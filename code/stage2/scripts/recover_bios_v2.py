"""Local, schema-constrained recovery of unfinished V2 biographies.
Keep original V2 checkpoint immutable; recovered and combined files are separate.
Place beside generate_bios_v2.py and prepare_profiles.py.
"""
import argparse
import hashlib
import json
from pathlib import Path
import generate_bios_v2 as v2

RECOVERY_PROMPT = (
    'For a fictional biography, select exactly one approved clause for each field. '
    'Return a JSON object keyed by the supplied field names, with the chosen clause '
    'as each value. Include all keys exactly once. Do not include additional keys, '
    'names, income, or other information. Approved choices:\n'
)

def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON key: ' + key)
        result[key] = value
    return result

def schema(p):
    opts = v2.alternatives(p)
    return {'type':'object', 'properties':{k:{'type':'string','enum':values} for k,values in opts.items()},
            'required':list(opts), 'additionalProperties':False}

def validate_response(p, response):
    obj = json.loads(response, object_pairs_hook=unique_object)
    opts = v2.alternatives(p)
    if not isinstance(obj, dict) or set(obj) != set(opts):
        raise ValueError('missing or unexpected fields')
    for k, values in opts.items():
        if not isinstance(obj[k],str) or obj[k] not in values:
            raise ValueError('unapproved clause for '+k)
    # Canonical field order; the local LLM selects every phrase.
    clauses = [obj[k] for k in opts]
    return v2.validate(p, {'clauses': clauses})

def read_jsonl(path):
    if not path.exists(): return []
    return [json.loads(line, object_pairs_hook=unique_object) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]

def append(path, rec):
    with path.open('a',encoding='utf-8') as f:
        f.write(json.dumps(rec,ensure_ascii=False)+'\n')

def load_checkpoint(path, byid):
    result = {}
    for rec in read_jsonl(path):
        tid = rec['target_id']
        if tid not in byid or tid in result:
            raise ValueError('unknown or duplicate checkpoint target: '+tid)
        clauses = v2.validate(byid[tid], {'clauses':rec['clauses']})
        if v2.render(clauses) != rec['bio']:
            raise ValueError('checkpoint rendering mismatch: '+tid)
        result[tid] = rec
    return result

def save_json(path, obj):
    path.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf-8')

def self_test():
    p = dict.fromkeys(v2.FIELDS,'')
    p.update(age='35',native_country='Canada',hours_per_week='40')
    opts = v2.alternatives(p)
    obj = {k:choices[0] for k,choices in opts.items()}
    assert validate_response(p,json.dumps(obj)) == list(obj.values())
    invalid = [dict(obj,age=obj['hours_per_week']), {k:v for k,v in obj.items() if k!='age'}, dict(obj,income='unknown'), dict(obj,occupation='unknown')]
    for case in invalid:
        try: validate_response(p,json.dumps(case))
        except ValueError: pass
        else: raise AssertionError('invalid accepted')
    duplicated = json.dumps(obj)[:-1]+', "native_country": '+json.dumps(obj['native_country'])+'}'
    try: validate_response(p,duplicated)
    except ValueError: pass
    else: raise AssertionError('duplicate key accepted')
    print('Offline self-test passed: valid case accepted and 5 invalid cases rejected.')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--model',default='qwen2.5:3b')
    ap.add_argument('--confirm-offline',action='store_true')
    ap.add_argument('--self-test',action='store_true')
    a=ap.parse_args()
    if a.self_test: self_test(); return
    if not a.confirm_offline: ap.error('Confirm local-only generation; disable cloud and disconnect internet as a precaution.')
    if 'cloud' in a.model.lower() or '/' in a.model: ap.error('Use a local model tag.')
    root=a.root; source=root/'profiles'/'structured_profiles.csv'; old=root/'bio_v2'; out=root/'bio_v2_recovery'
    profiles=v2.read(source); byid={p['target_id']:p for p in profiles}
    if len(profiles)!=500 or len(byid)!=500: raise SystemExit('Expected 500 unique structured targets.')
    oldmeta=json.loads((old/'bio_run_metadata.json').read_text(encoding='utf-8'))
    if oldmeta['profile_sha256']!=v2.sha(source) or oldmeta['script_sha256']!=v2.sha(Path(v2.__file__)) or oldmeta['model']!=a.model:
        raise SystemExit('Original V2 metadata does not match inputs, script, or model tag. Do not mix runs.')
    original=load_checkpoint(old/'bio_checkpoint.jsonl',byid)
    if not original: raise SystemExit('No original accepted biographies found.')
    tags=v2.request('/api/tags')['models']; version=v2.request('/api/version').get('version','unknown')
    model=next((m for m in tags if a.model in (m.get('name'),m.get('model'))),None)
    if not model or model.get('digest')!=oldmeta['model_digest']:
        raise SystemExit('Local model digest differs from the original V2 run.')
    out.mkdir(exist_ok=True)
    ck=out/'recovery_checkpoint.jsonl'; err=out/'recovery_errors.jsonl'; mp=out/'recovery_metadata.json'
    meta={'original_checkpoint_sha256':v2.sha(old/'bio_checkpoint.jsonl'), 'original_metadata_sha256':v2.sha(old/'bio_run_metadata.json'), 'original_accepted':len(original),'profile_sha256':v2.sha(source),'model':a.model,'model_digest':model['digest'],'ollama_version':version,'script_sha256':v2.sha(Path(__file__)),'prompt_sha256':hashlib.sha256(RECOVERY_PROMPT.encode()).hexdigest(),'method':'field-keyed JSON enums, LLM selects approved phrases, deterministic field order and rendering','temperature':0.3,'seed_base':65507000,'num_predict':512}
    if mp.exists():
        if json.loads(mp.read_text(encoding='utf-8'))!=meta: raise SystemExit('Recovery settings or source checkpoint changed; preserve both runs and investigate.')
    elif ck.exists(): raise SystemExit('Recovery checkpoint exists without metadata.')
    else: save_json(mp,meta)
    recovered=load_checkpoint(ck,byid)
    if set(original)&set(recovered): raise SystemExit('Overlapping original and recovered IDs.')
    attempts={}
    for r in read_jsonl(err): attempts[r['target_id']]=max(attempts.get(r['target_id'],0),r['attempt'])
    print(f'Preserved {len(original)} original biographies; {len(recovered)} previously recovered.',flush=True)
    for i,p in enumerate(profiles,1):
        tid=p['target_id']
        if tid in original or tid in recovered: continue
        opts=v2.alternatives(p); prompt=RECOVERY_PROMPT+json.dumps(opts,ensure_ascii=False)
        prev=attempts.get(tid,0)
        for n in range(prev+1,prev+5):
            try:
                response=v2.request('/api/generate',{'model':a.model,'prompt':prompt,'format':schema(p),'stream':False,'options':{'temperature':0.3,'num_predict':512,'seed':65507000+i*10000+n},'keep_alive':'10m'})
                clauses=validate_response(p,response['response'])
                rec={'target_id':tid,'clauses':clauses,'bio':v2.render(clauses),'attempt':n,'prompt_eval_count':response.get('prompt_eval_count'),'eval_count':response.get('eval_count'),'total_duration_ns':response.get('total_duration'),'generation_method':'field_keyed_recovery'}
                append(ck,rec); recovered[tid]=rec
                print(f'{len(original)+len(recovered)}/500 accepted ({tid} recovered)',flush=True); break
            except Exception as e:
                append(err,{'target_id':tid,'attempt':n,'error':str(e)})
                print(f'{tid} recovery attempt {n} failed: {e}',flush=True)
        else: print(f'{tid} deferred; rerun recovery to retry.',flush=True)
    combined={**original,**recovered}
    ordered=[combined[p['target_id']] for p in profiles if p['target_id'] in combined]
    complete=len(ordered)==500
    output=out/('synthetic_bios.csv' if complete else 'synthetic_bios_partial.csv')
    v2.write(output,[{'target_id':r['target_id'],'bio':r['bio']} for r in ordered],['target_id','bio'])
    audit=out/('bio_review_all.csv' if complete else f'bio_review_partial_{len(ordered)}.csv')
    if not audit.exists():
        v2.write(audit,[{**byid[r['target_id']],'bio':r['bio'],'all_present_facts_preserved':'','no_added_facts':'','review_notes':''} for r in ordered],['target_id']+v2.FIELDS+['bio','all_present_facts_preserved','no_added_facts','review_notes'])
    v2.write(out/'generation_provenance.csv',[{'target_id':r['target_id'],'generation_method':'field_keyed_recovery' if r['target_id'] in recovered else 'original_v2'} for r in ordered],['target_id','generation_method'])
    summary={'generated':len(ordered),'expected':500,'complete_generation':complete,'original_v2':len(original),'recovered':len(recovered),'missing_ids':[p['target_id'] for p in profiles if p['target_id'] not in combined],'actual_output':output.name,'full_review_file':audit.name,'semantic_review':'pending','method':'original V2 plus field-keyed recovery; constrained LLM selection, not free-form prose'}
    save_json(out/'bio_generation_summary.json',summary); print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
