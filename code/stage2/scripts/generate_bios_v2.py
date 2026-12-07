"""Stage 2 v2: local LLM selects and orders approved natural-language clauses.
The final prose is rendered from the model's JSON selections, not free-form LLM prose.
No fallback text, record IDs, income, or external requests. Requires prepare_profiles.py.
"""
import argparse, json, hashlib, random, urllib.request
from pathlib import Path
from prepare_profiles import FIELDS, read, write, sha

BASE='http://127.0.0.1:11434'
OPENER=urllib.request.build_opener(urllib.request.ProxyHandler({}))
PROMPT='''Write a short fictional profile by selecting exactly ONE natural-language clause for each supplied field, and ordering the clauses in a natural biographical order. Choose only from the approved clauses. Return a JSON object with a single key "clauses" containing the selected strings in your preferred order. Never add facts, names, identifiers, or income. Missing fields must not be described. The final writer will add the subject "This person" or "The individual" and punctuation. Use every supplied field exactly once. Approved alternatives by field:\n'''
SEX={'Male':'male','Female':'female'}
RACE={'White':'White','Black':'Black','Amer-Indian-Eskimo':'American Indian or Eskimo','Asian-Pac-Islander':'Asian or Pacific Islander','Other':'Other'}
MARITAL={'Married-civ-spouse':('is married to a civilian spouse','has a civilian spouse'),'Married-AF-spouse':('is married to a member of the armed forces','has a spouse in the armed forces'),'Married-spouse-absent':('is married with a spouse absent','has an absent spouse'),'Never-married':('has never married','has never been married'),'Divorced':('is divorced','has been divorced'),'Separated':('is separated','has a marital status of separated'),'Widowed':('is widowed','has a marital status of widowed')}
EDU={'Preschool':'preschool education','1st-4th':'education in grades 1 through 4','5th-6th':'education in grades 5 through 6','7th-8th':'education in grades 7 through 8','9th':'9th-grade education','10th':'10th-grade education','11th':'11th-grade education','12th':'12th-grade education','HS-grad':'a high school diploma','Some-college':'some college education','Assoc-acdm':'an academic associate degree','Assoc-voc':'a vocational associate degree','Bachelors':"a bachelor's degree",'Masters':"a master's degree",'Prof-school':'a professional school degree','Doctorate':'a doctorate'}
OCC={'Adm-clerical':'administrative or clerical work','Armed-Forces':'the armed forces','Craft-repair':'craft or repair work','Exec-managerial':'executive or managerial work','Farming-fishing':'farming or fishing work','Handlers-cleaners':'handling or cleaning work','Machine-op-inspct':'machine operation or inspection','Other-service':'other service work','Priv-house-serv':'private household service','Prof-specialty':'a professional specialty','Protective-serv':'protective services','Sales':'sales','Tech-support':'technical support','Transport-moving':'transportation or moving work'}
COUNTRY={'United-States':'the United States','Philippines':'the Philippines','Puerto-Rico':'Puerto Rico','Holand-Netherlands':'the Netherlands','South':'South (dataset category)','Outlying-US(Guam-USVI-etc)':'outlying US territories (dataset category)','Trinadad&Tobago':'Trinidad and Tobago','Hong':'Hong (dataset category)','England':'England','Scotland':'Scotland'}

def alternatives(p):
    out={}
    for f in FIELDS:
        v=p[f]
        if not v: continue
        if f=='age': a=[f'is {v} years old',f'is aged {v}']
        elif f=='sex': a=[f'is {SEX[v]}',f'has a recorded sex of {SEX[v]}']
        elif f=='race': a=[f'is in the {RACE[v]} racial category',f'has a recorded racial category of {RACE[v]}']
        elif f=='marital_status': a=list(MARITAL[v])
        elif f=='education': a=[f'has {EDU[v]}',f'has an educational background of {EDU[v]}']
        elif f=='native_country':
            c=COUNTRY.get(v,v.replace('-',' ')); a=[f'is originally from {c}',f'has a native country of {c}']
        elif f=='occupation': a=[f'works in {OCC[v]}',f'has an occupation in {OCC[v]}']
        elif f=='hours_per_week': a=[f'works {v} hours per week',f'usually works {v} hours each week']
        out[f]=a
    return out

def make_prompt(p,feedback=''):
    opts=alternatives(p)
    return PROMPT+json.dumps(opts,ensure_ascii=False)+(f'\nPrevious attempt failed: {feedback}. Use every field exactly once.' if feedback else '')

def schema(p):
    opts=alternatives(p); n=len(opts)
    return {'type':'object','properties':{'clauses':{'type':'array','items':{'type':'string','enum':[s for values in opts.values() for s in values]},'minItems':n,'maxItems':n}},'required':['clauses'],'additionalProperties':False}

def validate(p,obj):
    opts=alternatives(p); lookup={s:f for f,values in opts.items() for s in values}
    if not isinstance(obj,dict) or set(obj)!={'clauses'} or not isinstance(obj['clauses'],list): raise ValueError('expected JSON object with clauses array')
    seen=set()
    for c in obj['clauses']:
        if not isinstance(c,str) or c not in lookup: raise ValueError('unapproved clause')
        f=lookup[c]
        if f in seen: raise ValueError('duplicate field '+f)
        seen.add(f)
    if seen!=set(opts): raise ValueError('missing fields: '+', '.join(sorted(set(opts)-seen)))
    return obj['clauses']

def render(clauses):
    # Only punctuation and neutral subject insertion; model chose phrases and order.
    sentences=[]
    for i in range(0,len(clauses),3):
        group=clauses[i:i+3]; subject=('This person','The individual','This individual')[i//3]
        if len(group)==1: body=group[0]
        elif len(group)==2: body=group[0]+' and '+group[1]
        else: body=', '.join(group[:-1])+', and '+group[-1]
        sentences.append(subject+' '+body+'.')
    return ' '.join(sentences)

def request(path,payload=None):
    body=None if payload is None else json.dumps(payload).encode()
    req=urllib.request.Request(BASE+path,data=body,headers={'Content-Type':'application/json'})
    with OPENER.open(req,timeout=180) as r: return json.load(r)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]); ap.add_argument('--model',required=True); ap.add_argument('--limit',type=int,default=500); ap.add_argument('--confirm-offline',action='store_true'); a=ap.parse_args()
    if not a.confirm_offline: ap.error('Disable Ollama cloud and disconnect internet first.')
    if 'cloud' in a.model.lower() or '/' in a.model: ap.error('Use a standard local model tag.')
    if not 1<=a.limit<=500: ap.error('Limit must be 1–500.')
    root=a.root; source=root/'profiles'/'structured_profiles.csv'; profiles=read(source)
    if len(profiles)!=500 or len({p['target_id'] for p in profiles})!=500: raise SystemExit('Unexpected profile count or duplicate target IDs.')
    # v2 uses separate paths, preserving original pilot and metadata.
    outdir=root/'bio_v2'; outdir.mkdir(exist_ok=True)
    for p in profiles: alternatives(p)  # fail early if unsupported value
    try: tags=request('/api/tags')['models']; version=request('/api/version').get('version','unknown')
    except Exception as e: raise SystemExit(f'Cannot connect to local Ollama: {e}')
    model=next((m for m in tags if a.model in (m.get('name'),m.get('model'))),None)
    if not model or not model.get('digest'): raise SystemExit('Model not available locally.')
    meta={'profile_sha256':sha(source),'model':a.model,'model_digest':model['digest'],'ollama_version':version,'prompt_sha256':hashlib.sha256(PROMPT.encode()).hexdigest(),'script_sha256':sha(Path(__file__)),'temperature':0.3,'num_predict':512,'seed_base':65505000,'mode':'constrained local LLM clause selection and ordering; deterministic subject and punctuation'}
    metap=outdir/'bio_run_metadata.json'; ck=outdir/'bio_checkpoint.jsonl'; errors=outdir/'bio_errors.jsonl'
    if metap.exists():
        if json.loads(metap.read_text(encoding='utf-8'))!=meta: raise SystemExit('V2 settings changed: preserve the run directory and start a new run before mixing outputs.')
    elif ck.exists(): raise SystemExit('Checkpoint exists without metadata; inspect before resuming.')
    else: metap.write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    completed={}; byid={p['target_id']:p for p in profiles}
    if ck.exists():
        for line in ck.read_text(encoding='utf-8').splitlines():
            if line.strip():
                r=json.loads(line); clauses=validate(byid[r['target_id']],{'clauses':r['clauses']})
                if render(clauses)!=r['bio']: raise SystemExit('Checkpoint rendering mismatch.')
                completed[r['target_id']]=r
    failures={}
    if errors.exists():
        for line in errors.read_text(encoding='utf-8').splitlines():
            if line.strip():
                r=json.loads(line); failures[r['target_id']]=max(failures.get(r['target_id'],0),r['attempt'])
    for i,p in enumerate(profiles[:a.limit],1):
        tid=p['target_id']
        if tid in completed: continue
        feedback=''; previous=failures.get(tid,0)
        for attempt in range(previous,previous+4):
            try:
                response=request('/api/generate',{'model':a.model,'prompt':make_prompt(p,feedback),'format':schema(p),'stream':False,'options':{'temperature':0.3,'num_predict':512,'seed':65505000+i*10000+attempt},'keep_alive':'10m'})
                clauses=validate(p,json.loads(response['response'])); bio=render(clauses)
                rec={'target_id':tid,'clauses':clauses,'bio':bio,'attempt':attempt+1,'prompt_eval_count':response.get('prompt_eval_count'),'eval_count':response.get('eval_count'),'total_duration_ns':response.get('total_duration')}
                with ck.open('a',encoding='utf-8') as f: f.write(json.dumps(rec,ensure_ascii=False)+'\n')
                completed[tid]=rec; print(f'{len(completed)}/500 accepted (v2)',flush=True); break
            except Exception as e:
                # Do not feed arbitrary model text or exception contents into later prompts.
                feedback='invalid JSON, repeated or missing field, or unapproved wording'
                with errors.open('a',encoding='utf-8') as f: f.write(json.dumps({'target_id':tid,'attempt':attempt+1,'error':str(e)})+'\n')
                print(f'{tid} attempt {attempt+1} failed: {e}',flush=True)
        else: print(f'{tid} deferred; rerun to retry.',flush=True)
    ordered=[completed[p['target_id']] for p in profiles if p['target_id'] in completed]
    out=outdir/('synthetic_bios.csv' if len(ordered)==500 else 'synthetic_bios_partial.csv')
    write(out,[{'target_id':r['target_id'],'bio':r['bio']} for r in ordered],['target_id','bio'])
    selected=random.Random(65504000).sample(ordered,min(50,len(ordered)))
    audit=[{**byid[r['target_id']],'bio':r['bio'],'all_present_facts_preserved':'','no_added_facts':'','review_notes':''} for r in selected]
    fields=['target_id']+FIELDS+['bio','all_present_facts_preserved','no_added_facts','review_notes']
    audit_path=outdir/('bio_review_50.csv' if len(ordered)==500 else f'bio_review_partial_{len(ordered)}.csv')
    if not audit_path.exists(): write(audit_path,audit,fields)
    # Separate all-output review file; never overwrite prior annotations.
    if len(ordered)==500 and not (outdir/'bio_review_all.csv').exists():
        write(outdir/'bio_review_all.csv',[{**byid[r['target_id']],'bio':r['bio'],'all_present_facts_preserved':'','no_added_facts':'','review_notes':''} for r in ordered],fields)
    summary={'generated':len(ordered),'expected':500,'automatic_screen':'every nonmissing field represented by exactly one approved field-specific clause; no unapproved clauses','semantic_review':'pending; audit category mappings and generated biographies','complete_generation':len(ordered)==500,'model':a.model,'actual_output':out.name,'method':'constrained LLM clause selection and ordering; deterministic rendering, not unrestricted prose'}
    (outdir/'bio_generation_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2)); print('Review outputs; do not claim free-form generation or manual validation unless performed.')
if __name__=='__main__': main()
