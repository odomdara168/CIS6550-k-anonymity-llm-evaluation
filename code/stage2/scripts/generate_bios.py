"""Generate paired biographies using an installed *local* Ollama model.
Never transmits ground truth, income or record IDs; requires offline local execution.
"""
import argparse,csv,json,re,hashlib,urllib.request,urllib.error,time,random
from pathlib import Path
from prepare_profiles import FIELDS, read, write, sha

BASE='http://127.0.0.1:11434'
OPENER=urllib.request.build_opener(urllib.request.ProxyHandler({}))
PROMPT='''Write a short fictional profile in natural English, using ONLY the facts below. Include every supplied fact, preserve meaning exactly, do not guess absent facts, and do not add names, locations beyond native country, employers, years, salary, income, hobbies or other information. Native country is origin, not current residence; race and sex are dataset labels, not inferred from other information. Use digits for age and weekly hours if supplied. Vary phrasing naturally. Return only a 1–3 sentence biography, without headings, bullet lists or commentary. Do not mention that the facts came from a dataset.\nFacts: '''
LABELS={'age':'age in years','sex':'sex','race':'race category','marital_status':'marital status','education':'education category','native_country':'native country','occupation':'occupation category','hours_per_week':'usual hours worked per week'}
FINANCIAL=re.compile(r'\$|\b(?:income|salary|earnings|wage[s]?|50k|dollars)\b',re.I)

def request(path, payload=None):
    body=None if payload is None else json.dumps(payload).encode()
    req=urllib.request.Request(BASE+path,data=body,headers={'Content-Type':'application/json'})
    with OPENER.open(req,timeout=180) as r: return json.load(r)

def make_prompt(p):
    return PROMPT+json.dumps({LABELS[f]:p[f] for f in FIELDS if p[f]},ensure_ascii=False)

def checks(p,bio):
    reasons=[]
    if not (8<=len(bio.split())<=125): reasons.append('word count outside 8–125')
    if FINANCIAL.search(bio): reasons.append('financial information mentioned')
    if re.search(r'\bT\d{4}\b|\brecord_id\b|\btarget_id\b',bio,re.I): reasons.append('identifier mentioned')
    expected={p[f] for f in ('age','hours_per_week') if p[f]}
    allowed=expected|set(re.findall(r'\d+',p['education']))
    got=set(re.findall(r'\b\d+\b',bio))
    if not expected<=got or not got<=allowed: reasons.append('numeric values missing or invented')
    if '\n' in bio: reasons.append('multiple lines')
    return reasons

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]); ap.add_argument('--model',required=True); ap.add_argument('--limit',type=int,default=500); ap.add_argument('--confirm-offline',action='store_true',help='Confirm cloud features disabled and network disconnected after model download'); a=ap.parse_args()
    if not a.confirm_offline: ap.error('Disable Ollama cloud features and disconnect internet after downloading model; then use --confirm-offline.')
    if 'cloud' in a.model.lower() or '/' in a.model: ap.error('Use a locally downloaded standard model tag, not a cloud or remote model.')
    if not 1<=a.limit<=500: ap.error('--limit must be 1–500')
    root=a.root; source=root/'profiles'/'structured_profiles.csv'; profiles=read(source); assert len(profiles)==500
    try: tags=request('/api/tags')['models']; version=request('/api/version').get('version','unknown')
    except Exception as e: raise SystemExit(f'Cannot connect to local Ollama: {e}. Start Ollama and try again.')
    model=next((m for m in tags if a.model in (m.get('name'),m.get('model'))),None)
    if not model or not model.get('digest'): raise SystemExit('Model is not available locally. Download it first, then disconnect internet.')
    meta={'profile_sha256':sha(source),'model':a.model,'model_digest':model['digest'],'ollama_version':version,'prompt_sha256':hashlib.sha256(PROMPT.encode()).hexdigest(),'script_sha256':sha(Path(__file__)),'temperature':0.25,'num_predict':160,'seed_base':65503000,'mode':'local per-target generation'}
    metap=root/'results'/'bio_run_metadata.json'; ck=root/'private_evaluation'/'bio_checkpoint.jsonl'; errors=root/'private_evaluation'/'bio_errors.jsonl'; completed={}
    if metap.exists():
        if json.loads(metap.read_text(encoding='utf-8'))!=meta: raise SystemExit('Run settings changed; archive existing metadata and checkpoints before starting another run.')
    else: metap.write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    if ck.exists():
        for line in ck.read_text(encoding='utf-8').splitlines():
            if line.strip():
                r=json.loads(line); completed[r['target_id']]=r
    failures={}
    if errors.exists():
        for line in errors.read_text(encoding='utf-8').splitlines():
            if line.strip():
                r=json.loads(line); failures[r['target_id']]=max(failures.get(r['target_id'],0),r['attempt'])
    for i,p in enumerate(profiles[:a.limit],1):
        tid=p['target_id']
        if tid in completed: continue
        previous=failures.get(tid,0)
        for attempt in range(previous,previous+3):
            try:
                response=request('/api/generate',{'model':a.model,'prompt':make_prompt(p),'stream':False,'options':{'temperature':0.25,'num_predict':160,'seed':65503000+i*10000+attempt},'keep_alive':'10m'})
                bio=response['response'].strip().strip('"'); reasons=checks(p,bio)
                if reasons: raise ValueError('; '.join(reasons))
                rec={'target_id':tid,'bio':bio,'attempt':attempt+1,'prompt_eval_count':response.get('prompt_eval_count'),'eval_count':response.get('eval_count'),'total_duration_ns':response.get('total_duration')}
                with ck.open('a',encoding='utf-8') as f: f.write(json.dumps(rec,ensure_ascii=False)+'\n')
                completed[tid]=rec; print(f'{len(completed)}/500 accepted',flush=True); break
            except Exception as e:
                with errors.open('a',encoding='utf-8') as f: f.write(json.dumps({'target_id':tid,'attempt':attempt+1,'error':str(e)})+'\n')
                print(f'{tid} attempt {attempt+1} failed: {e}',flush=True)
        else: print(f'{tid} deferred; rerun to retry.',flush=True)
    ordered=[completed[p['target_id']] for p in profiles if p['target_id'] in completed]
    out=root/'profiles'/('synthetic_bios.csv' if len(ordered)==500 else 'synthetic_bios_partial.csv')
    write(out,[{'target_id':r['target_id'],'bio':r['bio']} for r in ordered],['target_id','bio'])
    selected=random.Random(65504000).sample(ordered,min(50,len(ordered)))
    source_byid={p['target_id']:p for p in profiles}
    audit=[{**source_byid[r['target_id']], 'bio':r['bio'],'all_present_facts_preserved':'','no_added_facts':'','review_notes':''} for r in selected]
    audit_path=root/'private_evaluation'/('bio_review_50.csv' if len(ordered)==500 else 'bio_review_partial.csv')
    if not audit_path.exists(): write(audit_path,audit,['target_id']+FIELDS+['bio','all_present_facts_preserved','no_added_facts','review_notes'])
    summary={'generated':len(ordered),'expected':500,'automatic_screen':'numeric agreement, financial/identifier terms, word count and format only','semantic_review':'pending; inspect audit CSV, ideally review all 500','complete_generation':len(ordered)==500,'model':a.model,'actual_output':out.name}
    (root/'results'/'bio_generation_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2)); print('Do not claim semantic validation until review has been completed.')
if __name__=='__main__':main()
