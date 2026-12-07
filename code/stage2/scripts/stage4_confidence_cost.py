"""Local aggregate-only confidence proxy and computational cost audit.
Uses unchanged benchmark scoring, no model requests, no individual exports.
The normalized score mass is NOT calibrated confidence.
"""
import argparse, csv, hashlib, importlib.util, inspect, json, math
from pathlib import Path
from datetime import datetime, timezone
import numpy as np

N=500
THRESHOLD=0.90
SCALE=1_000_000
REQUIRED_STATS_SHA='6f4480f0222ed3a03949c91cc1980db5edd8dbcc72135c2be44fe340630eed4a'
RELEASES=['adult_k2','adult_k5','adult_k10','adult_k25','adult_k10_l2']

def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def js(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def jsonl(p):return [json.loads(x) for x in p.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
def put(p,rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load(p):
    require(sha(p)==REQUIRED_STATS_SHA,'Previously validated Stage 4 statistics script differs')
    spec=importlib.util.spec_from_file_location('validated_stats',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def confidence_proxy(scores):
    # Normalized likelihood-ratio mass of a single maximum scoring row,
    # assuming an exhaustive uniform-prior single-match model. Not calibrated.
    shifted=(scores.astype(np.float64)-float(np.max(scores)))/SCALE
    return 1.0/float(np.exp(shifted).sum())

def evaluator(l1):
    src=inspect.getsource(l1.aggregate_fixed_benchmark)
    anchor='                top1.append(min(max(1-greater,0),ties)/ties);top5.append(min(max(5-greater,0),ties)/ties)'
    require(src.count(anchor)==1,'Unexpected original scoring structure')
    src=src.replace(anchor,anchor+'\n                collect(rel,mode,confidence_proxy(score),top1[-1])',1)
    src=src.replace('def aggregate_fixed_benchmark(stage1,root,pred,b2):','def aggregate_fixed_benchmark(stage1,root,pred,b2,collect):',1)
    env=dict(vars(l1));env['confidence_proxy']=confidence_proxy
    exec(compile(src,'<original scoring with aggregate-only confidence audit>','exec'),env)
    return env['aggregate_fixed_benchmark']

def summarize(method,rel,mode,values,expected):
    a=np.asarray(values,float);require(a.shape==(N,2) and np.all(np.isfinite(a)) and np.all((a>=0)&(a<=1)),'Invalid score audit')
    require(math.isclose(float(a[:,1].mean()),expected,abs_tol=1e-8,rel_tol=0),'Existing aggregate mismatch')
    accepted=a[:,0]>=THRESHOLD;n=int(accepted.sum())
    return dict(method=method,release=rel,profile_type=mode,targets=N,threshold=THRESHOLD,accepted=n,coverage=n/N,expected_precision=float(a[accepted,1].mean()) if n else None,expected_correct_accepted=float(a[accepted,1].sum()),mean_proxy=float(a[:,0].mean()),all_target_expected_top1=expected)

def costs(root,inputs,l1_records):
    rows=[]
    def add(method,scope,combinations,pt,ot,seconds,basis,note):
        rows.append(dict(method=method,scope=scope,targets=N,combinations=combinations,prompt_tokens=pt,output_tokens=ot,measured_seconds=seconds,seconds_per_1000_targets=seconds*2 if seconds is not None else None,prompt_tokens_per_1000_targets=pt*2 if pt is not None else None,output_tokens_per_1000_targets=ot*2 if ot is not None else None,api_fee_cad=0 if method.startswith('L') else None,timing_basis=basis,limitations=note))
    b2=js(inputs/'b2_summary.json');require(b2['targets']==N and b2['status']=='PASS','B2 summary invalid')
    add('B1','all recorded conditions',None,None,None,None,'not recorded','No isolated wall time in supplied summary; do not estimate.')
    add('B2','5 releases, 3 conditions each',7500,None,None,float(b2['elapsed_seconds']),'original invocation wall time','Includes calibration and evaluation; scaling is descriptive, not a forecast.')
    add('B3','generator-aware extraction and reused B2 results',None,None,None,None,'not recorded','Extraction runtime unavailable; B2 linkage was reused, not independently timed.')
    for field in ('prompt_eval_count','eval_count','total_duration_ns'):
        require(all(isinstance(r.get(field),(int,float)) and r[field]>=0 for r in l1_records),'Missing L1 telemetry: '+field)
    add('L1','500 extraction calls reused across releases',500,sum(r['prompt_eval_count'] for r in l1_records),sum(r['eval_count'] for r in l1_records),sum(r['total_duration_ns'] for r in l1_records)/1e9,'sum of recorded Ollama total_duration','Excludes unrecorded failed attempts and downstream classical scoring; not wall-clock time.')
    for method,folder,fn,expected_n in [('L2','stage3_l2_sensitivity_cap96_ctx16384/evaluation_20261207_062221_925894Z','l2_aggregate.csv',10),('L3','stage3_l3_local/evaluation_20261207_141455_092673Z','l3_aggregate.csv',12)]:
        path=root/folder; data=read(path/fn); meta=js(path/(method.lower()+'_summary.json'))
        require(len(data)==expected_n and all(int(r['targets'])==N for r in data) and meta['status']=='COMPLETE_FIXED_COHORT' and meta['combinations']==expected_n*N,'Incomplete '+method)
        require(len({(r.get('release',r.get('condition')),r['profile_type']) for r in data})==expected_n,'Duplicate conditions')
        add(method,'all release/profile conditions'+(' and profile-only controls' if method=='L3' else ''),expected_n*N,sum(int(r['prompt_tokens']) for r in data),sum(int(r['output_tokens']) for r in data),sum(float(r['request_seconds']) for r in data),'sum of recorded request seconds (including pilot records)','Reported tokens may omit unsuccessful requests; excludes non-request overhead. No hosted API fee; power/hardware costs unmeasured.')
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--stage1',type=Path);a=p.parse_args()
    root=a.root.resolve();scripts=root/'scripts';inputs=root/'stage4_aggregate_inputs'
    stats=load(scripts/'stage4_linkage_statistics.py');l1=stats.load(scripts/'stage3_l1.py',stats.EXPECTED_L1_SHA)
    s1=a.stage1.resolve() if a.stage1 else l1.find_stage1(root)
    b2=root.parent/'stage3_b2_20261207_024556_948593Z'; bm=js(b2/'b2_summary.json');b3=js(inputs/'b3_summary.json');lm=js(inputs/'l1_summary.json')
    require(bm['status']=='PASS' and bm['targets']==N and bm['script_sha256']==l1.B2_SHA and bm['profile_sha256']==l1.PROFILE_SHA,'B2 metadata mismatch')
    require(b3['status']=='PASS' and b3['b2_input_equivalence'] and b3['exact_profiles']==N and b3['exact_attribute_positions']==N*8,'B3 equivalence missing')
    require(sha(b2/'b2_aggregate.csv')==b3['b2_aggregate_sha256'] and sha(b2/'b2_summary.json')==b3['b2_summary_sha256'],'B2 files changed')
    pp=root/'profiles/structured_profiles.csv';bp=root/'bio_v2_recovery/synthetic_bios.csv'
    require(sha(pp)==l1.PROFILE_SHA==b3['profile_sha256'] and sha(bp)==l1.BIO_SHA==b3['bio_sha256'],'Fixed inputs changed')
    for rel,digest in js(root/'results/profile_validation.json')['source_sha256'].items():require(sha(s1/rel)==digest,'Stage 1 input changed: '+rel)
    meta=js(root/'stage3_l1_local/run_metadata.json');require(meta['b2_weights_sha256']==sha(b2/'b2_calibration_weights.csv') and meta['profile_sha256']==l1.PROFILE_SHA and meta['bio_sha256']==l1.BIO_SHA and meta['script_sha256']==stats.EXPECTED_L1_SHA,'L1 metadata mismatch')
    prof=l1.unique(read(pp));records=jsonl(root/'stage3_l1_local/private_extraction_checkpoint.jsonl');domains=l1.domains(s1)
    pred={r['target_id']:l1.validate(r['fields'],domains) for r in records}
    require(len(records)==N and set(pred)==set(prof) and lm['status']=='COMPLETE' and lm['generated']==N,'Incomplete L1 checkpoint')
    require(sum(x['exact'] for x in l1.extraction_stats(pred,prof))==lm['exact_attribute_positions'],'L1 extraction mismatch')
    rows=[]; ev=evaluator(l1)
    for method,profiles,aggfile,modes in [('B2/B3',prof,'b3_aggregate.csv',{'bio_rule_extracted_QI':'bio_llm_extracted_QI','bio_rule_extracted_all':'bio_llm_extracted_all'}),('L1',pred,'l1_aggregate.csv',{'bio_llm_extracted_QI':'bio_llm_extracted_QI','bio_llm_extracted_all':'bio_llm_extracted_all'})]:
        print('Auditing existing scores: '+method,flush=True); store={}
        def collect(rel,mode,confidence,correct):store.setdefault((rel,mode),[]).append((confidence,correct))
        ev(s1,root,profiles,b2,collect)
        saved=read(inputs/aggfile);require(len(saved)==10,'Invalid saved aggregate length')
        for r in saved:
            mode=modes[r['profile_type']];rows.append(summarize(method,r['release'],mode,store[(r['release'],mode)],float(r['expected_top1'])))
    cost=costs(root,inputs,records)
    out=root/('stage4_confidence_cost_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ'));out.mkdir()
    put(out/'stage4_confidence_aggregate.csv',rows);put(out/'stage4_cost_aggregate.csv',cost)
    summary=dict(status='PASS',targets=N,threshold=THRESHOLD,confidence_conditions=len(rows),conditions_with_acceptances=sum(r['accepted']>0 for r in rows),cost_methods=len(cost),limitations='Fixed exploratory threshold chosen before inspecting confidence values, not preregistered. Normalized likelihood-ratio mass under uniform single-match prior and conditional-independence approximation; not calibrated probability. B2/B3 share equivalent inputs; L1 inherits classical scores. No L2/L3 model confidence recorded, no cross-model calibrated precision claim. Missing B1/B3 timings remain unavailable. Recorded local inference has zero API fees, but electricity/hardware and hosted costs are not measured. No model calls or individual results exported.',review_folder=str(out))
    (out/'stage4_confidence_cost_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
