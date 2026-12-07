"""Read-only local statistical audit of completed fixed-cohort B1/B2/B3/L1 experiments.
Uses the original score calculations unchanged, captures only expected correctness
probabilities in RAM, validates means against saved aggregate CSVs, exports aggregates.
No model requests, no identities or individual results exported. Run in Stage 2 root.
"""
import argparse, csv, hashlib, importlib.util, inspect, json, math, textwrap
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

N=500
SEED=65504002
REPS=5000
EXPECTED_B1_SHA='0f4e77586cbfa7b57abd6916767118af32a0c3d0aa86fee0efcaed189e7335c5'
EXPECTED_L1_SHA='122fb172a53b4b8c46c2f9ac00efe1f82b2686a7118ac0303ef338e1d6463cea'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def js(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def require(ok,msg):
    if not ok: raise ValueError(msg)
def load(path,expected):
    require(sha(path)==expected,'Original script hash mismatch: '+path.name)
    spec=importlib.util.spec_from_file_location('original_'+path.stem,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def inject(fn,anchor,replacement):
    src=inspect.getsource(fn)
    require(src.count(anchor)==1,'Unexpected original evaluator structure')
    return src.replace(anchor,replacement,1)

def b1_evaluator(mod):
    # Only the original B1 evaluation block; no original main, file writing or preflight side effects.
    src=inspect.getsource(mod.main)
    start=src.index('    runs={x[\'release\']')
    end=src.index('    out=s2.parent/',start)
    body=src[start:end]
    anchor='            results.append('
    require(body.count(anchor)==1,'Unexpected B1 evaluation structure')
    body=body.replace(anchor,'            capture(release,mode,p1,p5)\n'+anchor)
    env=dict(vars(mod))
    exec(compile('def evaluate(s1, s2, prof, clean, truth, check, capture):\n'+body+'    return results\n','<original B1 read-only evaluation>','exec'),env)
    return env['evaluate']

def l1_evaluator(mod):
    anchor="            k=int(cfg[rel]['k']);v=float(np.mean(top1));"
    src=inject(mod.aggregate_fixed_benchmark,anchor,'            capture(rel,mode,top1,top5)\n'+anchor)
    src=src.replace('def aggregate_fixed_benchmark(stage1,root,pred,b2):','def aggregate_fixed_benchmark(stage1,root,pred,b2,capture):',1)
    env=dict(vars(mod));exec(compile(src,'<original L1 evaluation with aggregate capture>','exec'),env)
    return env['aggregate_fixed_benchmark']

def capture_into(store,method):
    def capture(rel,mode,p1,p5):
        for metric,values in [('top1',p1),('top5',p5)]:
            a=np.asarray(values,dtype=float)
            require(a.shape==(N,) and np.all(np.isfinite(a)) and np.all((a>=0)&(a<=1)),'Invalid expected outcome vector')
            key=(method,rel,mode,metric);require(key not in store,'Duplicate metric vector');store[key]=a
    return capture

def verify(store,method,path,mode_map=None,tol=1e-8):
    rows=read(path); require(len(rows)>0,'Empty saved aggregate: '+path.name)
    seen=set();checks=0
    for r in rows:
        mode=r['profile_type'];rel=r['release']
        if mode_map is not None:
            if mode not in mode_map: continue
            mode=mode_map[mode]
        require(int(r['targets'])==N and (rel,mode) not in seen,'Invalid saved aggregate cohort or duplicate')
        seen.add((rel,mode))
        for metric in ('top1','top5'):
            arr=store[(method,rel,mode,metric)]
            require(math.isclose(float(arr.mean()),float(r['expected_'+metric]),rel_tol=0,abs_tol=tol),'Saved aggregate mismatch: '+path.name+' '+rel+' '+mode+' '+metric)
            checks+=1
    require(checks>0,'No comparison rows in '+path.name)
    return checks

def contrast(index,a,b,rel,metric,label_a,label_b):
    diff=a-b; lo,hi=np.quantile(diff[index].mean(axis=1),[.025,.975])
    return {'release':rel,'metric':metric,'method_a':label_a,'method_b':label_b,'targets':N,'a_percent':100*float(a.mean()),'b_percent':100*float(b.mean()),'difference_pp':100*float(diff.mean()),'bootstrap_ci95_low_pp':100*float(lo),'bootstrap_ci95_high_pp':100*float(hi)}

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--stage1',type=Path);a=ap.parse_args()
    root=a.root.resolve(); scripts=root/'scripts'; inputs=root/'stage4_aggregate_inputs'
    b1=load(scripts/'stage3_preflight_b1.py',EXPECTED_B1_SHA); l1=load(scripts/'stage3_l1.py',EXPECTED_L1_SHA)
    s1=a.stage1.resolve() if a.stage1 else l1.find_stage1(root)
    b2=root.parent/'stage3_b2_20261207_024556_948593Z'
    bm=js(b2/'b2_summary.json');b3m=js(inputs/'b3_summary.json');l1m=js(inputs/'l1_summary.json')
    require(bm['status']=='PASS' and bm['targets']==N and bm['profile_sha256']==l1.PROFILE_SHA and bm['script_sha256']==l1.B2_SHA,'B2 metadata mismatch')
    require(b3m['status']=='PASS' and b3m['b2_input_equivalence'] is True and b3m['exact_profiles']==N and b3m['exact_attribute_positions']==N*8,'B3 equivalence not established')
    require(sha(b2/'b2_aggregate.csv')==b3m['b2_aggregate_sha256'] and sha(b2/'b2_summary.json')==b3m['b2_summary_sha256'],'B2/B3 hashes mismatch')
    profile=root/'profiles/structured_profiles.csv';bio=root/'bio_v2_recovery/synthetic_bios.csv'
    require(sha(profile)==l1.PROFILE_SHA==b3m['profile_sha256'] and sha(bio)==l1.BIO_SHA==b3m['bio_sha256'],'Fixed inputs changed')
    for rel,digest in js(root/'results/profile_validation.json')['source_sha256'].items(): require(sha(s1/rel)==digest,'Stage 1 input hash mismatch: '+rel)
    meta=js(root/'stage3_l1_local/run_metadata.json')
    require(meta['b2_weights_sha256']==sha(b2/'b2_calibration_weights.csv') and meta['profile_sha256']==l1.PROFILE_SHA and meta['bio_sha256']==l1.BIO_SHA and meta['script_sha256']==EXPECTED_L1_SHA,'L1 checkpoint metadata mismatch')
    prof=l1.unique(read(profile));clean=l1.unique(read(root/'private_evaluation/clean_qi_control.csv'));truth=l1.unique(read(root/'private_evaluation/ground_truth.csv'))
    records=b1.jsonl(root/'stage3_l1_local/private_extraction_checkpoint.jsonl'); domains=l1.domains(s1)
    pred={r['target_id']:l1.validate(r['fields'],domains) for r in records}
    require(len(records)==N and set(pred)==set(prof) and l1m['status']=='COMPLETE' and l1m['generated']==N,'Incomplete L1 checkpoint')
    stats=l1.extraction_stats(pred,prof)
    require(sum(x['exact'] for x in stats)==l1m['exact_attribute_positions'] and sum(all(pred[t][f]==prof[t][f] for f in l1.FIELDS) for t in pred)==l1m['exact_profiles'],'L1 extraction results changed')
    store={}; print('Rechecking B1 expected scores...',flush=True)
    b1_evaluator(b1)(s1,root,prof,clean,truth,lambda label,ok:require(ok,label),capture_into(store,'B1'))
    ev=l1_evaluator(l1); print('Rechecking B2/B3 expected scores with existing weights...',flush=True)
    ev(s1,root,prof,b2,capture_into(store,'B2/B3'))
    print('Rechecking L1 expected scores with existing weights...',flush=True)
    ev(s1,root,pred,b2,capture_into(store,'L1'))
    qi='bio_llm_extracted_QI';allf='bio_llm_extracted_all'
    checks=verify(store,'B1',inputs/'b1_aggregate.csv')
    checks+=verify(store,'B2/B3',inputs/'b2_aggregate.csv',{'noisy_structured_QI':qi,'noisy_structured_all':allf})
    checks+=verify(store,'B2/B3',inputs/'b3_aggregate.csv',{'bio_rule_extracted_QI':qi,'bio_rule_extracted_all':allf})
    checks+=verify(store,'L1',inputs/'l1_aggregate.csv')
    require(checks==80,'Unexpected number of saved aggregate checks')
    index=np.random.default_rng(SEED).integers(0,N,(REPS,N));rows=[]
    for rel in l1.RELEASES:
        for metric in ('top1','top5'):
            comparisons=[(('B1','noisy_structured_QI'),('B1','clean_QI_control'),'B1 noisy QIs','B1 clean QIs'),(('B2/B3',qi),('B1','noisy_structured_QI'),'B2 noisy QIs','B1 noisy QIs'),(('B2/B3',allf),('B2/B3',qi),'B2 all fields','B2 QIs only'),(('L1',qi),('B2/B3',qi),'L1 biography QIs','B3 biography QIs'),(('L1',allf),('B2/B3',allf),'L1 biography all fields','B3 biography all fields')]
            for (am,ap),(bm,bp),al,bl in comparisons:
                rows.append(contrast(index,store[am,rel,ap,metric],store[bm,rel,bp,metric],rel,metric,al,bl))
    out=root/('stage4_linkage_stats_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ'));out.mkdir()
    with (out/'stage4_linkage_paired_aggregate.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary={'status':'PASS','targets':N,'aggregate_mean_checks':checks,'comparisons':len(rows),'bootstrap_replicates':REPS,'seed':SEED,'limitations':'Expected tie-averaged outcomes, not observed binary predictions; no McNemar test. Fixed-cohort paired bootstrap assumes independent targets, intervals are exploratory and unadjusted for multiple comparisons. B3 linkage is derived from verified B2 input equivalence. No confidence threshold or run-to-run variance assessed. No model calls or target-level exports.','review_folder':str(out)}
    (out/'stage4_linkage_paired_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
