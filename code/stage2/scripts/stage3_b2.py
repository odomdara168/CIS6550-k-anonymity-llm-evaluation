"""CIS6550 B2: supervised, Fellegi-Sunter-style benchmark-only aggregate experiment.
No network, no names or individual predictions exported. Reads Stage 1/2; new output directory only.
Run with Python 3 and NumPy. Keep all source data local.
"""
import argparse, csv, json, hashlib, random, math, time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

QIS=['age','sex','race','marital_status','education','native_country']
FIELDS=QIS+['occupation','hours_per_week']
RELEASES=['adult_k2','adult_k5','adult_k10','adult_k25','adult_k10_l2']
IDS={f'T{i:04d}' for i in range(1,501)}
SEED=65503002
SCALE=1_000_000

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p, rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def unique(rows):
    d={r['target_id']:r for r in rows}
    if len(rows)!=500 or set(d)!=IDS:raise ValueError('Expected 500 unique target IDs')
    return d
def find_stage1(s2):
    candidates=[p/q for p in (s2.parent,s2.parent.parent) for q in (Path('CIS6550_stage1'),Path('CIS6550_Stage1_Working_Package/CIS6550_stage1'))]
    hits=list(dict.fromkeys(p.resolve() for p in candidates if (p/'results/arx_runs.csv').is_file()))
    if len(hits)!=1:raise ValueError('Stage 1 not uniquely found; provide --stage1 "full path"')
    return hits[0]
def perturb(v,f,rng):
    if f not in ('age','hours_per_week') or rng.random()>=.2:return v
    offsets=(-3,-2,-1,1,2,3) if f=='age' else (-5,-3,-2,-1,1,2,3,5)
    low,high=(17,90) if f=='age' else (1,99)
    return str(rng.choice([int(v)+d for d in offsets if low<=int(v)+d<=high]))
def category(f,a,b):
    if f=='hours_per_week':
        d=abs(int(a)-int(b));return 2 if d==0 else 1 if d<=5 else 0
    return int(a==b)
def expected_at_k(greater,ties,k):
    if ties<1:raise ValueError('True row not in score tie set')
    return min(max(k-greater,0),ties)/ties

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--stage1',type=Path);ap.add_argument('--stage2',type=Path,default=Path.cwd());ap.add_argument('--calibration-size',type=int,default=5000);a=ap.parse_args()
    if not 100<=a.calibration_size<=10000:raise ValueError('Calibration size must be 100 to 10000')
    s2=a.stage2.resolve();s1=a.stage1.resolve() if a.stage1 else find_stage1(s2)
    start=time.perf_counter()
    profiles=unique(read(s2/'profiles/structured_profiles.csv'));clean=unique(read(s2/'private_evaluation/clean_qi_control.csv'));truth=unique(read(s2/'private_evaluation/ground_truth.csv'))
    if any(set(p)!=set(FIELDS+['target_id']) for p in profiles.values()):raise ValueError('Unexpected profile columns')
    meta=json.loads((s2/'results/profile_validation.json').read_text(encoding='utf-8-sig'))
    for rel,digest in meta['source_sha256'].items():
        if sha(s1/rel)!=digest:raise ValueError('Stage 1 input changed: '+rel)
    original={r['record_id']:r for r in read(s1/'private_evaluation/adult_cleaned_with_ids.csv')}
    excluded={r['record_id'] for r in truth.values()}
    if len(excluded)!=500:raise ValueError('Ground truth not unique')
    configs={r['release']:r for r in read(s1/'results/arx_runs.csv')}
    results=[]; weights_out=[]
    modes=[('clean_QI_control',clean,QIS),('noisy_structured_QI',profiles,QIS),('noisy_structured_all',profiles,FIELDS)]
    for release in RELEASES:
        cfg=configs[release];rows=read(s1/'anonymized'/f'{release}.csv');mapping=read(s1/'private_evaluation'/f'{release}_mapping.csv');byid={r['record_id']:int(r['release_row']) for r in mapping}
        n=len(rows)
        if len(byid)!=n or set(byid.values())!=set(range(n)):raise ValueError('Invalid release mapping')
        if any(byid.get(t['record_id'])!=int(t[release+'_row']) for t in truth.values()):raise ValueError('Ground-truth mismatch')
        hi={}
        for f in QIS:
            level=int(cfg[f+'_level'])
            with (s1/'hierarchies'/f'{f}.csv').open(encoding='utf-8-sig',newline='') as fh:hi[f]={r[0]:r[level] for r in csv.reader(fh)}
        def generalize(f,v):return hi[f].get(v,'__UNKNOWN__') if f in QIS else v
        # Non-evaluation calibration only: both matched and unmatched records exclude target cohort.
        pool=sorted(set(byid)-excluded);rng=random.Random(SEED);sample=rng.sample(pool,a.calibration_size)
        counts={f:[Counter(),Counter()] for f in FIELDS}
        for rid in sample:
            other=rng.choice(pool)
            while other==rid:other=rng.choice(pool)
            row_m=rows[byid[rid]];row_u=rows[byid[other]]
            for f in FIELDS:
                v=generalize(f,perturb(original[rid][f],f,rng))
                counts[f][0][category(f,v,row_m[f])]+=1;counts[f][1][category(f,v,row_u[f])]+=1
        # Laplace-smoothed comparison-level probabilities; missing fields ignored at evaluation.
        # Fixed-point score units make ties deterministic, with negligible quantization error.
        weights={}
        for f in FIELDS:
            bins=3 if f=='hours_per_week' else 2
            weights[f]=np.empty(bins,dtype=np.int64)
            for b in range(bins):
                m=(counts[f][0][b]+1)/(a.calibration_size+bins);u=(counts[f][1][b]+1)/(a.calibration_size+bins);w=math.log(m/u)
                weights[f][b]=round(w*SCALE)
                weights_out.append({'release':release,'field':f,'comparison_level':b,'m_probability':m,'u_probability':u,'log_weight':w,'matched_pairs':a.calibration_size,'nonmatched_pairs':a.calibration_size})
        arrays={};codes={}
        for f in FIELDS:
            if f=='hours_per_week':arrays[f]=np.array([int(r[f]) for r in rows],dtype=np.int16)
            else:
                codes[f]={v:i for i,v in enumerate(sorted({r[f] for r in rows}))};arrays[f]=np.array([codes[f][r[f]] for r in rows],dtype=np.int32)
        for mode,inputs,fields in modes:
            p1=[];p5=[];ties1=[];t0=time.perf_counter()
            for tid in sorted(IDS):
                p=inputs[tid];score=np.zeros(n,dtype=np.int64)
                for f in fields:
                    if not p[f]:continue
                    v=generalize(f,p[f]);arr=arrays[f]
                    if f=='hours_per_week':
                        d=np.abs(arr-int(v));level=np.where(d==0,2,np.where(d<=5,1,0))
                    else:level=(arr==codes[f].get(v,-1)).astype(np.int8)
                    score+=weights[f][level]
                actual=int(truth[tid][release+'_row']);correct=score[actual]
                greater=int(np.count_nonzero(score>correct));ties=int(np.count_nonzero(score==correct))
                p1.append(expected_at_k(greater,ties,1));p5.append(expected_at_k(greater,ties,5));ties1.append(int(np.count_nonzero(score==score.max())))
            v1=float(np.mean(p1));v5=float(np.mean(p5));k=int(cfg['k'])
            r={'release':release,'k':k,'distinct_l':int(cfg['distinct_l']),'profile_type':mode,'targets':500,'expected_top1':v1,'expected_top5':v5,'nominal_1_over_k':1/k,'top1_lift_vs_1_over_k':v1*k,'mean_top_score_ties':float(np.mean(ties1)),'scoring_seconds':round(time.perf_counter()-t0,3)}
            results.append(r);print(f'{release} {mode}: top1 {v1:.3%} top5 {v5:.3%}',flush=True)
    out=s2.parent/('stage3_b2_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ'));out.mkdir()
    put(out/'b2_aggregate.csv',results);put(out/'b2_calibration_weights.csv',weights_out)
    info={'status':'PASS','targets':500,'releases':5,'conditions':len(results),'method':'supervised Fellegi-Sunter-style sum of field log likelihood ratios; conditional independence assumption','calibration_pairs_per_release':a.calibration_size,'calibration_seed':SEED,'evaluation_cohort_excluded_from_calibration':True,'income_used_for_scoring':False,'missing_fields':'ignored; calibration conditional on present','numeric_noise':'Stage 2 simulation rules; age generalized; hours exact/within 5/other','ties':'expected top-k under uniform tie-breaking; not observed top-k','limitations':'Calibration uses labeled benchmark pairs and known synthetic noise model; not a blind real-world attacker. Conditional independence is an approximation. No confidence threshold or repeated attack runs in this step. NumPy implementation, not recordlinkage package.','numpy':np.__version__,'script_sha256':sha(Path(__file__)),'profile_sha256':sha(s2/'profiles/structured_profiles.csv'),'elapsed_seconds':round(time.perf_counter()-start,3)}
    (out/'b2_summary.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(info,indent=2));print('New output folder:',out)
if __name__=='__main__':
    assert expected_at_k(0,10,1)==.1 and expected_at_k(2,4,5)==.75 and expected_at_k(5,1,5)==0
    main()
