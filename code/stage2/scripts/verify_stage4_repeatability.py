"""Read-only independent checks of the CIS6550 repeatability report.
Run from CIS6550_stage2. No network, model requests, or target-level exports.
"""
import csv, json, math, hashlib, random, statistics, sys
from pathlib import Path

ROOT = Path.cwd()
REPORT = ROOT / 'stage4_repeatability_local' / 'evaluation_20261207_170520_636363Z'
IDS = [f'T{i:04d}' for i in range(1,501)]
RELEASES = ['adult_k2','adult_k5','adult_k10','adult_k25','adult_k10_l2']
MODES = ['structured','biography']
FIELDS = ['age','sex','race','marital_status','education','native_country','occupation','hours_per_week']
SPECS = {'l1':('stage3_l1.py','stage3_l1_local','private_extraction_checkpoint.jsonl',None),
         'l2':('stage3_l2_sensitivity.py','stage3_l2_sensitivity_cap96_ctx16384','private_metric_checkpoint.jsonl',65503200),
         'l3':('stage3_l3.py','stage3_l3_local','private_metric_checkpoint.jsonl',65503300)}
checks = 0

def check(ok, label):
    global checks
    if not ok: raise ValueError(label)
    checks += 1

def js(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def csvrows(p):
    with p.open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))
def checkpoint(path, method):
    records = {}
    with path.open(encoding='utf-8-sig') as f:
        for line in f:
            if not line.strip(): continue
            r = json.loads(line)
            key = r['target_id'] if method == 'l1' else (r['release' if method=='l2' else 'condition'],r['mode'],r['target_id'])
            if key in records: raise ValueError(f'{method}: duplicate checkpoint key')
            records[key] = r
    return records

def close(a,b): return math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-9)

def main():
    s = js(REPORT/'repeatability_summary.json')
    for key,val in dict(status='PASS',targets_per_method=30,original_matched_subset=True,fresh_repeats=2,aggregate_metrics=69,planned_new_combinations=1380).items():
        check(s[key]==val, 'summary '+key)
    truth_rows=csvrows(ROOT/'profiles/structured_profiles.csv')
    truth={r['target_id']:r for r in truth_rows}
    check(len(truth_rows)==500 and set(truth)==set(IDS),'reference cohort')
    expected={}
    counts={}
    for method,(script,folder,ck,seed) in SPECS.items():
        orig=ROOT/folder
        meta=js(orig/'run_metadata.json')
        check(sha(ROOT/'scripts'/script)==meta['script_sha256'],method+' original script hash')
        check(meta['model_digest']==s['model_digest'],method+' model digest')
        if method=='l1': check(sha(ROOT/'profiles/structured_profiles.csv')==meta['profile_sha256'],'profile hash')
        selected=IDS.copy()
        if seed is not None: random.Random(seed).shuffle(selected)
        selected=selected[:30]
        conds=RELEASES if method=='l2' else ['profile_only',*RELEASES]
        def keyset(ids): return set(ids) if method=='l1' else {(c,m,t) for c in conds for m in MODES for t in ids}
        runs=[checkpoint(orig/ck,method)]
        check(set(runs[0])==keyset(IDS),method+' original cohort keys')
        for i in (1,2):
            work=ROOT/'stage4_repeatability_local'/f'repeat_{i}'/method
            m=js(work/'run_metadata.json')
            check({k:v for k,v in m.items() if k!='script_sha256'}=={k:v for k,v in meta.items() if k!='script_sha256'},method+f' repeat {i} metadata')
            runner=work.parent/f'repeat_{method}.py'
            check(sha(runner)==m['script_sha256'],method+f' repeat {i} runner hash')
            r=checkpoint(work/ck,method)
            check(set(r)==keyset(selected),method+f' repeat {i} cohort keys')
            runs.append(r)
        counts[method]=[len(runs[1]),len(runs[2])]
        def save(c,m,metric,vals): expected[(method.upper(),c,m,metric)]=[100*x for x in vals]
        def avg(xs): return statistics.mean(xs)
        if method=='l1':
            for metric in ('exact_profile','exact_attribute_position','valid_extraction'):
                vals=[]
                for run in runs:
                    matches=[sum(run[t]['fields'][f]==truth[t][f] for f in FIELDS) for t in selected]
                    vals.append(avg([x==8 for x in matches]) if metric=='exact_profile' else sum(matches)/240 if metric=='exact_attribute_position' else 1)
                save('profile_only','biography',metric,vals)
            continue
        for c in conds:
            for m in MODES:
                rr=[[run[c,m,t] for t in selected] for run in runs]
                reference=('full_covered','covered','sample_size','full_size','b2_1','b2_5') if method=='l2' else ('positive','global_correct','group_correct','pool_nonempty','homogeneous')
                for f in reference:
                    check(all([r[f] for r in seq]==[r[f] for r in rr[0]] for seq in rr[1:]),method+' reference consistency '+f)
                for metric,field in ([('top1','top1'),('top5','top5')] if method=='l2' else [('accuracy','correct')]):
                    save(c,m,metric,[avg([r[field] for r in seq]) for seq in rr])
                save(c,m,'scored',[avg([r['status']=='scored' for r in seq]) for seq in rr])
                if method=='l3' and {r['positive'] for r in rr[0]}=={0,1}:
                    save(c,m,'balanced_accuracy',[avg([avg([r['correct'] for r in seq if r['positive']==v]) for v in (0,1)]) for seq in rr])
    rows=csvrows(REPORT/'repeatability_aggregate.csv')
    check(len(rows)==69==len(expected),'metric count')
    seen=set()
    for r in rows:
        key=(r['method'],r['condition'],r['profile_type'],r['metric'])
        check(key in expected and key not in seen,'metric key')
        seen.add(key)
        check(int(r['targets'])==30,'metric target count')
        vals=expected[key]
        for col,v in zip(['original_subset_pct','repeat1_pct','repeat2_pct','mean_pct','sample_sd_pp','range_pp'],vals+[statistics.mean(vals),statistics.stdev(vals),max(vals)-min(vals)]):
            check(close(r[col],v),'recalculation '+str(key)+' '+col)
    check(sum(sum(x) for x in counts.values())==1380,'fresh checkpoint total')
    print(json.dumps({'status':'PASS','checks_passed':checks,'fresh_checkpoint_counts':counts,'metrics_recalculated':len(rows),'model_calls':0,'files_written':0,'scope':'repeatability checkpoint completeness, metadata and arithmetic; not a new experiment or independent validation of model predictions'},indent=2))

if __name__=='__main__':
    try: main()
    except Exception as e:
        print('FAIL: '+str(e),file=sys.stderr)
        sys.exit(1)
