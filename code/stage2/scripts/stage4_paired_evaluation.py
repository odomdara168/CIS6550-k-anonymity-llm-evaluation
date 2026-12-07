"""Local-only aggregate evaluation of completed L2/L3 checkpoints. No model calls.
Paired target bootstrap intervals are exploratory (IID-target resampling assumption).
Exact McNemar tests are used only for paired binary outcomes, not expected scores.
"""
import argparse, csv, json, math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

RELEASES = ('adult_k2','adult_k5','adult_k10','adult_k25','adult_k10_l2')
MODES = ('structured','biography')
N = 500
SEED = 65504001
REPS = 5000

def read_groups(path, condition_key, conditions):
    groups = defaultdict(dict)
    with path.open(encoding='utf-8-sig') as f:
        for line in f:
            if not line.strip(): continue
            r = json.loads(line)
            key = (r[condition_key], r['mode']); tid = r['target_id']
            if key[0] not in conditions or key[1] not in MODES or tid in groups[key]:
                raise ValueError('Unexpected condition or duplicate checkpoint entry: '+path.name)
            groups[key][tid] = r
    expected = {(c,m) for c in conditions for m in MODES}
    if set(groups) != expected or any(len(g)!=N for g in groups.values()):
        raise ValueError('Incomplete checkpoint: '+str(path))
    ids = sorted(next(iter(groups.values())))
    if any(set(g)!=set(ids) for g in groups.values()):
        raise ValueError('Target cohorts do not match: '+str(path))
    return groups, ids

def col(g, ids, field):
    a = np.array([g[i][field] for i in ids], dtype=float)
    if not np.all(np.isfinite(a)) or np.any((a<0)|(a>1)):
        raise ValueError('Invalid outcome field: '+field)
    return a

def mcnemar(a,b):
    if not np.all(np.isin(a,[0,1])) or not np.all(np.isin(b,[0,1])):
        raise ValueError('McNemar requires binary outcomes')
    win = int(np.sum((a==1)&(b==0))); loss = int(np.sum((a==0)&(b==1)))
    n=win+loss
    p=min(1.0,2*sum(math.comb(n,i) for i in range(min(win,loss)+1))/2**n) if n else 1.0
    return win,loss,p

def contrast(rows, index, method, condition, metric, a_name, b_name, a,b,binary):
    diff=a-b
    samples=diff[index].mean(axis=1)
    lo,hi=np.quantile(samples,[.025,.975])
    r={'method':method,'condition':condition,'metric':metric,'method_a':a_name,'method_b':b_name,
       'targets':len(a),'a_percent':100*float(a.mean()),'b_percent':100*float(b.mean()),
       'difference_pp':100*float(diff.mean()),'bootstrap_ci95_low_pp':100*float(lo),'bootstrap_ci95_high_pp':100*float(hi),
       'a_only_correct':'','b_only_correct':'','mcnemar_p_raw':'','mcnemar_p_holm':''}
    if binary:
        r['a_only_correct'],r['b_only_correct'],r['mcnemar_p_raw']=mcnemar(a,b)
    rows.append(r)

def validate_against_csv(groups,ids,path,condition_key, pairs):
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    keys={(r[condition_key],r['profile_type']) for r in rows}
    if len(rows)!=len(groups) or keys!=set(groups): raise ValueError('Aggregate conditions mismatch: '+path.name)
    for r in rows:
        g=groups[(r[condition_key],r['profile_type'])]
        if int(r['targets'])!=N:raise ValueError('Aggregate count mismatch')
        for csv_key,ck_key in pairs:
            if not math.isclose(float(r[csv_key]),float(col(g,ids,ck_key).mean()),abs_tol=1e-8):
                raise ValueError('Checkpoint and aggregate mismatch: '+path.name+' '+csv_key)
        if int(r['scored'])!=sum(v['status']=='scored' for v in g.values()):raise ValueError('Scored count mismatch')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());a=ap.parse_args()
    root=a.root.resolve();l2=root/'stage3_l2_sensitivity_cap96_ctx16384';l3=root/'stage3_l3_local'
    g2,ids=read_groups(l2/'private_metric_checkpoint.jsonl','release',RELEASES)
    g3,ids3=read_groups(l3/'private_metric_checkpoint.jsonl','condition',('profile_only',)+RELEASES)
    if ids!=ids3:raise ValueError('L2 and L3 target cohorts differ')
    validate_against_csv(g2,ids,l2/'evaluation_20261207_062221_925894Z'/'l2_aggregate.csv','release', [('observed_top1','top1'),('observed_top5','top5'),('matched_b2_expected_top1','b2_1'),('matched_b2_expected_top5','b2_5'),('sampled_coverage','covered')])
    validate_against_csv(g3,ids,l3/'evaluation_20261207_141455_092673Z'/'l3_aggregate.csv','condition',[('accuracy_all','correct'),('global_majority_accuracy','global_correct')])
    index=np.random.default_rng(SEED).integers(0,N,(REPS,N)); rows=[]
    for rel in RELEASES:
        for k in (1,5):
            for mode in MODES:
                g=g2[rel,mode]
                contrast(rows,index,'L2',rel,f'top{k}',f'Qwen {mode}',f'matched B2 expected ({mode})',col(g,ids,f'top{k}'),col(g,ids,f'b2_{k}'),False)
            contrast(rows,index,'L2',rel,f'top{k}','Qwen structured','Qwen biography',col(g2[rel,'structured'],ids,f'top{k}'),col(g2[rel,'biography'],ids,f'top{k}'),True)
    for cond in ('profile_only',)+RELEASES:
        for mode in MODES:
            g=g3[cond,mode];x=col(g,ids,'correct')
            key='global_correct' if cond=='profile_only' else 'group_correct'
            contrast(rows,index,'L3',cond,'accuracy',f'Qwen {mode}',key,x,col(g,ids,key),True)
            if cond!='profile_only':
                contrast(rows,index,'L3',cond,'accuracy',f'Qwen {mode}',f'Qwen profile-only {mode}',x,col(g3['profile_only',mode],ids,'correct'),True)
        contrast(rows,index,'L3',cond,'accuracy','Qwen structured','Qwen biography',col(g3[cond,'structured'],ids,'correct'),col(g3[cond,'biography'],ids,'correct'),True)
    # Holm adjustment across all binary comparisons reported here.
    tested=sorted((r for r in rows if r['mcnemar_p_raw']!=''),key=lambda r:r['mcnemar_p_raw']);prev=0
    for i,r in enumerate(tested):
        prev=max(prev,min(1,(len(tested)-i)*r['mcnemar_p_raw']));r['mcnemar_p_holm']=prev
    out=root/('stage4_paired_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ'));out.mkdir()
    with (out/'stage4_paired_aggregate.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary={'status':'PASS','targets':N,'l2_records':sum(map(len,g2.values())),'l3_records':sum(map(len,g3.values())),
             'comparisons':len(rows),'binary_mcnemar_tests':len(tested),'bootstrap_replicates':REPS,'seed':SEED,
             'limitations':'Fixed benchmark; paired target bootstrap assumes independent target sampling and is exploratory, not run-to-run variance. Expected B2 scores are fractional, so no McNemar p-value for those comparisons. Holm adjustment only for reported binary tests; bootstrap intervals unadjusted. No model calls. No individual target results exported. B1/B2/B3/L1 linkage comparisons and confidence thresholds not evaluated here.',
             'review_folder':str(out)}
    (out/'stage4_paired_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
