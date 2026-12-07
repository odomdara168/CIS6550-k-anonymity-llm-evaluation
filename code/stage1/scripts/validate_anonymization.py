import csv,json,sys,statistics
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
QI=['age','sex','race','marital_status','education','native_country']
FIELDS=QI+['occupation','hours_per_week','income']
def read(path):
    with path.open(newline='',encoding='utf-8') as f: return list(csv.DictReader(f))
original={r['record_id']:r for r in read(ROOT/'private_evaluation/adult_cleaned_with_ids.csv')}
hier={q:{r[0]:r for r in csv.reader((ROOT/'hierarchies'/f'{q}.csv').open(newline='',encoding='utf-8'))} for q in QI}
summary=[]; eligible=set(original)
for run in read(ROOT/'results/arx_runs.csv'):
    name=run['release']; k=int(run['k']); l=int(run['distinct_l']); levels={q:int(run[q+'_level']) for q in QI}
    data=read(ROOT/'anonymized'/f'{name}.csv'); mapping=read(ROOT/'private_evaluation'/f'{name}_mapping.csv')
    assert len(data)==len(mapping)==int(run['retained_rows'])
    assert len(data)+int(run['suppressed_rows'])==len(original)
    assert list(data[0])==FIELDS
    ids={m['record_id'] for m in mapping}; assert len(ids)==len(data); eligible &= ids
    groups=Counter(); sensitive=defaultdict(set)
    for i,(r,m) in enumerate(zip(data,mapping)):
        assert int(m['release_row'])==i
        src=original[m['record_id']]
        assert all(r[q]==hier[q][src[q]][levels[q]] for q in QI),(name,i,'generalization mismatch')
        assert all(r[f]==src[f] for f in ['occupation','hours_per_week','income']),(name,i,'non-QI changed')
        key=tuple(r[q] for q in QI); groups[key]+=1; sensitive[key].add(r['income'])
    min_k=min(groups.values()); min_l=min(map(len,sensitive.values())); assert min_k>=k
    if l: assert min_l>=l
    suppressed=len(original)-len(data); assert suppressed/len(original)<=float(run['suppression_limit'])
    summary.append({'release':name,'required_k':k,'required_distinct_l':l or '', 'retained_rows':len(data),'suppressed_rows':suppressed,'suppressed_pct':round(100*suppressed/len(original),4),'equivalence_classes':len(groups),'min_class_size':min_k,'median_class_size':statistics.median(groups.values()),'max_class_size':max(groups.values()),'min_income_diversity':min_l,'income_gt50k_pct':round(100*sum(r['income']=='>50K' for r in data)/len(data),4),'uniform_qi_guess_baseline_pct':round(100*len(groups)/len(data),4),'validation':'PASS'})
with (ROOT/'results/stage1_validation.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
(ROOT/'results/validation_summary.json').write_text(json.dumps({'release_checks':summary,'common_retained_count':len(eligible),'original_income_gt50k_pct':round(100*sum(r['income']=='>50K' for r in original.values())/len(original),4)},indent=2)+'\n')
print(json.dumps(summary,indent=2)); print('Common retained records:',len(eligible))
