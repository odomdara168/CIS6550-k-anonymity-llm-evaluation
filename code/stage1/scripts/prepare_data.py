import csv, sys, zipfile, io, json
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'adult.zip'
COLS=['age','workclass','fnlwgt','education','education_num','marital_status','occupation','relationship','race','sex','capital_gain','capital_loss','hours_per_week','native_country','income']
QI=['age','sex','race','marital_status','education','native_country']
FIELDS=QI+['occupation','hours_per_week','income']
rows=[]; counts={}; dropped=Counter()
with zipfile.ZipFile(SOURCE) as z:
    for name in ['adult.data','adult.test']:
        total=kept=0
        for line in io.TextIOWrapper(z.open(name),encoding='utf-8'):
            if not line.strip() or line.lstrip().startswith('|'): continue
            vals=next(csv.reader([line],skipinitialspace=True)); assert len(vals)==15,(name,len(vals))
            d=dict(zip(COLS,map(str.strip,vals))); total+=1
            d['income']=d['income'].rstrip('.')
            missing=[f for f in FIELDS if d[f] in ('?','')]
            if missing:
                dropped.update(missing); continue
            assert d['income'] in ('<=50K','>50K')
            rows.append({'record_id':f'R{len(rows)+1:06d}',**{f:d[f] for f in FIELDS}}); kept+=1
        counts[name]={'raw':total,'retained':kept,'excluded':total-kept}
def write(path,fields,rs):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rs)
write(ROOT/'private_evaluation'/'adult_cleaned_with_ids.csv',['record_id']+FIELDS,rows)
write(ROOT/'data'/'adult_cleaned.csv',FIELDS,[{f:r[f] for f in FIELDS} for r in rows])
marital={'Married-civ-spouse':'Married','Married-AF-spouse':'Married','Married-spouse-absent':'Married','Divorced':'Previously-married','Separated':'Previously-married','Widowed':'Previously-married','Never-married':'Never-married'}
educ={**dict.fromkeys(['Preschool','1st-4th','5th-6th','7th-8th','9th','10th','11th','12th'],'Below-high-school'),**dict.fromkeys(['HS-grad'],'High-school'),**dict.fromkeys(['Some-college','Assoc-acdm','Assoc-voc'],'Some-postsecondary'),**dict.fromkeys(['Bachelors','Masters','Prof-school','Doctorate'],'University-degree')}
regions={**dict.fromkeys(['United-States','Canada','Mexico'],'North-America'),**dict.fromkeys(['Puerto-Rico','Cuba','Jamaica','Dominican-Republic','Haiti','Trinadad&Tobago','Outlying-US(Guam-USVI-etc)','Honduras','Guatemala','El-Salvador','Nicaragua'],'Central-America-Caribbean'),**dict.fromkeys(['Columbia','Ecuador','Peru'],'South-America'),**dict.fromkeys(['England','Germany','France','Italy','Portugal','Poland','Ireland','Scotland','Greece','Hungary','Holand-Netherlands','Yugoslavia'],'Europe'),**dict.fromkeys(['India','China','Japan','Taiwan','Hong','Vietnam','Thailand','Laos','Cambodia','Philippines','South','Iran'],'Asia')}
def hierarchy(q,v):
    if q=='age':
        n=int(v); return [v]+[f'{n//s*s}-{n//s*s+s-1}' for s in (5,10,20)]+['*']
    if q=='marital_status': return [v,marital[v],'*']
    if q=='education': return [v,educ[v],'*']
    if q=='native_country': return [v,regions[v],'*']
    return [v,'*']
for q in QI:
    with (ROOT/'hierarchies'/f'{q}.csv').open('w',newline='',encoding='utf-8') as f:
        csv.writer(f).writerows(hierarchy(q,v) for v in sorted({r[q] for r in rows}))
summary={'sources':counts,'retained':len(rows),'missing_field_counts_nonexclusive':dict(dropped),'duplicates_retained':True,'qi':QI,'sensitive':'income','retained_non_qi':['occupation','hours_per_week']}
(ROOT/'results'/'preprocessing.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
