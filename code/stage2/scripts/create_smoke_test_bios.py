"""Template-only fixture for software smoke tests; never an LLM experiment dataset."""
from pathlib import Path
from prepare_profiles import read,write
ROOT=Path(__file__).resolve().parents[1]
def bio(p):
    clauses=[]
    for f,label in [('age','Age'),('sex','Sex'),('race','Race category'),('marital_status','Marital status'),('education','Education'),('native_country','Native country'),('occupation','Occupation'),('hours_per_week','Usual weekly working hours')]:
        if p[f]: clauses.append(f'{label}: {p[f]}')
    return '. '.join(clauses)+'.'
if __name__=='__main__':
    rows=read(ROOT/'profiles'/'structured_profiles.csv')[:10]
    write(ROOT/'profiles'/'template_smoke_test_ONLY.csv',[{'target_id':p['target_id'],'bio':bio(p)} for p in rows],['target_id','bio'])
