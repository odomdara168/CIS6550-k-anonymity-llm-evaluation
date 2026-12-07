"""CIS6550 B3 benchmark-only extraction and B2 equivalence check.
Regex for numeric fields and spaCy PhraseMatcher for fixed Stage 2 vocabulary.
No network, no external biographies, no row predictions or extracted profiles exported.
If all extracted inputs equal B2 inputs, reuse deterministic B2 aggregate metrics by
input equivalence (not an independent second record-linkage execution).
"""
import argparse, csv, hashlib, json, re, sys
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter, defaultdict
import spacy
from spacy.matcher import PhraseMatcher

FIELDS=['age','sex','race','marital_status','education','native_country','occupation','hours_per_week']
IDS={f'T{i:04d}' for i in range(1,501)}
RELEASES=['adult_k2','adult_k5','adult_k10','adult_k25','adult_k10_l2']
PROFILE_SHA='3f86c01864e3d2d56f49291ba4f92e2347f9f7e6c245801e098be31b03a7002d'
B2_SHA='6003c273d958bea33203f156ce03b721e74bd54663dcf2f1a066bae9ec0afa1a'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def unique(rows):
    out={r['target_id']:r for r in rows}
    if len(rows)!=500 or set(out)!=IDS:raise ValueError('Expected 500 distinct benchmark target IDs')
    return out

def locate_stage1(root):
    candidates=[p/q for p in (root.parent,root.parent.parent) for q in ('CIS6550_stage1','CIS6550_Stage1_Working_Package/CIS6550_stage1')]
    hits=list(dict.fromkeys(p.resolve() for p in candidates if (p/'results/arx_runs.csv').is_file()))
    if len(hits)!=1:raise ValueError('Stage 1 location ambiguous; pass --stage1')
    return hits[0]

def build_extractor(gen,stage1):
    # Public category vocabulary and fixed generator phrase definitions only;
    # never fit the extractor on target-specific structured values.
    domains={'sex':list(gen.SEX),'race':list(gen.RACE),'marital_status':list(gen.MARITAL),'education':list(gen.EDU),'occupation':list(gen.OCC)}
    with (stage1/'hierarchies/native_country.csv').open(encoding='utf-8-sig',newline='') as f:domains['native_country']=[r[0] for r in csv.reader(f)]
    nlp=spacy.blank('en'); matcher=PhraseMatcher(nlp.vocab,attr='LOWER'); labels={}
    for field,values in domains.items():
        for value in values:
            key=f'B3_{len(labels)}';p={f:'' for f in FIELDS};p[field]=value
            phrases=gen.alternatives(p)[field]
            matcher.add(key,[nlp.make_doc(s) for s in phrases]);labels[key]=(field,value)
    def extract(text):
        found=defaultdict(set);unknown=0
        # Constrained renderer boundary rules, not a general-purpose NLP system.
        sentences=re.split(r'(?<=\.)\s+(?=(?:This person|The individual|This individual)\s)',text.strip())
        for sent in sentences:
            body=re.sub(r'^(?:This person|The individual|This individual)\s+','',sent).removesuffix('.')
            for clause in re.split(r',\s*(?:and\s+)?|\s+and\s+(?=(?:is|has|works|usually works)\s)',body):
                clause=clause.strip();age=re.fullmatch(r'is (?:aged (\d+)|(\d+) years old)',clause,re.I)
                hours=re.fullmatch(r'(?:works (\d+) hours per week|usually works (\d+) hours each week)',clause,re.I)
                if age:found['age'].add(age.group(1) or age.group(2));continue
                if hours:found['hours_per_week'].add(hours.group(1) or hours.group(2));continue
                doc=nlp.make_doc(clause);matches={labels[nlp.vocab.strings[m]] for m,s,e in matcher(doc) if s==0 and e==len(doc)}
                if len(matches)!=1:unknown+=1;continue
                f,v=matches.pop();found[f].add(v)
        return {f:next(iter(found[f])) if len(found[f])==1 else '' for f in FIELDS},unknown,sum(len(v)>1 for v in found.values())
    return extract

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--stage2',type=Path,default=Path.cwd());ap.add_argument('--stage1',type=Path);ap.add_argument('--bios',type=Path);ap.add_argument('--b2-dir',type=Path);ap.add_argument('--generator',type=Path);a=ap.parse_args()
    root=a.stage2.resolve();stage1=a.stage1.resolve() if a.stage1 else locate_stage1(root)
    profile=root/'profiles/structured_profiles.csv';bios=a.bios or root/'bio_v2_recovery/synthetic_bios.csv'
    if sha(profile)!=PROFILE_SHA:raise ValueError('Not the fixed Stage 2 benchmark profiles')
    generator=a.generator or root/'scripts/generate_bios_v2.py'
    sys.path.insert(0,str(root/'scripts'));sys.path.insert(0,str(generator.resolve().parent))
    import importlib.util
    spec=importlib.util.spec_from_file_location('stage2_generator',generator);gen=importlib.util.module_from_spec(spec);spec.loader.exec_module(gen)
    dirs=sorted(root.parent.glob('stage3_b2_*'),reverse=True);b2=a.b2_dir or next((p for p in dirs if (p/'b2_summary.json').is_file()),None)
    if b2 is None:raise ValueError('B2 results missing; pass --b2-dir')
    meta=json.loads((b2/'b2_summary.json').read_text(encoding='utf-8-sig'))
    if meta.get('status')!='PASS' or meta.get('profile_sha256')!=PROFILE_SHA or meta.get('script_sha256')!=B2_SHA or meta.get('targets')!=500 or meta.get('calibration_pairs_per_release')!=5000:raise ValueError('B2 inputs or settings not verified')
    # Verify that the actual benchmark releases and ground-truth mappings match Stage 2 metadata.
    source=json.loads((root/'results/profile_validation.json').read_text(encoding='utf-8-sig'))
    for rel,digest in source['source_sha256'].items():
        if sha(stage1/rel)!=digest:raise ValueError('Stage 1 source changed: '+rel)
    bio_rows=unique(read(bios));extract=build_extractor(gen,stage1)
    # Extract from text only, before accessing the structured comparison values.
    extracted={};unknown=conflicts=0
    for tid,row in bio_rows.items():
        extracted[tid],u,c=extract(row['bio']);unknown+=u;conflicts+=c
    truth=unique(read(profile));stats=[]
    for f in FIELDS:
        c=Counter()
        for tid in IDS:
            t=truth[tid][f];p=extracted[tid][f]
            c['present']+=bool(t);c['missing']+=not t;c['exact']+=t==p;c['correct_present']+=bool(t) and t==p;c['omitted']+=bool(t) and not p;c['wrong_value']+=bool(t) and bool(p) and t!=p;c['invented']+=not t and bool(p)
        stats.append({'field':f,**{k:c[k] for k in ('present','missing','exact','correct_present','omitted','wrong_value','invented')}})
    exact_profiles=sum(all(extracted[t][f]==truth[t][f] for f in FIELDS) for t in IDS)
    equivalent=exact_profiles==500 and unknown==0 and conflicts==0
    out=root.parent/('stage3_b3_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ'));out.mkdir();put(out/'b3_extraction_aggregate.csv',stats)
    if equivalent:
        base=read(b2/'b2_aggregate.csv');selected=[r for r in base if r['profile_type'] in ('noisy_structured_QI','noisy_structured_all')]
        if len(selected)!=10 or {(r['release'],r['profile_type']) for r in selected}!={(r,m) for r in RELEASES for m in ('noisy_structured_QI','noisy_structured_all')}:raise ValueError('Missing B2 aggregate conditions')
        rows=[]
        for r in selected:
            r={k:v for k,v in r.items() if k!='scoring_seconds'};r['profile_type']=r['profile_type'].replace('noisy_structured','bio_rule_extracted');r['metric_derivation']='exact extracted-input equivalence to existing deterministic B2 results';rows.append(r)
            print(f"{r['release']} {r['profile_type']}: top1 {float(r['expected_top1']):.3%} top5 {float(r['expected_top5']):.3%}")
        put(out/'b3_aggregate.csv',rows)
    info={'status':'PASS' if equivalent else 'REVIEW_REQUIRED','targets':500,'exact_profiles':exact_profiles,'exact_attribute_positions':sum(r['exact'] for r in stats),'attribute_positions':4000,'correct_present':sum(r['correct_present'] for r in stats),'present_attributes':sum(r['present'] for r in stats),'unrecognized_clauses':unknown,'conflicting_fields':conflicts,'b2_input_equivalence':equivalent,'b3_linkage_metrics':'derived from verified B2 aggregate by exact input equality' if equivalent else 'not calculated: inputs differ','method':'regex and spaCy PhraseMatcher; generator-aware fixed vocabulary and boundaries; no general-purpose NER','limitations':'Rules use approved Stage 2 wording; favorable to B3 and not representative of unrestricted biographies. No independent record-linkage rerun or individual predictions. No claim of independent human semantic audit.','spacy_version':spacy.__version__,'profile_sha256':sha(profile),'bio_sha256':sha(bios),'generator_sha256':sha(generator),'b2_summary_sha256':sha(b2/'b2_summary.json'),'b2_aggregate_sha256':sha(b2/'b2_aggregate.csv')}
    (out/'b3_summary.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8');print(json.dumps(info,indent=2));print('New output folder:',out)
    if not equivalent:sys.exit(2)
if __name__=='__main__':main()
