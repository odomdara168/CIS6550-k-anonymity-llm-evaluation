"""Local evidence inventory only. No network, model calls, or attack experiments.
Run from Stage 2 or supply --stage1 and --stage2. Existing files are read only.
"""
import argparse, csv, hashlib, json
from pathlib import Path
from datetime import datetime, timezone

QIS = ['age','sex','race','marital_status','education','native_country']
RELEASES = ['adult_k2','adult_k5','adult_k10','adult_k25','adult_k10_l2']
S1 = ['README.md','stage1_methodology.md','data/adult_cleaned.csv',
      'scripts/prepare_data.py','scripts/Anonymize.java','scripts/validate_anonymization.py',
      'results/input_sha256.txt','results/preprocessing.json','results/arx_runs.csv',
      'results/stage1_validation.csv','results/validation_summary.json',
      'private_evaluation/adult_cleaned_with_ids.csv'] + [f'hierarchies/{q}.csv' for q in QIS] + [f'anonymized/{r}.csv' for r in RELEASES] + [f'private_evaluation/{r}_mapping.csv' for r in RELEASES]
S2 = ['README.md','stage2_methodology.md','profiles/structured_profiles.csv',
      'private_evaluation/ground_truth.csv','private_evaluation/clean_qi_control.csv',
      'results/noise_summary.csv','results/profile_validation.json','results/offline_tests.txt',
      'scripts/prepare_profiles.py','scripts/generate_bios.py','scripts/test_bio_checks.py',
      'scripts/create_smoke_test_bios.py','scripts/generate_bios_v2.py','scripts/recover_bios_v2.py',
      'bio_v2/bio_checkpoint.jsonl','bio_v2/bio_errors.jsonl','bio_v2/bio_run_metadata.json',
      'bio_v2/bio_generation_summary.json','bio_v2/synthetic_bios_partial.csv',
      'bio_v2_recovery/recovery_checkpoint.jsonl','bio_v2_recovery/recovery_metadata.json',
      'bio_v2_recovery/bio_generation_summary.json','bio_v2_recovery/generation_provenance.csv',
      'bio_v2_recovery/synthetic_bios.csv','bio_v2_recovery/bio_review_all.csv']
HISTORY = ['private_evaluation/bio_checkpoint.jsonl','private_evaluation/bio_errors.jsonl',
           'private_evaluation/bio_review_partial.csv','profiles/synthetic_bios_partial.csv',
           'results/bio_run_metadata.json','results/bio_generation_summary.json',
           'bio_v2/bio_review_partial_10.csv','bio_v2/bio_review_partial_30.csv',
           'bio_v2/bio_review_partial_455.csv','bio_v2/bio_review_partial_478.csv',
           'bio_v2_recovery/recovery_errors.jsonl']

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def js(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def csvrows(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def jsonl(p): return [json.loads(s) for s in p.read_text(encoding='utf-8-sig').splitlines() if s.strip()]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage1',type=Path)
    ap.add_argument('--stage2',type=Path,default=Path.cwd())
    a=ap.parse_args(); s2=a.stage2.resolve()
    if not (s2/'profiles/structured_profiles.csv').is_file():
        ap.error('Run from CIS6550_stage2 or supply --stage2 with its full path.')
    candidates=[p/rel for p in (s2.parent,s2.parent.parent) for rel in ('CIS6550_stage1','CIS6550_Stage1_Working_Package/CIS6550_stage1')]
    hits=list(dict.fromkeys(p.resolve() for p in candidates if p.is_dir()))
    if a.stage1: s1=a.stage1.resolve()
    elif len(hits)==1: s1=hits[0]
    else: ap.error('Cannot uniquely locate Stage 1. Supply --stage1 with its full path.')
    if not s1.is_dir(): ap.error('Stage 1 folder not found.')
    missing=[]; optional=[]; manifest=[]; failures=[]; skipped=[]; passes=[]
    hashes={}
    for label,root,required in [('Stage1',s1,S1),('Stage2',s2,S2)]:
        for rel in required:
            if not (root/rel).is_file(): missing.append(f'{label}/{rel}')
        for p in sorted(root.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:
                rel=p.relative_to(root).as_posix()
                digest=sha(p); hashes[p.resolve()]=digest
                manifest.append({'stage':label,'file':rel,'bytes':p.stat().st_size,'sha256':digest})
    for rel in HISTORY:
        if not (s2/rel).is_file(): optional.append('Stage2/'+rel)
    def check(name,paths,fn):
        if not all(p.is_file() for p in paths): skipped.append(name); return
        try:
            (passes if fn() else failures).append(name)
        except Exception as exc: failures.append(name+' (cannot validate: '+type(exc).__name__+')')
    pv=s2/'results/profile_validation.json'; v=s2/'bio_v2'; r=s2/'bio_v2_recovery'
    vm=v/'bio_run_metadata.json'; rm=r/'recovery_metadata.json'; ck=v/'bio_checkpoint.jsonl'; rc=r/'recovery_checkpoint.jsonl'
    if pv.is_file():
        for rel,digest in js(pv)['source_sha256'].items():
            p=s1/rel; check('Stage1 input hash: '+rel,[p],lambda p=p,digest=digest:hashes.get(p.resolve())==digest)
    profiles=s2/'profiles/structured_profiles.csv'
    for name,p,meta,key in [('V2 profile hash',profiles,vm,'profile_sha256'),('Recovery profile hash',profiles,rm,'profile_sha256'),('V2 script hash',s2/'scripts/generate_bios_v2.py',vm,'script_sha256'),('Recovery script hash',s2/'scripts/recover_bios_v2.py',rm,'script_sha256'),('Preserved V2 checkpoint',ck,rm,'original_checkpoint_sha256'),('Preserved V2 metadata',vm,rm,'original_metadata_sha256')]:
        check(name,[p,meta],lambda p=p,meta=meta,key=key:hashes.get(p.resolve())==js(meta)[key])
    check('Same model digest',[vm,rm],lambda:js(vm)['model_digest']==js(rm)['model_digest'])
    ids={f'T{i:04d}' for i in range(1,501)}
    for p in [profiles,s2/'private_evaluation/ground_truth.csv',s2/'private_evaluation/clean_qi_control.csv',r/'synthetic_bios.csv',r/'bio_review_all.csv',r/'generation_provenance.csv']:
        def count_ok(p=p):
            rows=csvrows(p); return len(rows)==500 and {x['target_id'] for x in rows}==ids
        check('500 unique targets: '+p.relative_to(s2).as_posix(),[p],count_ok)
    def checkpoints_ok():
        x=jsonl(ck); y=jsonl(rc); return len(x)==493 and len(y)==7 and {z['target_id'] for z in x+y}==ids
    check('493 original + 7 recovery checkpoint rows',[ck,rc],checkpoints_ok)
    def summary_ok():
        x=js(r/'bio_generation_summary.json'); return x['generated']==x['expected']==500 and x['complete_generation'] is True and x['original_v2']==493 and x['recovered']==7 and x['missing_ids']==[]
    check('Final generation summary',[r/'bio_generation_summary.json'],summary_ok)
    # Original input archives were not included in the generated working packages.
    for filename in ['adult.zip','libarx-3.9.2.jar','CIS6550_Stage1_Working_Package.zip','CIS6550_Stage2_Working_Package.zip']:
        locations=[p/filename for p in (s1,s2,s1.parent,s2.parent,s2.parent.parent,Path.home()/'Downloads')]
        found=next((p for p in locations if p.is_file()),None)
        if found:
            manifest.append({'stage':'Original archives','file':filename,'bytes':found.stat().st_size,'sha256':sha(found)})
            if filename in ('adult.zip','libarx-3.9.2.jar') and (s1/'results/input_sha256.txt').is_file():
                expected=dict((name,digest) for digest,name in (line.split(maxsplit=1) for line in (s1/'results/input_sha256.txt').read_text().splitlines() if line.strip()))
                check('Original input hash: '+filename,[found],lambda found=found,filename=filename:sha(found)==expected[filename])
        else: optional.append('Archive not found in checked folders: '+filename)
    out=s2/('inventory_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ')); out.mkdir()
    with (out/'private_file_manifest.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['stage','file','bytes','sha256']); w.writeheader(); w.writerows(manifest)
    summary={'status':'PASS' if not missing and not failures and not skipped else 'CHECK_REQUIRED','files_inventoried':len(manifest),'required_files_missing':missing,'integrity_checks_passed':len(passes),'integrity_checks_failed':failures,'checks_skipped':skipped,'optional_evidence_not_found':optional,'scope':'Inventory and selected integrity checks only; not a semantic audit or attack experiment.'}
    (out/'inventory_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2)); print('\nSaved locally in:',out)
    return 0 if summary['status']=='PASS' else 1

if __name__=='__main__': raise SystemExit(main())
