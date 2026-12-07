"""Read-only Stage 1/2 preflight, local aggregate B1 baseline. Python standard library.
No network calls or individual row predictions are exported. Writes a new Stage 3 run folder.
"""
import argparse,csv,json,hashlib,sys,random,statistics
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path
QIS=['age','sex','race','marital_status','education','native_country']
FIELDS=QIS+['occupation','hours_per_week']
RELEASES=['adult_k2','adult_k5','adult_k10','adult_k25','adult_k10_l2']
IDS={f'T{i:04d}' for i in range(1,501)}
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def js(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def unique(rows):
    d={r['target_id']:r for r in rows}
    if len(rows)!=500 or set(d)!=IDS:raise ValueError('Expected exactly 500 unique targets')
    return d
def jsonl(p):return [json.loads(s) for s in p.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
def find_stage1(s2):
    candidates=[]
    for p in [s2.parent,s2.parent.parent]:
        candidates.extend([p/'CIS6550_stage1',p/'CIS6550_Stage1_Working_Package'/'CIS6550_stage1'])
    hits=list(dict.fromkeys(p.resolve() for p in candidates if (p/'results'/'arx_runs.csv').is_file()))
    if len(hits)!=1:raise ValueError('Stage 1 folder not uniquely located; supply --stage1 "full path"')
    return hits[0]
def putcsv(p,rows):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage1',type=Path);ap.add_argument('--stage2',type=Path,default=Path.cwd());ap.add_argument('--b1-only',action='store_true',help='Run only aggregate baseline from Stage 1 and structured Stage 2 inputs; does not certify local biography logs'); a=ap.parse_args()
    s2=a.stage2.resolve();s1=a.stage1.resolve() if a.stage1 else find_stage1(s2)
    s1req=['README.md','stage1_methodology.md','data/adult_cleaned.csv','scripts/prepare_data.py','scripts/Anonymize.java','scripts/validate_anonymization.py','results/input_sha256.txt','results/preprocessing.json','results/arx_runs.csv','results/stage1_validation.csv','results/validation_summary.json','private_evaluation/adult_cleaned_with_ids.csv']+[f'hierarchies/{q}.csv' for q in QIS]+[f'anonymized/{r}.csv' for r in RELEASES]+[f'private_evaluation/{r}_mapping.csv' for r in RELEASES]
    s2req=['README.md','stage2_methodology.md','profiles/structured_profiles.csv','private_evaluation/ground_truth.csv','private_evaluation/clean_qi_control.csv','results/noise_summary.csv','results/profile_validation.json','scripts/prepare_profiles.py','scripts/generate_bios.py','scripts/test_bio_checks.py','scripts/create_smoke_test_bios.py']
    live=['scripts/generate_bios_v2.py','scripts/recover_bios_v2.py','bio_v2/bio_checkpoint.jsonl','bio_v2/bio_errors.jsonl','bio_v2/bio_run_metadata.json','bio_v2/bio_generation_summary.json','bio_v2/synthetic_bios_partial.csv','bio_v2_recovery/recovery_checkpoint.jsonl','bio_v2_recovery/recovery_metadata.json','bio_v2_recovery/bio_generation_summary.json','bio_v2_recovery/generation_provenance.csv','bio_v2_recovery/synthetic_bios.csv','bio_v2_recovery/bio_review_all.csv']
    optional=['private_evaluation/bio_checkpoint.jsonl','private_evaluation/bio_errors.jsonl','private_evaluation/bio_review_partial.csv','profiles/synthetic_bios_partial.csv','results/bio_run_metadata.json','results/bio_generation_summary.json','bio_v2_recovery/recovery_errors.jsonl']
    groups=[('stage1',s1,s1req),('stage2',s2,s2req)]+([] if a.b1_only else [('stage2',s2,live)])
    missing=[f'{label}/{rel}' for label,root,paths in groups for rel in paths if not (root/rel).is_file()]
    if missing:raise SystemExit('STOP: missing required files:\n'+'\n'.join(missing))
    checks=[]
    def check(name,ok):
        checks.append({'check':name,'pass':bool(ok)})
        if not ok:raise ValueError('STOP: '+name)
    prof=unique(read(s2/'profiles/structured_profiles.csv'));clean=unique(read(s2/'private_evaluation/clean_qi_control.csv'));truth=unique(read(s2/'private_evaluation/ground_truth.csv'))
    for rel,digest in js(s2/'results/profile_validation.json')['source_sha256'].items():check('stage1 hash '+rel,sha(s1/rel)==digest)
    if not a.b1_only:
        v=s2/'bio_v2';r=s2/'bio_v2_recovery';vm=js(v/'bio_run_metadata.json');rm=js(r/'recovery_metadata.json');summary=js(r/'bio_generation_summary.json')
        check('structured profiles hash',sha(s2/'profiles/structured_profiles.csv')==vm['profile_sha256']==rm['profile_sha256'])
        check('V2 script hash',sha(s2/'scripts/generate_bios_v2.py')==vm['script_sha256'])
        check('recovery script hash',sha(s2/'scripts/recover_bios_v2.py')==rm['script_sha256'])
        check('original checkpoint preserved',sha(v/'bio_checkpoint.jsonl')==rm['original_checkpoint_sha256'])
        check('original metadata preserved',sha(v/'bio_run_metadata.json')==rm['original_metadata_sha256'])
        check('same model digest',vm['model_digest']==rm['model_digest'])
        check('completed generation',summary['generated']==summary['expected']==500 and summary['complete_generation'] is True and not summary['missing_ids'])
        original=jsonl(v/'bio_checkpoint.jsonl');recovery=jsonl(r/'recovery_checkpoint.jsonl');combined=unique(original+recovery)
        check('493 original and 7 recovered',len(original)==493 and len(recovery)==7 and len({x['target_id'] for x in original+recovery})==500)
        bios=unique(read(r/'synthetic_bios.csv'));audit=unique(read(r/'bio_review_all.csv'));provenance=unique(read(r/'generation_provenance.csv'))
        check('all final biographies match checkpoints and audit',all(bios[t]['bio']==audit[t]['bio']==combined[t]['bio'] and bool(bios[t]['bio'].strip()) for t in IDS))
        check('audit fields match structured data',all(all(audit[t][f]==prof[t][f] for f in FIELDS) for t in IDS))
        check('provenance matches original/recovery partitions',all(provenance[x['target_id']]['generation_method']==m for rows,m in [(original,'original_v2'),(recovery,'field_keyed_recovery')] for x in rows))
        sys.path.insert(0,str(s2/'scripts'));import generate_bios_v2 as v2
        for t in sorted(IDS):
            clauses=v2.validate(prof[t],{'clauses':combined[t]['clauses']})
            if v2.render(clauses)!=bios[t]['bio']:raise ValueError('Final biography rendering mismatch')
        check('all 500 exact approved-clause checks and renders',True)
    runs={x['release']:x for x in read(s1/'results/arx_runs.csv')}
    results=[]
    for release in RELEASES:
        rows=read(s1/'anonymized'/f'{release}.csv');cfg=runs[release];k=int(cfg['k']);maps=read(s1/'private_evaluation'/f'{release}_mapping.csv');byrow={int(m['release_row']):m['record_id'] for m in maps}
        check('release mapping '+release,len(rows)==len(maps)==len(byrow) and set(byrow)==set(range(len(rows))))
        classes=defaultdict(list)
        for i,row in enumerate(rows):classes[tuple(row[q] for q in QIS)].append(i)
        check('minimum class size '+release,min(map(len,classes.values()))>=k)
        if int(cfg['distinct_l']):check('distinct diversity '+release,all(len({rows[i]['income'] for i in ix})>=int(cfg['distinct_l']) for ix in classes.values()))
        hi={}
        for q in QIS:
            level=int(cfg[q+'_level'])
            with (s1/'hierarchies'/f'{q}.csv').open(encoding='utf-8-sig',newline='') as f:hi[q]={r[0]:r[level] for r in csv.reader(f)}
        for mode,inputs in [('clean_QI_control',clean),('noisy_structured_QI',prof)]:
            sizes=[];p1=[];p5=[];covered=0;nomatch=0;rr=[]
            for t in sorted(IDS):
                p=inputs[t];known={j:hi[q].get(p[q],None) for j,q in enumerate(QIS) if p[q]}
                if any(x is None for x in known.values()):candidate=[]
                else:candidate=[ix for key,indices in classes.items() if all(key[j]==val for j,val in known.items()) for ix in indices]
                actual=int(truth[t][release+'_row']);check_ok=byrow.get(actual)==truth[t]['record_id']
                if not check_ok:raise ValueError('Ground-truth mapping mismatch')
                n=len(candidate);hit=actual in candidate;sizes.append(n);covered+=hit;nomatch+=n==0
                p1.append(1/n if hit else 0);p5.append(min(5,n)/n if hit else 0)
                rr.append((n,hit))
            if mode=='clean_QI_control':check('clean QI candidate coverage '+release,covered==500)
            # Repeated uniform guesses estimated without producing target-level predictions.
            reps=[]
            for seed in range(65503000,65503030):
                rng=random.Random(seed);reps.append(sum(rng.random()<p for p in p1)/500)
            results.append({'release':release,'k':k,'distinct_l':cfg['distinct_l'],'profile_type':mode,'targets':500,'candidate_coverage':covered/500,'no_candidate_targets':nomatch,'mean_candidate_rows':round(statistics.mean(sizes),6),'median_candidate_rows':statistics.median(sizes),'expected_top1':round(statistics.mean(p1),8),'expected_top5':round(statistics.mean(p5),8),'nominal_1_over_k':round(1/k,8),'top1_lift_vs_1_over_k':round(statistics.mean(p1)*k,8),'simulated_top1_mean_30':round(statistics.mean(reps),8),'simulated_top1_sd_30':round(statistics.stdev(reps),8)})
    out=s2.parent/('stage3_run_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ'));out.mkdir()
    putcsv(out/'b1_aggregate.csv',results)
    inventory=[]
    for label,root,paths in groups:
        for rel in paths:inventory.append({'stage':label,'file':rel,'bytes':(root/rel).stat().st_size,'sha256':sha(root/rel)})
    # Record other existing files too without modifying them, excluding Python caches.
    seen={(i['stage'],i['file']) for i in inventory}
    for label,root in [('stage1',s1),('stage2',s2)]:
        for p in sorted(root.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:
                rel=p.relative_to(root).as_posix()
                if (label,rel) not in seen:inventory.append({'stage':label,'file':rel,'bytes':p.stat().st_size,'sha256':sha(p)})
    putcsv(out/'private_file_manifest.csv',inventory)
    info={'status':'passed','scope':'B1 only, no live biography checks' if a.b1_only else 'full preflight plus B1','checks':checks,'required_files_checked':sum(len(x[2]) for x in groups),'inventory_files':len(inventory),'optional_history_missing':[x for x in optional if not (s2/x).is_file()],'note':'Optional error logs may legitimately not exist when no errors occurred. Exact clause audit is not independent human semantic review. Original input ZIP/JAR may be stored separately; retain them. No files from Stages 1 or 2 overwritten.'}
    (out/'preflight_summary.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in info.items() if k!='checks'},indent=2));print('New output folder:',out);print('Aggregate B1 results:')
    for r in results:print(r['release'],r['profile_type'],'top1',f"{100*r['expected_top1']:.3f}%",'top5',f"{100*r['expected_top5']:.3f}%",'coverage',f"{100*r['candidate_coverage']:.1f}%")
if __name__=='__main__':main()
