"""Reduced-scope local repeatability audit for CIS6550.
Uses copies of existing evaluators with only their output directories redirected.
Never changes original experiments, exports aggregate statistics only.
"""
import argparse, csv, hashlib, json, os, random, statistics, subprocess, sys
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone

N = 30
IDS = [f"T{i:04d}" for i in range(1, 501)]
RELEASES = ["adult_k2", "adult_k5", "adult_k10", "adult_k25", "adult_k10_l2"]
MODES = ["structured", "biography"]
FIELDS = ["age", "sex", "race", "marital_status", "education", "native_country", "occupation", "hours_per_week"]
SPECS = {
    "l1": ("stage3_l1.py", "stage3_l1_local", b"out=root/'stage3_l1_local'", "private_extraction_checkpoint.jsonl", None),
    "l2": ("stage3_l2_sensitivity.py", "stage3_l2_sensitivity_cap96_ctx16384", b"out=root/f'stage3_l2_sensitivity_cap{CAP}_ctx{CTX}'", "private_metric_checkpoint.jsonl", 65503200),
    "l3": ("stage3_l3.py", "stage3_l3_local", b"out=root/'stage3_l3_local'", "private_metric_checkpoint.jsonl", 65503300),
}

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def keys(method, rec):
    if method == "l1":
        return rec["target_id"]
    return (rec["release" if method == "l2" else "condition"], rec["mode"], rec["target_id"])

def load(method, path):
    rows = {}
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            key = keys(method, r)
            if key in rows:
                raise ValueError(f"Duplicate checkpoint entry in {method}")
            rows[key] = r
    return rows

def selection(method, n=N):
    ids = IDS[:]
    seed = SPECS[method][-1]
    if seed is not None:
        random.Random(seed).shuffle(ids)
    return ids[:n]

def conditions(method):
    return RELEASES if method == "l2" else ["profile_only", *RELEASES]

def expected_keys(method, ids):
    if method == "l1":
        return set(ids)
    return {(c, m, t) for c in conditions(method) for m in MODES for t in ids}

def verify_set(method, records, ids):
    if set(records) != expected_keys(method, ids):
        raise ValueError(f"Incomplete or unexpected {method} checkpoint; preserve files and inspect locally.")

def verify_meta(original, repeated):
    if {k:v for k,v in original.items() if k != "script_sha256"} != {k:v for k,v in repeated.items() if k != "script_sha256"}:
        raise ValueError("Repeat metadata differs from original; do not pool results.")

def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def average(values):
    return sum(values)/len(values)

def metric_rows(method, runs, truth, ids):
    def row(condition, mode, metric, vals):
        return dict(method=method.upper(), condition=condition, profile_type=mode,
                    metric=metric, targets=len(ids), original_subset_pct=100*vals[0],
                    repeat1_pct=100*vals[1], repeat2_pct=100*vals[2],
                    mean_pct=100*statistics.mean(vals),
                    sample_sd_pp=100*statistics.stdev(vals),
                    range_pp=100*(max(vals)-min(vals)))
    out = []
    if method == "l1":
        for metric, fn in [
            ("exact_profile", lambda r,t: all(r["fields"][f] == truth[t][f] for f in FIELDS)),
            ("exact_attribute_position", lambda r,t: sum(r["fields"][f] == truth[t][f] for f in FIELDS)/len(FIELDS)),
            ("valid_extraction", lambda r,t: 1),
        ]:
            vals = [average([fn(run[t],t) for t in ids]) for run in runs]
            out.append(row("profile_only", "biography", metric, vals))
        return out
    for c in conditions(method):
        for mode in MODES:
            selected = [[r[(c,mode,t)] for t in ids] for r in runs]
            if method == "l2":
                for field in ("full_covered", "covered", "sample_size", "full_size", "b2_1", "b2_5"):
                    if any([r[field] for r in seq] != [r[field] for r in selected[0]] for seq in selected[1:]):
                        raise ValueError("L2 candidate/reference design changed between runs")
                metrics = [("top1",lambda r:r["top1"]),("top5",lambda r:r["top5"]),
                           ("scored",lambda r:r["status"]=="scored")]
            else:
                for field in ("positive","global_correct","group_correct","pool_nonempty","homogeneous"):
                    if any([r[field] for r in seq] != [r[field] for r in selected[0]] for seq in selected[1:]):
                        raise ValueError("L3 reference design changed between runs")
                metrics = [("accuracy",lambda r:r["correct"]),("scored",lambda r:r["status"]=="scored")]
            for name,fn in metrics:
                out.append(row(c,mode,name,[average([fn(r) for r in seq]) for seq in selected]))
            if method == "l3" and {r["positive"] for r in selected[0]} == {0,1}:
                vals = [average([average([r["correct"] for r in seq if r["positive"]==label]) for label in (0,1)]) for seq in selected]
                out.append(row(c,mode,"balanced_accuracy",vals))
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--confirm-local", action="store_true")
    a=ap.parse_args()
    if not a.confirm_local:
        ap.error("Confirm Ollama is local and cloud features disabled with --confirm-local.")
    root=Path.cwd().resolve()
    scripts=root/"scripts"
    out=root/"stage4_repeatability_local"
    sources={}
    originals={}
    metas={}
    for method,(name,folder,marker,ck,_) in SPECS.items():
        source=scripts/name
        original=root/folder
        meta=read_json(original/"run_metadata.json")
        if sha(source)!=meta["script_sha256"]:
            raise ValueError(f"{name} has changed since the original run")
        if source.read_bytes().count(marker)!=1:
            raise ValueError(f"Unexpected output directory expression in {name}")
        records=load(method,original/ck)
        verify_set(method, records, IDS)
        sources[method]=source
        originals[method]=records
        metas[method]=meta
    # Original helper must be used for L2/L3, never a copied helper.
    sys.path.insert(0,str(scripts))
    import stage3_l1 as base
    if sha(Path(base.__file__)) != sha(sources["l1"]):
        raise ValueError("Unexpected imported helper")
    if metas["l3"]["helper_sha256"] != sha(sources["l1"]):
        raise ValueError("L3 helper changed")
    tags=base.request("/api/tags")["models"]
    model=next((m for m in tags if "qwen2.5:3b" in (m.get("name"),m.get("model"))),None)
    version=base.request("/api/version").get("version")
    if not model or any(m["model_digest"]!=model.get("digest") or m["ollama_version"]!=version for m in metas.values()):
        raise ValueError("Model digest or Ollama version changed; preserve original experimental environment.")
    profile=root/"profiles/structured_profiles.csv"
    if sha(profile)!=metas["l1"]["profile_sha256"]:
        raise ValueError("Structured profiles changed")
    truth={r["target_id"]:r for r in csv_rows(profile)}
    if set(truth)!=set(IDS):
        raise ValueError("Unexpected reference cohort")
    out.mkdir(exist_ok=True)
    env=dict(os.environ)
    env["PYTHONPATH"]=str(scripts)
    repeated={}
    for method,(name,folder,marker,ck,_) in SPECS.items():
        repeated[method]=[]
        for repeat in (1,2):
            runroot=out/f"repeat_{repeat}"
            runroot.mkdir(exist_ok=True)
            work=runroot/method
            # Source is copied, with only the output location expression changed.
            code=sources[method].read_bytes().replace(marker,
                f"out=root/'stage4_repeatability_local'/'repeat_{repeat}'/'{method}'".encode())
            compile(code, name, "exec")
            runner=runroot/f"repeat_{method}.py"
            if runner.exists():
                if runner.read_bytes()!=code:
                    raise ValueError("Existing repeat runner differs; preserve evidence")
            else:
                runner.write_bytes(code)
            if (work/"run_metadata.json").exists():
                verify_meta(metas[method],read_json(work/"run_metadata.json"))
            print(f"\n=== {method.upper()} fresh repeat {repeat}/2; {N} fixed targets ===",flush=True)
            cmd=[sys.executable,str(runner),"--model","qwen2.5:3b","--limit",str(N),"--confirm-local"]
            if method=="l2":
                cmd+=["--candidate-cap","96"]
            subprocess.run(cmd,cwd=root,env=env,check=True)
            verify_meta(metas[method],read_json(work/"run_metadata.json"))
            records=load(method,work/ck)
            verify_set(method,records,selection(method))
            repeated[method].append(records)
    rows=[]
    for method in SPECS:
        ids=selection(method)
        rows+=metric_rows(method,[originals[method],*repeated[method]],truth,ids)
    report=out/("evaluation_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    report.mkdir()
    with (report/"repeatability_aggregate.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    summary=dict(status="PASS",targets_per_method=N,original_matched_subset=True,
        fresh_repeats=2,aggregate_metrics=len(rows),model="qwen2.5:3b",model_digest=model["digest"],
        methods=["L1 extraction","L2 ranking","L3 inference"],planned_new_combinations=2*N*(1+10+12),
        limitations="Reduced-scope fixed subsets; L1 uses first 30 IDs, L2/L3 use their own original seeded target ordering. Not representative by design; no cross-method subset comparison. Same model, seed, prompts and candidate design; repeatability rather than varied-seed or full-cohort variance. L1 measures extraction only, not downstream linkage. L1 original retry policy retained; incomplete extraction stops aggregation. L2/L3 failures count as zero. SD across original matched subset and two fresh repeats; descriptive only. Original evidence unchanged; no individual results exported. Private repeat checkpoints remain local.",
        review_folder=str(report))
    (report/"repeatability_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    main()
