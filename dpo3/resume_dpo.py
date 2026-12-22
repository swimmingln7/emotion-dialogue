"""Recover the interrupted dpo3 validation without touching original batch records."""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

def read(p):
    return [json.loads(s) for s in p.read_text(encoding="utf8").splitlines() if s.strip()]

def save(p,rows):
    with p.open("x",encoding="utf8",newline="\n") as f:
        for x in rows:print(json.dumps(x,ensure_ascii=False),file=f)

def restore(inputs,partial):
    recovered={}
    with partial.open("rb") as f:
        for line in f:
            try:r=json.loads(line)
            except (ValueError,UnicodeError):
                if not line.endswith(b"\n") and not f.read():break
                raise
            i=r["input_index"]
            if not 0<=i<len(inputs):raise ValueError(i)
            k=inputs[i]["id"]
            if k in recovered or k!=r["prediction"]["id"] or k!=r["raw"]["id"]:raise ValueError(k)
            recovered[k]=(r["prediction"],r["raw"])
    return recovered

def main():
    os.chdir(Path(__file__).resolve().parent)
    os.environ["PYTHONHASHSEED"]="0"
    d=Path("val_dpo")
    def run(*args):subprocess.run([sys.executable,"-u",*map(str,args)],check=True)
    if all((d/name).is_file() for name in ("submission.jsonl","raw_outputs.jsonl")):
        run("run.py","score_dpo","report")
        return
    data=read(Path("data/full_val.inputs.jsonl"))
    if len(data)!=2354 or len({x["id"] for x in data})!=2354:raise ValueError("Unexpected validation IDs")
    temp=Path(tempfile.mkdtemp(prefix="recovery_",dir=d))
    journal=d/"batch_records.partial.jsonl"
    for f in (journal,d/"status.json",d/"input_preflight.json"):
        if f.exists():shutil.copy2(f,temp/f.name)
    got=restore(data,temp/journal.name)
    missing=[x for x in data if x["id"] not in got]
    print("Recovered:",len(got),"Missing:",len(missing),"Backup:",temp,flush=True)
    if len(missing)>50:raise RuntimeError("Unexpected number missing. Inspect backup before spending GPU time.")
    if missing:
        save(temp/"missing.jsonl",missing)
        out=temp/"tail"
        run("scripts/evaluate_batch.py","generate","--base","base","--adapter","run_dpo","--inputs",temp/"missing.jsonl","--output",out,"--batch-size","16","--max-batch-tokens","32768","--max-new-tokens","1200")
        for x,p,r in zip(missing,read(out/"submission.jsonl"),read(out/"raw_outputs.jsonl"),strict=True):
            if x["id"]!=p["id"] or p["id"]!=r["id"]:raise ValueError("Mismatched tail ID")
            got[x["id"]]=(p,r)
    for j,name in enumerate(["submission.jsonl","raw_outputs.jsonl"]):
        save(temp/name,[got[x["id"]][j] for x in data])
    run("scripts/evaluate_batch.py","metrics","--answers","data/full_val.answers.jsonl","--results",temp)
    for name in ("submission.jsonl","raw_outputs.jsonl","local_metrics.json"):
        path=d/name
        if path.exists() and path.read_bytes()!=(temp/name).read_bytes():raise FileExistsError(path)
    for name in ("submission.jsonl","raw_outputs.jsonl","local_metrics.json"):
        if not (d/name).exists():os.link(temp/name,d/name)
    from cloud_train.common import write_json
    write_json(d/"status.json",dict(status="completed",processed_samples=len(data),resumed_samples=len(missing),backup=str(temp),timing="Interrupted run, no full throughput estimate"))
    run("run.py","report")
    print("RECOVERY OK: 2354 samples")
if __name__=="__main__":main()
