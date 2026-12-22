"""Cloud stages, invoke from dpo3. Each child gets a fresh CUDA context."""
import os,subprocess,sys,time
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
os.environ.update(PYTHONHASHSEED="0",PYTHONUTF8="1")
def run(*args):
    Path("logs").mkdir(exist_ok=True)
    cmd=[sys.executable,"-u",*args]
    start=time.monotonic()
    with open("logs/"+stage+".log","a",encoding="utf8") as log:
        print(time.asctime(),cmd,file=log,flush=True)
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf8",errors="replace") as child:
            for line in child.stdout:
                print(line,end="",flush=True);print(line,end="",file=log,flush=True)
            if child.wait():raise SystemExit(child.returncode)
        print("elapsed_seconds",round(time.monotonic()-start,1),file=log)
def generate(adapter,src,out):
    run("scripts/evaluate_batch.py","generate","--base","base","--adapter",adapter,"--inputs","data/"+src+".jsonl",
        "--output",out,"--batch-size","16","--max-new-tokens","1200","--max-batch-tokens","32768")
def main(stage):
    if stage=="download" and Path("base").is_symlink():raise SystemExit("Do not download through a symlink")
    if stage in ("download","check","review","lock","report","sft","dpo"):
        run("experiment.py",stage)
    elif stage=="mine":generate("sft","mine","mine")
    elif stage=="smoke":
        for mode in ("sft","dpo"):
            run("experiment.py",mode,"--smoke")
            generate("test_"+mode,"smoke","reload_"+mode)
    elif stage in ("val_sft","val_dpo"):
        generate("run_"+stage[4:],"full_val.inputs",stage)
        score(stage)
    elif stage in ("score_sft","score_dpo"):score("val_"+stage[6:])
    else:raise SystemExit("Unknown stage")
def score(folder):
    run("scripts/evaluate_batch.py","metrics","--answers","data/full_val.answers.jsonl","--results",folder)
if __name__=="__main__":
    for stage in sys.argv[1:]:main(stage)
