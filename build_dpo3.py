from pathlib import Path
import shutil,tarfile,json,random,collections,sys
p=Path("dpo3")
s=next(Path("submission").glob("AI*ln7/evidence/report_records"))
for name in ["cloud_train","scripts","participant","data","sft"]:(p/name).mkdir(parents=True,exist_ok=True)
for name in ["cloud_train/"+n+".py" for n in ["common","__init__","evaluate","prepare_data"]]+["scripts/evaluate_batch.py","participant/run_inference.py","requirements-cloud-train.txt"]:
 shutil.copyfile(s/name,p/name)
with tarfile.open("cloud_downloads/full_all_adapter.tar.gz") as f:
 for m in f:
  if m.isfile() and "/adapter/" in m.name and not m.name.endswith(".bin"):(p/"sft"/Path(m.name).name).write_bytes(f.extractfile(m).read())
script=p/"scripts/evaluate_batch.py"
script.write_text(script.read_text(encoding="utf8").replace("if metadata[\"base_model_manifest\"] != manifest:",'if any(manifest["files"].get(k)!=v for k,v in metadata["base_model_manifest"]["files"].items() if k not in ("download_request.json","README.md","LICENSE")):'),encoding="utf8")
c=p/"cloud_train/common.py"
t=c.read_text(encoding="utf8")
t=t[:t.index("def official_system_prompt")]+'def official_system_prompt() -> str:\n    return read_json(ROOT / "sft/training_metadata.json")["system_prompt"]\n\n\n'+t[t.index("def messages_for"):]
c.write_text(t,encoding="utf8")
d=s/"work_cloud/data/prepared"
for n in ["full_val.inputs.jsonl","full_val.answers.jsonl"]:shutil.copyfile(d/n,p/"data"/n)
for n in ["base","full_all"]:
 for file in ["local_metrics.json","submission.jsonl"]:
  shutil.copyfile(s/f"work_cloud/results/{n}_full_val_batch16"/file,p/"data"/(n+"_"+file))
sys.path.insert(0,str(p.resolve()))
from cloud_train.prepare_data import tokenize_sample
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(str(p/"sft"),local_files_only=True)
def load(file):return [json.loads(x) for x in file.read_text(encoding="utf8").splitlines()]
val={str(x["history"]) for x in load(d/"full_val.inputs.jsonl")}
raw=load(next(Path(".").glob("训练*/train/train_public.jsonl")))
groups=collections.defaultdict(list)
for m in load(d/"mapping.jsonl"):
 if m["split"]!="train":continue
 src=m["sources"][0];r=raw[src["line"]-1];cut=src["target_user_turn_id"]
 a=next(x["target"] for x in r["prediction_points"] if x["target_user_turn_id"]==cut and x["assistant_response_turn_id"]==src["assistant_response_turn_id"])
 groups[a["emotion_label"]].append((m["id"],r,cut,dict(a,memory_refs=[])))
rng=random.Random(42)
for g in groups.values():rng.shuffle(g)
rows=[];seen=set()
while len(rows)<1600 and any(groups.values()):
 for label,g in sorted(groups.items()):
  if not g or len(rows)>=1600:continue
  i,r,cut,a=g.pop()
  if r["conversation_id"] in seen:continue
  h=[dict(role=x["role"],content=x["content"]) for x in r["turns"] if x["turn_id"]<=cut]
  row=dict(id=i,history=h,target=a,conversation_id=r["conversation_id"])
  if str(h) in val or tokenize_sample(row,tok)["total_tokens"]>2048:continue
  seen.add(r["conversation_id"]);rows.append(row)
assert len(rows)==1600
for k,v in {"pool":rows,"mine":[dict(id=x["id"],history=x["history"]) for x in rows],"smoke":load(d/"full_val.inputs.jsonl")[:3]}.items():
 (p/f"data/{k}.jsonl").write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in v),encoding="utf8")
print(collections.Counter(x["target"]["emotion_label"] for x in rows))
