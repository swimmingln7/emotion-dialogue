"""Run from the isolated dpo3 directory. All generated outputs stay here."""
import argparse, json, random, math, csv
from pathlib import Path
from collections import Counter
from cloud_train.common import (read_json,write_json,write_jsonl,sha256,tokenizer_identity,
    verify_base_model,package_versions,require_hash_seed)
from cloud_train.prepare_data import tokenize_sample

P=Path
def rows(path):
    return [json.loads(s) for s in P(path).read_text(encoding="utf8").splitlines()]
def idx(path):
    r=rows(path); d={x["id"]:x for x in r}
    assert len(d)==len(r)
    return d

def check(download):
    from transformers import AutoTokenizer
    meta=read_json(P("sft/training_metadata.json"))
    m=meta["base_model_manifest"]
    if download:
        from huggingface_hub import snapshot_download
        snapshot_download(m["model_id"],revision=m["revision"],local_dir="base",
            allow_patterns=[n for n in m["files"] if n.endswith((".json",".safetensors",".txt")) and n!="download_request.json"])
    base=P("base").resolve()
    if not (base/"model_manifest.json").exists():
        if not download: raise FileNotFoundError("Missing base/model_manifest.json; check symlink or use download")
        for n,f in m["files"].items():
            if n not in ("download_request.json","README.md","LICENSE"):
                assert sha256(base/n)==f["sha256"], n
        # Separate the verified model files from non-model provenance records.
        m["files"]={n:f for n,f in m["files"].items() if n not in ("download_request.json","README.md","LICENSE")}
        write_json(base/"model_manifest.json",m)
    actual=verify_base_model(base)
    assert tokenizer_identity(base)==meta["tokenizer_identity"]
    for n,f in m["files"].items():
        if n not in ("download_request.json","README.md","LICENSE"):
            assert actual["files"][n]==f,n
    a=AutoTokenizer.from_pretrained(base,local_files_only=True)
    b=AutoTokenizer.from_pretrained("sft",local_files_only=True)
    for x in rows("data/pool.jsonl")[:5]:
        assert tokenize_sample(x,a)["input_ids"]==tokenize_sample(x,b)["input_ids"]
    print("BASE OK",package_versions())

def candidates():
    pred=idx("mine/submission.jsonl");raw=idx("mine/raw_outputs.jsonl")
    pool=idx("data/pool.jsonl")
    assert pred.keys()==raw.keys()==pool.keys()
    out=[]
    for i,r in pool.items():
        a=r["target"];b=pred[i]
        if not raw[i]["raw_valid_target"] or raw[i]["hit_generation_limit"]:continue
        field=None
        if a["emotion_label"]!=b["emotion_label"]:field="emotion_label"
        elif any(set(a["user_profile"][k])!=set(b["user_profile"][k]) for k in a["user_profile"]):field="user_profile"
        if field:
            out.append(dict(id=i,history=r["history"],chosen=a,rejected={**a,field:b[field]},field=field))
    return out

def pairs(review):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained("sft",local_files_only=True)
    groups={"emotion_label":[],"user_profile":[]}
    for x in candidates():
        if all(tokenize_sample({**x,"target":x[k]},tok)["total_tokens"]<=2048 for k in ("chosen","rejected")):
            groups[x["field"]].append(x)
    path=P("review.csv")
    if not review:
        with path.open("x",encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f);w.writerow(["id","field","history","chosen","rejected","keep"])
            for g in groups.values():
                for x in g:w.writerow([x["id"],x["field"],json.dumps(x["history"],ensure_ascii=False),
                    *[json.dumps(x[k][x["field"]],ensure_ascii=False) for k in ("chosen","rejected")],"1"])
        print("候选数", {k:len(v) for k,v in groups.items()});return
    with path.open(encoding="utf-8-sig") as f:keep={r["id"] for r in csv.DictReader(f) if r["keep"]=="1"}
    e,u=[[x for x in g if x["id"] in keep] for g in groups.values()]
    rng=random.Random(42);rng.shuffle(e);rng.shuffle(u)
    selected=(e[:200]+u[:100]+e[200:]+u[100:])[:300];rng.shuffle(selected)
    if len(selected)<80:raise ValueError("Fewer than 80 pairs: stop and report error analysis")
    if P("pairs.jsonl").exists():raise FileExistsError("pairs.jsonl")
    write_jsonl(P("pairs.jsonl"),selected)
    print("锁定",Counter(x["field"] for x in selected),sha256(P("pairs.jsonl")))

def objective(net,examples,mode,acc=8,beta=.1):
    import torch
    import torch.nn.functional as F
    def lp(t):
        inputs=torch.tensor([t["input_ids"]],device=next(net.parameters()).device)
        start=t["prompt_tokens"]
        logits=net(input_ids=inputs,use_cache=False).logits[0,start-1:-1].float()
        return -F.cross_entropy(logits,inputs[0,start:],reduction="sum")
    net.train()  # Dropout is zeroed by train(); keep gradient checkpointing active.
    if mode=="dpo":
        with torch.no_grad():
            ref=[(lp(a)-lp(b)).item() for a,b in examples]
    params=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=5e-6,weight_decay=0)
    for lo in range(0,len(examples),acc):
        chunk=examples[lo:lo+acc];opt.zero_grad(set_to_none=True);losses=[]
        for j,(a,b) in enumerate(chunk,lo):
            if mode=="sft":
                loss=-lp(a)/(len(a["input_ids"])-a["prompt_tokens"])
                value=loss.detach().item()
                (loss/len(chunk)).backward()
            else:
                # Exact first derivative of -log sigmoid(beta * margin), one graph at a time.
                with torch.no_grad():
                    z=beta*(lp(a)-lp(b)-ref[j])
                    value=-F.logsigmoid(z).item()
                    weight=beta*torch.sigmoid(-z)/len(chunk)
                (-weight*lp(a)).backward()
                (weight*lp(b)).backward()
            losses.append(value)
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        if lo==0 and norm.item()==0:raise RuntimeError("Zero first gradient")
        opt.step()
        print(json.dumps(dict(step=lo//acc+1,loss=sum(losses)/len(losses),grad_norm=norm.item())),flush=True)

def train(mode,smoke):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig,set_seed
    from peft import PeftModel,prepare_model_for_kbit_training
    set_seed(42)
    out=P(("test_" if smoke else "run_")+mode)
    if out.exists():raise FileExistsError(out)
    assert torch.cuda.is_bf16_supported()
    base=P("base").resolve()
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
    pairs=rows("pairs.jsonl")
    if smoke:pairs=pairs[:10]
    examples=[tuple(tokenize_sample({**x,"target":x[k]},tok) for k in ("chosen","rejected")) for x in pairs]
    assert all(t["total_tokens"]<=2048 for pair in examples for t in pair)
    model=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,device_map={"":0},dtype=torch.bfloat16,
        attn_implementation="sdpa",quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16))
    model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={"use_reentrant":False})
    model=PeftModel.from_pretrained(model,"sft",is_trainable=True,local_files_only=True)
    model.train()
    for mod in model.modules():
        if isinstance(mod,torch.nn.Dropout):mod.p=0.
    model.print_trainable_parameters()
    objective(model,examples,mode)
    model.save_pretrained(out,save_embedding_layers=False)
    assert sha256(out/"adapter_model.safetensors")!=sha256(P("sft/adapter_model.safetensors"))
    parent=read_json(P("sft/training_metadata.json"))
    write_json(out/"training_metadata.json",dict(system_prompt=parent["system_prompt"],tokenizer_identity=parent["tokenizer_identity"],
        base_model_manifest=verify_base_model(base),mode=mode,n=len(pairs),seed=42,epochs=1,lr=5e-6,acc=8,beta=.1 if mode=="dpo" else None,
        parent=sha256(P("sft/adapter_model.safetensors")),data_sha256=sha256(P("pairs.jsonl")),packages=package_versions(),
        peak_GiB=torch.cuda.max_memory_allocated()/2**30))
    print("SAVED",out)

def report():
    truth=idx("data/full_val.answers.jsonl");previous=None
    for name in ("base","full_all","sft","dpo"):
        prefix="data/"+name+"_" if name in ("base","full_all") else "val_"+name+"/"
        if not P(prefix+"local_metrics.json").exists():continue
        m=read_json(P(prefix+"local_metrics.json"));pred=idx(prefix+"submission.jsonl")
        assert truth.keys()==pred.keys() and len(pred)==m["samples"]==2354
        assert sha256(P(prefix+"submission.jsonl"))==m["submission_sha256"]
        assert sha256(P("data/full_val.answers.jsonl"))==m["answers_sha256"]
        correct={i for i in truth if pred[i]["emotion_label"]==truth[i]["emotion_label"]}
        print(name,*[f"{x:.3%}" for x in [m["emotion_accuracy"],m["emotion_macro_f1"],m["raw_valid_target_rate"],
            *(m["profile"][k]["micro_f1"] for k in ("personality_traits","interests","style"))]])
        if previous is not None:print("vs preceding row: fixed",len(correct-previous),"regressed",len(previous-correct))
        if name=="dpo" and P("val_sft/local_metrics.json").exists():
            control=idx("val_sft/submission.jsonl")
            history=idx("data/full_val.inputs.jsonl")
            write_jsonl(P("changed.jsonl"),[dict(id=i,history=history[i]["history"],gold=truth[i]["emotion_label"],
                sft=control[i]["emotion_label"],dpo=pred[i]["emotion_label"],change="fixed" if i in correct else "regressed")
                for i in sorted(previous^correct)])
        previous=correct

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["check","download","review","lock","sft","dpo","report"])
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args();a=args.action
    if a=="report":report()
    else:
        require_hash_seed()
        if a in ("check","download"):check(a=="download")
        elif a in ("review","lock"):pairs(a=="lock")
        else:train(a,args.smoke)
