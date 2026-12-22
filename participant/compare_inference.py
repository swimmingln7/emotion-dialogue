"""Pair base/adapter inference on identical inputs; export archived results honestly.

Replay (no model execution):
  python participant/compare_inference.py replay --out submission/video_ln7/v5_compare/evidence
Fresh cloud inference (verified 4B base + full_all adapter required):
  python participant/compare_inference.py live --base-model /root/work_cloud/models/qwen3_4b_base --adapter /root/work_cloud/runs/full_all/adapter --inputs INPUT.jsonl --out NEW_DIR
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from participant import run_inference as official
try:
    # The cloud upload package is extracted flat under /root.
    from cloud_train.common import validate_target,tokenizer_identity
except ModuleNotFoundError:
    # Local workspace keeps that same package in its upload staging directory.
    from cloud_upload_20261108.cloud_train.common import validate_target,tokenizer_identity

DEFAULT_EVIDENCE=PROJECT/'submission/AI技术赛道-数字人综合情感对话模型-ln7'
MODEL_ID='Qwen/Qwen3-4B-Instruct-2507'
REVISION='cdbee75f17c01a7cc42f958dc650907174af0554'

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def rows(path):
    result={}
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():continue
        row=json.loads(line);key=row['id']
        if key in result:raise ValueError(f'Duplicate sample ID: {key}')
        result[key]=row
    if not result:raise ValueError(f'No samples: {path}')
    return result
def raw_structure(text):
    try:
        obj=json.loads(text)
        validate_target(obj)
        return {'valid':True,'object':obj,'reason':None}
    except (ValueError,TypeError,KeyError) as error:
        try:obj=json.loads(text)
        except ValueError:obj=None
        return {'valid':False,'object':obj,'reason':str(error)}

def replay(args):
    evidence=Path(args.evidence).resolve()
    root=evidence/'evidence/report_records/work_cloud'
    input_path=root/'data/prepared/full_val.inputs.jsonl'
    answer_path=root/'data/prepared/full_val.answers.jsonl'
    inputs,answers=rows(input_path),rows(answer_path)
    sources=[input_path,answer_path]
    group={}
    for side,folder in [('base','base_full_val_batch16'),('tuned','full_all_full_val_batch16')]:
        run=root/'results'/folder
        pred_path,raw_path,metric_path=run/'submission.jsonl',run/'raw_outputs.jsonl',run/'local_metrics.json'
        preds,raw=rows(pred_path),rows(raw_path);metrics=read(metric_path)
        if inputs.keys()!=preds.keys() or inputs.keys()!=raw.keys() or inputs.keys()!=answers.keys():raise ValueError('Input/answer/prediction/raw ID sets differ')
        n=len(inputs)
        accuracy=sum(preds[k]['emotion_label']==answers[k]['emotion_label'] for k in inputs)/n
        f1s=[]
        for label in sorted(official.EMOTIONS):
            tp=sum(preds[k]['emotion_label']==label and answers[k]['emotion_label']==label for k in inputs)
            fp=sum(preds[k]['emotion_label']==label and answers[k]['emotion_label']!=label for k in inputs)
            fn=sum(preds[k]['emotion_label']!=label and answers[k]['emotion_label']==label for k in inputs)
            f1s.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
        valid=sum(bool(v['raw_valid_target']) for v in raw.values())/n
        for k,value in [('emotion_accuracy',accuracy),('emotion_macro_f1',sum(f1s)/16),('raw_valid_target_rate',valid)]:
            if abs(metrics[k]-value)>1e-12:raise ValueError(f'Archived metric verification failed: {side}/{k}')
        group[side]={'predictions':preds,'raw':raw,'metrics':metrics}
        sources.extend([pred_path,raw_path,metric_path])
    wanted=args.sample_id or ['test_000007_t9']
    comparisons=[]
    for identifier in wanted:
        if identifier not in inputs:raise ValueError(f'Unknown sample ID: {identifier}')
        paired={'id':identifier,'history':inputs[identifier]['history'],'reference':answers[identifier],'same_input_for_both':True}
        for side in ['base','tuned']:
            raw=group[side]['raw'][identifier]
            checked=raw_structure(raw['text'])
            if checked['valid']!=raw['raw_valid_target']:raise ValueError(f'Raw schema flag mismatch for {identifier}/{side}')
            paired[side]={'prediction':group[side]['predictions'][identifier],'raw_text':raw['text'],'raw_object':checked['object'],'raw_valid_target':raw['raw_valid_target'],'schema_error':checked['reason'],'input_tokens':raw['input_tokens']}
        if paired['base']['input_tokens']!=paired['tuned']['input_tokens']:raise ValueError('Paired input token counts differ')
        comparisons.append(paired)
    meta_path=root/'runs/full_all/adapter/training_metadata.json';meta=read(meta_path);sources.append(meta_path)
    result={'mode':'archived_inference_replay','fresh_model_execution':False,'model_id':meta['base_model_manifest']['model_id'],'base_revision':meta['base_model_manifest']['revision'],'adapter':'full_all','training_samples':15279,'system_prompt_sha256':hashlib.sha256(meta['system_prompt'].encode()).hexdigest(),'same_decoding_protocol':{'do_sample':False,'max_new_tokens':1200,'quantization':'4bit NF4','compute_dtype':'BF16'},'comparisons':comparisons,'aggregate':{side:group[side]['metrics'] for side in ['base','tuned']},'source_manifest':[{'path':str(p.relative_to(PROJECT)) if p.is_relative_to(PROJECT) else str(p),'bytes':p.stat().st_size,'sha256':digest(p)} for p in sources],'scope':'Public validation n=2354. Example replies are not a human reply-quality evaluation.'}
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    dump(out/'comparison.json',result)
    selected=[inputs[k] for k in wanted]
    (out/'selected_inputs.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in selected),encoding='utf-8')
    print(json.dumps({'mode':result['mode'],'samples':len(comparisons),'aggregate_samples':len(inputs),'metrics_recomputed':True,'output':str((out/'comparison.json').resolve())},ensure_ascii=False))

def live(args):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
    from peft import PeftModel
    if not torch.cuda.is_available():raise RuntimeError('Fresh 4B comparison needs a CUDA GPU; use replay only for archived outputs.')
    base,adapter=Path(args.base_model).resolve(),Path(args.adapter).resolve()
    meta=read(adapter/'training_metadata.json');manifest=read(base/'model_manifest.json')
    if manifest!=meta['base_model_manifest']:raise ValueError('Adapter and base manifest differ')
    if manifest['model_id']!=MODEL_ID or manifest['revision']!=REVISION:raise ValueError('Expected verified Qwen3-4B-Instruct-2507 revision')
    if tokenizer_identity(base)!=meta['tokenizer_identity']:raise ValueError('Tokenizer/config differs from adapter training')
    # Confirm current local bytes still match the verified manifest.
    for name,entry in manifest['files'].items():
        p=base/name
        if p.stat().st_size!=entry['bytes'] or digest(p)!=entry['sha256']:raise ValueError(f'Base manifest byte mismatch: {name}')
    out=Path(args.out)
    if out.exists() and any(out.iterdir()):raise ValueError('Choose an empty output directory')
    out.mkdir(parents=True,exist_ok=True)
    samples=official.read_jsonl(Path(args.inputs))
    prompt=meta['system_prompt'] # Same exact training prompt for both models.
    tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
    if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype)
    model=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,trust_remote_code=False,device_map={'':0},dtype=dtype,quantization_config=quant,attn_implementation='sdpa')
    model.eval();model.config.use_cache=True
    encoded={}
    for sample in samples:
        messages=[{'role':'system','content':prompt},{'role':'user','content':official.conversation_text(sample)}]
        tokens=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_tensors='pt')
        limit=getattr(model.config,'max_position_embeddings',args.max_input_tokens+args.max_new_tokens)
        if tokens.shape[1]>args.max_input_tokens or tokens.shape[1]+args.max_new_tokens>limit:raise ValueError(f'Full history exceeds input/context budget: {sample["id"]}; no truncation performed')
        encoded[sample['id']]=tokens
    pair={s['id']:{'id':s['id'],'history':s['history'],'same_input_for_both':True} for s in samples}
    for side in ['base','tuned']:
        if side=='tuned':
            model=PeftModel.from_pretrained(model,adapter,is_trainable=False,local_files_only=True);model.eval()
        records=[]
        for sample in samples:
            tokens=encoded[sample['id']].to(model.device)
            torch.cuda.synchronize();start=time.perf_counter()
            with torch.inference_mode():
                generated=model.generate(input_ids=tokens,attention_mask=torch.ones_like(tokens),do_sample=False,max_new_tokens=args.max_new_tokens,pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id)
            torch.cuda.synchronize();elapsed=time.perf_counter()-start
            text=tokenizer.decode(generated[0,tokens.shape[1]:],skip_special_tokens=True)
            pred,parse_failed=official.parse_prediction(sample['id'],text)
            raw=raw_structure(text)
            record={'prediction':pred,'raw_text':text,'raw_object':raw['object'],'raw_valid_target':raw['valid'],'schema_error':raw['reason'],'parse_failed':parse_failed,'input_tokens':tokens.shape[1],'generation_seconds':elapsed}
            pair[sample['id']][side]=record;records.append({'id':sample['id'],**record})
        dump(out/f'{side}_outputs.json',records)
    result={'mode':'fresh_inference','fresh_model_execution':True,'model_id':MODEL_ID,'base_revision':REVISION,'adapter_path':str(adapter),'input_sha256':digest(args.inputs),'system_prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'same_decoding_protocol':{'do_sample':False,'max_new_tokens':args.max_new_tokens,'quantization':'4bit NF4','compute_dtype':str(dtype)},'comparisons':list(pair.values()),'aggregate':None,'scope':'These fresh samples have no aggregate score unless separately evaluated against supplied answers.'}
    dump(out/'comparison.json',result)
    print(json.dumps({'mode':'fresh_inference','samples':len(pair),'output':str(out.resolve())},ensure_ascii=False))

def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub=parser.add_subparsers(dest='mode',required=True)
    p=sub.add_parser('replay',help='Export and verify archived real base/tuned outputs; no model execution')
    p.add_argument('--evidence',default=str(DEFAULT_EVIDENCE));p.add_argument('--sample-id',action='append');p.add_argument('--out',required=True);p.set_defaults(func=replay)
    p=sub.add_parser('live',help='Run both models sequentially on identical prompts and full histories')
    p.add_argument('--base-model',required=True);p.add_argument('--adapter',required=True);p.add_argument('--inputs',required=True);p.add_argument('--out',required=True);p.add_argument('--max-input-tokens',type=int,default=10000);p.add_argument('--max-new-tokens',type=int,default=1200);p.set_defaults(func=live)
    args=parser.parse_args()
    if getattr(args,'max_input_tokens',1)<=0 or getattr(args,'max_new_tokens',1)<=0:parser.error('Token budgets must be positive')
    args.func(args)

if __name__=='__main__':main()
