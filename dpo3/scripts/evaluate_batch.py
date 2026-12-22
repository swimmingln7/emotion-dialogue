"""Batched quality evaluation with length grouping and adaptive CUDA OOM backoff."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloud_train.common import (
    messages_for, new_directory, object_hash, official_system_prompt,
    package_versions, project_path, read_json, sha256, tokenizer_identity,
    validate_target, verify_base_model, write_json, write_jsonl, require_hash_seed,
)
from cloud_train.evaluate import score


def load_model(args, base, manifest):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, BitsAndBytesConfig

    adapter_files = None
    if args.adapter:
        adapter = project_path(args.adapter)
        metadata = read_json(adapter / "training_metadata.json")
        if metadata["tokenizer_identity"] != tokenizer_identity(base):
            raise ValueError("Adapter tokenizer/config differs from base")
        if any(manifest["files"].get(k)!=v for k,v in metadata["base_model_manifest"]["files"].items()
               if k not in ("download_request.json","README.md","LICENSE")):
            raise ValueError("Adapter base revision/weights differ")
        if metadata["system_prompt"] != official_system_prompt():
            raise ValueError("Adapter prompt differs from the current prompt")
        adapter_files = {path.name: sha256(path) for path in adapter.iterdir() if path.is_file()}
    config = AutoConfig.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    dtype = getattr(config, "dtype", None) or getattr(config, "torch_dtype", None) or torch.bfloat16
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype)
    if not args.full_precision:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    options = {
        "device_map": {"": 0}, "dtype": dtype, "local_files_only": True,
        "trust_remote_code": False, "attn_implementation": "sdpa",
    }
    if not args.full_precision:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    model = AutoModelForCausalLM.from_pretrained(base, **options)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False, local_files_only=True)
    model.eval()
    model.config.use_cache = True
    return model, dtype, adapter_files


def batch_indices(order, position, lengths, batch_size, max_batch_tokens, max_new_tokens):
    selected = [order[position]]
    for index in order[position + 1:position + batch_size]:
        padded_length = max(lengths[item] for item in selected + [index])
        if (padded_length + max_new_tokens) * (len(selected) + 1) > max_batch_tokens:
            break
        selected.append(index)
    return selected


def generate_batch(model, tokenizer, prompts, max_new_tokens):
    import torch

    encoded = generated = None
    try:
        encoded = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt")
        encoded = {key: value.to("cuda") for key, value in encoded.items()}
        width = encoded["input_ids"].shape[1]
        with torch.inference_mode():
            generated = model.generate(
                **encoded, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, temperature=1.0, top_p=1.0, top_k=50,
            )
        return generated[:, width:].cpu().tolist()
    finally:
        del generated, encoded


def generate(args):
    require_hash_seed()
    import torch
    from transformers import AutoTokenizer
    from participant.run_inference import parse_prediction, percentile95, read_jsonl

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if min(args.batch_size, args.max_batch_tokens, args.max_input_tokens, args.max_new_tokens) <= 0:
        raise ValueError("Batch and token limits must be positive")
    print(f"BATCH_SETTINGS batch_size={args.batch_size} max_batch_tokens={args.max_batch_tokens} max_new_tokens={args.max_new_tokens}", flush=True)
    base, inputs, output = map(project_path, (args.base, args.inputs, args.output))
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    manifest = verify_base_model(base)
    samples = read_jsonl(inputs)
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer requires a pad or EOS token")
    prompts = [tokenizer.apply_chat_template(messages_for(row), tokenize=False, add_generation_prompt=True) for row in samples]
    lengths = [len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) for prompt in prompts]
    context = read_json(base / "config.json")["max_position_embeddings"]
    preflight = [{"id": row["id"], "input_tokens": length,
                  "within_budget": length <= args.max_input_tokens and length + args.max_new_tokens <= context}
                 for row, length in zip(samples, lengths)]
    new_directory(output)
    write_json(output / "input_preflight.json", preflight)
    write_json(output / "status.json", {"status": "running", "processed_samples": 0})
    processed = 0
    try:
        if not all(row["within_budget"] for row in preflight):
            raise ValueError("Input budget exceeded. Inspect input_preflight.json")
        model, dtype, adapter_files = load_model(args, base, manifest)
        eos = model.generation_config.eos_token_id
        eos_ids = set(eos) if isinstance(eos, (list, tuple)) else {eos}
        order = sorted(range(len(samples)), key=lambda index: (lengths[index], index))
        predictions, raw_outputs = [None] * len(samples), [None] * len(samples)
        effective_batch_size = args.batch_size
        batches = []
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        generation_started = time.perf_counter()
        partial = output / "batch_records.partial.jsonl"
        with partial.open("w", encoding="utf-8", newline="\n") as journal:
            while processed < len(order):
                indices = batch_indices(order, processed, lengths, effective_batch_size, args.max_batch_tokens, args.max_new_tokens)
                torch.cuda.synchronize()
                started = time.perf_counter()
                try:
                    continuations = generate_batch(model, tokenizer, [prompts[index] for index in indices], args.max_new_tokens)
                    torch.cuda.synchronize()
                except torch.OutOfMemoryError:
                    if len(indices) == 1:
                        raise
                    effective_batch_size = max(1, len(indices) // 2)
                    gc.collect()
                    torch.cuda.empty_cache()
                    print(f"CUDA OOM: retrying the same samples with batch size {effective_batch_size}", flush=True)
                    continue
                records = []
                for index, tokens in zip(indices, continuations):
                    for offset, token in enumerate(tokens):
                        if token in eos_ids:
                            tokens = tokens[:offset + 1]
                            break
                    decoded = tokenizer.decode(tokens, skip_special_tokens=True)
                    prediction, parse_failed = parse_prediction(samples[index]["id"], decoded)
                    raw_json_object = raw_valid_target = False
                    try:
                        value = json.loads(decoded)
                        raw_json_object = isinstance(value, dict)
                        if raw_json_object:
                            validate_target(value)
                            raw_valid_target = True
                    except (ValueError, TypeError, KeyError):
                        pass
                    raw = {
                        "id": samples[index]["id"], "text": decoded,
                        "input_tokens": lengths[index], "output_tokens": len(tokens),
                        "hit_generation_limit": len(tokens) == args.max_new_tokens,
                        "raw_json_object": raw_json_object, "raw_valid_target": raw_valid_target,
                        "parse_failed": parse_failed, "batch_size": len(indices),
                    }
                    records.append((index, prediction, raw))
                batch_ms = (time.perf_counter() - started) * 1000
                for index, prediction, raw in records:
                    raw["latency_ms"] = batch_ms
                    predictions[index], raw_outputs[index] = prediction, raw
                    journal.write(json.dumps({"input_index": index, "prediction": prediction, "raw": raw}, ensure_ascii=False) + "\n")
                journal.flush()
                processed += len(indices)
                batches.append({"samples": len(indices), "input_ids": [samples[index]["id"] for index in indices], "latency_ms": batch_ms})
                write_json(output / "status.json", {"status": "running", "processed_samples": processed})
                print(f"[{processed}/{len(samples)}] batch={len(indices)} {batch_ms / 1000:.2f}s", flush=True)
        generation_seconds = time.perf_counter() - generation_started
        if any(row is None for row in predictions + raw_outputs):
            raise RuntimeError("One or more inputs have no output")
        for name, rows in (("submission.jsonl", predictions), ("raw_outputs.jsonl", raw_outputs)):
            staging = output / (name + ".tmp")
            write_jsonl(staging, rows)
            staging.rename(output / name)
        latencies = [row["latency_ms"] for row in raw_outputs[:100]]
        failures = [row["id"] for row in raw_outputs if row["parse_failed"]]
        write_json(output / "performance_report.json", {
            "version": "cloud_batch_quality_evaluation_v1", "backend": "transformers",
            "is_official_performance": False,
            "timing_scope": "Development batch completion latency per request, first 100 original input IDs; generation wall time covers all batches; model loading excluded",
            "hardware_label": torch.cuda.get_device_name(0),
            "quantization": "full_precision" if args.full_precision else "4bit_nf4",
            "dtype": str(dtype), "base_model_manifest": manifest,
            "adapter_files": adapter_files, "export_adapter_files": None,
            "generation": {"do_sample": False, "max_new_tokens": args.max_new_tokens, "temperature": 1.0, "top_p": 1.0, "top_k": 50},
            "batch_size": args.batch_size, "max_batch_tokens": args.max_batch_tokens,
            "length_grouped": True, "smallest_batch_size_after_backoff": effective_batch_size,
            "samples": len(samples), "required_rounds": 100, "rounds": len(latencies), "complete": len(latencies) == 100,
            "average_latency_ms": sum(latencies) / len(latencies), "p95_latency_ms": percentile95(latencies), "latencies_ms": latencies,
            "generation_wall_seconds": generation_seconds, "samples_per_second": len(samples) / generation_seconds,
            "output_tokens_per_second": sum(row["output_tokens"] for row in raw_outputs) / generation_seconds,
            "batches": batches, "parse_failure_count": len(failures), "parse_failure_ids": failures,
            "test_file_sha256": sha256(inputs), "submission_sha256": sha256(output / "submission.jsonl"),
            "system_prompt_sha256": object_hash(official_system_prompt()), "packages": package_versions(),
            "max_memory_allocated_bytes": torch.cuda.max_memory_allocated(),
        })
        partial.unlink()
        write_json(output / "status.json", {"status": "completed", "processed_samples": processed})
        print(f"BATCH_EVALUATION_COMPLETED: {len(samples)} samples in {generation_seconds / 60:.2f} minutes", flush=True)
    except BaseException as error:
        write_json(output / "status.json", {"status": "failed", "processed_samples": processed, "error": str(error)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generator = commands.add_parser("generate")
    generator.add_argument("--base", default="work_cloud/models/qwen3_4b_base")
    generator.add_argument("--adapter")
    generator.add_argument("--inputs", default="work_cloud/data/prepared/full_val.inputs.jsonl")
    generator.add_argument("--output", required=True)
    generator.add_argument("--max-new-tokens", type=int, default=1200)
    generator.add_argument("--max-input-tokens", type=int, default=32768)
    generator.add_argument("--batch-size", type=int, default=16)
    generator.add_argument("--max-batch-tokens", type=int, default=32768)
    generator.add_argument("--full-precision", action="store_true")
    metrics = commands.add_parser("metrics")
    metrics.add_argument("--answers", default="work_cloud/data/prepared/full_val.answers.jsonl")
    metrics.add_argument("--results", required=True)
    args = parser.parse_args()
    if args.command == "generate":
        generate(args)
    else:
        print(json.dumps(score(project_path(args.answers), project_path(args.results)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
