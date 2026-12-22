"""Generate local predictions, then score them in a separate command."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

from .common import (
    PROFILE_FIELDS, iter_jsonl, messages_for, new_directory, object_hash,
    official_system_prompt, package_versions, project_path, read_json,
    require_hash_seed, sha256, tokenizer_identity, validate_target, write_json, verify_base_model,
)


def unique_rows(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for line, row in iter_jsonl(path):
        identifier = row.get("id")
        if not isinstance(identifier, str) or identifier in rows:
            raise ValueError(f"{path}:{line}: missing or duplicate ID")
        rows[identifier] = row
    if not rows:
        raise ValueError(f"Empty file: {path}")
    return rows


def score(answers_path: Path, results_dir: Path) -> dict:
    from participant.run_inference import EMOTIONS, PROFILE_LABELS

    answers = unique_rows(answers_path)
    predictions = unique_rows(results_dir / "submission.jsonl")
    if answers.keys() != predictions.keys():
        raise ValueError("Prediction IDs must match reference IDs exactly")
    count = len(answers)
    per_class = {}
    for label in sorted(EMOTIONS):
        tp = fp = fn = support = 0
        for identifier, answer in answers.items():
            expected = answer["emotion_label"] == label
            predicted = predictions[identifier].get("emotion_label") == label
            support += expected
            tp += expected and predicted
            fp += predicted and not expected
            fn += expected and not predicted
        denominator = 2 * tp + fp + fn
        per_class[label] = {"f1": 2 * tp / denominator if denominator else 0.0, "support": support}
    profiles = {}
    for field in PROFILE_FIELDS:
        tp = fp = fn = exact = invalid = 0
        for identifier, answer in answers.items():
            expected = set(answer["user_profile"][field])
            profile = predictions[identifier].get("user_profile")
            values = profile.get(field) if isinstance(profile, dict) else None
            valid = isinstance(values, list) and all(isinstance(value, str) for value in values)
            if valid:
                valid = len(values) == len(set(values)) and set(values) <= PROFILE_LABELS[field]
            invalid += not valid
            predicted = set(values) if valid else set()
            tp += len(expected & predicted)
            fp += len(predicted - expected)
            fn += len(expected - predicted)
            exact += valid and expected == predicted
        denominator = 2 * tp + fp + fn
        profiles[field] = {
            "micro_f1": 2 * tp / denominator if denominator else 0.0,
            "exact_match": exact / count, "invalid_samples": invalid,
        }
    valid_fields = 0
    for identifier in answers:
        prediction = predictions[identifier]
        try:
            if set(prediction) != {"id", "response_text", "emotion_label", "user_profile", "memory_refs"}:
                raise ValueError("Unexpected result fields")
            validate_target({key: value for key, value in prediction.items() if key != "id"})
            valid_fields += 1
        except (ValueError, TypeError, KeyError):
            pass
    metrics = {
        "samples": count,
        "emotion_accuracy": sum(predictions[key].get("emotion_label") == value["emotion_label"] for key, value in answers.items()) / count,
        "emotion_macro_f1": sum(value["f1"] for value in per_class.values()) / len(per_class),
        "emotion_per_class": per_class, "profile": profiles,
        "majority_emotion_baseline_accuracy": max(Counter(row["emotion_label"] for row in answers.values()).values()) / count,
        "valid_output_fields_rate": valid_fields / count,
        "zero_denominator_f1": 0.0,
        "answers_sha256": sha256(answers_path),
        "submission_sha256": sha256(results_dir / "submission.jsonl"),
        "scope": "Local development metrics; official scoring weights are unspecified.",
    }
    raw_path = results_dir / "raw_outputs.jsonl"
    if raw_path.is_file():
        raw_rows = unique_rows(raw_path)
        if raw_rows.keys() != answers.keys():
            raise ValueError("Raw output IDs do not match the prediction IDs")
        metrics["raw_json_object_rate"] = sum(bool(row["raw_json_object"]) for row in raw_rows.values()) / count
        metrics["raw_valid_target_rate"] = sum(bool(row["raw_valid_target"]) for row in raw_rows.values()) / count
        metrics["parse_failure_count"] = sum(bool(row["parse_failed"]) for row in raw_rows.values())
    else:
        metrics["parse_failure_count"] = read_json(results_dir / "performance_report.json")["parse_failure_count"]
    write_json(results_dir / "local_metrics.json", metrics)
    return metrics


def generate(args: argparse.Namespace) -> None:
    require_hash_seed()
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from participant.run_inference import parse_prediction, percentile95, read_jsonl

    if not torch.cuda.is_available():
        raise RuntimeError("Generation requires an available CUDA GPU")
    if args.max_new_tokens <= 0 or args.max_input_tokens <= 0:
        raise ValueError("Token limits must be positive")
    base, inputs = project_path(args.base), project_path(args.inputs)
    samples = read_jsonl(inputs)
    adapter_files = None
    export_adapter_files = None
    manifest = verify_base_model(base) if (base / "model_manifest.json").is_file() else None
    if manifest is None and not (base / "export_manifest.json").is_file():
        raise FileNotFoundError("Use a verified downloaded base model or a published export")
    if args.adapter:
        adapter = project_path(args.adapter)
        adapter_files = {path.name: sha256(path) for path in adapter.iterdir() if path.is_file()}
        metadata = read_json(adapter / "training_metadata.json")
        if metadata["tokenizer_identity"] != tokenizer_identity(base):
            raise ValueError("Adapter was trained with a different base tokenizer/config")
        if metadata["system_prompt"] != official_system_prompt():
            raise ValueError("The current official prompt differs from the training prompt")
        if metadata["base_model_manifest"] != manifest:
            raise ValueError("Adapter base model weights/revision differ")
    if (base / "export_manifest.json").is_file():
        exported = read_json(base / "export_manifest.json")
        export_adapter_files = exported["adapter_files"]
        if exported["system_prompt"] != official_system_prompt():
            raise ValueError("Export prompt differs from the current official prompt")
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model_config = AutoConfig.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    dtype = getattr(model_config, "dtype", None) or getattr(model_config, "torch_dtype", None) or torch.bfloat16
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype)
    if not args.full_precision:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    options = {"device_map": {"": 0}, "dtype": dtype,
               "local_files_only": True, "trust_remote_code": False, "attn_implementation": "sdpa"}
    if not args.full_precision:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype,
        )
    model = AutoModelForCausalLM.from_pretrained(base, **options)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False, local_files_only=True)
    model.eval()
    model.config.use_cache = True
    output = project_path(args.output)
    new_directory(output)
    write_json(output / "status.json", {"status": "running"})
    preflight = []
    for sample in samples:
        length = len(tokenizer.apply_chat_template(messages_for(sample), tokenize=True, add_generation_prompt=True))
        context = getattr(model.config, "max_position_embeddings", None)
        allowed = length <= args.max_input_tokens and (context is None or length + args.max_new_tokens <= context)
        preflight.append({"id": sample["id"], "input_tokens": length, "within_budget": allowed})
    write_json(output / "input_preflight.json", preflight)
    if not all(row["within_budget"] for row in preflight):
        write_json(output / "status.json", {"status": "failed", "error": "Input token budget exceeded", "failures": [row for row in preflight if not row["within_budget"]]})
        raise ValueError("Input budget exceeded. Inspect input_preflight.json and choose a tested larger budget")
    latencies: list[float] = []
    failures = []
    torch.cuda.reset_peak_memory_stats()
    try:
        with (output / "submission.jsonl").open("w", encoding="utf-8", newline="\n") as predictions, \
                (output / "raw_outputs.jsonl").open("w", encoding="utf-8", newline="\n") as raw:
            for index, sample in enumerate(samples, 1):
                torch.cuda.synchronize()
                started = time.perf_counter()
                prompt = tokenizer.apply_chat_template(messages_for(sample), tokenize=False, add_generation_prompt=True)
                encoded = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
                input_length = encoded["input_ids"].shape[1]
                context = getattr(model.config, "max_position_embeddings", None)
                if input_length > args.max_input_tokens:
                    raise ValueError(f"{sample['id']}: {input_length} input tokens exceed --max-input-tokens; no truncation was applied")
                if context and input_length + args.max_new_tokens > context:
                    raise ValueError(f"{sample['id']}: input and generation budget exceed model context")
                encoded = {key: value.to("cuda") for key, value in encoded.items()}
                with torch.inference_mode():
                    generated = model.generate(
                        **encoded, max_new_tokens=args.max_new_tokens,
                        do_sample=False, pad_token_id=tokenizer.pad_token_id,
                        temperature=1.0, top_p=1.0, top_k=50,
                    )
                continuation = generated[0, input_length:]
                decoded = tokenizer.decode(continuation, skip_special_tokens=True)
                prediction, parse_failed = parse_prediction(sample["id"], decoded)
                raw_json_object = raw_valid_target = False
                try:
                    value = json.loads(decoded)
                    raw_json_object = isinstance(value, dict)
                    if raw_json_object:
                        validate_target(value)
                        raw_valid_target = True
                except (ValueError, TypeError, KeyError):
                    pass
                torch.cuda.synchronize()
                latency = (time.perf_counter() - started) * 1000
                if len(latencies) < 100:
                    latencies.append(latency)
                if parse_failed:
                    failures.append(sample["id"])
                predictions.write(json.dumps(prediction, ensure_ascii=False) + "\n")
                predictions.flush()
                raw.write(json.dumps({
                    "id": sample["id"], "text": decoded,
                    "input_tokens": input_length, "output_tokens": continuation.numel(),
                    "hit_generation_limit": continuation.numel() == args.max_new_tokens,
                    "raw_json_object": raw_json_object, "raw_valid_target": raw_valid_target,
                    "parse_failed": parse_failed, "latency_ms": latency,
                }, ensure_ascii=False) + "\n")
                raw.flush()
                print(f"[{index}/{len(samples)}] {sample['id']} {latency:.0f} ms", flush=True)
        write_json(output / "performance_report.json", {
            "version": "cloud_train_development", "backend": "transformers",
            "timing_scope": "local prompt formatting+tokenize+generate+decode+parse+raw validation; model loading excluded",
            "hardware_label": torch.cuda.get_device_name(0),
            "quantization": "full_precision" if args.full_precision else "4bit_nf4",
            "dtype": str(dtype), "base_model_manifest": manifest,
            "adapter_files": adapter_files, "export_adapter_files": export_adapter_files,
            "generation": {"do_sample": False, "max_new_tokens": args.max_new_tokens, "temperature": 1.0, "top_p": 1.0, "top_k": 50},
            "required_rounds": 100, "rounds": len(latencies), "complete": len(latencies) == 100,
            "samples": len(samples), "average_latency_ms": sum(latencies) / len(latencies),
            "p95_latency_ms": percentile95(latencies), "latencies_ms": latencies,
            "parse_failure_count": len(failures), "parse_failure_ids": failures,
            "test_file_sha256": sha256(inputs), "submission_sha256": sha256(output / "submission.jsonl"),
            "system_prompt_sha256": object_hash(official_system_prompt()), "packages": package_versions(),
            "max_memory_allocated_bytes": torch.cuda.max_memory_allocated(),
        })
        write_json(output / "status.json", {"status": "completed"})
    except BaseException as error:
        write_json(output / "status.json", {"status": "failed", "error": str(error)})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generator = commands.add_parser("generate")
    generator.add_argument("--base", default="work_cloud/models/qwen3_4b_base")
    generator.add_argument("--adapter")
    generator.add_argument("--inputs", default="work_cloud/data/prepared/dev100.inputs.jsonl")
    generator.add_argument("--output", required=True)
    generator.add_argument("--max-new-tokens", type=int, default=1200)
    generator.add_argument("--max-input-tokens", type=int, default=2048)
    generator.add_argument("--full-precision", action="store_true")
    metrics = commands.add_parser("metrics")
    metrics.add_argument("--answers", default="work_cloud/data/prepared/dev100.answers.jsonl")
    metrics.add_argument("--results", required=True)
    args = parser.parse_args()
    if args.command == "generate":
        generate(args)
    else:
        result = score(project_path(args.answers), project_path(args.results))
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
