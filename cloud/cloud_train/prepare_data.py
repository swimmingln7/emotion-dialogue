"""Expand official prediction points and construct answer-only SFT labels."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import random
from pathlib import Path
import tempfile
from typing import Any

from .common import (
    commit_directory, iter_jsonl, messages_for, object_hash, official_system_prompt,
    project_path, read_json, require_hash_seed, sha256, tokenizer_identity,
    validate_target, write_json, write_jsonl,
)


def expand(path: Path, schema_path: Path, split: str) -> tuple[list[dict], list[dict], dict]:
    from jsonschema import Draft202012Validator

    validator = Draft202012Validator(read_json(schema_path))
    samples: list[dict] = []
    skipped: list[dict] = []
    seen: dict[str, dict] = {}
    conflicts: set[str] = set()
    conversations = points = empty = 0
    for line_number, conversation in iter_jsonl(path):
        try:
            validator.validate(conversation)
        except Exception as error:
            raise ValueError(f"{path}:{line_number}: invalid conversation schema") from error
        conversations += 1
        turns = conversation["turns"]
        identifiers = [turn["turn_id"] for turn in turns]
        if identifiers != sorted(set(identifiers)):
            raise ValueError(f"{path}:{line_number}: turn IDs must be unique and sorted")
        by_id = {turn["turn_id"]: turn for turn in turns}
        empty += not bool(conversation["prediction_points"])
        for point in conversation["prediction_points"]:
            points += 1
            cutoff = point["target_user_turn_id"]
            reply_id = point["assistant_response_turn_id"]
            source = {
                "split": split, "line": line_number,
                "conversation_id": conversation["conversation_id"],
                "target_user_turn_id": cutoff, "assistant_response_turn_id": reply_id,
            }
            if cutoff not in by_id or by_id[cutoff]["role"] != "user":
                raise ValueError(f"Invalid target user turn: {source}")
            if reply_id not in by_id or by_id[reply_id]["role"] != "assistant":
                raise ValueError(f"Invalid target assistant turn: {source}")
            if reply_id <= cutoff:
                skipped.append({**source, "reason": "assistant_not_after_user"})
                continue
            history = [
                {"role": turn["role"], "content": turn["content"]}
                for turn in turns if turn["turn_id"] <= cutoff
            ]
            if history[-1]["role"] != "user":
                raise ValueError(f"History must end with the target user turn: {source}")
            target = copy.deepcopy(point["target"])
            target["memory_refs"] = []
            validate_target(target)
            history_hash = object_hash(history)
            if split == "train" and history_hash in seen:
                original = seen[history_hash]
                original["sources"].append(source)
                if object_hash(original["target"]) != object_hash(target):
                    conflicts.add(history_hash)
                    skipped.append({**source, "reason": "conflicting_target", "history_sha256": history_hash})
                    continue
                skipped.append({**source, "reason": "duplicate_input", "kept_source": original["source"]})
                continue
            sample = {
                "id": f"test_{len(samples) + 1:06d}_t{cutoff}",
                "history": history, "target": target, "source": source,
                "history_sha256": history_hash, "sources": [source],
            }
            samples.append(sample)
            seen[history_hash] = sample
    quarantined = [row for row in samples if row["history_sha256"] in conflicts]
    for row in quarantined:
        skipped.append({"reason": "quarantined_conflicting_input", "sources": row["sources"], "history_sha256": row["history_sha256"]})
    samples = [row for row in samples if row["history_sha256"] not in conflicts]
    return samples, skipped, {
        "conversations": conversations, "prediction_points": points,
        "empty_prediction_points": empty, "valid_samples": len(samples),
        "skip_reasons": dict(Counter(row["reason"] for row in skipped)),
        "conflicting_inputs": len(conflicts),
    }


def tokenize_sample(sample: dict, tokenizer: Any) -> dict:
    import json

    messages = messages_for(sample)
    prompt_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    answer = json.dumps(sample["target"], ensure_ascii=False, separators=(",", ":"))
    complete_ids = tokenizer.apply_chat_template(
        messages + [{"role": "assistant", "content": answer}],
        tokenize=True, add_generation_prompt=False,
    )
    if complete_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError(f"Chat template token boundary mismatch: {sample['id']}")
    if len(complete_ids) <= len(prompt_ids):
        raise ValueError(f"No answer tokens: {sample['id']}")
    return {
        **sample, "input_ids": complete_ids,
        "labels": [-100] * len(prompt_ids) + complete_ids[len(prompt_ids):],
        "prompt_tokens": len(prompt_ids), "total_tokens": len(complete_ids),
        "rendered_prompt": tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
        "prompt_sha256": object_hash(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)),
    }


def sample_rows(rows: list[dict], count: int, seed: int) -> list[dict]:
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    if count > len(shuffled):
        raise ValueError(f"Requested {count} samples but only {len(shuffled)} fit the length budget")
    return shuffled if count == 0 else shuffled[:count]


def input_rows(rows: list[dict]) -> list[dict]:
    return [{"id": row["id"], "history": row["history"]} for row in rows]


def answer_rows(rows: list[dict]) -> list[dict]:
    return [{"id": row["id"], **row["target"]} for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", default="训练-验证-数据集")
    parser.add_argument("--model", default="work_cloud/models/qwen3_4b_base")
    parser.add_argument("--output", default="work_cloud/data/prepared")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_length < 128:
        parser.error("Invalid max length")
    require_hash_seed()
    output = project_path(args.output)
    if output.exists():
        raise FileExistsError(f"Choose a fresh data output directory: {output}")
    raw_root, model_dir = project_path(args.raw_root), project_path(args.model)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    train_path = raw_root / "train/train_public.jsonl"
    val_path = raw_root / "val/val_public.jsonl"
    train, skipped, train_stats = expand(train_path, raw_root / "train/train_public.schema.json", "train")
    validation, val_skipped, val_stats = expand(val_path, raw_root / "val/val_public.schema.json", "val")
    if val_skipped:
        raise ValueError("Validation contains invalid prediction points; inspect the source data")
    train_hashes = {row["history_sha256"] for row in train}
    overlap = train_hashes & {row["history_sha256"] for row in validation}
    if overlap:
        raise ValueError(f"Train/validation overlap: {len(overlap)} inputs")

    eligible, long_rows = [], []
    for index, row in enumerate(train, 1):
        tokenized = tokenize_sample(row, tokenizer)
        if tokenized["total_tokens"] <= args.max_length:
            eligible.append(tokenized)
        else:
            long_rows.append({"source": row["source"], "total_tokens": tokenized["total_tokens"], "reason": "over_length"})
        if index % 1000 == 0:
            print(f"Tokenized {index}/{len(train)} training samples", flush=True)
    chosen = sample_rows(eligible, 0, args.seed)
    if not chosen:
        raise ValueError("No training samples fit the length budget")

    conversation_ids = sorted({row["source"]["conversation_id"] for row in validation})
    random.Random(args.seed).shuffle(conversation_ids)
    dev_ids = set(conversation_ids[:len(conversation_ids) // 2])
    dev, holdout = [], []
    validation_lengths = []
    for row in validation:
        prompt_length = len(tokenizer.apply_chat_template(messages_for(row), tokenize=True, add_generation_prompt=True))
        row["prompt_tokens"] = prompt_length
        validation_lengths.append({"id": row["id"], "prompt_tokens": prompt_length})
        if row["source"]["conversation_id"] in dev_ids:
            if prompt_length <= args.max_length:
                dev.append(row)
        else:
            holdout.append(row)
    fast = sample_rows(dev, min(100, len(dev)), args.seed)
    held = sample_rows(holdout, min(200, len(holdout)), args.seed)
    if not fast or not held:
        raise ValueError("Both development and holdout pools must contain samples")
    warnings = []
    for name, actual, requested in (("train100", len(chosen[:100]), 100), ("train2000", len(chosen[:2000]), 2000), ("dev100", len(fast), 100), ("holdout200", len(held), 200)):
        if actual < requested:
            warnings.append(f"{name}: requested {requested}, available {actual}")
    report = {
        "seed": args.seed, "max_length": args.max_length,
        "raw_hashes": {str(path.relative_to(raw_root)): sha256(path) for path in sorted(raw_root.rglob("*")) if path.is_file()},
        "tokenizer_identity": tokenizer_identity(model_dir),
        "system_prompt": official_system_prompt(),
        "system_prompt_sha256": object_hash(official_system_prompt()),
        "train": train_stats, "validation": val_stats,
        "eligible_training_samples": len(eligible), "over_length_samples": len(long_rows),
        "selected_training_samples": len(chosen), "selected_validation_samples": len(fast),
        "training_emotions_before_length_filter": dict(Counter(row["target"]["emotion_label"] for row in train)),
        "training_emotions_after_length_filter": dict(Counter(row["target"]["emotion_label"] for row in eligible)),
        "selected_training_emotions": dict(Counter(row["target"]["emotion_label"] for row in chosen)),
        "selected_validation_emotions": dict(Counter(row["target"]["emotion_label"] for row in fast)),
        "holdout_samples": len(holdout), "full_validation_samples": len(validation),
        "selected_holdout_samples": len(held), "warnings": warnings,
        "train100_samples": len(chosen[:100]), "train2000_samples": len(chosen[:2000]),
        "training_length_coverage": len(eligible) / len(train),
        "development_conversation_ids": sorted(dev_ids),
        "holdout_conversation_ids": sorted(set(conversation_ids) - dev_ids),
        "selected_holdout_emotions": dict(Counter(row["target"]["emotion_label"] for row in held)),
        "full_validation_emotions": dict(Counter(row["target"]["emotion_label"] for row in validation)),
        "eligible_development_emotions": dict(Counter(row["target"]["emotion_label"] for row in dev)),
        "training_total_tokens": {"min": min(row["total_tokens"] for row in chosen), "max": max(row["total_tokens"] for row in chosen), "mean": sum(row["total_tokens"] for row in chosen) / len(chosen)},
        "validation_prompt_lengths": validation_lengths,
        "train_validation_duplicate_inputs": len(overlap),
        "note": "Fast validation contains short samples from the development conversation pool. Holdout conversations are disjoint.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="prepare-", dir=output.parent) as temporary:
        staging = Path(temporary) / "data"
        staging.mkdir()
        write_jsonl(staging / "train100.jsonl", chosen[:100])
        write_jsonl(staging / "train2000.jsonl", chosen[:2000])
        write_jsonl(staging / "train_all.jsonl", chosen)
        write_jsonl(staging / "skipped.jsonl", skipped + long_rows)
        write_jsonl(staging / "mapping.jsonl", [{"id": row["id"], "split": row["source"]["split"], "history_sha256": row["history_sha256"], "sources": row["sources"]} for row in train + validation])
        for name, rows in (("dev100", fast), ("holdout200", held), ("full_val", validation)):
            write_jsonl(staging / f"{name}.inputs.jsonl", input_rows(rows))
            write_jsonl(staging / f"{name}.answers.jsonl", answer_rows(rows))
            write_jsonl(staging / f"{name}.mapping.jsonl", [{"id": row["id"], "source": row["source"]} for row in rows])
        write_json(staging / "data_report.json", report)
        write_json(staging / "preview.json", [
            {"id": row["id"], "source": row["source"], "history": row["history"],
             "target": row["target"], "prompt_tokens": row["prompt_tokens"],
             "total_tokens": row["total_tokens"],
             "supervised_text": tokenizer.decode([token for token in row["labels"] if token != -100])}
            for row in chosen[:3]
        ])
        commit_directory(staging, output)
    for warning in warnings:
        print(f"WARNING {warning}")
    print(f"Prepared {len(chosen)} training samples and {len(fast)} validation inputs in {output}")


if __name__ == "__main__":
    main()
