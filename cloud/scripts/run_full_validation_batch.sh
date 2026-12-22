#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
source scripts/env.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p artifacts/backups

exec 9>artifacts/logs/full_validation.lock
flock -n 9 || { echo "A full-validation pipeline is already running." >&2; exit 1; }

# Measure the complete validation prompts before training and preserve their histories.
MAX_INPUT_TOKENS="$(python - <<'PY'
from cloud_train.common import (
    ROOT, iter_jsonl, messages_for, object_hash, official_system_prompt,
    read_json, sha256, tokenizer_identity, write_json,
)
from transformers import AutoTokenizer

base = ROOT / "work_cloud/models/qwen3_4b_base"
data = ROOT / "work_cloud/data/prepared"
report = read_json(data / "data_report.json")
if report["tokenizer_identity"] != tokenizer_identity(base):
    raise ValueError("Prepared tokenizer identity differs from base model")
if report["system_prompt"] != official_system_prompt():
    raise ValueError("Prepared prompt differs from the current prompt")
samples = [row for _, row in iter_jsonl(data / "full_val.inputs.jsonl")]
answers = [row for _, row in iter_jsonl(data / "full_val.answers.jsonl")]
ids = [row["id"] for row in samples]
if len(ids) != len(set(ids)) or ids != [row["id"] for row in answers]:
    raise ValueError("Full-validation IDs are duplicated or differ from references")
if len(samples) != report["full_validation_samples"]:
    raise ValueError("Full-validation count differs from the preparation report")
tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
lengths = [len(tokenizer.apply_chat_template(messages_for(row), tokenize=True, add_generation_prompt=True)) for row in samples]
maximum = max(lengths)
context = read_json(base / "config.json")["max_position_embeddings"]
if maximum + 1200 > context:
    raise ValueError(f"Full-validation input {maximum} plus generation budget 1200 exceeds model context {context}")
write_json(ROOT / "artifacts/environment/full_val_preflight.json", {
    "samples": len(samples), "max_prompt_tokens": maximum,
    "max_new_tokens": 1200, "model_context": context,
    "inputs_sha256": sha256(data / "full_val.inputs.jsonl"),
    "answers_sha256": sha256(data / "full_val.answers.jsonl"),
    "system_prompt_sha256": object_hash(official_system_prompt()),
})
print(maximum)
PY
)"
echo "Full-validation maximum prompt tokens: $MAX_INPUT_TOKENS"

if [[ -f work_cloud/runs/full_all/finished.json ]]; then
  python - <<'PY'
from cloud_train.common import ROOT, read_json, sha256

run = ROOT / "work_cloud/runs/full_all"
if read_json(run / "status.json")["status"] != "completed":
    raise ValueError("Existing full_all run is incomplete")
metadata = read_json(run / "run_config.json")
expected = read_json(ROOT / "configs/cloud_4b_qlora.json")
expected.update(num_train_epochs=1, max_steps=-1)
if metadata["config"] != expected:
    raise ValueError("Completed full_all run has different training settings")
if metadata["data_sha256"] != sha256(ROOT / "work_cloud/data/prepared/train_all.jsonl"):
    raise ValueError("Completed full_all run used different training data")
if read_json(run / "adapter/training_metadata.json") != metadata:
    raise ValueError("Completed full_all adapter metadata is inconsistent")
print("Using the completed full_all run")
PY
else
  python -m cloud_train.train \
    --config configs/cloud_4b_qlora.json \
    --data work_cloud/data/prepared/train_all.jsonl \
    --epochs 1 \
    --output work_cloud/runs/full_all
fi

# Publish the completed adapter backup before the two full inference passes.
if [[ ! -e artifacts/backups/full_all_adapter.tar.gz ]]; then
  tar -czf artifacts/backups/full_all_adapter.tar.gz.partial \
    work_cloud/runs/full_all/adapter \
    work_cloud/runs/full_all/run_config.json \
    work_cloud/runs/full_all/finished.json \
    configs cloud_train scripts artifacts/environment
  mv -n artifacts/backups/full_all_adapter.tar.gz.partial artifacts/backups/full_all_adapter.tar.gz
  sha256sum artifacts/backups/full_all_adapter.tar.gz > artifacts/backups/full_all_adapter.tar.gz.sha256
fi

for variant in base full_all; do
  result="work_cloud/results/${variant}_full_val_batch16"
  adapter_args=()
  if [[ "$variant" == full_all ]]; then
    adapter_args=(--adapter work_cloud/runs/full_all/adapter)
  fi
  if [[ ! -e "$result" ]]; then
    python scripts/evaluate_batch.py generate \
      --base work_cloud/models/qwen3_4b_base \
      "${adapter_args[@]}" \
      --inputs work_cloud/data/prepared/full_val.inputs.jsonl \
      --output "$result" \
      --max-input-tokens "$MAX_INPUT_TOKENS" \
      --max-new-tokens 1200 \
      --batch-size 16 \
      --max-batch-tokens 32768
  fi
  python - "$result" <<'PY'
import sys
from cloud_train.common import ROOT, read_json, sha256

result = ROOT / sys.argv[1]
if read_json(result / "status.json")["status"] != "completed":
    raise ValueError(f"Evaluation is incomplete. Inspect {result}")
performance = read_json(result / "performance_report.json")
if performance["test_file_sha256"] != sha256(ROOT / "work_cloud/data/prepared/full_val.inputs.jsonl"):
    raise ValueError("Existing evaluation used a different validation input")
if performance["submission_sha256"] != sha256(result / "submission.jsonl"):
    raise ValueError("Existing evaluation checksum differs")
if performance.get("batch_size") != 16 or performance.get("max_batch_tokens") != 32768:
    raise ValueError("Existing evaluation used different batch settings")
if result.name == "full_all_full_val_batch16":
    adapter = ROOT / "work_cloud/runs/full_all/adapter"
    files = {path.name: sha256(path) for path in adapter.iterdir() if path.is_file()}
    if performance["adapter_files"] != files:
        raise ValueError("Existing evaluation used a different adapter")
elif performance.get("adapter_files") is not None:
    raise ValueError("Base-model evaluation unexpectedly used an adapter")
PY
  python -m cloud_train.evaluate metrics \
    --answers work_cloud/data/prepared/full_val.answers.jsonl \
    --results "$result"
done

python - <<'PY'
from cloud_train.common import ROOT, iter_jsonl, read_json, sha256, write_json

results = ROOT / "work_cloud/results"
base = read_json(results / "base_full_val_batch16/local_metrics.json")
tuned = read_json(results / "full_all_full_val_batch16/local_metrics.json")
base_performance = read_json(results / "base_full_val_batch16/performance_report.json")
tuned_performance = read_json(results / "full_all_full_val_batch16/performance_report.json")
answers = ROOT / "work_cloud/data/prepared/full_val.answers.jsonl"
count = sum(1 for _ in iter_jsonl(answers))
for metrics in (base, tuned):
    if metrics["samples"] != count or metrics["answers_sha256"] != sha256(answers):
        raise ValueError("Metrics differ from the full-validation references")
for key in ("test_file_sha256", "system_prompt_sha256", "quantization", "dtype", "generation", "base_model_manifest", "batch_size", "max_batch_tokens"):
    if base_performance[key] != tuned_performance[key]:
        raise ValueError(f"Evaluation settings differ: {key}")
rows = []
for key in ("emotion_accuracy", "emotion_macro_f1", "raw_json_object_rate", "raw_valid_target_rate", "valid_output_fields_rate"):
    rows.append({"metric": key, "base": base[key], "fine_tuned": tuned[key], "delta": tuned[key] - base[key]})
for field in ("personality_traits", "interests", "style"):
    for key in ("micro_f1", "exact_match"):
        before, after = base["profile"][field][key], tuned["profile"][field][key]
        rows.append({"metric": f"{field}.{key}", "base": before, "fine_tuned": after, "delta": after - before})
write_json(results / "full_all_full_val_batch16/full_comparison.json", {
    "samples": count, "scope": "Complete public validation, including development samples; batched quality evaluation",
    "answers_sha256": sha256(answers), "comparison": rows,
    "base_metrics": base, "fine_tuned_metrics": tuned,
})
lines = ["# Full-validation comparison", "", f"Samples per model: {count}", "",
         "| Metric | Base | Fine-tuned | Change (percentage points) |",
         "|---|---:|---:|---:|"]
for row in rows:
    lines.append(f"| {row['metric']} | {100 * row['base']:.2f}% | {100 * row['fine_tuned']:.2f}% | {100 * row['delta']:+.2f} |")
lines.extend(["", f"Base parse failures: {base['parse_failure_count']}",
              f"Fine-tuned parse failures: {tuned['parse_failure_count']}", "",
              "This public validation set includes development samples. Reply quality requires paired manual review."])
(results / "full_all_full_val_batch16/full_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
PY

if [[ ! -e artifacts/backups/full_all_validation_batch16.tar.gz ]]; then
  python -m cloud_train.package_backup \
    --run work_cloud/runs/full_all \
    --data work_cloud/data/prepared \
    --results work_cloud/results/base_full_val_batch16 work_cloud/results/full_all_full_val_batch16 \
    --report submission/技术报告.md \
    --include-checkpoints \
    --output artifacts/backups/full_all_validation_batch16.tar.gz
fi
echo "Full training, batched full-validation comparison and backup completed."
