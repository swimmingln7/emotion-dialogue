"""Collect completed experiment evidence and export recorded loss points for reporting."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def collect(root: Path, output: Path) -> dict:
    root = root.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new archive filename: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    entries = {}
    missing = []
    incomplete = []
    curve_summary = {}
    with tempfile.TemporaryDirectory(prefix="report-records-", dir=output.parent) as temporary:
        staging = Path(temporary) / "report_records"
        staging.mkdir()

        def save(relative: str, data: bytes, source: str) -> None:
            destination = staging / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
            entries[relative] = {"bytes": len(data), "sha256": digest(data), "source": source}

        def snapshot(relative: str) -> bytes | None:
            source = root / relative
            if not source.is_file():
                missing.append(relative)
                return None
            if source.is_symlink() or not source.resolve().is_relative_to(root):
                raise ValueError(f"Unsafe evidence path: {source}")
            # Capture the prefix present at opening time, including live log files.
            with source.open("rb") as handle:
                data = handle.read(os.fstat(handle.fileno()).st_size)
            save(relative, data, str(source))
            return data

        for run in ("pilot2000", "full_all"):
            prefix = f"work_cloud/runs/{run}"
            for name in ("run_config.json", "finished.json", "status.json", "step_times.jsonl",
                         "adapter/training_metadata.json", "adapter/adapter_config.json"):
                snapshot(f"{prefix}/{name}")
            state_data = snapshot(f"{prefix}/trainer_state.json")
            if state_data is not None:
                state = json.loads(state_data.decode("utf-8-sig"))
                points = [row for row in state.get("log_history", []) if "loss" in row]
                stream = io.StringIO(newline="")
                writer = csv.DictWriter(stream, fieldnames=["step", "epoch", "loss", "learning_rate", "grad_norm"], extrasaction="ignore")
                writer.writeheader()
                writer.writerows(points)
                save(f"derived/{run}_loss_curve.csv", stream.getvalue().encode("utf-8-sig"), f"{prefix}/trainer_state.json log_history")
                curve_summary[run] = {
                    "recorded_loss_points": len(points),
                    "first_step": points[0].get("step") if points else None,
                    "last_step": points[-1].get("step") if points else None,
                    "trainer_global_step": state.get("global_step"),
                }

        result_names = ("base_dev100", "pilot2000_dev100", "base_full_val_batch16", "full_all_full_val_batch16")
        for name in result_names:
            prefix = f"work_cloud/results/{name}"
            status_data = snapshot(f"{prefix}/status.json")
            status = json.loads(status_data.decode("utf-8-sig")) if status_data else {}
            required = ("local_metrics.json", "performance_report.json", "submission.jsonl", "raw_outputs.jsonl")
            ready = status.get("status") == "completed" and all((root / prefix / item).is_file() for item in required)
            if not ready:
                incomplete.append({"result": name, "status": status.get("status", "missing"), "note": "Final result files will be collected after generation and metrics complete"})
                continue
            for item in required:
                snapshot(f"{prefix}/{item}")
            for item in ("input_preflight.json", "full_comparison.json", "full_comparison.md"):
                if (root / prefix / item).is_file():
                    snapshot(f"{prefix}/{item}")

        data_prefix = "work_cloud/data/prepared"
        for item in ("data_report.json", "preview.json", "mapping.jsonl", "skipped.jsonl",
                     "dev100.inputs.jsonl", "dev100.answers.jsonl",
                     "holdout200.inputs.jsonl", "holdout200.answers.jsonl",
                     "full_val.inputs.jsonl", "full_val.answers.jsonl"):
            snapshot(f"{data_prefix}/{item}")
        for item in ("configs/cloud_4b_qlora.json", "requirements-cloud-train.txt", "requirements-cloud-inference.txt",
                     "work_cloud/models/qwen3_4b_base/model_manifest.json",
                     "work_cloud/models/qwen3_4b_base/download_request.json",
                     "participant/run_inference.py", "participant/start.sh",
                     "participant/templates/submission_schema.json", "UPLOAD_MANIFEST.json"):
            snapshot(item)
        for directory, patterns in (("artifacts/environment", ("*.json", "*.txt")),
                                    ("artifacts/logs", ("*.log",)),
                                    ("cloud_train", ("*.py",)), ("scripts", ("*.py", "*.sh"))):
            for pattern in patterns:
                for path in sorted((root / directory).glob(pattern)):
                    snapshot(path.relative_to(root).as_posix())
        manifest = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "source_root": str(root), "curve_summary": curve_summary,
            "incomplete_evaluations": incomplete, "missing_files": missing,
            "live_logs": "Each log is a byte-prefix snapshot taken at opening time",
            "files": entries,
        }
        (staging / "collection_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        archive = Path(temporary) / "records.tar.gz"
        with tarfile.open(archive, "w:gz") as handle:
            handle.add(staging, arcname="report_records")
        os.link(archive, output)
    checksum = hashlib.sha256()
    with output.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(block)
    output.with_name(output.name + ".sha256").write_text(f"{checksum.hexdigest()}  {output.name}\n", encoding="utf-8")
    print(json.dumps({"archive": str(output), "bytes": output.stat().st_size,
                      "curve_summary": curve_summary, "incomplete_evaluations": incomplete,
                      "missing_file_count": len(missing), "sha256": checksum.hexdigest()}, ensure_ascii=False, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="/root")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    collect(Path(args.root), Path(args.output))


if __name__ == "__main__":
    main()
