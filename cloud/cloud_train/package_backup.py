"""Build a checksummed, recoverable archive of a completed cloud experiment."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import tarfile
import tempfile

from .common import ROOT, complete_checkpoint, project_path, read_json, sha256, write_json


def validate_experiment(run: Path, data: Path, results: list[Path]) -> dict:
    if (run / ".training.lock").exists():
        raise RuntimeError("Selected run is still locked")
    if read_json(run / "status.json").get("status") != "completed":
        raise ValueError("Selected run has not completed")
    finished = read_json(run / "finished.json")
    if finished.get("status") != "completed" or finished.get("global_step", 0) <= 0:
        raise ValueError("Missing successful training completion")
    metadata = read_json(run / "run_config.json")
    if metadata != read_json(run / "adapter/training_metadata.json"):
        raise ValueError("Adapter metadata differs from selected run")
    if not (run / "adapter/adapter_model.safetensors").is_file():
        raise FileNotFoundError("Selected adapter weights are missing")
    if metadata["data_report"] != read_json(data / "data_report.json"):
        raise ValueError("Prepared dataset differs from selected training run")
    if not any(sha256(path) == metadata["data_sha256"] for path in data.glob("train*.jsonl")):
        raise ValueError("Training data checksum differs from selected run")
    if len({path.name for path in results}) != len(results):
        raise ValueError("Result directory names must be unique")
    adapter_files = {path.name: sha256(path) for path in (run / "adapter").iterdir() if path.is_file()}
    selected_run_evaluated = False
    for result in results:
        performance = read_json(result / "performance_report.json")
        metrics = read_json(result / "local_metrics.json")
        checksum = sha256(result / "submission.jsonl")
        if performance["submission_sha256"] != checksum or metrics["submission_sha256"] != checksum:
            raise ValueError(f"Evaluation files are inconsistent: {result}")
        if performance.get("adapter_files") == adapter_files or performance.get("export_adapter_files") == adapter_files:
            selected_run_evaluated = True
        status = result / "status.json"
        if status.exists() and read_json(status).get("status") != "completed":
            raise ValueError(f"Evaluation is incomplete: {result}")
    if not selected_run_evaluated:
        raise ValueError("At least one evaluation must match the selected adapter checksums")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--results", nargs="+", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--include-checkpoints", action="store_true")
    args = parser.parse_args()
    run, data, report = map(project_path, (args.run, args.data, args.report))
    results = [project_path(value) for value in args.results]
    metadata = validate_experiment(run, data, results)
    output = project_path(args.output)
    if not output.name.endswith(".tar.gz"):
        parser.error("--output must end in .tar.gz")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="backup-", dir=output.parent) as temporary:
        bundle = Path(temporary) / "cloud_backup"
        bundle.mkdir()
        for name in ("cloud_train", "configs", "scripts", "participant"):
            shutil.copytree(ROOT / name, bundle / name, ignore=shutil.ignore_patterns("model", "__pycache__", "*.pyc"))
        for name in ("requirements-cloud-train.txt", "requirements-cloud-inference.txt", "CLOUD_TRAINING.md", "README_UPLOAD.md"):
            shutil.copy2(ROOT / name, bundle / name)
        shutil.copytree(data, bundle / "work_cloud/data/prepared")
        target_run = bundle / "work_cloud/runs" / run.name
        shutil.copytree(run, target_run, ignore=shutil.ignore_patterns("checkpoint-*", ".training.lock"))
        if args.include_checkpoints:
            candidates = sorted(run.glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[-1]), reverse=True)
            selected = None
            for path in candidates:
                try:
                    complete_checkpoint(path)
                except FileNotFoundError:
                    continue
                selected = path
                break
            if selected is None:
                raise FileNotFoundError("No complete checkpoint is available for resume")
            shutil.copytree(selected, target_run / selected.name)
        for result in results:
            shutil.copytree(result, bundle / "work_cloud/results" / result.name)
        shutil.copy2(report, bundle / "technical_report.md")
        for name in ("environment", "logs", "submission_receipts"):
            path = ROOT / "artifacts" / name
            if path.exists():
                shutil.copytree(path, bundle / "artifacts" / name)
        write_json(bundle / "base_model_manifest.json", metadata["base_model_manifest"])
        base = project_path(metadata["config"]["model_path"])
        for path in base.glob("LICENSE*"):
            if path.is_file():
                destination = bundle / "base_model_license" / path.name
                destination.parent.mkdir(exist_ok=True)
                shutil.copy2(path, destination)
        write_json(bundle / "backup_manifest.json", {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "original_root": str(ROOT), "include_checkpoint": args.include_checkpoints,
            "files": {path.relative_to(bundle).as_posix(): {"bytes": path.stat().st_size, "sha256": sha256(path)}
                      for path in sorted(bundle.rglob("*")) if path.is_file()},
        })
        archive = Path(temporary) / "backup.tar.gz"
        with tarfile.open(archive, "w:gz") as handle:
            handle.add(bundle, arcname="cloud_backup")
        os.link(archive, output)
    digest = sha256(output)
    output.with_name(output.name + ".sha256").write_text(f"{digest}  {output.name}\n", encoding="utf-8")
    print(f"Backup saved to {output}\nSHA256 {digest}")


if __name__ == "__main__":
    main()
