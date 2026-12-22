"""Package real experiment records and a completed technical report for judging."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import re
import shutil
import tempfile
import zipfile

from .common import ROOT, project_path, read_json, sha256, write_json
from .package_backup import validate_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="work_cloud/runs/pilot2000")
    parser.add_argument("--data", default="work_cloud/data/prepared")
    parser.add_argument("--results", nargs="+", required=True)
    parser.add_argument("--report", default="submission/技术报告.md")
    parser.add_argument("--team", default="ln7")
    parser.add_argument("--output", default=".")
    args = parser.parse_args()
    if not re.fullmatch(r"[\w\-\u4e00-\u9fff]{1,50}", args.team):
        parser.error("Team name must contain 1-50 letters, digits, Chinese characters, underscores or hyphens")
    run, data, report = project_path(args.run), project_path(args.data), project_path(args.report)
    validate_experiment(run, data, [project_path(value) for value in args.results])
    if read_json(run / "status.json").get("status") != "completed":
        raise ValueError("The selected run has not completed")
    if not (run / "finished.json").is_file() or not (run / "adapter/training_metadata.json").is_file():
        raise FileNotFoundError("Training completion records or adapter metadata are missing")
    text = report.read_text(encoding="utf-8-sig")
    if "待填写" in text or not text.strip():
        raise ValueError("Complete submission/技术报告.md using real results before packaging")
    output = project_path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    name = "AI技术赛道-数字人综合情感对话模型-" + args.team
    archive = output / (name + ".zip")
    if archive.exists():
        raise FileExistsError(f"Refusing to replace an existing report archive: {archive}")
    with tempfile.TemporaryDirectory(prefix="report-", dir=output) as temporary:
        bundle = Path(temporary) / name
        bundle.mkdir()
        shutil.copy2(report, bundle / "技术报告.md")
        shutil.copytree(ROOT / "cloud_train", bundle / "代码/cloud_train", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copytree(ROOT / "configs", bundle / "代码/configs")
        official = bundle / "代码/participant"
        official.mkdir(parents=True)
        for relative in ("start.sh", "run_inference.py", "requirements.txt", "configs/inference_config.json"):
            destination = official / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / "participant" / relative, destination)
        records = bundle / "训练记录"
        records.mkdir()
        for path in run.iterdir():
            if path.is_file() and path.suffix in {".json", ".jsonl", ".log", ".txt"}:
                shutil.copy2(path, records / path.name)
        shutil.copy2(run / "adapter/training_metadata.json", records / "training_metadata.json")
        for name in ("environment", "logs", "submission_receipts"):
            source = ROOT / "artifacts" / name
            if source.exists():
                shutil.copytree(source, records / name)
        shutil.copytree(ROOT / "scripts", bundle / "代码/scripts")
        shutil.copytree(ROOT / "participant/templates", official / "templates")
        for source in ROOT.glob("requirements-cloud-*.txt"):
            shutil.copy2(source, bundle / "代码" / source.name)
        shutil.copy2(data / "data_report.json", bundle / "数据处理统计.json")
        result_names: set[str] = set()
        for result_arg in args.results:
            result = project_path(result_arg)
            if result.name in result_names:
                raise ValueError("Each result directory must have a distinct final directory name")
            result_names.add(result.name)
            for required in ("submission.jsonl", "performance_report.json", "local_metrics.json"):
                if not (result / required).is_file():
                    raise FileNotFoundError(f"Missing evaluation artifact: {result / required}")
            shutil.copytree(result, bundle / "验证结果" / result.name)
        export = ROOT / "participant/model/export_manifest.json"
        if export.is_file():
            shutil.copy2(export, bundle / "export_manifest.json")
        write_json(bundle / "文件清单.json", {
            "created_utc": datetime.now(timezone.utc).isoformat(), "team": args.team,
            "files": {str(path.relative_to(bundle)): {"bytes": path.stat().st_size, "sha256": sha256(path)}
                      for path in sorted(bundle.rglob("*")) if path.is_file()},
        })
        temporary_zip = Path(temporary) / "report.zip"
        with zipfile.ZipFile(temporary_zip, "w", compression=zipfile.ZIP_DEFLATED) as handle:
            for path in sorted(bundle.rglob("*")):
                if path.is_file():
                    handle.write(path, arcname=str(Path(name) / path.relative_to(bundle)))
        # A hard link publishes without overwriting a concurrently created archive.
        import os
        os.link(temporary_zip, archive)
    write_json(output / (name + ".manifest.json"), {"archive": archive.name, "sha256": sha256(archive)})
    print(f"Expert report archive created: {archive}")
    print("Place this archive directly under /root in the final competition image.")


if __name__ == "__main__":
    main()
