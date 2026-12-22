"""Configure the existing official inference interface for the target cloud GPU."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess

from .common import ROOT, read_json, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardware-label", required=True, help="Actual evaluation/deployment GPU label")
    parser.add_argument("--conda-base", help="Persistent conda installation path for non-interactive start.sh")
    args = parser.parse_args()
    if not args.hardware_label.strip() or "fill-in" in args.hardware_label:
        parser.error("Provide the actual cloud GPU label")
    path = ROOT / "participant/configs/inference_config.json"
    config = read_json(path)
    config.update({
        "backend": "transformers", "model_path": "./model",
        "hardware_label": args.hardware_label, "performance_rounds": 100,
        "trust_remote_code": False,
        "generation": {"max_new_tokens": 1200, "do_sample": False, "temperature": 1.0, "top_p": 1.0, "top_k": 50},
    })
    conda_base = args.conda_base or os.environ.get("COMPETITION_CONDA_BASE")
    if not conda_base:
        executable = os.environ.get("CONDA_EXE", "conda")
        conda_base = subprocess.check_output([executable, "info", "--base"], text=True).strip()
    base = Path(conda_base).resolve()
    if not (base / "etc/profile.d/conda.sh").is_file():
        raise FileNotFoundError(f"Conda initialization script missing: {base}")
    (path.parent / "conda_base.txt").write_text(str(base) + "\n", encoding="utf-8")
    write_json(path, config)
    print(f"Configured {path}")
    print("Next, manually exercise the official entry in a fresh shell and saved-image instance.")


if __name__ == "__main__":
    main()
