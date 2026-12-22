"""Configure the existing official inference interface for the target cloud GPU."""
from __future__ import annotations

import argparse

from local3060.common import ROOT, read_json, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardware-label", required=True, help="Actual evaluation/deployment GPU label")
    args = parser.parse_args()
    if not args.hardware_label.strip() or "fill-in" in args.hardware_label:
        parser.error("Provide the actual cloud GPU label")
    path = ROOT / "participant/configs/inference_config.json"
    config = read_json(path)
    config.update({
        "backend": "transformers", "model_path": "./model",
        "hardware_label": args.hardware_label, "performance_rounds": 100,
    })
    write_json(path, config)
    print(f"Configured {path}")
    print("Next, manually exercise the official entry in a fresh shell and saved-image instance.")


if __name__ == "__main__":
    main()
