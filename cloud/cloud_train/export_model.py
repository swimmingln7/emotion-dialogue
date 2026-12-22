"""Merge a selected adapter into a standalone model, preferably on the cloud GPU."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import tempfile

from .common import (
    commit_directory, official_system_prompt, package_versions, project_path,
    read_json, require_hash_seed, sha256, tokenizer_identity, write_json, verify_base_model,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", default="participant/model")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16")
    args = parser.parse_args()
    require_hash_seed()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base, adapter, output = project_path(args.base), project_path(args.adapter), project_path(args.output)
    if output == base or output == adapter or base.is_relative_to(output) or adapter.is_relative_to(output):
        raise ValueError("Export destination must not contain the base model or adapter")
    if output.exists() and any(path.name != ".gitkeep" for path in output.iterdir()):
        raise FileExistsError(f"Choose a fresh export directory: {output}")
    metadata = read_json(adapter / "training_metadata.json")
    if metadata["tokenizer_identity"] != tokenizer_identity(base):
        raise ValueError("Base model/config/tokenizer differ from training")
    manifest = metadata["base_model_manifest"]
    if manifest != verify_base_model(base):
        raise ValueError("Base revision/manifest differs from training")
    if manifest is not None:
        for name, details in manifest["files"].items():
            if name.endswith(".safetensors"):
                source = base / name
                if not source.is_file() or sha256(source) != details["sha256"]:
                    raise ValueError(f"Base weights differ from the training download: {name}")
    if metadata["system_prompt"] != official_system_prompt():
        raise ValueError("Official prompt differs from the training environment; check PYTHONHASHSEED and Python version")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run this export in the prepared cloud environment")
    model = AutoModelForCausalLM.from_pretrained(
        base, dtype=getattr(torch, args.dtype), device_map={"": args.device},
        local_files_only=True, trust_remote_code=False, attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(model, adapter, local_files_only=True)
    merged = model.merge_and_unload(safe_merge=True)
    merged.config.use_cache = True
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="export-", dir=output.parent) as temporary:
        staging = Path(temporary) / "model"
        merged.save_pretrained(staging, safe_serialization=True, max_shard_size="2GB")
        tokenizer.save_pretrained(staging)
        for path in staging.rglob("*"):
            if path.is_symlink():
                raise ValueError(f"Export contains a symlink: {path}")
        for pattern in ("LICENSE*", "NOTICE*", "README.md"):
            for source in base.glob(pattern):
                if source.is_file() and not (staging / source.name).exists():
                    shutil.copy2(source, staging / source.name)
        write_json(staging / "export_manifest.json", {
            "standalone": True, "dtype": args.dtype,
            "base_model_manifest": metadata["base_model_manifest"],
            "adapter_files": {path.name: sha256(path) for path in adapter.iterdir() if path.is_file()},
            "system_prompt": metadata["system_prompt"],
            "system_prompt_sha256": metadata["system_prompt_sha256"],
            "packages": package_versions(),
            "files": {path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)} for path in staging.iterdir() if path.is_file()},
        })
        commit_directory(staging, output)
    print(f"Standalone model exported to {output}")
    print("Next, manually run the official inference entry from a fresh process and from the saved image.")


if __name__ == "__main__":
    main()
