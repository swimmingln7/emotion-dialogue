"""Download a fixed model revision with resumable local files."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone

from .common import package_versions, project_path, read_json, sha256, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--revision", default="cdbee75f17c01a7cc42f958dc650907174af0554")
    parser.add_argument("--output", default="work_cloud/models/qwen3_4b_base")
    args = parser.parse_args()
    if len(args.revision) != 40 or any(c not in "0123456789abcdef" for c in args.revision):
        parser.error("--revision must be the full 40-character commit hash")

    from huggingface_hub import snapshot_download

    output = project_path(args.output)
    request = {"model_id": args.model_id, "revision": args.revision}
    marker = output / "download_request.json"
    if output.exists() and any(output.iterdir()):
        if not marker.is_file() or read_json(marker) != request:
            raise FileExistsError(f"Output belongs to another download: {output}")
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".download.lock"
    with lock.open("x", encoding="utf-8"):
        pass
    try:
        write_json(marker, request)
        snapshot_download(
            repo_id=args.model_id, revision=args.revision, local_dir=output,
            allow_patterns=[
                "*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken",
                "*.jinja", "LICENSE*", "README*", "NOTICE*", "merges.txt", "vocab.json",
            ],
        )
        for name in ("config.json", "tokenizer_config.json", "generation_config.json", "tokenizer.json"):
            if not (output / name).is_file():
                raise FileNotFoundError(f"Download is missing {name}")
        if not list(output.glob("*.safetensors")):
            raise FileNotFoundError("No safetensors weights found")
        if not list(output.glob("LICENSE*")):
            raise FileNotFoundError("Model license is missing")
        tokenizer_config = read_json(output / "tokenizer_config.json")
        if not tokenizer_config.get("chat_template") and not list(output.glob("*.jinja")):
            raise FileNotFoundError("Chat template is missing")
        index = output / "model.safetensors.index.json"
        if index.is_file():
            for name in set(read_json(index)["weight_map"].values()):
                if not (output / name).is_file():
                    raise FileNotFoundError(f"Missing weight shard: {name}")
        files = {
            str(path.relative_to(output)): {"bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in output.iterdir()
            if path.is_file() and path.name not in {lock.name, "model_manifest.json"}
        }
        write_json(output / "model_manifest.json", {
            **request, "created_utc": datetime.now(timezone.utc).isoformat(),
            "files": files, "packages": package_versions(),
        })
    finally:
        lock.unlink()
    print(f"Downloaded model to {output}")


if __name__ == "__main__":
    main()
