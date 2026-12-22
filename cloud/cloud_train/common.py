"""Paths, official prompt integration, and artifact serialization."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
PROFILE_FIELDS = ("personality_traits", "interests", "style")
MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


def project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: Any) -> None:
    """Replace one metadata file atomically within its own directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False,
            prefix=path.name + ".", suffix=".tmp", newline="\n",
        ) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def iter_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with path.open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: {error.msg}") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            yield line_number, row


def write_jsonl(path: Path, rows: Any) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def object_hash(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def require_hash_seed() -> None:
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError(
            "Set PYTHONHASHSEED=0 before starting Python. In Bash use "
            "export PYTHONHASHSEED=0. This keeps the official emotion list stable."
        )


def official_system_prompt() -> str:
    from participant.run_inference import EMOTIONS, PROFILE_LABELS, SYSTEM_PROMPT

    return SYSTEM_PROMPT.format(
        emotions=", ".join(EMOTIONS),
        personality=", ".join(sorted(PROFILE_LABELS["personality_traits"])),
        interests=", ".join(sorted(PROFILE_LABELS["interests"])),
        styles=", ".join(sorted(PROFILE_LABELS["style"])),
    )


def messages_for(sample: dict[str, Any]) -> list[dict[str, str]]:
    from participant.run_inference import conversation_text

    return [
        {"role": "system", "content": official_system_prompt()},
        {"role": "user", "content": conversation_text(sample)},
    ]


def tokenizer_identity(model_dir: Path) -> dict[str, str]:
    names = (
        "config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
        "merges.txt", "special_tokens_map.json", "chat_template.jinja",
    )
    files = {name: sha256(model_dir / name) for name in names if (model_dir / name).is_file()}
    if "config.json" not in files or "tokenizer_config.json" not in files:
        raise FileNotFoundError(f"Incomplete local model directory: {model_dir}")
    return files


def package_versions() -> dict[str, str]:
    versions = {}
    for name in ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "huggingface-hub"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def new_directory(path: Path) -> None:
    """Create a fresh run directory, refusing existing artifacts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir(exist_ok=False)


def commit_directory(staging: Path, destination: Path) -> None:
    """Publish a completed artifact into a new or placeholder-only directory."""
    if destination.exists():
        entries = list(destination.iterdir())
        if entries and not (
            len(entries) == 1 and entries[0].name == ".gitkeep"
            and entries[0].is_file() and entries[0].stat().st_size == 0
        ):
            raise FileExistsError(f"Refusing to replace existing artifacts: {destination}")
        if entries:
            entries[0].unlink()
        destination.rmdir()
    staging.rename(destination)


def validate_target(target: dict[str, Any]) -> None:
    from participant.run_inference import EMOTIONS, PROFILE_LABELS

    if set(target) != {"response_text", "emotion_label", "user_profile", "memory_refs"}:
        raise ValueError("Target must contain exactly four official output fields")
    if not isinstance(target["response_text"], str) or not target["response_text"].strip():
        raise ValueError("Target response_text must be nonempty")
    if target["emotion_label"] not in EMOTIONS:
        raise ValueError("Invalid target emotion")
    profile = target["user_profile"]
    if not isinstance(profile, dict) or set(profile) != set(PROFILE_FIELDS):
        raise ValueError("Invalid user_profile fields")
    for name, allowed in PROFILE_LABELS.items():
        values = profile[name]
        if not isinstance(values, list) or not all(isinstance(item, str) for item in values):
            raise ValueError(f"Invalid profile list: {name}")
        if len(values) != len(set(values)) or not set(values) <= allowed:
            raise ValueError(f"Invalid profile labels: {name}")
    if target["memory_refs"] != []:
        raise ValueError("This pipeline expects memory_refs=[]")


def verify_base_model(model_dir: Path) -> dict:
    manifest = read_json(model_dir / "model_manifest.json")
    if manifest["model_id"] != MODEL_ID or manifest["revision"] != MODEL_REVISION:
        raise ValueError("Unexpected base model identity")
    for name, details in manifest["files"].items():
        source = model_dir / name
        path = source.resolve()
        if source.is_symlink() or not path.is_relative_to(model_dir.resolve()) or not path.is_file():
            raise ValueError(f"Missing or unsafe model file: {name}")
        if path.stat().st_size != details["bytes"] or sha256(path) != details["sha256"]:
            raise ValueError(f"Model checksum mismatch: {name}")
    return manifest


def complete_checkpoint(path: Path) -> None:
    for name in ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json", "optimizer.pt", "scheduler.pt", "training_args.bin", "rng_state.pth", "training_metadata.json"):
        if not (path / name).is_file():
            raise FileNotFoundError(f"Incomplete checkpoint: {path / name}")
