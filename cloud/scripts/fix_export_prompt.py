"""Preserve the exported training prompt in the official inference entry."""
from __future__ import annotations

import argparse
import ast
import hashlib
import os
from pathlib import Path
import shutil
import tempfile


OLD = '''            if identity.get("system_prompt") != system_prompt:
                raise ValueError("推理提示词与导出模型记录不一致，请核对 PYTHONHASHSEED 和 Python 版本")'''

NEW = '''            recorded_prompt = identity.get("system_prompt")
            prompt_prefix, prompt_suffix = system_prompt.split(", ".join(EMOTIONS), 1)
            if not isinstance(recorded_prompt, str) or not (
                recorded_prompt.startswith(prompt_prefix) and recorded_prompt.endswith(prompt_suffix)
            ):
                raise ValueError("导出提示词的任务说明或画像枚举与当前代码不一致")
            recorded_emotions = recorded_prompt[
                len(prompt_prefix):len(recorded_prompt) - len(prompt_suffix)
            ].split(", ")
            if len(recorded_emotions) != len(EMOTIONS) or set(recorded_emotions) != EMOTIONS:
                raise ValueError("导出提示词的情绪枚举与当前代码不一致")
            prompt_hash = hashlib.sha256(json.dumps(
                recorded_prompt, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")).hexdigest()
            if identity.get("system_prompt_sha256") != prompt_hash:
                raise ValueError("导出提示词校验值不一致")
            # Reuse the exact training prompt, including the recorded emotion order.
            system_prompt = recorded_prompt'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="/root")
    args = parser.parse_args()
    target = Path(args.root).resolve() / "participant/run_inference.py"
    original = target.read_bytes()
    source = original.decode("utf-8").replace("\r\n", "\n")
    if NEW in source:
        print("PROMPT_FIX_ALREADY_APPLIED")
        return
    if source.count(OLD) != 1:
        raise ValueError("Unexpected inference code. Keep the current file and inspect its prompt check first.")
    updated = source.replace(OLD, NEW, 1)
    ast.parse(updated, filename=str(target))
    backup = target.with_name(target.name + ".before_promptfix." + hashlib.sha256(original).hexdigest()[:12])
    if backup.exists() and backup.read_bytes() != original:
        raise ValueError(f"Backup has different contents: {backup}")
    if not backup.exists():
        backup.write_bytes(original)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(updated.encode("utf-8"))
    try:
        shutil.copymode(target, temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"BACKUP {backup}")
    print("PROMPT_FIX_APPLIED")


if __name__ == "__main__":
    main()
