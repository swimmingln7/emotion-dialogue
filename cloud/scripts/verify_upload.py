"""Verify every uploaded file using the supplied SHA256 manifest."""
from pathlib import Path
import hashlib
import json

root = Path(__file__).resolve().parents[1]
manifest = json.loads((root / "UPLOAD_MANIFEST.json").read_text(encoding="utf-8"))
for name, expected in manifest["files"].items():
    path = root / name
    if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise SystemExit(f"Missing or unsafe file: {name}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    if path.stat().st_size != expected["bytes"] or digest.hexdigest() != expected["sha256"]:
        raise SystemExit(f"Checksum mismatch: {name}")
print(f"UPLOAD_OK ({len(manifest['files'])} files)")
