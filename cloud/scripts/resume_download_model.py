"""Resume the pinned Qwen model from checksum-matched ModelScope files."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import socket
import sys
import time
from urllib.parse import urlencode

import requests
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from cloud_train.common import package_versions, read_json, sha256, write_json

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
HF_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
MS_REVISION = "2de2439ea21be1dc5cb21f22f88af07e43393cbb"

# Populated from verified upstream file inventories before distribution.
EXPECTED_FILES = {
    "LICENSE": {
        "bytes": 11343,
        "sha256": "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"
    },
    "README.md": {
        "bytes": 8168,
        "sha256": "8e3dd0c3b5b11897cc71092ccfe517bb7a9783479baa3665aad73c8d1a2041cd"
    },
    "config.json": {
        "bytes": 727,
        "sha256": "5beea1a4a34c62782bfb2f911c606741a3bab8f92d80a118fa053c28af12e8ba"
    },
    "generation_config.json": {
        "bytes": 238,
        "sha256": "835fffe355c9438e7a25be099b3fccaa98350b83451f9fd2d99512e74f1ade48"
    },
    "merges.txt": {
        "bytes": 1671839,
        "sha256": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"
    },
    "model-00001-of-00003.safetensors": {
        "bytes": 3957900840,
        "sha256": "75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6"
    },
    "model-00002-of-00003.safetensors": {
        "bytes": 3987450520,
        "sha256": "0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1"
    },
    "model-00003-of-00003.safetensors": {
        "bytes": 99630640,
        "sha256": "7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d"
    },
    "model.safetensors.index.json": {
        "bytes": 32819,
        "sha256": "d6c42883a895dfef5b0080ed2116a1bcd764f558406b98923d675978a1abf29c"
    },
    "tokenizer.json": {
        "bytes": 11422654,
        "sha256": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
    },
    "tokenizer_config.json": {
        "bytes": 9377,
        "sha256": "a62ff0a2472a0fa1b8eaabcb57c59b58afa42a22831dc141400b6e0cf2b65ce3"
    },
    "vocab.json": {
        "bytes": 2776833,
        "sha256": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"
    }
}


def verify_file(path: Path, expected: dict) -> bool:
    return (path.is_file() and not path.is_symlink()
            and path.stat().st_size == expected["bytes"]
            and sha256(path) == expected["sha256"])


def download_file(output: Path, name: str, expected: dict, session: requests.Session) -> None:
    destination = output / name
    if destination.exists():
        if verify_file(destination, expected):
            print(f"VERIFIED {name}", flush=True)
            return
        raise ValueError(f"Existing completed file differs from pinned model: {destination}")
    staging = output / ".modelscope-download" / (name + ".part")
    staging.parent.mkdir(parents=True, exist_ok=True)
    if not staging.exists():
        candidates = [path for path in (output / ".cache/huggingface/download").glob(name + ".*.incomplete")
                      if path.is_file() and not path.is_symlink() and path.stat().st_size <= expected["bytes"]]
        if candidates:
            partial = max(candidates, key=lambda path: path.stat().st_size)
            partial.rename(staging)
            print(f"RESUME {name}: retained {staging.stat().st_size:,} downloaded bytes", flush=True)
    url = f"https://modelscope.cn/api/v1/models/{MODEL_ID}/repo?" + urlencode({"Revision": MS_REVISION, "FilePath": name})
    for attempt in range(1, 4):
        try:
            offset = staging.stat().st_size if staging.exists() else 0
            if offset > expected["bytes"]:
                raise ValueError(f"Partial file exceeds expected size: {staging}")
            if offset == expected["bytes"]:
                break
            headers = {"Accept-Encoding": "identity"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            with session.get(url, headers=headers, stream=True, timeout=(15, 60)) as response:
                response.raise_for_status()
                if response.headers.get("Content-Encoding", "identity") != "identity":
                    raise ValueError("Unexpected content encoding")
                mode = "ab" if offset else "wb"
                if response.status_code == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if not match or int(match[1]) != offset or int(match[3]) != expected["bytes"]:
                        raise ValueError("Download server returned an unexpected byte range")
                elif response.status_code == 200:
                    # A server may ignore Range. Restart cleanly to avoid appending a whole file.
                    offset, mode = 0, "wb"
                else:
                    raise ValueError(f"Unexpected HTTP status: {response.status_code}")
                length = response.headers.get("Content-Length")
                if length is not None and int(length) != expected["bytes"] - offset:
                    raise ValueError("Download response length differs from the pinned file")
                with staging.open(mode) as handle, tqdm(total=expected["bytes"], initial=offset, unit="B", unit_scale=True, desc=name, mininterval=1) as progress:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            if handle.tell() + len(chunk) > expected["bytes"]:
                                raise ValueError("Download exceeds expected size")
                            handle.write(chunk)
                            progress.update(len(chunk))
            if staging.stat().st_size != expected["bytes"]:
                raise requests.ConnectionError("Incomplete response body")
            break
        except requests.RequestException as error:
            print(f"Attempt {attempt}/3 failed for {name}: {error}", flush=True)
            if attempt == 3:
                raise
            time.sleep(5)
    print(f"CHECKSUM {name}", flush=True)
    if not verify_file(staging, expected):
        raise ValueError(f"SHA256 mismatch. Partial data retained for inspection: {staging}")
    if destination.exists():
        raise FileExistsError(f"Destination appeared during download: {destination}")
    staging.rename(destination)
    print(f"VERIFIED {name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="work_cloud/models/qwen3_4b_base")
    args = parser.parse_args()
    output = Path(args.output).expanduser()
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    request = {"model_id": MODEL_ID, "revision": HF_REVISION}
    marker = output / "download_request.json"
    if any(output.iterdir()) and (not marker.is_file() or read_json(marker) != request):
        raise ValueError("Output belongs to a different download")
    with (output / ".download.lock").open("x", encoding="utf-8") as handle:
        handle.write(f"pid={os.getpid()} host={socket.gethostname()}\n")
    try:
        write_json(marker, request)
        print(f"Source: ModelScope {MS_REVISION}\nPinned HF revision: {HF_REVISION}", flush=True)
        with requests.Session() as session:
            for name, expected in EXPECTED_FILES.items():
                download_file(output, name, expected, session)
        index = read_json(output / "model.safetensors.index.json")
        if not set(index["weight_map"].values()) <= EXPECTED_FILES.keys():
            raise ValueError("Weight index references unexpected files")
        files = dict(EXPECTED_FILES)
        files[marker.name] = {"bytes": marker.stat().st_size, "sha256": sha256(marker)}
        write_json(output / "model_manifest.json", {
            **request, "created_utc": datetime.now(timezone.utc).isoformat(),
            "download_source": "https://modelscope.cn/" + MODEL_ID,
            "source_revision": MS_REVISION,
            "upstream_reference": "Hugging Face fixed-revision blob and LFS digests matched against ModelScope contents",
            "files": files, "packages": package_versions(),
        })
    finally:
        (output / ".download.lock").unlink()
    print(f"Downloaded model to {output}", flush=True)


if __name__ == "__main__":
    main()
