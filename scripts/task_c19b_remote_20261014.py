#!/usr/bin/env python3
"""C19b native-vLLM adapter with a mandatory, resumable checkpoint size gate."""
import fnmatch
import hashlib
import json
from pathlib import Path
import time

import task_c19_remote_20261014 as base

EXPECTED_SAFETENSORS_BYTES = 186395827182
PATTERNS = ("*.json", "*.jinja", "*.txt", "*.model", "*.safetensors")
ORIGINAL_SERVE = base.serve


def verify_download(model, manifest):
    """Require every serving file, exact lengths, and all index shards."""
    required = [row for row in manifest["files"]
                if any(fnmatch.fnmatch(row["name"], pattern) for pattern in PATTERNS)]
    expected = sum(row["size"] for row in required if row["name"].endswith(".safetensors"))
    if expected != EXPECTED_SAFETENSORS_BYTES:
        raise RuntimeError(f"wrong frozen checkpoint total: {expected}")
    mismatches = []
    for row in required:
        path = model / row["name"]
        actual = path.stat().st_size if path.is_file() else None
        if actual != row["size"]:
            mismatches.append(dict(name=row["name"], expected=row["size"], actual=actual))
    if mismatches:
        raise RuntimeError("incomplete checkpoint: " + json.dumps(mismatches[:12]))
    index = json.loads((model / "model.safetensors.index.json").read_text())
    known = {row["name"] for row in required}
    missing = sorted(set(index["weight_map"].values()) - known)
    if missing:
        raise RuntimeError("unverified index shards: " + repr(missing))
    return dict(verified=True, repo=manifest["repo"], revision=manifest["revision"],
                required_files=len(required), required_bytes=sum(row["size"] for row in required),
                safetensors_bytes=expected, verified_unix=time.time(),
                config_sha256=hashlib.sha256((model / "config.json").read_bytes()).hexdigest())


def download():
    # No token is inherited or consulted; only pinned public files are fetched.
    from huggingface_hub import HfApi, snapshot_download
    manifest = json.loads((base.ROOT / "expected_model_manifest.json").read_text())
    assert manifest["repo"] == base.MODEL and manifest["revision"] == base.REVISION
    info = HfApi().model_info(base.MODEL, revision=base.REVISION, files_metadata=True, token=False)
    remote = {row.rfilename: row.size for row in info.siblings}
    assert info.sha == base.REVISION
    assert all(remote.get(row["name"]) == row["size"] for row in manifest["files"])
    env = base.clean_env(False)
    import os
    for key in list(os.environ):
        if key not in env:
            del os.environ[key]
    os.environ.update(env)
    receipt = dict(repo=base.MODEL, revision=base.REVISION, token=False,
                   started_unix=time.time(), attempts=[])
    base.save(base.ROOT / "download_receipt.json", receipt)
    for attempt in range(1, 4):
        try:
            snapshot_download(base.MODEL, revision=base.REVISION, token=False,
                local_dir=base.ROOT / "model", cache_dir=base.ROOT / "cache",
                max_workers=4, allow_patterns=["*.json", "*.jinja", "*.txt", "*.model"])
            snapshot_download(base.MODEL, revision=base.REVISION, token=False,
                local_dir=base.ROOT / "model", cache_dir=base.ROOT / "cache",
                max_workers=8, allow_patterns=list(PATTERNS))
            verified = verify_download(base.ROOT / "model", manifest)
            receipt.update(finished_unix=time.time(), verification=verified)
            base.save(base.ROOT / "download_receipt.json", receipt)
            base.save(base.ROOT / "verified_download_receipt.json", verified)
            print(json.dumps(verified), flush=True)
            return
        except Exception as error:
            receipt["attempts"].append(dict(attempt=attempt, unix=time.time(),
                                             error_type=type(error).__name__, error=str(error)))
            base.save(base.ROOT / "download_receipt.json", receipt)
            if attempt == 3:
                raise
            time.sleep(10)


def serve(args):
    manifest = json.loads((base.ROOT / "expected_model_manifest.json").read_text())
    verified = verify_download(base.ROOT / "model", manifest)
    base.save(base.ROOT / "verified_download_receipt.json", verified)
    if args.kv_dtype == "fp8":
        raise RuntimeError("stock QSA requires BF16 main KV; use auto or bfloat16")
    ORIGINAL_SERVE(args)


if __name__ == "__main__":
    base.download = download
    base.serve = serve
    base.main()
