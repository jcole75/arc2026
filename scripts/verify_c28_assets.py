#!/usr/bin/env python3
"""Read-only C28 asset receipts. Downloads metadata only, never model weights.

Requires the existing local Kaggle credentials. --compare-gh200 reads file
sizes/config hashes over SSH; credentials are never sent to the remote host.
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
from zoneinfo import ZoneInfo
import zipfile

from kaggle.api.kaggle_api_extended import KaggleApi
import notebook_fp8_lora as fp8


def verify(compare_gh200=False):
    api = KaggleApi()
    api.authenticate()
    receipt = {"checked_central": datetime.now(ZoneInfo("America/Chicago")).isoformat(), "datasets": {}}
    for slug in (fp8.MODEL_DATASET, fp8.C1F_DATASET, "jcole75/vllm0300-cu130-py312-wheelhouse", "jcole75/arc2026-qwen38-opencode-runtime"):
        files, token = [], None
        while True:
            result = api.dataset_list_files(slug, page_token=token, page_size=1000)
            files.extend({"name": row.name, "bytes": row.total_bytes} for row in result.files)
            token = getattr(result, "next_page_token", None)
            if not token:
                break
        receipt["datasets"][slug] = {"files": files, "file_count": len(files), "total_bytes": sum(row["bytes"] for row in files)}
    model_files = {row["name"]: row["bytes"] for row in receipt["datasets"][fp8.MODEL_DATASET]["files"]}
    assert all(model_files.get(name) == count for name, count in fp8.WEIGHT_BYTES.items()), "FP8 shard sizes differ"
    assert all(name in model_files for name in ("config.json", "model.safetensors.index.json", "crc32.txt", "tokenizer.json", "tokenizer_config.json"))
    adapter_files = {row["name"]: row["bytes"] for row in receipt["datasets"][fp8.C1F_DATASET]["files"]}
    assert adapter_files == {"adapter_config.json": 1249, "adapter_model.safetensors": 435268528}, "C1f upload is incomplete or changed"
    with tempfile.TemporaryDirectory(prefix="c28-metadata-") as directory:
        def small_file(slug, name):
            assert name in {"config.json", "model.safetensors.index.json", "crc32.txt", "adapter_config.json", "requirements.lock"}
            with contextlib.redirect_stdout(io.StringIO()):
                api.dataset_download_file(slug, name, path=directory, quiet=True)
            path = Path(directory) / name
            if not path.is_file():
                for archive in Path(directory).glob("*.zip"):
                    with zipfile.ZipFile(archive) as handle:
                        if name in handle.namelist():
                            path.write_bytes(handle.read(name))
            data = path.read_bytes()
            receipt["datasets"][slug].setdefault("metadata_sha256", {})[name] = hashlib.sha256(data).hexdigest()
            return data
        config = json.loads(small_file(fp8.MODEL_DATASET, "config.json"))
        index = json.loads(small_file(fp8.MODEL_DATASET, "model.safetensors.index.json"))
        small_file(fp8.MODEL_DATASET, "crc32.txt")
        adapter = json.loads(small_file(fp8.C1F_DATASET, "adapter_config.json"))
        small_file("jcole75/vllm0300-cu130-py312-wheelhouse", "requirements.lock")
    metadata = receipt["datasets"][fp8.MODEL_DATASET]["metadata_sha256"]
    assert metadata["config.json"] == fp8.MODEL_CONFIG_SHA256
    assert metadata["model.safetensors.index.json"] == fp8.MODEL_INDEX_SHA256
    assert set(index["weight_map"].values()) == set(fp8.WEIGHT_BYTES)
    quant = config["quantization_config"]
    receipt["quantization"] = {key: quant[key] for key in ("quant_method", "fmt", "weight_block_size", "activation_scheme")}
    receipt["adapter"] = {key: adapter[key] for key in ("r", "lora_alpha", "base_model_name_or_path", "target_modules")}
    assert receipt["datasets"][fp8.C1F_DATASET]["metadata_sha256"]["adapter_config.json"] == fp8.C1F_CONFIG_SHA256
    assert adapter["r"] == 16
    if compare_gh200:
        code = """import pathlib,json,hashlib
p=pathlib.Path('/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-FP8')
files={f.name:f.stat().st_size for f in p.iterdir() if f.is_file() and f.name!='download.log'}
print(json.dumps({'files':files,'metadata_sha256':{n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in ('config.json','model.safetensors.index.json')}}))
"""
        result = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "ubuntu@192.222.56.189", "python3 -"],
                                input=code, text=True, capture_output=True, timeout=45, check=True)
        remote = json.loads(result.stdout)
        assert remote["files"] == model_files, "GH200 and Kaggle file names/sizes differ"
        assert all(metadata[name] == digest for name, digest in remote["metadata_sha256"].items())
        receipt["gh200_comparison"] = {"file_names_and_sizes_match": True, "config_and_index_sha256_match": True,
                                       "file_count": len(remote["files"]), "total_bytes": sum(remote["files"].values()),
                                       "ignored_local_download_log_bytes": 5}
    receipt.update(status="VERIFIED_METADATA_AND_FILE_SIZES", full_weight_checksums_recomputed=False,
                   model_weights_downloaded=False, kaggle_mutations=False)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-gh200", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.compare_gh200)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "checked_central": result["checked_central"], "output": str(args.output)}))
