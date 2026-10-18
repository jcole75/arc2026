#!/usr/bin/env python3
"""Inspect Python source in the C28 wheel through bounded HTTP byte ranges.

No wheel installation/execution, GPU imports or uploads. Signed URLs and local
credentials are never printed or written to the receipt.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

from kaggle.api.kaggle_api_extended import ApiDownloadDatasetRequest, KaggleApi
import requests

WHEEL = "vllm-0.30.0-cp38-abi3-manylinux_2_28_x86_64.whl"
WHEEL_BYTES = 314883777
SOURCES = (
    "vllm/lora/peft_helper.py",
    "vllm/model_executor/kernels/linear/__init__.py",
    "vllm/model_executor/kernels/linear/scaled_mm/cutlass.py",
    "vllm/model_executor/kernels/linear/scaled_mm/marlin.py",
    "vllm/model_executor/layers/quantization/fp8.py",
    "vllm/model_executor/layers/quantization/utils/marlin_utils_fp8.py",
    "vllm/model_executor/layers/quantization/utils/w8a8_utils.py",
    "vllm/v1/spec_decode/metrics.py",
)


class RangeFile(io.RawIOBase):
    def __init__(self, url):
        self._url, self.position, self.bytes_read = url, 0, 0

    def seek(self, offset, whence=0):
        self.position = offset + (0 if whence == 0 else self.position if whence == 1 else WHEEL_BYTES)
        return self.position

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def read(self, size=-1):
        size = min(WHEEL_BYTES - self.position, WHEEL_BYTES - self.position if size < 0 else size)
        if not size:
            return b""
        if not 0 < size < 4_000_000:
            raise ValueError("refusing an oversized wheel byte-range read")
        try:
            with requests.get(self._url, headers={"Range": f"bytes={self.position}-{self.position + size - 1}"},
                              stream=True, timeout=30) as response:
                if response.status_code != 206:
                    raise RuntimeError(f"range request returned status {response.status_code}")
                data = response.raw.read(size)
        except requests.RequestException as exc:
            raise RuntimeError(f"wheel byte-range request failed ({type(exc).__name__})") from None
        if len(data) != size:
            raise RuntimeError("short wheel byte-range read")
        self.position += size
        self.bytes_read += size
        return data


def inspect_sources(directory):
    api = KaggleApi()
    api.authenticate()
    request = ApiDownloadDatasetRequest()
    request.owner_slug, request.dataset_slug = "jcole75", "vllm0300-cu130-py312-wheelhouse"
    request.file_name = WHEEL
    with api.build_kaggle_client() as client:
        redirect = client.datasets.dataset_api_client.download_dataset(request)
        stream = RangeFile(redirect.request.url)
    directory.mkdir(parents=True, exist_ok=True)
    files = []
    with zipfile.ZipFile(stream) as archive:
        for name in SOURCES:
            data = archive.read(name)
            (directory / name.replace("/", "__")).write_bytes(data)
            files.append({"name": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    return {"wheel": WHEEL, "wheel_bytes": WHEEL_BYTES, "range_bytes_downloaded": stream.bytes_read,
            "source_files": files, "wheel_executed": False, "full_wheel_downloaded": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("/tmp/c28-wheel-source"))
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    receipt = inspect_sources(args.source_dir)
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({key: value for key, value in receipt.items() if key != "source_files"}))
