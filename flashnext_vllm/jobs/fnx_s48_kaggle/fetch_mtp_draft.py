#!/usr/bin/env python3
"""Kaggle notebook (CPU, internet): fetch the hybrid repo's MTP drafter into /kaggle/working/mtp-int4-g32/, the input
the r64 stack's overlay build, cache kernel and entry mount as <owner>/arc2fnx-mtp-drafter (the entry runs offline).

The drafter is runtime/mtp-int4-g32 of albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE at the revision fnx_boot.py pins (the
one every eval box downloaded with FNX_DL_MTP=1): INT4-g32 routed experts + BF16 dense, 4.16 GB. Every file is checked
against its size from the repo's tree listing and the large ones against their LFS SHA-256, then fnx_mtp_draft.json
records them; kaggle_fast.locate skips a dir holding that marker when it looks for the hybrid (the drafter has its
own model.safetensors.index.json).
"""
import hashlib
import json
import time
import urllib.request
from pathlib import Path

REPO = "albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE"
REV = "c6af9fee7ad2cb8ef44b534a99b8c1b81fb0f6da"
SUB = "runtime/mtp-int4-g32"
# name: (bytes, LFS sha256 or None), from the repo's tree listing at REV
FILES = {
    ".gitattributes": (1635, None), "chat_template.jinja": (8952, None), "compact_sources.json": (563, None),
    "config.json": (4915, None), "generation_config.json": (202, None), "model.safetensors.index.json": (451501, None),
    "mtp-dense.safetensors": (2723937440, "93d8bce44063c60b20cea684b8b6821638e25d01b00924b30671f0fbed192bb7"),
    "mtp-routed-experts-int4.safetensors": (1416156712,
                                            "e02727d8a1e974085c6c2674cefd4f0b1ef8954883e2908590b78efbbc86f615"),
    "preprocessor_config.json": (390, None),
    "tokenizer.json": (12809320, "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"),
    "tokenizer_config.json": (17928, None), "video_preprocessor_config.json": (385, None),
    "vocab.json": (6722759, None)}
OUT = Path("/kaggle/working/mtp-int4-g32")


def fetch(name: str, size: int, sha: str | None) -> dict:
    url = f"https://huggingface.co/{REPO}/resolve/{REV}/{SUB}/{name}"
    dst = OUT / name
    for attempt in range(5):
        t, h = time.time(), hashlib.sha256()
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(dst, "wb") as f:
                while chunk := r.read(16 << 20):
                    f.write(chunk)
                    h.update(chunk)
        except OSError as exc:
            print(f"{name}: attempt {attempt + 1} failed: {exc!r}", flush=True)
            time.sleep(10 * (attempt + 1))
            continue
        got = dst.stat().st_size
        if got == size and (sha is None or h.hexdigest() == sha):
            return {"bytes": got, "sha256": h.hexdigest(), "seconds": round(time.time() - t, 1)}
        print(f"{name}: got {got} bytes sha {h.hexdigest()[:12]}, want {size} {(sha or '')[:12]}", flush=True)
    raise SystemExit(f"could not fetch {name}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0, files = time.time(), {}
    for name, (size, sha) in FILES.items():
        files[name] = fetch(name, size, sha)
        print(name, files[name], flush=True)
    (OUT / "fnx_mtp_draft.json").write_text(json.dumps(
        {"repo": REPO, "revision": REV, "subdir": SUB, "files": files,
         "gb": round(sum(f["bytes"] for f in files.values()) / 1e9, 2), "seconds": round(time.time() - t0)},
        indent=1) + "\n")
    print("MTP drafter ready:", OUT, flush=True)


if __name__ == "__main__":
    main()
