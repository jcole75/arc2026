#!/usr/bin/env python3
"""
Author: Claude Opus 5.5 (autoresearch-arena session)
Date: 12-October-2026
PURPOSE: Stage the INT8 W8A8 Qwen3.8-27B (RukaRat/Qwen3.8-27B-INT8-W8A8-imatrix-MTP, Son's "wawa" ask in #arc-2 on
    12-Oct: INT8 weights and per-token INT8 activations on every large linear layer, GDN projections included) for
    Kaggle 4xL4 runs, which may not use the internet in this competition. A notebook's output disk is 20 GiB and the
    checkpoint is 31.2 GB, so two CPU notebooks (no GPU hours) each download part of a pinned revision:
      a: model-00001-of-00002.safetensors (18.6 GiB) and every small file (config, index, tokenizer, templates);
      b: model-00002-of-00002.safetensors (9.7 GiB) and model-mtp.safetensors (0.8 GiB).
    A GPU notebook's setup cell (build_bench4.py SETUP) symlinks both halves into one folder for vLLM.
    Usage: build_w8a8_weights.py [--out DIR]; then kaggle kernels push -p DIR/a and DIR/b.
SRP/DRY check: Pass - notebook assembly only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = "RukaRat/Qwen3.8-27B-INT8-W8A8-imatrix-MTP"
REV = "23f7b0288adbe1b04fc228804f808808f56313c0"      # 12-Oct-2026
OUT = Path("/Volumes/Samsung 9100 SSD/kaggle/arc-prize-2026-arc-agi-2/tps-bench/w8a8-weights")
IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
SIZES = {"model-00001-of-00002.safetensors": 19955338576, "model-00002-of-00002.safetensors": 10439155576,
         "model-mtp.safetensors": 849400424}
SMALL = ["config.json", "generation_config.json", "model.safetensors.index.json", "tokenizer.json",
         "tokenizer_config.json", "chat_template.jinja", "preprocessor_config.json", "processor_config.json",
         "video_preprocessor_config.json", "recipe.yaml", "README.md", "LICENSE"]
PARTS = {"a": ["model-00001-of-00002.safetensors"] + SMALL,
         "b": ["model-00002-of-00002.safetensors", "model-mtp.safetensors"]}

CELL = r'''# Part __PART__ of the INT8 W8A8 Qwen3.8-27B (__REPO__ at __REV__) as notebook output, so a 4xL4 run without
# internet can attach it (built 12-Oct-2026 by Dr. Opus, autoresearch-arena, for Son's "wawa" test). The GPU notebook
# symlinks parts a and b into one folder.
import os, subprocess, sys, json, time
t = time.time()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub>=0.34"], check=False)
# Plain HTTP: on 12-Oct the xet backend held a whole download in RAM on Jethro, and part a is one 18.6 GiB file.
ENV = dict(os.environ, HF_HUB_DISABLE_XET="1", HF_HUB_ENABLE_HF_TRANSFER="0")
PART = "__PART__"
FILES = __FILES__
SIZES = __SIZES__
DEST = "/kaggle/working/w8a8"
code = ("from huggingface_hub import hf_hub_download\n"
        f"for f in {FILES!r}:\n"
        f"    print(hf_hub_download({'__REPO__'!r}, f, revision={'__REV__'!r}, local_dir={DEST!r}), flush=True)\n")
r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=10000, env=ENV)
print(r.returncode, r.stdout[-2000:], r.stderr[-2000:])
for junk in (".cache", ".huggingface"):
    subprocess.run(["rm", "-rf", os.path.join(DEST, junk)])
files = {f: os.path.getsize(os.path.join(DEST, f)) for f in os.listdir(DEST)}
print(files, f"{time.time() - t:.0f} s")
json.dump(files, open(f"/kaggle/working/w8a8_part_{PART}_files.json", "w"), indent=1)
missing = [f for f in FILES if f not in files]
wrong = {f: files[f] for f, n in SIZES.items() if f in files and files[f] != n}
assert not missing and not wrong, (missing, wrong)
print(subprocess.run("df -h /kaggle/working", shell=True, capture_output=True, text=True).stdout)
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    for part, files in PARTS.items():
        slug = f"markbarney/arc2-w8a8-weights-{part}"
        title = slug.split("/")[1]
        src = (CELL.replace("__PART__", part).replace("__REPO__", REPO).replace("__REV__", REV)
               .replace("__FILES__", repr(files)).replace("__SIZES__", repr({f: SIZES[f] for f in files if f in SIZES})))
        compile(src, "cell", "exec")
        nb = {"cells": [{"cell_type": "markdown", "metadata": {},
                         "source": f"# INT8 W8A8 Qwen3.8-27B, part {part} (CPU download for the ARC-2 speed bench)"},
                        {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}],
              "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                           "language_info": {"name": "python"}},
              "nbformat": 4, "nbformat_minor": 5}
        meta = {"id": slug, "title": title, "code_file": f"{title}.ipynb", "language": "python",
                "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
                "enable_internet": True, "keywords": [], "dataset_sources": [], "kernel_sources": [],
                "competition_sources": [], "model_sources": [], "docker_image": IMAGE}
        d = Path(a.out) / part
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{title}.ipynb").write_text(json.dumps(nb, indent=1))
        (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        print(f"built {d} ({sum(SIZES.get(f, 0) for f in files) / 2 ** 30:.1f} GiB of weights)")


if __name__ == "__main__":
    main()
