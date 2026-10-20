#!/usr/bin/env python3
"""Kaggle 4x L4 notebook (offline): build the keep-384 INT4 overlay from the mounted public hybrid and prove the
fnx_overlay loader lossless, i.e. box_overlay.py run on Kaggle instead of a GCP box.

  venv        the offline vLLM 0.30 venv (kaggle_venv_build.py output) extracted to /tmp/arc2/venv, wheels unzipped
  prefetch    the hybrid's expert / dense shards into the page cache with 128 streams (the pruner reads them
              single-threaded; gcsfuse gives ~70 MB/s per stream)
  box_overlay prune (keep384_jack) -> INT4 requant ("full") -> build_overlay -> boots A (stock loader on the
              materialized checkpoint) and B (fnx_overlay), both with parameter hashes and greedy prompts; the PLE
              shards are prefetched before boot A; B runs a 16k-prompt workload, then every compile cache is packed
Output (/kaggle/working): overlay/ (fnx_overlay.json + INT4 dense + config), cache/ (boot_cache_pack.tar,
cache_manifest.json), overlay_verify.json, boot_*/ logs, hashes, greedy outputs.
"""
import json
import os
import sys
import time
from pathlib import Path

BUNDLE = Path(__file__).resolve().parent
os.environ.update(JOB_DIR=str(BUNDLE), OUT_DIR="/kaggle/working", TMP_DIR="/tmp/arc2", FNX_OV_BOOTS="AB",
                  FNX_OV_JIT_BOOT="B", FNX_OV_WHEELS_INSTALLED="1")
os.environ.setdefault("BUDGET_SECONDS", "5400")
sys.path.insert(0, str(BUNDLE))
import kaggle_fast as kf  # noqa: E402  (helpers only: locate, Prefetch, extract_venv, install_wheels)


def ple_files(hybrid: Path) -> set:
    """Shard files holding only PLE table rows."""
    wmap = json.loads((hybrid / "model.safetensors.index.json").read_text())["weight_map"]
    by = {}
    for name, f in wmap.items():
        by.setdefault(f, []).append("ngram_embedding.shard_" in name)
    return {f for f, flags in by.items() if all(flags)}


def prefetch(files, label, streams=128, chunk=64 << 20):
    pf = kf.Prefetch([(str(f), 0, f.stat().st_size) for f in files], streams, chunk=chunk)
    pf.run()
    kf.event(label, gb=round(pf.bytes / 1e9, 1), seconds=round(pf.t_end - pf.t_start, 1),
             gb_per_s=round(pf.bytes / 1e9 / max(pf.t_end - pf.t_start, 1e-3), 2))


def main():
    kf.event("start", job="kaggle_build_overlay", container_age_s=kf.container_age())
    inputs = kf.locate()
    kf.event("located", **{k: str(v) for k, v in inputs.items()})
    hybrid = inputs["hybrid"]
    parts = sorted(inputs["venv"].glob("venv-*-of-*.tar"))
    prefetch(parts, "venv_cached", 192, 16 << 20)
    kf.event("venv_ready", **kf.extract_venv(inputs["venv"]))
    kf.event("libcuda", target=kf.libcuda_link_dir())  # before fnx_boot: its ENV_BASE copies os.environ
    import fnx_boot as fb

    kf.event("wheels", installed=kf.install_wheels(BUNDLE, fb.PY))
    link = fb.MODELS / "hybrid"
    if not link.exists():
        link.symlink_to(hybrid, target_is_directory=True)
    fb.mark("env", kaggle=True)
    fb.mark("dl", source=str(hybrid))
    ple = ple_files(hybrid)
    shards = sorted(hybrid.glob("*.safetensors"))
    prefetch([f for f in shards if f.name not in ple], "prefetch_experts_dense")
    import box_overlay

    box_overlay.main(pre_boot=lambda: prefetch([f for f in shards if f.name in ple], "prefetch_ple"))
    kf.event("end", seconds=round(time.time() - kf.T0))


if __name__ == "__main__":
    main()
