#!/usr/bin/env python3
"""Kaggle 4x L4 notebook (offline): build the stack48 overlay from the mounted public hybrid, prove it lossless on the
stack48 server and pack its compile caches (box_overlay_s48.py run on Kaggle, as kaggle_build_overlay.py runs Jack's).

  venv      the offline vLLM 0.30 venv (kaggle_venv_build.py output, a kernel input) extracted to /tmp/arc2/venv;
            this bundle's wheels unzipped into it (arc2_fnx_load with the uneven-mask fix, arc2_fnx_plugins,
            the dp_tp_moe entry point)
  prefetch  the hybrid's expert / dense shards into the page cache (128 streams); the PLE shards before the boots
  build     box_overlay_s48.main: prune, requant, overlay, boots A (stock) and B (overlay), hash check, cache pack
Output (/kaggle/working): overlay/, cache/, overlay_verify.json, boot_*/ logs.
"""
import json
import os
import sys
import time
from pathlib import Path

BUNDLE = Path(__file__).resolve().parent
os.environ.update(JOB_DIR=str(BUNDLE), OUT_DIR="/kaggle/working", TMP_DIR="/tmp/arc2")
os.environ.setdefault("BUDGET_SECONDS", "10800")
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
    kf.event("start", job="kaggle_build_s48", container_age_s=kf.container_age())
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
    import box_overlay_s48

    box_overlay_s48.main(pre_boot=lambda: prefetch([f for f in shards if f.name in ple], "prefetch_ple"))
    kf.event("end", seconds=round(time.time() - kf.T0))


if __name__ == "__main__":
    main()
