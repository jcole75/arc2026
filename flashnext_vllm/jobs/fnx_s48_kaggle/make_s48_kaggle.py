#!/usr/bin/env python3
"""Stage the Kaggle pieces of the stack48 Flash-Next entry: jobs/fnx_s48_kaggle/_kaggle/<kind>/ (gitignored).

  bundle   dataset   <owner>/arc2fnx-s48-bundle: kaggle_fast.py (Jack's 10-22 fast-load helpers), fnx_boot.py + helpers,
                     the build scripts (kaggle_build_s48.py, box_overlay_s48.py, s48_config.py, build_overlay.py,
                     prune_experts.py, requant_dense.py), keep340_tau.json, the lev-d W8A16 tile table, the ARC-AGI-2
                     training challenges (warm-up prompts only) and three wheels: arc2_fnx_load (fnx_overlay loader,
                     uneven-mask fix), arc2_fnx_plugins (this tree, including the untracked skip / W8A16 / pause /
                     logits modules) and the dp_tp_moe entry point
  build    notebook  <owner>/arc2fnx-s48-overlay-build (4x L4, offline): kaggle_build_s48.py on the public hybrid;
                     its output (overlay/, cache/) is the entry's overlay + compile-cache input
Push: C:\\Python312\\python.exe -m kaggle datasets create -p jobs/fnx_s48_kaggle/_kaggle/bundle  (then: datasets version)
      C:\\Python312\\python.exe -m kaggle kernels push -p jobs/fnx_s48_kaggle/_kaggle/build
Usage: make_s48_kaggle.py <bundle|build|cache> [--owner sonphamorg] [--env K=V ...] [--stack s56]
--stack s56 (Son, 23-Oct): the 56-lane stack. s56_config.py ships as s48_config.py (the module name every Kaggle
script imports) in <owner>/arc2fnx-s56-bundle, with the P2P and top-64 logits plugins in the wheel; its cache
kernel is <owner>/arc2fnx-s56-cache. The overlay build is the s48 one (same keep340_tau checkpoint).
--stack s56k: the same with s56k_config.py (stack56 + the KV block re-pack): arc2fnx-s56k-bundle / -cache.
"""
import argparse
import importlib.util
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location("mkl", ROOT / "jobs/fnx_kaggle_load/make_kaggle_load.py")
mkl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mkl)
spec = importlib.util.spec_from_file_location("dp2_bundle", ROOT / "jobs/fnx_dp2/make_bundle.py")
dp2_bundle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dp2_bundle)

W8_TABLE = HERE / "w8a16_configs.json"  # copy of out/lev-d-1022-final/k8bench/w8a16_configs.json (out/ is gitignored)
FILES = {"kaggle_fast.py": HERE / "kaggle_fast.py", "kaggle_build_s48.py": HERE / "kaggle_build_s48.py",
         "kaggle_cache_s48.py": HERE / "kaggle_cache_s48.py",
         "box_overlay_s48.py": HERE / "box_overlay_s48.py", "s48_config.py": HERE / "s48_config.py",
         "build_overlay.py": HERE / "build_overlay.py", "fnx_boot.py": ROOT / "jobs/fnx_boot/fnx_boot.py",
         "fnx_bootlab.py": ROOT / "jobs/fnx_bootlab/fnx_bootlab.py", "fnx_lanes.py": ROOT / "jobs/fnx_lanes/fnx_lanes.py",
         "depth_load.py": ROOT / "arc2vllm/depth_load.py", "vllm_metrics.py": ROOT / "arc2vllm/vllm_metrics.py",
         "prune_experts.py": ROOT / "arc2vllm/prune_experts.py", "requant_dense.py": ROOT / "arc2vllm/requant_dense.py",
         "safetensors_raw.py": ROOT / "arc2vllm/safetensors_raw.py", "keep340_tau.json": ROOT / "masks/cap/keep340_tau.json",
         "w8a16_configs.json": W8_TABLE,
         "arc-agi-2_training_challenges.json": Path(r"D:\codex-work\arc2026\data\arc-agi-2_training_challenges.json")}
PLUGIN_EXTRA = ["arc2_fnx_plugins/logits_topk.py", "arc2_fnx_plugins/moe_capture.py",
                "arc2_fnx_plugins/pause_in_place.py", "arc2_fnx_plugins/w8a16.py"]  # untracked so far
S56_EXTRA = ["arc2_fnx_plugins/p2p_comm.py", "arc2_fnx_plugins/kv_block.py",
             "arc2_fnx_plugins/indexer_shard.py", "arc2_fnx_plugins/hada_pad.py"]  # stack56: P2P, KV block, indexer shard, hadacore pad (untracked)


def wheels(out: Path, s56: bool = False) -> list[Path]:
    dp2_bundle.wheel(ROOT / "fnx/plugins", out, extra=PLUGIN_EXTRA + (S56_EXTRA if s56 else []))
    dp2_bundle.wheel(ROOT / "jobs/fnx_dp2/dptp_entry", out, extra=["pyproject.toml"])
    with tempfile.TemporaryDirectory() as tmp:  # the loader plugin is untracked here: build from a plain copy
        shutil.copytree(HERE / "plugin", Path(tmp) / "plugin")
        subprocess.run([sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "-w", str(out), str(Path(tmp) / "plugin")],
                       check=True)
    whl = sorted(out.glob("*.whl"))
    plug = next(w for w in whl if w.name.startswith("arc2_fnx_plugins-"))
    names = zipfile.ZipFile(plug).namelist()
    for mod in ("skip_experts.py", "w8a16.py", "dp_tp_moe.py", "lm_head_quant.py", "embed_host.py", "hc_quant.py",
                "per_layer_experts.py") + (("logits_topk.py", "p2p_comm.py", "kv_block.py", "hada_pad.py") if s56 else ()):
        if f"arc2_fnx_plugins/{mod}" not in names:
            raise SystemExit(f"plugin wheel lacks {mod}")
    load = next(w for w in whl if w.name.startswith("arc2_fnx_load-"))
    zl = zipfile.ZipFile(load)
    if b"model_expert_maps" not in zl.read("arc2_fnx_load/overlay_loader.py"):
        raise SystemExit("loader wheel lacks the per-layer EP read filter")
    if "arc2_fnx_load/ple_pin.py" not in zl.namelist():
        raise SystemExit("loader wheel lacks the exact-size PLE pinning")
    return whl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["bundle", "build", "cache"])
    ap.add_argument("--owner", default="sonphamorg")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--stack", choices=["s48", "s56", "s56k", "s56h"], default="s48")
    a = ap.parse_args()
    s56 = a.stack in ("s56", "s56k", "s56h")
    out = HERE / "_kaggle" / (a.kind + {"s48": "", "s56": "56", "s56k": "56k", "s56h": "56h"}[a.stack])
    if a.kind == "bundle":
        tmp = HERE / "_build" / "wheels"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        files = dict(FILES, **{w.name: w for w in wheels(tmp, s56)})
        if s56:
            files["s48_config.py"] = HERE / f"{a.stack}_config.py"
        if any("solution" in n or "evaluation" in n for n in files):
            raise SystemExit("no evaluation data or solutions in the bundle")
        mkl.write_dataset(out, a.owner, f"arc2fnx-{a.stack}-bundle", files)
    elif a.kind == "cache":  # stack48 boot + compile-cache pack, no NVARC (~15 min); the entry restores it
        env = dict(e.split("=", 1) for e in a.env)
        mkl.write_kernel(out, a.owner, f"arc2fnx-{a.stack}-cache",
                         [mkl.RUN_CELL.format(env=repr(env), script="kaggle_cache_s48.py")],
                         [mkl.HYBRID, f"{a.owner}/arc2fnx-{a.stack}-bundle"],
                         [f"{a.owner}/arc2fnx-venv-vllm030", f"{a.owner}/arc2fnx-s48-overlay-build"])
    else:
        env = dict(e.split("=", 1) for e in a.env)
        mkl.write_kernel(out, a.owner, "arc2fnx-s48-overlay-build",
                         [mkl.RUN_CELL.format(env=repr(env), script="kaggle_build_s48.py")],
                         [mkl.HYBRID, f"{a.owner}/arc2fnx-s48-bundle"], [f"{a.owner}/arc2fnx-venv-vllm030"])


if __name__ == "__main__":
    main()
