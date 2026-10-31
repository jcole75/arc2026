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
--stack r64v2 (Son, 31-Oct): r64 + the 50.0 eval60 arm's levers (r64v2_config.py: FP8 indexer + KV block 1280, compact
rejection, GDN replay, gdn_spec_private, state slots; FNX_STACK_UTIL / _SKIP / _LOGIT_BIAS knobs) in
<owner>/arc2fnx-r64v2-bundle, on r64's overlay build and cache.
--stack r64 (Son, 25-Oct): REAP-256 + MTP-1 at 64 lanes (r64_config.py) in <owner>/arc2fnx-r64-bundle with
keep256_reap.json and the QSA sparse table plugin; its own overlay build (<owner>/arc2fnx-r64-overlay-build: the
REAP-256 checkpoint) and cache kernel (<owner>/arc2fnx-r64-cache), both mounting the MTP drafter.
  mtp      notebook  <owner>/arc2fnx-mtp-drafter (CPU, internet): fetch_mtp_draft.py, the hybrid repo's MTP drafter at
                     fnx_boot's pinned revision (4.16 GB, size- and SHA-checked) -> /kaggle/working/mtp-int4-g32/
  rehearse box dir   _box_r64reh/: the built r64 bundle (as bundle.tar), the built r64 entry notebook (arc2026's
                     notebook_fnx_only.py --stack r64), the drafter and venv notebooks' scripts, the public evaluation
                     challenges and rehearse_r64.py: the whole Kaggle chain on an arc2-jobs box before any push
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
R64_EXTRA = ["arc2_fnx_plugins/qsa_sparse_tune.py"]  # r64: the QSA sparse launch table (untracked)
D3_EXTRA = ["arc2_fnx_plugins/gdn_replay.py", "arc2_fnx_plugins/compact_reject.py"]  # r64d3: eval120 arm D3's levers
K_EXTRA = ["arc2_fnx_plugins/state_slots.py"]  # r64k: PLE + indexer-ring states in private slots (28-Oct)
R_EXTRA = ["arc2_fnx_plugins/kv_roll.py", "arc2_fnx_plugins/compact_reject.py"]  # r64r: in-server roll + compact reject
V2_EXTRA = ["arc2_fnx_plugins/gdn_spec_private.py"]  # r64v2: the GDN state's MTP column in private buffers (needs GDN replay)
R64_FILES = {"keep256_reap.json": ROOT / "masks/repair/keep256_reap.json"}
DRAFTER = "arc2fnx-mtp-drafter"


def wheels(out: Path, s56: bool = False, r64: bool = False, d3: bool = False, k: bool = False,
           rr: bool = False, v2: bool = False) -> list[Path]:
    dp2_bundle.wheel(ROOT / "fnx/plugins", out, extra=PLUGIN_EXTRA + (S56_EXTRA if s56 else []) + (R64_EXTRA if r64 else [])
                     + (D3_EXTRA if d3 else []) + (K_EXTRA if k else []) + (R_EXTRA if rr else []) + (V2_EXTRA if v2 else []))
    dp2_bundle.wheel(ROOT / "jobs/fnx_dp2/dptp_entry", out, extra=["pyproject.toml"])
    with tempfile.TemporaryDirectory() as tmp:  # the loader plugin is untracked here: build from a plain copy
        shutil.copytree(HERE / "plugin", Path(tmp) / "plugin")
        subprocess.run([sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "-w", str(out), str(Path(tmp) / "plugin")],
                       check=True)
    whl = sorted(out.glob("*.whl"))
    plug = next(w for w in whl if w.name.startswith("arc2_fnx_plugins-"))
    names = zipfile.ZipFile(plug).namelist()
    for mod in (("skip_experts.py", "w8a16.py", "dp_tp_moe.py", "lm_head_quant.py", "embed_host.py", "hc_quant.py",
                 "per_layer_experts.py") + (("logits_topk.py", "p2p_comm.py", "kv_block.py", "hada_pad.py") if s56 else ())
                + (("qsa_sparse_tune.py", "unquant_moe.py") if r64 else ()) + (("gdn_replay.py", "compact_reject.py") if d3 else ())
                + (("state_slots.py",) if k else ()) + (("kv_roll.py", "compact_reject.py") if rr else ())
                + (("gdn_spec_private.py", "logits_topk.py") if v2 else ())):
        if f"arc2_fnx_plugins/{mod}" not in names:
            raise SystemExit(f"plugin wheel lacks {mod}")
    load = next(w for w in whl if w.name.startswith("arc2_fnx_load-"))
    zl = zipfile.ZipFile(load)
    if b"model_expert_maps" not in zl.read("arc2_fnx_load/overlay_loader.py"):
        raise SystemExit("loader wheel lacks the per-layer EP read filter")
    if "arc2_fnx_load/ple_pin.py" not in zl.namelist():
        raise SystemExit("loader wheel lacks the exact-size PLE pinning")
    if r64 and b"plain_load" not in zl.read("arc2_fnx_load/overlay_loader.py"):
        raise SystemExit("loader wheel lacks the plain-checkpoint fallback (the MTP drafter)")
    return whl


def rehearsal_box(out: Path, nvarc: bool = False, notebook: Path | None = None, bundle: Path | None = None,
                  stages: str = "", entry_timeout: int = 0) -> None:
    """The r64 rehearsal box: built bundle + built entry notebook + the scripts of the notebooks they need. nvarc: the
    NVARC + FN entry (arc2026 scripts/notebook_fnx_s48.py --stack r64) and NVARC's runtime recipe (nvarc_env.sh, the
    Unsloth utility's qwen3.patch and the Kaggle model's sha256 table from jobs/nvarc_sweep). notebook / bundle: any
    built notebook and bundle dir (e.g. a timed NVARC + FN test on r64d3); stages / entry_timeout go to rehearse_r64.py
    (REHEARSE_STAGES, REHEARSE_ENTRY_TIMEOUT)."""
    import tarfile

    bundle = bundle or HERE / "_kaggle" / "bundler64"
    entry = HERE / "_kaggle" / ("entryr64" if nvarc else "entryfnxr64")
    nb = [notebook] if notebook else sorted(entry.glob(("arc2026-nvarc38-fnx-r64-*" if nvarc else "arc2026-fnx-only-r64-*") + ".ipynb"))
    if not (bundle / "s48_config.py").exists() or len(nb) != 1:
        raise SystemExit("build the r64 bundle (make_s48_kaggle.py bundle --stack r64) and the r64 entry "
                         "(arc2026 scripts/" + ("notebook_fnx_s48.py" if nvarc else "notebook_fnx_only.py") + " --stack r64) first")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    with tarfile.open(out / "bundle.tar", "w") as tf:
        for f in sorted(bundle.iterdir()):
            if f.name != "dataset-metadata.json" and f.is_file():
                tf.add(f, arcname=f.name)
    shutil.copy2(nb[0], out / nb[0].name)
    for src in (HERE / "fetch_mtp_draft.py", ROOT / "jobs/fnx_kaggle_load/kaggle_venv_build.py", HERE / "rehearse_r64.py"):
        (out / src.name).write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))
    if nvarc:
        (out / "nvarc_env.sh").write_bytes((HERE / "nvarc_env.sh").read_bytes().replace(b"\r\n", b"\n"))
        for name in ("qwen3.patch", "model_sha256.json"):
            shutil.copy2(ROOT / "jobs/nvarc_sweep" / name, out / name)
    shutil.copy2(Path(r"D:\codex-work\arc2026\data\arc-agi-2_evaluation_challenges.json"),
                 out / "arc-agi_evaluation_challenges.json")
    (out / "run.sh").write_text("#!/usr/bin/env bash\n"
                                "# arc2-jobs box: the r64 entry rehearsed as Kaggle runs it (rehearse_r64.py)\n"
                                "set -uo pipefail\n"
                                'echo "r64 rehearsal start $(date -u +%FT%TZ) host=$(hostname)"\n'
                                "nvidia-smi -L || true\ndf -h / /tmp /dev/shm || true\nfree -g || true\n"
                                + (f"export REHEARSE_STAGES={stages}\n" if stages else "")
                                + (f"export REHEARSE_ENTRY_TIMEOUT={entry_timeout}\n" if entry_timeout else "")
                                + "python3 -u /kaggle/input/job/rehearse_r64.py\n"
                                'echo "rehearse_r64 exit $? $(date -u +%FT%TZ)"\n', newline="\n")
    names = [f.name for f in out.iterdir()]
    if any("solution" in n for n in names) or any(n == "kaggle_fast.py" for n in names):
        raise SystemExit("no solutions, and no loose kaggle_fast.py (C26 wants exactly one bundle under /kaggle/input)")
    print("built", out, sorted(names))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["bundle", "build", "cache", "mtp", "rehearse"])
    ap.add_argument("--owner", default="sonphamorg")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--stack", choices=["s48", "s56", "s56k", "s56h", "r64", "r64d3", "r64k", "r64r", "r64fly", "r64v2"], default="s48")
    ap.add_argument("--variant", choices=["fnx-only", "nvarc"], default="fnx-only", help="rehearse: which r64 entry")
    ap.add_argument("--notebook", type=Path, default=None, help="rehearse: this built notebook (out: _box_<stem>)")
    ap.add_argument("--stages", default="", help="rehearse: comma list of rehearse_r64.py stages (default: all)")
    ap.add_argument("--entry-timeout", type=int, default=0, help="rehearse: entry stage timeout in seconds")
    a = ap.parse_args()
    r64, d3 = a.stack in ("r64", "r64d3", "r64k", "r64r", "r64fly", "r64v2"), a.stack in ("r64d3", "r64v2")  # r64's checkpoint, overlay, cache
    k, rr, v2 = a.stack in ("r64k", "r64v2"), a.stack in ("r64r", "r64fly"), a.stack == "r64v2"  # r64v2: D3 + slots + spec private
    s56 = a.stack in ("s56", "s56k", "s56h") or r64
    if a.kind == "mtp":  # CPU + internet: the drafter as a notebook output the offline kernels mount
        mkl.write_kernel(HERE / "_kaggle" / "mtp", a.owner, DRAFTER, [(HERE / "fetch_mtp_draft.py").read_text(encoding="utf-8")],
                         [], internet=True, gpu=False)
        return
    if a.kind == "rehearse":
        nv = a.variant == "nvarc"
        bundle = HERE / "_kaggle" / ("bundle" + {"r64": "r64", "r64d3": "r64d3", "r64k": "r64k", "r64r": "r64r", "r64fly": "r64fly", "r64v2": "r64v2"}.get(a.stack, "r64"))
        out = HERE / (f"_box_{a.notebook.stem}" if a.notebook else ("_box_r64reh_nv" if nv else "_box_r64reh"))
        rehearsal_box(out, nvarc=nv, notebook=a.notebook, bundle=bundle, stages=a.stages, entry_timeout=a.entry_timeout)
        return
    out = HERE / "_kaggle" / (a.kind + {"s48": "", "s56": "56", "s56k": "56k", "s56h": "56h", "r64": "r64", "r64d3": "r64d3",
                                        "r64k": "r64k", "r64r": "r64r", "r64fly": "r64fly", "r64v2": "r64v2"}[a.stack])
    build_kernel = f"{a.owner}/arc2fnx-{'r64' if r64 else 's48'}-overlay-build"
    drafter = [f"{a.owner}/{DRAFTER}"] if r64 else []
    if a.kind == "bundle":
        tmp = HERE / "_build" / "wheels"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        files = dict(FILES, **(R64_FILES if r64 else {}), **{w.name: w for w in wheels(tmp, s56, r64, d3, k, rr, v2)})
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
                         [f"{a.owner}/arc2fnx-venv-vllm030", build_kernel] + drafter)
    else:  # r64 builds its own (REAP-256) overlay from its own bundle; stack48 / 56 / 56k / 56h share the s48 one
        env = dict(e.split("=", 1) for e in a.env)
        mkl.write_kernel(out, a.owner, build_kernel.split("/", 1)[1],
                         [mkl.RUN_CELL.format(env=repr(env), script="kaggle_build_s48.py")],
                         [mkl.HYBRID, f"{a.owner}/arc2fnx-{'r64' if r64 else 's48'}-bundle"],
                         [f"{a.owner}/arc2fnx-venv-vllm030"] + drafter)


if __name__ == "__main__":
    main()
