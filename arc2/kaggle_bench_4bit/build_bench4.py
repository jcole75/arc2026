#!/usr/bin/env python3
"""
Author: Claude Opus 5.5 (autoresearch-arena session)
Date: 12-October-2026
PURPOSE: Build the Kaggle 4xL4 notebook that measures the 4-bit options for the ARC-2 Qwen3.8-27B server on a
    newer vLLM (bench4_cell.py does the measuring). The shipped notebook's vLLM 0.19 (stock PyPI wheel) has no
    4-bit KV cache; v0.26+ has int4_per_token_head in the Triton backend, which runs on the L4. The competition
    forbids internet on 4xL4, so vLLM comes from an offline wheelhouse (the output of the CPU notebook
    markbarney/arc2-vllm031-wheelhouse). Settings, in order: A = FP8 weights + fp8 KV (the new version's own
    baseline), B = FP8 weights + int4 KV, C = the public GPTQ W4A16 weights on Kaggle (josephayanda, used by our
    w4-vote notebook) + int4 KV; 16 then 32 lanes at ~20k context each.
    Output: <out>/<name>/ with the notebook, kernel-metadata.json (markbarney/arc2-tps-bench4, NvidiaL4, the
    shipped notebook's docker image and model source) and variant.json.
    --preset dflash instead compares the MTP drafter with DFlash2 (z-lab/Qwen3.8-27B-DFlash2, a 3.85 GB block
    drafter; its weights come from the CPU notebook markbarney/arc2-dflash2-weights): A = MTP 6, D = DFlash2 k=7,
    both fp8 KV and prefix caching off, each at 8, 16 and 32 lanes started clean, with a profiler window.
    --preset sharded (bench10) runs bench9's DFlash2 + FP8 setting at 16 lanes against the same plus vLLM 0.31's
    --enable-batch-sharded-sampling, the INT8 W8A8 weights and an explicit KV pool, after an NCCL sweep.
    Usage: build_bench4.py [--name b4-v031-kv4] [--preset kv4|dflash|...|sharded] [--vllm 0.31.0] [--cap-min 85]
           [--window-s 75] [--depth 20000] [--dflash-k 7] [--nccl-bench]
SRP/DRY check: Pass - notebook assembly only; measurement lives in bench4_cell.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMP = Path("/Volumes/Samsung 9100 SSD/kaggle/arc-prize-2026-arc-agi-2")
BASE_META = COMP / "ours/qwen38-xhigh/kernel-metadata.json"
OUT = COMP / "tps-bench"

SETUP = r'''# Gate, input paths and the newer vLLM (speed bench only: internet on, never a submission).
import glob, json, os, subprocess, sys, time
RUN_START_TS = time.time()
# Hard stop: whatever hangs, the kernel is killed at the cap plus ten minutes, so a stuck install or server can never
# bill the 12-hour session limit.
_WATCHDOG = subprocess.Popen(["bash", "-c", f"sleep {(__CAP_MIN__ + 10) * 60}; pkill -9 -f [v]llm.entrypoints; "
                              f"kill -9 {os.getpid()}"], start_new_session=True)
_g = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout
_g = [x.strip() for x in _g.split("\n") if x.strip()]
print("GPUs:", _g)
if len(_g) != 4 or not all("L4" in x for x in _g):
    raise SystemExit(f"WRONG ACCELERATOR {_g}: this bench needs 4x L4")
print(subprocess.run("df -h / /tmp /kaggle/working | cat", shell=True, capture_output=True, text=True).stdout)


def _find(marker, must_contain=""):
    hits = [os.path.dirname(p) for p in glob.glob(f"/kaggle/input/**/{marker}", recursive=True)
            if must_contain in p.lower()]
    return sorted(hits, key=len)[0] if hits else None


ARC_DATA = _find("arc-agi_evaluation_challenges.json") or "/kaggle/input/competitions/arc-prize-2026-arc-agi-2"
MODEL_DIR = _find("config.json", "qwen3-8-27b-fp8") or "/kaggle/input/models/mikedan7/qwen3-8-27b-fp8-official/pytorch/hf-fp8/1"
W4_DIR = _find("config.json", "gptq-w4a16")
DFLASH_DIR = _find("config.json", "dflash2")


def _join_w8a8():
    # The INT8 W8A8 checkpoint comes in two CPU-notebook outputs (20 GiB output limit); vLLM wants one folder.
    a = _find("model-00001-of-00002.safetensors", "w8a8-weights-a")
    b = _find("model-00002-of-00002.safetensors", "w8a8-weights-b")
    if not (a and b):
        return None
    d = "/tmp/w8a8"
    os.makedirs(d, exist_ok=True)
    for src in (a, b):
        for f in os.listdir(src):
            if not os.path.exists(os.path.join(d, f)):
                os.symlink(os.path.join(src, f), os.path.join(d, f))
    return d


W8A8_DIR = _join_w8a8()
_whl = sorted(glob.glob("/kaggle/input/**/vllm-__VLLM__-*.whl", recursive=True))
WHEELS = os.path.dirname(_whl[0]) if _whl else None
print("data:", ARC_DATA, "| model:", MODEL_DIR, "| 4-bit weights:", W4_DIR, "| W8A8:", W8A8_DIR, "| DFlash2:", DFLASH_DIR,
      "| wheels:", WHEELS)
if WHEELS is None:
    raise SystemExit("the vLLM __VLLM__ wheelhouse is not attached")

_t = time.time()
try:
    _r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-input", "--no-index", "--find-links", WHEELS,
                         "vllm==__VLLM__"], capture_output=True, text=True, timeout=1500)
except subprocess.TimeoutExpired:
    raise SystemExit("pip install took over 25 minutes")
print(f"pip install vllm==__VLLM__ (offline wheelhouse): rc {_r.returncode} in {time.time() - _t:.0f} s")
print(_r.stdout[-1500:])
print(_r.stderr[-3000:])
if _r.returncode != 0:
    raise SystemExit("pip install failed")
_env = os.environ.copy()
_real = "/usr/local/nvidia/lib64"     # the real 580 driver ahead of the image's 570 compat copy, as the shipped notebook does
if os.path.exists(_real + "/libcuda.so"):
    _env["LD_LIBRARY_PATH"] = _real + ":" + _env.get("LD_LIBRARY_PATH", "")
    _env["LD_PRELOAD"] = _real + "/libcuda.so"
_v = subprocess.run([sys.executable, "-c",
                     "import torch, vllm; ok = torch.cuda.is_available(); print('vllm', vllm.__version__, '| torch', "
                     "torch.__version__, '| cuda', torch.version.cuda, '| gpus seen', torch.cuda.device_count() if ok "
                     "else 0, '| capability', torch.cuda.get_device_capability(0) if ok else None)"],
                    capture_output=True, text=True, env=_env)
print(_v.stdout[-800:], _v.stderr[-1500:])
if "gpus seen 4" not in _v.stdout:
    raise SystemExit("torch from the new install does not see the four GPUs")
'''


NCCL_BENCH = r'''
# All-reduce microbenchmark under several NCCL settings (about 3 min), before any server starts. bench8 timed the
# default, LL128, Simple, Tree, P2P_LEVEL=SYS and P2P_DISABLE: none beat the default (shared memory through the host
# bridge, ~4.4 GB/s). bench10 tries the copy-engine and channel settings, and times two pairs of cards (TP2 x DP2).
# A setting that cuts the 128-row all-reduce by 15% or more becomes NCCL_BEST, which a server setting can pick up.
open("/kaggle/working/ar_bench.py", "w").write(__AR_BENCH__)
print(subprocess.run("nvidia-smi topo -m", shell=True, capture_output=True, text=True).stdout)
AR_RESULTS = {}
for _label, _extra in __NCCL_SETTINGS__:
    _e = dict(_env, **_extra)
    try:
        _r = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "4",
                             "/kaggle/working/ar_bench.py", _label], capture_output=True, text=True, env=_e, timeout=240)
        _l = [l for l in _r.stdout.splitlines() if l.startswith("AR_BENCH")]
        print(_l or _r.stderr[-600:], flush=True)
        if _l:
            AR_RESULTS[_label] = (_extra, json.loads(_l[0][len("AR_BENCH "):]))
    except Exception as _ex:
        print("ar_bench", _label, "failed:", _ex, flush=True)
NCCL_BEST = None
if "default" in AR_RESULTS:
    _base = AR_RESULTS["default"][1].get("us_128x5120")
    _cands = [(r.get("us_128x5120"), lab, ex) for lab, (ex, r) in AR_RESULTS.items() if lab != "default" and r.get("us_128x5120")]
    if _base and _cands:
        _t, _lab, _ex = min(_cands)
        if _t <= 0.85 * _base:
            NCCL_BEST = _ex
        print(f"NCCL_BEST: {_lab} at {_t} us against default {_base} us -> {NCCL_BEST}", flush=True)
json.dump({k: v[1] for k, v in AR_RESULTS.items()}, open("/kaggle/working/ar_bench.json", "w"), indent=1)
'''


# bench8's sweep, and bench10's: the copy engine for the shared-memory path, more channels, the copy engine for P2P.
NCCL_SETTINGS = {
    False: [("default", {}), ("LL128", {"NCCL_PROTO": "LL128"}), ("Simple", {"NCCL_PROTO": "Simple"}),
            ("Tree", {"NCCL_ALGO": "Tree"}), ("P2P_LEVEL_SYS", {"NCCL_P2P_LEVEL": "SYS"}),
            ("P2P_DISABLE", {"NCCL_P2P_DISABLE": "1"})],
    True: [("default", {}),
           ("SHM_CE", {"NCCL_SHM_USE_CUDA_MEMCPY": "1"}),
           ("SHM_CE_recv", {"NCCL_SHM_USE_CUDA_MEMCPY": "1", "NCCL_SHM_MEMCPY_MODE": "2"}),
           ("SHM_CE_both", {"NCCL_SHM_USE_CUDA_MEMCPY": "1", "NCCL_SHM_MEMCPY_MODE": "3"}),
           ("channels4", {"NCCL_MIN_NCHANNELS": "4"}),
           ("channels8", {"NCCL_MIN_NCHANNELS": "8", "NCCL_MAX_NCHANNELS": "8"}),
           ("Simple_ch8", {"NCCL_PROTO": "Simple", "NCCL_MIN_NCHANNELS": "8"}),
           ("threads512", {"NCCL_NTHREADS": "512"}),
           ("P2P_SYS_CE", {"NCCL_P2P_LEVEL": "SYS", "NCCL_P2P_USE_CUDA_MEMCPY": "1"})]}


def code_cell(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="b4-v031-kv4")
    ap.add_argument("--vllm", default="0.31.0")
    ap.add_argument("--cap-min", type=int, default=85)
    ap.add_argument("--window-s", type=int, default=75)
    ap.add_argument("--depth", type=int, default=20000)
    ap.add_argument("--slug", default="markbarney/arc2-tps-bench4")
    ap.add_argument("--preset", choices=["kv4", "dflash", "drafter2", "drafter3", "w4only", "dflash_w4", "dflash_fp8", "sharded"], default="kv4")
    ap.add_argument("--nccl-bench", action="store_true", help="time all-reduces under several NCCL settings first")
    ap.add_argument("--dflash-k", type=int, default=7)
    ap.add_argument("--profile", action="store_true", help="one torch-profiler window per setting (dflash preset)")
    ap.add_argument("--dflash-weights", default="markbarney/arc2-dflash2-weights")
    ap.add_argument("--wheelhouse", default="markbarney/arc2-vllm031-wheelhouse",
                    help="CPU notebook whose output holds the offline wheels (internet is not allowed on 4xL4 here)")
    a = ap.parse_args()

    d = a.depth
    dflash = {"method": "dflash", "model_var": "DFLASH_DIR", "num_speculative_tokens": a.dflash_k}
    presets = {
        "kv4": [{"name": "A-fp8kv", "kv": "fp8", "stages": [(16, d), (32, d)], "min_left_s": 1500},
                {"name": "B-int4kv", "kv": "int4_per_token_head", "stages": [(16, d), (32, d)], "min_left_s": 1500},
                {"name": "C-w4a16-int4kv", "kv": "int4_per_token_head", "model_var": "W4_DIR",
                 "stages": [(32, d)], "min_left_s": 1200, "fallback_kv": "fp8"}],
        # the drafter question and the lane-scaling question: MTP 6 against DFlash2, each at 8, 16 and 32 lanes
        # started clean, prefix caching off (on 0.31 it puts this hybrid model's GDN cache in 'align' mode, which
        # doubled the pool each lane used in bench4 v2), one profiler window at 32 lanes.
        "dflash": [{"name": "A-mtp6-fp8kv", "kv": "fp8", "stages": [(8, d), (16, d), (32, d)], "fresh_stages": True,
                    "min_left_s": 1500, "profile": a.profile, "extra": ["--no-enable-prefix-caching"]},
                   {"name": "D-dflash2-fp8kv", "kv": "fp8", "spec": dflash, "stages": [(8, d), (16, d), (32, d)],
                    "fresh_stages": True, "min_left_s": 1500, "profile": a.profile,
                    "extra": ["--no-enable-prefix-caching"]}]}
    # bench6 (12-Oct): DFlash2 against MTP 6 within one run, plus DFlash2 on the 4-bit weights. Lane counts stay
    # inside the pool: each lane also reserves (1 + k) GDN state pages (about 39k tokens at k=7).
    off = ["--no-enable-prefix-caching"]
    presets["drafter2"] = [
        {"name": "D-dflash2-fp8w", "kv": "fp8", "spec": dflash, "stages": [(8, d), (16, d)], "fresh_stages": True,
         "min_left_s": 1200, "profile": a.profile, "extra": off},
        {"name": "W-dflash2-w4a16", "kv": "fp8", "spec": dflash, "model_var": "W4_DIR", "stages": [(16, d)],
         "min_left_s": 900, "extra": off},
        {"name": "A-mtp6-fp8w", "kv": "fp8", "stages": [(16, d)], "min_left_s": 900, "extra": off}]
    # bench7 (12-Oct): bench6's DFlash2 server died of OOM on its first batch (an 80 MB activation with 61 MB free at
    # utilisation 0.96: the drafter's aux hidden states are not covered by vLLM's memory profile). DFlash2 now runs
    # at 0.90 with 4096 batched tokens, and lane counts respect the pool (about 51k a lane at k=7 and 12k context).
    dfl = {"gpu_util": 0.90, "batched": 4096, "extra": off}
    presets["drafter3"] = [
        dict(dfl, name="D-dflash2-fp8w", kv="fp8", spec=dflash, stages=[(8, d), (12, d)], fresh_stages=True,
             min_left_s=1200),
        dict(dfl, name="W-dflash2-w4a16", kv="fp8", spec=dflash, model_var="W4_DIR", stages=[(12, d), (16, d)],
             fresh_stages=True, min_left_s=1000, profile=a.profile),
        {"name": "M-mtp6-w4a16", "kv": "fp8", "model_var": "W4_DIR", "stages": [(16, d)], "min_left_s": 700,
         "extra": off}]
    # bench7 as run (12-Oct, advisor): ONE setting, the 4-bit weights with everything else as bench5's A, so the
    # Marlin bucket (40 of 156 ms a step) is measured as a single change: 8 and 16 lanes at 16k, a profile at 16.
    # bench7 v1 died the same way as bench6: an 80 MB (8192 x 5120 bf16) buffer in the target forward on the first
    # 8192-token batch, 77 MB free at 0.96 (likely the GPTQ act-order permutation workspace, outside vLLM's memory
    # profile). v2: utilisation 0.90 and 4096 batched tokens, as for DFlash2.
    presets["w4only"] = [{"name": "M-mtp6-w4a16", "kv": "fp8", "model_var": "W4_DIR", "stages": [(8, d), (16, d)],
                          "fresh_stages": True, "min_left_s": 900, "profile": a.profile, "extra": off,
                          "gpu_util": 0.90, "batched": 4096}]
    # bench8 (12-Oct): bench7 v2 put communication at 81 of 186 ms a step at 16 lanes (all-reduce 54, logits gathers
    # 27) and the logits path at about 50 ms. DFlash2 drafts in one pass (one lm_head and gather instead of seven), so
    # it is the largest single lever; it runs on the 4-bit weights with the memory headroom that fixed bench7.
    presets["dflash_w4"] = [dict(dfl, name="DW-dflash2-w4a16", kv="fp8", spec=dflash, model_var="W4_DIR",
                                 stages=[(8, d), (16, d)], fresh_stages=True, min_left_s=900, profile=a.profile)]
    # bench9 (12-Oct): the shippable, lossless change is DFlash2 on the official FP8 weights (the W4A16 weights are
    # borderline on the Jethro drift gate and buy only 6-7%). Same flags as bench8 otherwise.
    presets["dflash_fp8"] = [dict(dfl, name="DF-dflash2-fp8w", kv="fp8", spec=dflash, stages=[(8, d), (16, d)],
                                  fresh_stages=True, min_left_s=900)]
    # bench10: vLLM 0.31's batch-sharded sampling (each card samples a quarter of the lanes from an all-to-all of the
    # logits, instead of every card all-gathering the full-vocab logits: 11 of ~155 ms a step at 16 lanes in bench8).
    # Same run, same prompts: A = bench9's setting, S = A + the flag, W = A on INT8 W8A8 weights, M = S + an explicit
    # KV pool (below). 16 lanes at 16k; ms/step is the number to compare, and M's pool size. W measures the step only:
    # its weights are ~31.2 GB against FP8's ~30.9, so its pool and lanes at depth match A's, and depth is not
    # measured here.
    dfl16 = dict(dfl, kv="fp8", spec=dflash, stages=[(16, d)], fresh_stages=True)
    # M: the lane pool. bench9's log: 8.84 GiB weights + non-torch, 2.37 activations, 0.81 CUDA graphs, 8.61 KV of
    # 22.03, and vLLM's own advice was --kv-cache-memory-bytes 9.53 GiB "to fully utilize". 9.2 GiB keeps ~0.8 GiB
    # free for the buffers its profile misses (bench6 died 80 MB short at 0.96 / 8192). With max_num_seqs 16, as the
    # notebook runs. At real depth the pool, not the step, caps DFlash2's lanes (each lane holds 8 fp32 GDN states,
    # ~0.3 GiB a card), so a bigger pool is more lanes.
    # W (Son's "wawa", #arc-2 12-Oct): INT8 weights and per-token INT8 activations on every large linear layer
    # (RukaRat/Qwen3.8-27B-INT8-W8A8-imatrix-MTP, staged by build_w8a8_weights.py), CUTLASS int8 GEMMs on the L4's
    # tensor cores in place of Marlin's FP8 weight-only kernels; A's flags otherwise, so W against A is the weights.
    sh = off + ["--enable-batch-sharded-sampling"]
    presets["sharded"] = [dict(dfl16, name="A-dflash2-fp8w", min_left_s=1500),
                          dict(dfl16, name="S-dflash2-fp8w-sharded", min_left_s=1300, extra=sh),
                          dict(dfl16, name="W-dflash2-w8a8int8", min_left_s=1200, model_var="W8A8_DIR"),
                          dict(dfl16, name="M-sharded-kvmem9.2", min_left_s=1100, max_seqs=16,
                               extra=sh + ["--kv-cache-memory-bytes", str(int(9.2 * 2 ** 30))])]
    # (An N = S + NCCL_BEST setting was cut on 12-Oct, advisor: bench8's sweep found no NCCL setting that helps, and a
    # fifth server start costs ~18 min. The setup sweep still prints NCCL_BEST; a later bench can pick it up.)
    configs = presets[a.preset]
    bench = (HERE / "bench4_cell.py").read_text()
    for k, v in {"__CAP_MIN__": str(a.cap_min), "__CONFIGS__": repr(configs), "__WINDOW_S__": str(a.window_s)}.items():
        assert bench.count(k) == 1, k
        bench = bench.replace(k, v)
    setup = SETUP.replace("__VLLM__", a.vllm).replace("__CAP_MIN__", str(a.cap_min))
    if a.nccl_bench:
        setup += (NCCL_BENCH.replace("__AR_BENCH__", repr((HERE / "ar_bench.py").read_text()))
                  .replace("__NCCL_SETTINGS__", repr(NCCL_SETTINGS[a.preset == "sharded"])))
    for src in (setup, bench):
        compile(src, "cell", "exec")

    title = a.slug.split("/")[1]
    nb = {"cells": [{"cell_type": "markdown", "metadata": {},
                     "source": f"# ARC-2 4-bit bench: {a.name}\n\nvLLM {a.vllm} from PyPI on 4xL4. Settings: "
                               + "; ".join(f"{c['name']} (kv {c['kv']})" for c in configs)
                               + ". Speed bench built by build_bench4.py, not a submission."},
                    code_cell(setup), code_cell(bench)],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    base = json.loads(BASE_META.read_text())
    meta = {"id": a.slug, "title": title, "code_file": f"{title}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": False, "keywords": ["gpu"], "dataset_sources": [],
            "kernel_sources": [a.wheelhouse] + ([a.dflash_weights] if a.preset in ("dflash", "drafter2", "drafter3",
                                                                                 "dflash_w4", "dflash_fp8", "sharded") else [])
                              + (["markbarney/arc2-w8a8-weights-a", "markbarney/arc2-w8a8-weights-b"]
                                 if a.preset == "sharded" else []),
            "competition_sources": base["competition_sources"],
            "model_sources": base["model_sources"] + ["josephayanda/qwen3-8-27b-gptq-w4a16/PyTorch/default/2"],
            "docker_image": base["docker_image"], "machine_shape": "NvidiaL4"}
    out = OUT / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{title}.ipynb").write_text(json.dumps(nb, indent=1))
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    (out / "variant.json").write_text(json.dumps({"name": a.name, "vllm": a.vllm, "cap_min": a.cap_min,
                                                  "window_s": a.window_s, "configs": configs}, indent=2))
    print(f"built {out}")


if __name__ == "__main__":
    main()
