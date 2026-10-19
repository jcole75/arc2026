#!/usr/bin/env python3
"""Build the lean ARCsmith L4x4 Kaggle notebook and its kernel bundle.

The notebook inlines standalone/lean_arcsmith/{sandbox,lean_solver}.py, installs the
existing offline vLLM 0.27.1 wheelhouse, serves Qwen3.8-27B NVFP4, and runs the lean
loop. A fallback submission is written before any model work starts.

Usage: python scripts/create_lean_arcsmith_kaggle_notebook.py [--visible-seconds 3600]
Then:   kaggle kernels push -p dist/kaggle-kernels/lean-arcsmith-l4
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "standalone" / "lean_arcsmith"
OUT = ROOT / "dist" / "kaggle-kernels" / "lean-arcsmith-l4"

RUN_CELL = r'''
import json, os, shutil, subprocess, sys, tarfile, time, urllib.request
from pathlib import Path

STARTED = time.time()
HIDDEN = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower() not in {"", "0", "false", "no", "off"}
BUDGET = S["hidden_seconds"] if HIDDEN else S["visible_seconds"]
DEADLINE = STARTED + BUDGET
COMP = Path("/kaggle/input/arc-prize-2026-arc-agi-2")
if not COMP.exists():
    COMP = Path("/kaggle/input/competitions/arc-prize-2026-arc-agi-2")
WORK = Path("/kaggle/working")
LEAN = WORK / "lean"
challenges_path = COMP / ("arc-agi_test_challenges.json" if HIDDEN else "arc-agi_evaluation_challenges.json")
challenges = json.loads(challenges_path.read_text())
if not HIDDEN and S["visible_task_limit"]:
    keep = sorted(challenges)[: S["visible_task_limit"]]
    challenges = {k: challenges[k] for k in keep}
(LEAN / "challenges.json").write_text(json.dumps(challenges))

def write_submission(preds=None):
    sub = {}
    for tid, task in challenges.items():
        rows = (preds or {}).get(tid)
        if not rows or len(rows) != len(task["test"]):
            rows = [{"attempt_1": [[0]], "attempt_2": [[0]]} for _ in task["test"]]
        sub[tid] = rows
    (WORK / "submission.json").write_text(json.dumps(sub))

write_submission()  # fail-safe before any model work
print("tasks", len(challenges), "hidden", HIDDEN, "budget", BUDGET, flush=True)

def find_input(slug):
    short = slug.rsplit("/", 1)[-1]
    for root in (Path("/kaggle/input") / short, Path("/kaggle/input/datasets") / slug,
                 Path("/kaggle/input") / slug.replace("/", "-")):
        if root.exists():
            return root
    raise FileNotFoundError(slug)

def first_named(root, name):
    return root / name if (root / name).is_file() else sorted(root.rglob(name))[0]

# --- offline vLLM wheelhouse -------------------------------------------------
t = time.time()
wheel_ds = find_input(S["wheel_dataset"])
manifest = json.loads(first_named(wheel_ds, "wheelhouse_pack_manifest_v1.json").read_text())
wheel_dir, site = Path("/tmp/lean_wheels"), Path("/tmp/lean_site")
shutil.rmtree(wheel_dir, ignore_errors=True); wheel_dir.mkdir(parents=True)
for name in sorted(manifest.get("packs", {})):
    (pack,) = sorted(wheel_ds.rglob(name))
    with tarfile.open(pack, "r:*") as tar:
        tar.extractall(wheel_dir)
subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--no-compile",
                "--target", str(site), *map(str, sorted(wheel_dir.glob("*.whl")))],
               check=True, stdout=subprocess.DEVNULL)
print(f"wheels installed in {time.time()-t:.0f}s", flush=True)

# --- vLLM server ---------------------------------------------------------------
model_root = first_named(find_input(S["model_dataset"]), "config.json").parent
env = os.environ.copy()
env["PYTHONPATH"] = str(site) + os.pathsep + env.get("PYTHONPATH", "")
env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1")
libs = [str(p) for p in (site / "nvidia").glob("*/lib") if p.is_dir()]
link_dir = Path("/tmp/lean_cuda_link"); link_dir.mkdir(exist_ok=True)
driver = next(p for p in map(Path, ("/usr/lib/x86_64-linux-gnu/libcuda.so.1", "/usr/local/nvidia/lib64/libcuda.so.1",
                                    "/lib/x86_64-linux-gnu/libcuda.so.1", "/usr/lib64/libcuda.so.1")) if p.is_file())
(link_dir / "libcuda.so").unlink(missing_ok=True); (link_dir / "libcuda.so").symlink_to(driver.resolve())
for key in ("LD_LIBRARY_PATH", "LIBRARY_PATH"):
    env[key] = os.pathsep.join([str(link_dir), *libs, env.get(key, "")])
cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", str(model_root),
       "--host", "127.0.0.1", "--port", "8042", "--served-model-name", "q27",
       "--quantization", "compressed-tensors", "--tensor-parallel-size", str(S["tp"]),
       "--distributed-executor-backend", "mp", "--disable-custom-all-reduce",
       "--max-model-len", str(S["max_model_len"]), "--max-num-seqs", str(S["max_num_seqs"]),
       "--max-num-batched-tokens", str(S["max_batched_tokens"]),
       "--gpu-memory-utilization", str(S["gpu_mem"]), "--enable-prefix-caching",
       "--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": 2}),
       "--language-model-only", "--no-enable-log-requests",
       "--attention-config", json.dumps({"use_trtllm_attention": False})]
server_log = (WORK / "vllm_server.log").open("w")
server = subprocess.Popen(cmd, env=env, stdout=server_log, stderr=subprocess.STDOUT, start_new_session=True)
t = time.time()
while True:
    if server.poll() is not None:
        raise RuntimeError("vLLM exited: " + (WORK / "vllm_server.log").read_text()[-3000:])
    try:
        with urllib.request.urlopen("http://127.0.0.1:8042/health", timeout=3) as r:
            if r.status == 200:
                break
    except OSError:
        pass
    if time.time() > DEADLINE - 600:
        raise TimeoutError("server not ready")
    time.sleep(5)
print(f"server ready in {time.time()-t:.0f}s (total {time.time()-STARTED:.0f}s)", flush=True)

# --- lean loop -----------------------------------------------------------------
solve_seconds = DEADLINE - time.time() - S["reserve_seconds"]
args = [sys.executable, str(LEAN / "lean_solver.py"), "--challenges", str(LEAN / "challenges.json"),
        "--out", str(WORK / "lean_run"), "--total-seconds", str(int(solve_seconds))]
for k, v in S["solver_args"].items():
    args += [f"--{k}", str(v)]
solver = subprocess.run(args, cwd=LEAN, timeout=solve_seconds + 300)
lean_sub = WORK / "lean_run" / "submission.json"
if lean_sub.exists():
    write_submission(json.loads(lean_sub.read_text()))
server.terminate()
print(f"done in {time.time()-STARTED:.0f}s", flush=True)

if not HIDDEN:
    sols_path = COMP / "arc-agi_evaluation_solutions.json"
    sols = json.loads(sols_path.read_text())
    sub = json.loads((WORK / "submission.json").read_text())
    total = right = 0
    for tid in challenges:
        for j, sol in enumerate(sols[tid]):
            total += 1
            right += sol in (sub[tid][j]["attempt_1"], sub[tid][j]["attempt_2"])
    print(f"VISIBLE top-2: {right}/{total}", flush=True)
    print((WORK / "lean_run" / "summary.json").read_text())
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--visible-seconds", type=int, default=3600)
    ap.add_argument("--visible-task-limit", type=int, default=0, help="0 = all 120")
    ap.add_argument("--title", default="Lean ARCsmith L4x4")
    args = ap.parse_args()
    settings = {
        "model_dataset": "jcole75/qwen38-27b-nvfp4-hf-snapshot",
        "wheel_dataset": "jcole75/qwen38-vllm0271-cu130-packs-20260822bm",
        "hidden_seconds": 12 * 3600 - 900,
        "visible_seconds": args.visible_seconds,
        "visible_task_limit": args.visible_task_limit,
        "reserve_seconds": 240,
        "tp": 4, "max_model_len": 32768, "max_num_seqs": 64, "max_batched_tokens": 8192,
        "gpu_mem": 0.88,
        "solver_args": {"samples": 6, "rounds": 2, "repair-width": 3, "stop-after": 2,
                        "think-tokens": 8192, "answer-tokens": 3072, "task-seconds": 1500,
                        "concurrency": 16, "base-url": "http://127.0.0.1:8042", "model": "q27"},
    }
    md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
    code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
    cells = [
        md("# Lean ARCsmith on 4x L4\n\nQwen3.8-27B NVFP4 (vLLM TP4) writes `transform(grid)` programs; "
           "a label-free sandbox checks them on the train pairs; short feedback rounds repair failures. "
           "Source: `standalone/lean_arcsmith/`."),
        code("S = " + json.dumps(settings, indent=1)),
        code("import os\nos.makedirs('/kaggle/working/lean', exist_ok=True)"),
        code("%%writefile /kaggle/working/lean/sandbox.py\n" + (SRC / "sandbox.py").read_text()),
        code("%%writefile /kaggle/working/lean/lean_solver.py\n" + (SRC / "lean_solver.py").read_text()),
        code(RUN_CELL.strip()),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                      "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 5}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "lean-arcsmith-l4.ipynb").write_text(json.dumps(nb, indent=1))
    meta = {"id": "jcole75/lean-arcsmith-l4x4", "title": args.title, "code_file": "lean-arcsmith-l4.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
            "enable_tpu": False, "enable_internet": False, "machine_shape": "NvidiaL4",
            "dataset_sources": [settings["model_dataset"], settings["wheel_dataset"]],
            "competition_sources": ["arc-prize-2026-arc-agi-2"], "kernel_sources": [], "model_sources": [],
            "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
            "docker_image_pinning_type": "original"}
    (OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
