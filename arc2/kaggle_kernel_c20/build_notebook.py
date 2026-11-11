"""Build the c20 (4B + 2B ensemble) notebook on top of our-min-v1.

Strategy: take our currently-Kaggle-shipped notebook (30.14 score, with the
nll-fp32 + adamw_torch + try-except patches) and add ENSEMBLE patches:

1. arc_solver.py: refactor worker() to accept `model_path` and
   `output_suffix` args. Drives are env-var fallback so backward compat
   with old starter.py is preserved.

2. starter.py: do TWO phases — phase 1 runs all tasks with 4B
   (model_path=4b, output_suffix=""), phase 2 runs same tasks with 2B
   (output_suffix=".2B"). Both phases write to /kaggle/inference_outputs/.
   The decoder picks up everything.

3. kernel-metadata.json: add 2B model_source (it's already there in our
   metadata via `qwen3_2b_grids15_sft141` — verify).

Aggregation: NVARC's existing `score_full_probmul_3` automatically averages
log-probabilities across ALL files in inference_outputs/ — adding 2B's
outputs with `.2B` suffix means each unique candidate grid gets votes from
both models. Geometric mean over (16 augs × 2 models) = 32 effective votes
per candidate (vs 16 today). Independent error modes from different model
scales = real ensemble gain.

Output: arc2/kaggle_kernel_c20/arc2026_our_c20.ipynb
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE_NB = Path("/tmp/our_min_for_c20/arc2026-our-min-v1.ipynb")
OUT_NB = ROOT / "arc2026_our_c20.ipynb"
OUT_META = ROOT / "kernel-metadata.json"


def patch_arc_solver(src: str) -> str:
    """Add model_path + output_suffix params to worker() in arc_solver.py."""
    if "%%writefile arc_solver.py" not in src:
        raise SystemExit("not the arc_solver writefile cell")

    # 1. Change worker signature.
    src = src.replace(
        "def worker(rank, queue, end_time):",
        'def worker(rank, queue, end_time, model_path=None, output_suffix=""):\n'
        "    # c20: model_path + output_suffix support (env-var fallback for backcompat)\n"
        "    import os as _os\n"
        '    if model_path is None:\n'
        '        model_path = _os.environ.get("ARC_MODEL_PATH", "/kaggle/input/qwen3_4b_grids15_sft139/transformers/bfloat16/1")\n'
        '    if not output_suffix:\n'
        '        output_suffix = _os.environ.get("ARC_OUTPUT_SUFFIX", "")',
    )

    # 2. Replace `model_name=_resolve_model_path()` (helper that walks /kaggle/input
    #    looking for qwen3_4b's config.json) with our explicit model_path arg.
    needle = "model_name=_resolve_model_path(),"
    if needle not in src:
        # Fallback: try the literal path (older versions of the notebook)
        needle_alt = 'model_name="/kaggle/input/qwen3_4b_grids15_sft139/transformers/bfloat16/1",'
        if needle_alt in src:
            src = src.replace(needle_alt, "model_name=model_path,")
            return src
        raise SystemExit("can't find model_name needle (neither helper nor literal)")
    src = src.replace(needle, "model_name=model_path,")

    # 3. Suffix the output filename so 4B and 2B don't overwrite each other.
    needle = 'with bz2.BZ2File(os.path.join(dir_outputs, subkey), "w") as f:'
    repl = 'with bz2.BZ2File(os.path.join(dir_outputs, subkey + output_suffix), "w") as f:'
    if needle not in src:
        raise SystemExit("can't find BZ2File needle")
    src = src.replace(needle, repl)

    return src


def patch_starter(src: str) -> str:
    """Modify starter.py to do TWO phases — 4B then 2B."""
    if "%%writefile starter.py" not in src:
        raise SystemExit("not the starter writefile cell")

    # Replace the entire local_worker + main with a 2-phase version.
    new_starter = """%%writefile starter.py
import os
import time
import json
import torch
import argparse
import torch.multiprocessing as mp


MODEL_4B = "/kaggle/input/qwen3_4b_grids15_sft139/transformers/bfloat16/1"
MODEL_2B = "/kaggle/input/qwen3_2b_grids15_sft141/transformers/bfloat16/1"


def local_worker(rank, queue, end_time, model_path, output_suffix):

    os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)
    torch.set_default_device("cpu")

    if rank > 0:
        # Phase-aware sentinel — different filename per phase to avoid stale collisions.
        sentinel_dir = f"/kaggle/worker_phase{output_suffix or '_4B'}"
        while not os.path.exists(f"{sentinel_dir}_{rank-1}"):
            time.sleep(5)

    from arc_solver import worker

    sentinel_dir = f"/kaggle/worker_phase{output_suffix or '_4B'}"
    with open(f"{sentinel_dir}_{rank}", "w") as f:
        f.write("Ok")

    print(f"[Rank {rank}] start phase {output_suffix or 'BASE_4B'}!", flush=True)
    worker(rank, queue, end_time, model_path=model_path, output_suffix=output_suffix)
    print(f"[Rank {rank}] done phase {output_suffix or 'BASE_4B'}!", flush=True)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--end-time", type=float, default=0.0)
    args = parser.parse_args()

    rerun_mode = os.getenv("KAGGLE_IS_COMPETITION_RERUN")

    if rerun_mode:
        test_path = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json"
    else:
        test_path = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_challenges.json"

    with open(test_path, "r") as f:
        data = json.load(f)

    tasks = []
    for key in sorted(data.keys()):
        if not rerun_mode:
            if key not in ["0934a4d8", "36a08778", "981571dc", "aa4ec2a5", "135a2760", "247ef758", "a25697e4", "fc7cae8d"]:
                continue
        tasks.append(key)

    # === Phase 1: 4B base model ===
    print(f"[c20] phase 1: 4B on {len(tasks)} tasks", flush=True)
    queue4 = mp.Manager().Queue()
    for k in tasks:
        queue4.put(k)
    for _ in range(4):
        queue4.put(None)
    mp.spawn(local_worker, args=(queue4, args.end_time, MODEL_4B, ""), nprocs=4)

    # === Phase 2: 2B base model — outputs get ".2B" suffix ===
    print(f"[c20] phase 2: 2B on {len(tasks)} tasks", flush=True)
    queue2 = mp.Manager().Queue()
    for k in tasks:
        queue2.put(k)
    for _ in range(4):
        queue2.put(None)
    mp.spawn(local_worker, args=(queue2, args.end_time, MODEL_2B, ".2B"), nprocs=4)

    print("[c20] both phases complete", flush=True)
"""
    return new_starter


def main() -> None:
    nb = json.loads(BASE_NB.read_text())

    n_patched = 0
    for c in nb["cells"]:
        if c.get("cell_type") != "code":
            continue
        src = "".join(c.get("source", []))
        if src.startswith("%%writefile arc_solver.py"):
            new = patch_arc_solver(src)
            c["source"] = new.splitlines(keepends=True)
            c["outputs"] = []
            c["execution_count"] = None
            n_patched += 1
            print("[patch] arc_solver.py — worker() takes model_path + output_suffix")
        elif src.startswith("%%writefile starter.py"):
            new = patch_starter(src)
            c["source"] = new.splitlines(keepends=True)
            c["outputs"] = []
            c["execution_count"] = None
            n_patched += 1
            print("[patch] starter.py — two-phase 4B → 2B mp.spawn")

    if n_patched != 2:
        raise SystemExit(f"expected 2 patches, applied {n_patched}")

    OUT_NB.write_text(json.dumps(nb, indent=1))
    print(f"\nwrote {OUT_NB}")

    # Build kernel-metadata.json — add 2B model_source if not already there.
    base_meta = json.loads((Path("/tmp/our_min_for_c20") / "kernel-metadata.json").read_text())
    model_sources = list(base_meta.get("model_sources", []))
    needed_2b = "sorokin/qwen3_2b_grids15_sft141/Transformers/bfloat16/1"
    if needed_2b not in model_sources:
        model_sources.append(needed_2b)

    our_meta = {
        "id": "sonphamorg/arc2026-our-c20-v1",
        "title": "arc2026-our-c20-v1",
        "code_file": "arc2026_our_c20.ipynb",
        "language": base_meta.get("language", "python"),
        "kernel_type": base_meta.get("kernel_type", "notebook"),
        "is_private": "true",
        "enable_gpu": base_meta.get("enable_gpu", True),
        "enable_tpu": base_meta.get("enable_tpu", False),
        "enable_internet": base_meta.get("enable_internet", False),
        "keywords": base_meta.get("keywords", ["gpu"]),
        "kernel_sources": base_meta.get("kernel_sources", []),
        "competition_sources": base_meta.get("competition_sources", []),
        "model_sources": model_sources,
        "docker_image": base_meta.get("docker_image", ""),
        "machine_shape": base_meta.get("machine_shape", "NvidiaL4"),
    }
    OUT_META.write_text(json.dumps(our_meta, indent=2))
    print(f"wrote {OUT_META}")
    print(f"  model_sources: {model_sources}")


if __name__ == "__main__":
    main()
