"""Run a single candidate end-to-end on the chosen eval tier.

  python3 -m arc2.bench.run_candidate <candidate_name>            # uses spec's tier
  python3 -m arc2.bench.run_candidate <candidate_name> --tier T1  # override
  python3 -m arc2.bench.run_candidate <candidate_name> --gpu 0    # which GPU

Pipeline:
  1. Load candidate spec
  2. Materialise workdir under arc2/bench/workdirs/<name>/
     - apply patches to arc2/runner/arc_solver.py → workdir/arc_solver.py
     - copy arc_loader/arc_decoder/starter from arc2/runner/
     - copy a thin local_starter that imports from this workdir
  3. Run the local_starter on the tier's task list
  4. Score outputs vs ground truth, write results JSON to
     arc2/bench/results/<name>/<tier>.json
  5. Print paired-comparison vs current champion (arc2/runner/ outputs)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ARC2_ROOT = Path(__file__).resolve().parent.parent
RUNNER = ARC2_ROOT / "runner"
BENCH = ARC2_ROOT / "bench"
EVAL = ARC2_ROOT / "data" / "_kaggle_input" / "arc-prize-2025" / "arc-agi_evaluation_challenges.json"
SOL = ARC2_ROOT / "data" / "_kaggle_input" / "arc-prize-2025" / "arc-agi_evaluation_solutions.json"

# Champion outputs to compare against (the 32.48 % vanilla NVARC fork run).
CHAMPION_OUT = ARC2_ROOT / "data" / "_kaggle_inference_outputs"


def _materialise_workdir(spec) -> Path:
    workdir = BENCH / "workdirs" / spec.name
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)

    # arc_solver — patched
    base = (RUNNER / "arc_solver.py").read_text()
    patched = spec.apply(base)
    (workdir / "arc_solver.py").write_text(patched)

    # arc_loader / arc_decoder / starter — verbatim
    for f in ("arc_loader.py", "arc_decoder.py", "starter.py"):
        shutil.copy(RUNNER / f, workdir / f)

    # Output dir for this candidate's predictions
    outdir = ARC2_ROOT / "data" / f"_bench_{spec.name}"
    outdir.mkdir(parents=True, exist_ok=True)

    # Repoint dir_outputs in the patched arc_solver.py to per-candidate dir
    sv = workdir / "arc_solver.py"
    sv_text = sv.read_text()
    sv_text = sv_text.replace(
        '"/home/son/GitHub/autoresearch-arena/arc2/data/_kaggle_inference_outputs"',
        f'"{outdir}"',
    )
    sv.write_text(sv_text)

    return workdir


def _run_starter(workdir: Path, tier_tasks: list[str], wall_seconds: int, gpu: int) -> int:
    """Spawn a subprocess that imports from workdir and runs starter on tier_tasks."""
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["OMP_NUM_THREADS"] = "12"

    driver = workdir / "_driver.py"
    driver.write_text(f"""
import sys, time, queue
from pathlib import Path
sys.path.insert(0, {repr(str(workdir))})

from arc_solver import worker

q = queue.Queue()
for t in {tier_tasks!r}:
    q.put(t)
q.put(None)

Path("/tmp/arc2_worker0").write_text("Ok")

end_time = time.time() + {wall_seconds}
print(f"[bench] worker start, end_time = {{time.ctime(end_time)}}", flush=True)
t0 = time.time()
worker(0, q, end_time)
print(f"[bench] worker done in {{time.time() - t0:.1f}}s", flush=True)
""")

    cmd = ["/home/son/anaconda3/envs/arc2/bin/python", str(driver)]
    return subprocess.call(cmd, env=env)


def _score(spec, tier_tasks: list[str]) -> dict:
    """Compute paired score on tier_tasks: candidate vs champion."""
    sys.path.insert(0, str(RUNNER))
    from arc_loader import ArcDataset
    from arc_decoder import ArcDecoder, score_kgmon

    dataset = ArcDataset.from_file(str(EVAL)).load_replies(str(SOL))
    split = dataset.split_multi_replies()

    def score_dir(out_dir: Path) -> tuple[int, int, set]:
        if not out_dir.exists() or not any(out_dir.iterdir()):
            return 0, 0, set()
        dec = ArcDecoder(split, n_guesses=2)
        dec.load_decoded_results(str(out_dir))
        bk = set(dec.decoded_results.keys())
        tids = sorted({k.split("_")[0] for k in bk})
        # restrict to tier overlap
        tids = [t for t in tids if t in set(tier_tasks)]
        if not tids:
            return 0, 0, set()
        # filter decoded_results too
        dec.decoded_results = {k: v for k, v in dec.decoded_results.items() if k.split("_")[0] in set(tids)}
        res = dec.run_selection_algo(selection_algorithm=score_kgmon)
        sub = dataset.get_submission(res)
        correct = total = 0
        correct_tasks = set()
        for t in tids:
            for i, true_g in enumerate(dataset.replies[t]):
                total += 1
                if any(sub[t][i][k] == true_g for k in ("attempt_1", "attempt_2")):
                    correct += 1
                    correct_tasks.add((t, i))
        return correct, total, correct_tasks

    cand_dir = ARC2_ROOT / "data" / f"_bench_{spec.name}"
    cand_correct, cand_total, cand_set = score_dir(cand_dir)
    champ_correct, champ_total, champ_set = score_dir(CHAMPION_OUT)

    # Paired comparison: only compare on inputs both have predictions for.
    paired_inputs = set()
    paired_cand = paired_champ = 0
    if cand_total and champ_total:
        # Use intersection of (task, test_input_index) pairs.
        cand_keys = {(t, i) for t in tier_tasks for i in range(len(dataset.replies.get(t, [])))}
        # Strict: only count tasks both produced ANY output for
        cand_tasks = {p.name.split("_")[0].split(".")[0] for p in (ARC2_ROOT / "data" / f"_bench_{spec.name}").iterdir()}
        champ_tasks = {f.split("_")[0] for f in os.listdir(CHAMPION_OUT)} if CHAMPION_OUT.exists() else set()
        shared = cand_tasks & champ_tasks
        for t in shared:
            for i in range(len(dataset.replies.get(t, []))):
                paired_inputs.add((t, i))
        paired_cand = sum(1 for k in paired_inputs if k in cand_set)
        paired_champ = sum(1 for k in paired_inputs if k in champ_set)

    return {
        "candidate": spec.name,
        "cand_correct": cand_correct,
        "cand_total": cand_total,
        "cand_pct": (cand_correct / cand_total * 100) if cand_total else 0.0,
        "champ_correct": champ_correct,
        "champ_total": champ_total,
        "champ_pct": (champ_correct / champ_total * 100) if champ_total else 0.0,
        "paired_n": len(paired_inputs),
        "paired_cand": paired_cand,
        "paired_champ": paired_champ,
        "paired_delta_pp": ((paired_cand - paired_champ) / max(1, len(paired_inputs))) * 100,
    }


def main() -> None:
    from arc2.bench.candidate_spec import load
    from arc2.bench.eval_sets import get_tier

    ap = argparse.ArgumentParser()
    ap.add_argument("candidate")
    ap.add_argument("--tier", default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--wall", type=int, default=12 * 3600)
    ap.add_argument("--score-only", action="store_true",
                    help="Skip TTT — just score whatever's in _bench_<name>/")
    args = ap.parse_args()

    spec = load(args.candidate)
    tier_name = args.tier or spec.eval_tier
    tier_tasks = get_tier(tier_name)

    print(f"[bench] candidate: {spec.name}")
    print(f"[bench] description: {spec.description}")
    print(f"[bench] tier: {tier_name} ({len(tier_tasks)} tasks)")
    print(f"[bench] hardware: {spec.hardware} (gpu={args.gpu})")

    if not args.score_only:
        workdir = _materialise_workdir(spec)
        print(f"[bench] workdir: {workdir}")
        t0 = time.time()
        rc = _run_starter(workdir, tier_tasks, args.wall, args.gpu)
        wall = time.time() - t0
        print(f"[bench] starter rc={rc}, wall={wall:.1f}s")
        if rc != 0:
            print(f"[bench] FAILED — starter returned {rc}")
            return

    result = _score(spec, tier_tasks)
    result["tier"] = tier_name
    result["hypothesis"] = spec.hypothesis
    result["expected_gain_pp"] = spec.expected_gain_pp

    out_path = BENCH / "results" / spec.name / f"{tier_name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))

    print()
    print(f"=== RESULT ===")
    print(f"candidate       : {result['cand_correct']}/{result['cand_total']} = {result['cand_pct']:.2f}%")
    print(f"champion        : {result['champ_correct']}/{result['champ_total']} = {result['champ_pct']:.2f}%")
    print(f"paired (n={result['paired_n']}): cand {result['paired_cand']} vs champ {result['paired_champ']}  → Δ = {result['paired_delta_pp']:+.2f}pp")
    print(f"saved → {out_path}")


if __name__ == "__main__":
    main()
