"""Re-run inference on saved per-cohort TTT checkpoints with fewer denoising steps and more views.

For each cohort of a kaggle_drm_runner output directory this builds an AIRV suite of the
cohort's own tasks with N views, evaluates the cohort's final adapted checkpoint with
`arch.diffusion_num_inference_steps=S`, and sums exact top-k query hits across cohorts.

usage: cohort_fast_inference.py RUNNER_OUTPUT_DIR SOLUTIONS_JSON LABEL STEPS VIEWS [CONFIG]
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path("/home/jcole75/arc2026/drm/DenoisingRecursionModels")
PY = "/home/jcole75/arc2026/.venv/bin/python"
WORK = Path("/media/jcole75/8T/arc2026-runs/wsp_weight_space_20261103/cohort_inference")


def final_checkpoint(cohort: Path) -> Path:
    adapt = next(cohort.glob("runs/*/adapt"))
    steps = sorted(adapt.glob("step_*"), key=lambda p: int(p.name.split("_")[1]))
    return steps[-1]


def run(runner_out, solutions, label, steps, views, config):
    sol = json.load(open(solutions))
    sol = {k.split("::")[-1]: v for k, v in sol.items()}
    env = dict(os.environ, PYTHONPATH=str(ROOT), DISABLE_COMPILE="1", WANDB_MODE="disabled",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    totals = {"queries": 0, "top1": 0, "top2": 0, "covered": 0}
    per_task = {}
    for cohort in sorted(Path(runner_out, "cohorts").glob("cohort_*")):
        ch_path = cohort / "data/airv/source/arc_submission_test_challenges.json"
        tasks = json.load(open(ch_path))
        out = WORK / label / cohort.name
        suite = WORK / "suites" / f"{Path(runner_out).parent.name}_{cohort.name}_v{views}"
        if not (suite / "test_puzzles.json").exists():
            suite.parent.mkdir(parents=True, exist_ok=True)
            sol_path = suite.parent / f"{suite.name}_solutions.json"
            json.dump({k: sol[k] for k in tasks}, open(sol_path, "w"))
            subprocess.run([PY, "-m", "dataset.build_arc_eval_suite", "--arc2-challenges", str(ch_path),
                            "--arc2-solutions", str(sol_path), "--arc2-only", "--output-dir", str(suite),
                            "--num-aug", str(views), "--seed", "20260808"],
                           cwd=ROOT, env=env, check=True, stdout=subprocess.DEVNULL)
        metrics = out / "step_0" / "metrics.json"
        if not metrics.exists():
            (WORK / label).mkdir(parents=True, exist_ok=True)
            log = open(WORK / label / f"{cohort.name}.log", "w")
            subprocess.run([PY, "-u", "evaluate_checkpoint.py", "--config-name", config,
                            "--checkpoint", str(final_checkpoint(cohort)), "--output-dir", str(out), "--step", "0",
                            "global_batch_size=96", f"data_paths=[{suite}]", f"data_paths_test=[{suite}]",
                            "eval_seed=20260808", "arch.diffusion_inference_confidence_masking=false",
                            f"arch.diffusion_num_inference_steps={steps}",
                            f"evaluators.0.pass_Ks=[1,2,5,10,{views + 1}]"],
                           cwd=ROOT, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
        diag = json.load(open(out / "step_0/evaluators/ARC/candidate_diagnostics.json"))["queries"]
        for q in diag:
            r = q["correct_rank"]
            task = q["task_name"].split("::")[-1]
            totals["queries"] += 1
            totals["top1"] += r == 1
            totals["top2"] += r is not None and r <= 2
            totals["covered"] += r is not None
            per_task.setdefault(task, []).append(r)
        print(cohort.name, {k: v for k, v in totals.items()}, flush=True)
    summary = {"label": label, "steps": steps, "views": views, **totals, "per_task_correct_rank": per_task}
    json.dump(summary, open(WORK / label / "summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_task_correct_rank"}))


if __name__ == "__main__":
    a = sys.argv[1:]
    run(a[0], a[1], a[2], int(a[3]), int(a[4]),
        a[5] if len(a) > 5 else "cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval")
