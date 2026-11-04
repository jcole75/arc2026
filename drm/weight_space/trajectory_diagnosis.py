"""Diagnose DRM denoising trajectories: is the answer found and then lost?

Reads trajectories/all.json from an eval run (eval_trajectory_mode=all) and
reports, per view and per query, whether the gold grid was produced at any of
the 16 denoising steps versus at the final step. Tasks are split into dev/test
halves by a hash of the task id so that edits chosen on dev can be confirmed
on test.
"""
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path


def split_of(task_id: str) -> str:
    return "dev" if int(hashlib.sha256(task_id.encode()).hexdigest(), 16) % 2 == 0 else "test"


def main(run_dir, data_dir):
    run_dir, data_dir = Path(run_dir), Path(data_dir)
    names = json.load(open(data_dir / "identifiers.json"))
    traj = json.load(open(next(run_dir.glob("step_*/trajectories/all.json"))))["trajectories"]
    # A view's identifier names the task and augmentation; queries of one task share it,
    # so counts are aggregated per task.
    tasks = defaultdict(lambda: {"final": 0, "any": 0, "lost": 0, "views": 0})
    step_correct = defaultdict(int)
    for t in traj:
        task = names[int(t["puzzle_identifier"])].split("|||")[0].split("::")[-1]
        v = tasks[task]
        v["views"] += 1
        v["final"] += t["is_final_correct"]
        v["any"] += t["is_any_step_correct"]
        v["lost"] += t["is_any_step_correct"] and not t["is_final_correct"]
        for s in t["correct_steps"]:
            step_correct[s] += 1
    print(f"views={sum(v['views'] for v in tasks.values())} "
          f"final_correct={sum(v['final'] for v in tasks.values())} "
          f"any_step_correct={sum(v['any'] for v in tasks.values())} "
          f"lost={sum(v['lost'] for v in tasks.values())}")
    print("views correct at each step:", [step_correct[s] for s in range(1, 17)])
    for split in ("dev", "test"):
        ts = {k: v for k, v in tasks.items() if split_of(k) == split}
        print(f"{split}: tasks={len(ts)} with_final_view={sum(v['final'] > 0 for v in ts.values())} "
              f"with_any_step_view={sum(v['any'] > 0 for v in ts.values())} "
              f"lost_views={sum(v['lost'] for v in ts.values())}")
    print("tasks where views lose a found answer:")
    for k, v in sorted(tasks.items(), key=lambda kv: -kv[1]["lost"]):
        if v["lost"]:
            print(f"  {k} [{split_of(k)}] views={v['views']} final={v['final']} any={v['any']} lost={v['lost']}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
