#!/usr/bin/env python3
"""Read-only SSH snapshot and deterministic selection of failed TRAINING tasks."""
import argparse
import json
import shlex
import subprocess
from pathlib import Path

from common import ROOT, SCHEMA, digest, file_hash, now, write_json

RUN = "/lambda/nfs/east-3/arc2026-drm/runs/rft_traces_arc2train_xhigh_a1_gh200_20261005"


def fetch(host, run):
    # Remote script only reads the named run. No remote file or schedule mutation.
    script = '''import hashlib,json
from pathlib import Path
p=Path(RUN_PATH)
raw={name:(p/name).read_bytes() for name in ("records.jsonl","submission.json")}
records=[json.loads(x) for x in raw["records.jsonl"].decode().splitlines() if x]
hashes={}
for r in records:
    name=f'{r["task"]}_{r["test_index"]}_a{r["attempt"]}.json.gz'
    f=p/"traces"/name
    hashes[name]=hashlib.sha256(f.read_bytes()).hexdigest() if f.is_file() else None
print(json.dumps({"run":str(p),"records":records,"submission":json.loads(raw["submission.json"]),
 "sha256":{k:hashlib.sha256(v).hexdigest() for k,v in raw.items()},"trace_sha256":hashes}))
'''.replace("RUN_PATH", repr(run))
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, "python3 -"]
    result = subprocess.run(command, input=script, capture_output=True, text=True, timeout=120, check=True)
    value = json.loads(result.stdout)
    value["ssh_host"] = host
    value["command"] = shlex.join(command)
    return value


def select(snapshot, challenges, solutions, eval_ids, count=50, seed=20261010):
    if set(challenges) & set(eval_ids):
        raise ValueError("Training/evaluation task-ID overlap")
    seen, wrong, correct, source_errors = set(), {}, 0, []
    for rec in snapshot["records"]:
        tid, index = rec["task"], rec["test_index"]
        if rec["attempt"] != 1 or (tid, index) in seen:
            raise ValueError("Source must contain unique first attempts")
        seen.add((tid, index))
        if tid not in challenges or tid not in solutions or tid in eval_ids:
            raise ValueError("Non-training source task: " + tid)
        if not (0 <= index < len(challenges[tid]["test"]) == len(solutions[tid])):
            raise ValueError("Source test-index/solution mismatch")
        if rec.get("error") or rec.get("finish") != "stop":
            source_errors.append({"task": tid, "test_index": index, "error": rec.get("error"),
                                  "finish": rec.get("finish")})
            continue  # Only completed model responses are eligible failures.
        predicted = snapshot["submission"][tid][index]["attempt_1"]
        if predicted == solutions[tid][index]:
            correct += 1
        else:
            wrong.setdefault(tid, []).append(index)
    # Hash ranking, frozen before teacher calls; no difficulty/teacher-score selection.
    ranked = sorted(wrong, key=lambda tid: (digest({"seed": seed, "task": tid}), tid))
    if len(ranked) < count:
        raise ValueError("Not enough failed training tasks")
    return ranked[:count], wrong, {"first_attempt_outputs": len(seen), "correct_outputs": correct,
                                   "source_errors_excluded": source_errors,
                                   "completed_outputs": len(seen) - len(source_errors),
                                   "wrong_outputs": len(seen) - len(source_errors) - correct, "failed_tasks": len(wrong),
                                   "failed_ids_sha256": digest(sorted(wrong))}


def expansion_ids(ranked, pilot_ids, count):
    """Take every remaining eligible task, preserving the pilot's frozen ranking."""
    if len(pilot_ids) != 50 or ranked[:50] != pilot_ids or len(set(ranked)) != len(ranked):
        raise ValueError("Pilot must be the original 50-task prefix of the eligible ranking")
    remaining = ranked[50:]
    if count != len(remaining) or count != 112:
        raise ValueError("C5b must select all 112 remaining eligible tasks")
    return remaining


def verified_pilot(path):
    path = Path(path).resolve()
    complete = json.loads((path / "COMPLETE.json").read_text())
    if complete["status"] != "complete":
        raise ValueError("Expansion requires a completed verified pilot")
    for name, expected in complete["artifacts_sha256"].items():
        if file_hash(path / name) != expected:
            raise ValueError("Pilot completion hash mismatch: " + name)
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["summary"]["verified_targets"] < 20:
        raise ValueError("Pilot expansion gate did not pass")
    if not json.loads((path / "host/standalone_audit20.json").read_text())["passed"]:
        raise ValueError("Pilot standalone audit did not pass")
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ssh-host", default="ubuntu@192.222.56.189")
    ap.add_argument("--source-run", default=RUN)
    ap.add_argument("--snapshot", help="Use an already saved read-only snapshot")
    ap.add_argument("--pilot", help="Completed pilot50 directory; selects its entire 112-task complement")
    ap.add_argument("--count", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261010)
    args = ap.parse_args()
    if not args.pilot and args.count != 50:
        raise SystemExit("C5 pilot selection is fixed at 50; expansion requires a verified pilot gate")
    pilot = verified_pilot(args.pilot) if args.pilot else None
    out = Path(args.out)
    if (out / "manifest.json").exists() or (out / "GENERATION_COMPLETE.json").exists():
        raise SystemExit("Refusing to replace a frozen panel")
    out.mkdir(parents=True, exist_ok=True)
    host = out / "host"
    host.mkdir(exist_ok=True)
    snapshot = json.loads(Path(args.snapshot).read_text()) if args.snapshot else fetch(args.ssh_host, args.source_run)
    write_json(host / "source_snapshot.json", snapshot)
    paths = {"challenges": ROOT / "data/arc-agi-2_training_challenges.json",
             "solutions": ROOT / "data/arc-agi-2_training_solutions.json",
             "eval_challenges": ROOT / "data/arc-agi-2_evaluation_challenges.json"}
    challenges, solutions = [json.loads(paths[k].read_text()) for k in ("challenges", "solutions")]
    eval_ids = set(json.loads(paths["eval_challenges"].read_text()))  # No eval solution file is opened.
    ids, wrong, stats = select(snapshot, challenges, solutions, eval_ids, args.count, args.seed)
    if pilot:
        if (pilot["selection"]["seed"] != args.seed or pilot["source_snapshot_sha256"] != file_hash(host / "source_snapshot.json")
                or pilot["dataset_sha256"] != {k: file_hash(v) for k, v in paths.items()}
                or pilot["source_stats"] != stats):
            raise SystemExit("Expansion source, dataset, seed, or eligibility differs from the frozen pilot")
        ranked, _, _ = select(snapshot, challenges, solutions, eval_ids, len(wrong), args.seed)
        ids = expansion_ids(ranked, pilot["task_ids"], args.count)
    tasks = {tid: challenges[tid] for tid in ids}
    if (out / "panel.json").exists():
        partial = json.loads((out / "panel.json").read_text())
        if partial["task_ids"] != ids or partial["tasks_sha256"] != digest(tasks):
            raise SystemExit("Partial preparation has a different panel; refusing to replace it")
    if any("output" in pair for task in tasks.values() for pair in task["test"]):
        raise SystemExit("Test labels must not occur in panel.json")
    panel = {"schema": SCHEMA, "split": "training", "created_ct": now(), "task_ids": ids,
             "task_ids_sha256": digest(ids), "tasks_sha256": digest(tasks), "tasks": tasks}
    write_json(out / "panel.json", panel)
    write_json(host / "solutions.json", {tid: solutions[tid] for tid in ids})
    write_json(host / "excluded_eval_ids.json", sorted(eval_ids))
    write_json(host / "failed_task_ids.json", sorted(wrong))
    per_task = []
    for tid in ids:
        traces = {str(i): snapshot["trace_sha256"][f"{tid}_{i}_a1.json.gz"] for i in wrong[tid]}
        if any(h is None for h in traces.values()):
            raise SystemExit("Completed-response failure is missing its source trace: " + tid)
        record_hashes = {str(i): digest(next(r for r in snapshot["records"]
                                           if r["task"] == tid and r["test_index"] == i)) for i in wrong[tid]}
        prediction_hashes = {str(i): digest(snapshot["submission"][tid][i]["attempt_1"]) for i in wrong[tid]}
        per_task.append({"task_id": tid, "split": "training", "challenge_sha256": digest(tasks[tid]),
                         "solution_sha256": digest(solutions[tid]), "failed_student_test_indices": wrong[tid],
                         "failed_trace_sha256": traces, "failed_source_record_sha256": record_hashes,
                         "failed_student_prediction_sha256": prediction_hashes,
                         "missing_failed_trace_indices": [int(i) for i, h in traces.items() if h is None],
                         "training_pairs": len(tasks[tid]["train"]),
                         "test_outputs": len(tasks[tid]["test"]), "status": "selected"})
    manifest = {"schema": SCHEMA, "created_ct": now(), "split": "training", "selection_count": len(ids),
                "selection": {"method": "ascending SHA256 of canonical {seed,task}", "seed": args.seed},
                "task_ids": ids, "task_ids_sha256": digest(ids), "tasks_sha256": panel["tasks_sha256"],
                "panel_file_sha256": file_hash(out / "panel.json"), "source_stats": stats,
                "dataset_sha256": {k: file_hash(v) for k, v in paths.items()},
                "eval120_exclusion": {"count": len(eval_ids), "ids_sha256": digest(sorted(eval_ids)),
                                      "intersection": [], "evaluation_solutions_opened": False},
                "source": {k: snapshot[k] for k in ("run", "ssh_host", "command", "sha256")},
                "source_snapshot_sha256": file_hash(host / "source_snapshot.json"),
                "selected_solutions_file_sha256": file_hash(host / "solutions.json"),
                "per_task": per_task}
    if pilot:
        manifest["expansion"] = {"pilot_directory": str(Path(args.pilot).resolve()),
                                 "pilot_manifest_sha256": file_hash(Path(args.pilot) / "manifest.json"),
                                 "pilot_verified_targets_sha256": file_hash(Path(args.pilot) / "verified_targets.jsonl"),
                                 "pilot_task_ids_sha256": pilot["task_ids_sha256"],
                                 "pilot_verified_targets": pilot["summary"]["verified_targets"],
                                 "remaining_count": len(ids), "pilot_intersection": []}
    write_json(out / "manifest.json", manifest)
    print(json.dumps({"selected": len(ids), **stats, "panel_sha256": manifest["panel_file_sha256"],
                      "test_outputs": sum(t["test_outputs"] for t in per_task)}), flush=True)


if __name__ == "__main__":
    main()
