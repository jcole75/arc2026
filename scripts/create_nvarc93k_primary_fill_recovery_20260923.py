#!/usr/bin/env python3
"""Build a local recovery candidate; never upload or start a GPU job."""
from __future__ import annotations

import hashlib
import json

import create_nvarc93k_primary_fill_hardened_20260922 as previous

OUTPUT = previous.base.ROOT / "notebooks/nvarc93k-primary-fill-recovery-20260923.ipynb"

SCHEDULER = '''def write_phase_receipt(receipt):
    path = Path("dual_lr_phase_receipt.json")
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True))
    os.replace(tmp, path)


def eligibility_rows(keys, challenge_data, predicted_rows):
    # Coverage is the presence of a valid decoded prediction, never correctness.
    return {
        key: [f"{key}_{i}" for i in range(len(challenge_data[key]["test"]))
              if f"{key}_{i}" not in predicted_rows]
        for key in keys
    }


def predicted_rows(arm):
    from arc_decoder import ArcDecoder
    decoder = ArcDecoder(None, n_guesses=2)
    decoder.load_decoded_results(str(Path(CFG.OUTPUT_DIR) / arm))
    return {key for key, samples in decoder.decoded_results.items() if samples}


def public_probe_plan(keys, challenge_data):
    if not getattr(CFG, "PUBLIC_EXERCISE_FILL", False) or CFG.is_rerun():
        return {"enabled": False}
    # Deterministic choices from visible structure and queue order, never labels.
    deferred = []
    multi = next((k for k in keys if len(challenge_data[k]["test"]) > 1), None)
    single = next((k for k in keys if len(challenge_data[k]["test"]) == 1), None)
    if multi is not None:
        deferred.append(f"{multi}_{len(challenge_data[multi]['test']) - 1}")
    if single is not None:
        deferred.append(f"{single}_0")
    all_rows = [f"{key}_{i}" for key in keys for i in range(len(challenge_data[key]["test"]))]
    primary_rows = [key for key in all_rows if key not in deferred]
    if not deferred or not primary_rows:
        raise RuntimeError("Public recovery probe needs both primary and deferred test rows")
    primary_keys = [key for key in keys if any(row.rsplit("_", 1)[0] == key for row in primary_rows)]
    return {"enabled": True, "selection": "visible structure and queue order only",
            "deferred_rows": deferred, "primary_rows": primary_rows,
            "primary_task_keys": primary_keys}


def save_public_primary_snapshot():
    from arc_loader import ArcDataset
    from make_submission import selected_submission
    data = ArcDataset.from_file(CFG.challenges_path())
    submission, keys = selected_submission(data, "lr5e5")
    rows = {}
    for key in keys:
        task_id, index = key.rsplit("_", 1)
        rows[key] = submission[task_id][int(index)]
    path = Path("public_primary_answers_before_fill.json")
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"rows": rows}, indent=2))
    os.replace(tmp, path)


def main(end_time: float):
    CFG.apply_runtime_environment()
    os.makedirs(CFG.OUTPUT_DIR, exist_ok=True)
    keys = keys_to_run()
    with open(CFG.challenges_path()) as handle:
        challenge_data = json.load(handle)
    probe = public_probe_plan(keys, challenge_data)
    receipt = {
        "policy": "missing_predictions_only; retain both primary answers",
        "started_at": time.time(), "end_time": end_time,
        "task_count": len(keys),
        "test_output_count": sum(len(challenge_data[k]["test"]) for k in keys),
        "phases": [],
        "public_validation": probe,
    }
    print(CFG.augmentation_summary())
    print(f"Queued {len(keys)} tasks; TTT_GROUP_SIZE={CFG.TTT_GROUP_SIZE}")
    write_phase_receipt(receipt)
    manager = mp.Manager()

    def run_phase(arm, learning_rate, phase_keys, target_base_keys=None, phase_end_time=None):
        phase_deadline = min(end_time, phase_end_time) if phase_end_time is not None else end_time
        phase = {
            "arm": arm, "learning_rate": learning_rate, "task_keys": list(phase_keys),
            "target_test_rows": target_base_keys, "started_at": time.time(),
            "seconds_remaining_at_start": max(0.0, phase_deadline - time.time()),
            "end_time": phase_deadline,
        }
        receipt["phases"].append(phase)
        if not phase_keys:
            phase["status"] = "skipped_no_missing_predictions"
            write_phase_receipt(receipt)
            print(f"Skipping {arm}: no eligible tasks")
            return
        if time.time() + CFG.MIN_SECONDS_TO_START_GROUP >= phase_deadline:
            phase["status"] = "skipped_budget"
            write_phase_receipt(receipt)
            print(f"Skipping {arm}: insufficient global time remains")
            return
        phase["status"] = "running"
        write_phase_receipt(receipt)
        try:
            queue = manager.Queue()
            for group in chunked(phase_keys, CFG.TTT_GROUP_SIZE):
                queue.put(group)
            for _ in range(CFG.NUM_GPUS):
                queue.put(None)
            clear_worker_flags(CFG.NUM_GPUS)
            print(f"Starting {arm} on all {CFG.NUM_GPUS} GPUs at LR={learning_rate}")
            mp.spawn(local_worker,
                     args=(queue, phase_deadline, arm, learning_rate, target_base_keys),
                     nprocs=CFG.NUM_GPUS, join=True)
            phase["status"] = "workers_returned"
        except Exception as exc:
            # spawn has joined/terminated sibling processes before raising.
            # Keep their committed predictions and still try the missing rows.
            phase["status"] = "worker_failure"
            phase["error"] = f"{type(exc).__name__}: {exc}"
            print(f"{arm} worker failure; preserving outputs and continuing recovery: {exc}")
        finally:
            phase["finished_at"] = time.time()
            write_phase_receipt(receipt)

    try:
        if probe["enabled"]:
            primary_end = end_time - CFG.PUBLIC_FILL_RESERVE_SECONDS
            print("PUBLIC RECOVERY PROBE:", json.dumps(probe, sort_keys=True))
            run_phase("lr5e5", "5e-5", probe["primary_task_keys"], probe["primary_rows"], primary_end)
            save_public_primary_snapshot()
        else:
            run_phase("lr5e5", "5e-5", keys)
        missing = eligibility_rows(keys, challenge_data, predicted_rows("lr5e5"))
        missing_keys = [key for key in keys if missing[key]]
        target_rows = [row for key in missing_keys for row in missing[key]]
        receipt["after_primary"] = {
            "missing_rows_by_task": missing,
            "eligible_tasks": len(missing_keys), "missing_outputs": len(target_rows),
            "seconds_remaining": max(0.0, end_time - time.time()),
        }
        write_phase_receipt(receipt)
        print(f"Lower-LR eligibility: {len(missing_keys)}/{len(keys)} tasks, "
              f"{len(target_rows)} missing predictions; existing guesses need not be correct")
        run_phase("lr2e5", "2e-5", missing_keys, target_rows)
        all_rows = predicted_rows("lr5e5") | predicted_rows("lr2e5")
        final_missing = eligibility_rows(keys, challenge_data, all_rows)
        receipt["after_fill"] = {
            "missing_rows_by_task": final_missing,
            "missing_outputs": sum(len(v) for v in final_missing.values()),
        }
    finally:
        receipt["finished_at"] = time.time()
        receipt["seconds_unused"] = max(0.0, end_time - time.time())
        write_phase_receipt(receipt)
        manager.shutdown()


'''


def build_notebook():
    notebook = previous.build_notebook()
    cells = {}
    for cell in notebook["cells"]:
        source = previous.base._text(cell)
        if source.startswith("%%writefile "):
            cells[source.splitlines()[0].split()[1]] = cell

    def get(name):
        return previous.base._text(cells[name]).split("\n", 1)[1]

    def put(name, source):
        compile(source, name, "exec")
        previous.base._set_text(cells[name], f"%%writefile {name}\n" + source)

    settings = get("settings.py")
    settings = previous.replace(settings, "PUBLIC_FINALIZE_SECONDS = 2 * 60\n", '''PUBLIC_FINALIZE_SECONDS = 2 * 60
# Public-only control-flow validation; the hidden branch ignores both settings.
PUBLIC_EXERCISE_FILL = True
PUBLIC_FILL_RESERVE_SECONDS = 12 * 60
''')
    put("settings.py", settings)

    starter = get("starter.py")
    starter = previous.replace(starter,
        "def local_worker(rank, queue, end_time, arm, learning_rate):",
        "def local_worker(rank, queue, end_time, arm, learning_rate, target_base_keys=None):")
    starter = previous.replace(starter,
        '    CFG.OUTPUT_DIR = os.path.join(CFG.OUTPUT_DIR, arm)\n',
        '''    CFG.OUTPUT_DIR = os.path.join(CFG.OUTPUT_DIR, arm)
    CFG.INFERENCE_TARGET_BASE_KEYS = None if target_base_keys is None else frozenset(target_base_keys)
''')
    start = starter.index("def main(end_time: float):")
    end = starter.index('if __name__ == "__main__":', start)
    starter = starter[:start] + SCHEDULER + starter[end:]
    put("starter.py", starter)

    solver = get("arc_solver.py")
    solver = previous.replace(solver,
        "def process_group(rank, group_keys, arc_test_set, model, tokenizer, default_weights, collator, formatter, max_new_tokens, max_score, end_time):",
        '''def inference_rows(group_ds):
    split = group_ds.split_multi_replies()
    wanted = getattr(CFG, "INFERENCE_TARGET_BASE_KEYS", None)
    if wanted is not None:
        # Filter after splitting, preserving original test-row indices.
        split = split.change_keys([key for key in split.keys if key in wanted])
    return split


def process_group(rank, group_keys, arc_test_set, model, tokenizer, default_weights, collator, formatter, max_new_tokens, max_score, end_time):''')
    solver = previous.replace(solver,
        "        puzzle_ds_multi = group_ds.split_multi_replies()\n",
        "        puzzle_ds_multi = inference_rows(group_ds)\n")
    put("arc_solver.py", solver)

    run_all = get("run_all.py")
    run_all = previous.replace(run_all, "import os\n", "import os\nimport json\n")
    run_all = previous.replace(run_all, "    end_time = CFG.compute_end_time()\n", '''    end_time = CFG.compute_end_time()
    runtime_receipt = {"started_at": time.time(), "end_time": end_time,
                       "starter_exit_code": None, "errors": []}
''')
    run_all = previous.replace(run_all, "        result_code = process.wait()\n", '''        result_code = process.wait()
        runtime_receipt["starter_exit_code"] = result_code
        if result_code:
            runtime_receipt["errors"].append(f"starter.py exited with code {result_code}")
''')
    run_all = previous.replace(run_all, "    except Exception:\n        traceback.print_exc()\n", '''    except Exception as exc:
        runtime_receipt["errors"].append(f"coordinator: {type(exc).__name__}: {exc}")
        traceback.print_exc()
''')
    run_all = previous.replace(run_all, "        except Exception:\n            traceback.print_exc()\n", '''        except Exception as exc:
            runtime_receipt["errors"].append(f"final merge: {type(exc).__name__}: {exc}")
            traceback.print_exc()
        if os.path.isfile("dual_lr_phase_receipt.json"):
            with open("dual_lr_phase_receipt.json") as handle:
                phases = json.load(handle)
            for phase in phases.get("phases", []):
                if phase.get("status") == "worker_failure":
                    runtime_receipt["errors"].append(f"{phase['arm']}: {phase.get('error')}")
        runtime_receipt["finished_at"] = time.time()
        runtime_receipt["status"] = "degraded" if runtime_receipt["errors"] else "finished"
        with open("dual_lr_runtime_receipt.json.tmp", "w") as handle:
            json.dump(runtime_receipt, handle, indent=2, sort_keys=True)
        os.replace("dual_lr_runtime_receipt.json.tmp", "dual_lr_runtime_receipt.json")
        print("NVARC runtime status:", json.dumps(runtime_receipt, sort_keys=True))
    # Public acceptance must surface crashes. Hidden reruns retain the partial
    # submission; final notebook validation still rejects missing/invalid output.
    return 1 if runtime_receipt["errors"] and not CFG.is_rerun() else 0
''')
    run_all = previous.replace(run_all, 'if __name__ == "__main__":\n    main()\n',
                               'if __name__ == "__main__":\n    sys.exit(main())\n')
    put("run_all.py", run_all)

    merger = get("make_submission.py")
    merger = previous.replace(merger, "        distinct_slots = 0\n", "        distinct_slots = 0\n        row_sources = {}\n")
    merger = previous.replace(merger, '                base_key = f"{task_id}_{index}"\n', '''                base_key = f"{task_id}_{index}"
                row_sources[base_key] = "lr5e5" if base_key in high_keys else "lr2e5" if base_key in low_keys else "placeholder"
''')
    merger = previous.replace(merger, '            "distinct_attempt_pairs": distinct_slots,\n', '            "distinct_attempt_pairs": distinct_slots,\n            "row_sources": row_sources,\n')
    put("make_submission.py", merger)

    report_source = (previous.base.ROOT / "scripts/nvarc_public_report.py").read_text()
    compile(report_source, "public_report.py", "exec")
    report_cell = {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": []}
    previous.base._set_text(report_cell, "%%writefile public_report.py\n" + report_source)
    entrypoint_index = next(i for i, cell in enumerate(notebook["cells"])
                           if 'result = subprocess.run([sys.executable, "run_all.py"]' in previous.base._text(cell))
    entrypoint = notebook["cells"][entrypoint_index]
    source = previous.base._text(entrypoint)
    source = previous.replace(source, 'print("run_all.py return code:", result.returncode)\n', '''print("run_all.py return code:", result.returncode)
from public_report import main as report_public_results
report_public_results()
''')
    previous.base._set_text(entrypoint, source)
    notebook["cells"].insert(entrypoint_index, report_cell)

    previous.base._set_text(notebook["cells"][0], previous.base._text(notebook["cells"][0]) + '''

Recovery changes (2026-09-23; local candidate, GPU validation pending): a primary
worker failure no longer prevents the missing-answer phase from starting.
Lower LR decodes only missing test rows, retaining their original indices;
it still trains on the task's training pairs and never replaces existing primary
predictions. Phase receipts record eligibility, skipped-phase reasons, remaining
time and failures. Public validation reports infrastructure failures explicitly;
hidden reruns preserve partial submissions and record degraded status.
This remains missing-answer recovery, not an unconditional second LR pass.

Public validation now exercises both phases: one entire single-test task and
the last row of one multi-test task are deliberately deferred from primary.
The choices use visible structure and queue order, not answers. Twelve minutes
are reserved for recovery within the existing 30-minute public limit. The final
report checks lower-LR admission and output provenance, confirms that primary
answers were preserved, and prints top-1/top-2 exact-match scores when public
solutions are available. Scores are for this small diagnostic panel. Hidden
competition reruns disable the probe and scoring before any labels are opened.
''')
    notebook["metadata"]["arc2026_recovery_audit"] = {
        "date": "2026-09-23", "reference_submission": 56479620,
        "reference_version": 4, "reference_public_score": 28.89,
        "status": "local_candidate_gpu_validation_pending",
        "eligibility_policy": "missing_predictions_only",
        "public_recovery_probe": "whole single-test task plus last multi-test row; label-free selection",
    }
    return notebook


def main():
    notebook = build_notebook()
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = previous.base._text(cell)
        if source.startswith("%%writefile "):
            source = source.split("\n", 1)[1]
        compile(source, "notebook-cell", "exec")
    payload = json.dumps(notebook, indent=1) + "\n"
    OUTPUT.write_text(payload)
    print(json.dumps({"output": str(OUTPUT), "sha256": hashlib.sha256(payload.encode()).hexdigest()}))


if __name__ == "__main__":
    main()
