"""27B-only notebook templates; solver and serving sources still come from the frozen base."""

from __future__ import annotations

import ast


DIRECT_SETTING_KEYS = (
    "no_nvarc", "model_dataset", "wheel_dataset", "runtime_dataset", "model_config_sha256",
    "wheel_manifest_sha256", "wheel_lock_sha256", "wheel_format", "hidden_max_seconds",
    "visible_max_seconds", "hidden_archive_reserve_seconds", "visible_archive_reserve_seconds",
    "served_model_name", "server_port", "tensor_parallel_size", "server_context_tokens",
    "max_num_seqs", "max_batched_tokens", "mtp_tokens", "skip_trtllm_artifact_probe",
    "kv_cache_bytes", "server_extra_args", "prefix_caching", "fallback_stage", "kv_cache_dtype",
    "direct_max_tokens", "direct_visible_max_tokens", "direct_attempts", "direct_concurrency",
    "direct_reasoning_effort", "direct_visible_reasoning_effort", "direct_launch_reserve_seconds",
    "direct_stream_tokens_per_second", "direct_min_useful_tokens", "direct_slot_policy",
    "direct_chain_tests", "direct_second_guess",
    "server_env", "direct_follow_up", "preload_weights",
    "direct_task_order",
    "llm", "adapter_dataset", "adapter_rank", "adapter_config_sha256", "adapter_weight_bytes",
    "fp8_index_sha256", "fp8_weight_bytes", "base_served_model_name", "speed_canary",
)
DIRECT_FILES = {"scripts/direct_arm.py", "scripts/arcprize_system_prompt.txt"}


EARLY_HELPERS = r'''
def _atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")
    os.replace(temporary, path)


def _empty_submission(challenges):
    return {task_id: [{"attempt_1": [[0]], "attempt_2": [[0]]} for _ in task["test"]]
            for task_id, task in challenges.items()}


def _direct_plan(challenges):
    ordered = sorted(challenges, key=lambda key: (len(json.dumps(challenges[key])), key))
    return {"format_version": 1, "policy": "27b-first-and-distinct-follow-up", "jobs": [
        {"task_id": key, "task_order": order,
         "all_test_indices": list(range(len(challenges[key]["test"]))),
         "queries": [{"test_index": index, "empty_slots": ["attempt_1", "attempt_2"],
                      "replaceable_slots": []} for index in range(len(challenges[key]["test"]))]}
        for order, key in enumerate(ordered)]}


def _validate_direct_plan(plan, challenges):
    if not isinstance(plan, dict) or plan != _direct_plan(challenges):
        raise RuntimeError("direct plan must cover every task and output exactly once in smallest-first order")
    return sum(len(task["test"]) for task in challenges.values())


def _prepare_direct_panel(started, working=Path("/kaggle/working"), roots=None):
    for key in ("ARC_INLINE_PUBLIC_VALIDATION", "ARC_INLINE_PRIMARY_TASK_IDS",
                "ARC_INLINE_PRIMARY_STOP", "ARC_INLINE_CHALLENGES"):
        os.environ.pop(key, None)
    if hidden_rerun():
        return {"enabled": False, "started_unix": started}
    roots = roots or [Path("/kaggle/input/competitions/arc-prize-2026-arc-agi-2"),
                      Path("/kaggle/input/arc-prize-2026-arc-agi-2")]
    source = next((root / "arc-agi_evaluation_challenges.json" for root in roots
                   if (root / "arc-agi_evaluation_challenges.json").is_file()), None)
    if source is None:
        raise FileNotFoundError("Public acceptance requires evaluation challenges")
    tasks = json.loads(source.read_text())
    panel = {key: {"train": tasks[key]["train"],
                   "test": [{"input": row["input"]} for row in tasks[key]["test"]]}
             for key in PUBLIC_TASK_IDS}
    directory = working / "inline_acceptance"
    directory.mkdir(parents=True, exist_ok=True)
    challenge_path = directory / "public_evaluation_challenges.json"
    _atomic_json(challenge_path, panel)
    info = {"enabled": True, "kind": "27b_only", "started_unix": started,
            "max_seconds": 3000, "task_ids": PUBLIC_TASK_IDS,
            "challenge_path": str(challenge_path), "source": str(source),
            "solutions_path": str(source.with_name("arc-agi_evaluation_solutions.json")),
            "scope": "four reused public evaluation tasks; direct integration check, not an accuracy comparison"}
    _atomic_json(directory / "PLAN.json", info)
    return info


def _write_early_fallback(working, challenge_path, started, maximum):
    challenges = _load_challenges(challenge_path)
    fallback = _empty_submission(challenges)
    if not _valid_submission(fallback, challenges):
        raise RuntimeError("early zero-grid fallback is not a complete valid submission")
    plan = _direct_plan(challenges)
    outputs = _validate_direct_plan(plan, challenges)
    clock = {"format_version": 2, "start": started, "hard_stop": started + maximum,
             "total_seconds": maximum, "deadline_started_in_first_execution_cell": True,
             "deadline_source": "first-execution-cell-27b-only"}
    # The root submission is durable before source cells, package setup, or any model launch.
    for name, value in (("submission.json", fallback), ("direct_only_fallback.json", fallback),
                        ("direct_only_plan.json", plan), ("direct_only_clock.json", clock)):
        _atomic_json(working / name, value)
    receipt = {"format_version": 1, "status": "complete_zero_grid_fallback",
               "started_unix": started, "written_unix": time.time(), "task_count": len(challenges),
               "test_outputs": outputs, "query_labels_read": False,
               "challenge_path": str(challenge_path),
               "challenge_sha256": hashlib.sha256(challenge_path.read_bytes()).hexdigest(),
               "fallback_sha256": hashlib.sha256((working / "direct_only_fallback.json").read_bytes()).hexdigest(),
               "plan_sha256": hashlib.sha256((working / "direct_only_plan.json").read_bytes()).hexdigest()}
    _atomic_json(working / "direct_only_fallback_receipt.json", receipt)
    print("EARLY COMPLETE 27B FALLBACK:", json.dumps(receipt, sort_keys=True), flush=True)
    return receipt


def _verify_early_fallback(working, challenges, challenge_path, started):
    fallback_path = working / "direct_only_fallback.json"
    fallback = json.loads(fallback_path.read_text())
    plan_path = working / "direct_only_plan.json"
    plan = json.loads(plan_path.read_text())
    receipt = json.loads((working / "direct_only_fallback_receipt.json").read_text())
    clock = json.loads((working / "direct_only_clock.json").read_text())
    if (not _valid_submission(fallback, challenges) or fallback != _empty_submission(challenges)
            or receipt.get("status") != "complete_zero_grid_fallback"
            or receipt.get("started_unix") != started or clock.get("start") != started
            or clock.get("deadline_started_in_first_execution_cell") is not True
            or not started <= receipt.get("written_unix", 0) <= time.time() + 1
            or receipt.get("task_count") != len(challenges)
            or receipt.get("test_outputs") != _validate_direct_plan(plan, challenges)
            or receipt.get("challenge_sha256") != hashlib.sha256(challenge_path.read_bytes()).hexdigest()
            or receipt.get("fallback_sha256") != hashlib.sha256(fallback_path.read_bytes()).hexdigest()
            or receipt.get("plan_sha256") != hashlib.sha256(plan_path.read_bytes()).hexdigest()):
        raise RuntimeError("early direct fallback, plan, clock, or bound receipt is invalid or stale")
    return fallback, plan, receipt
'''

EARLY_FOOTER = r'''
HIDDEN_RERUN = hidden_rerun()
INLINE_VALIDATION_INFO = _prepare_direct_panel(DIRECT_STARTED_UNIX)
_early_working = Path("/kaggle/working")
_early_working.mkdir(parents=True, exist_ok=True)
_early_challenges = _competition_file(HIDDEN_RERUN)
EARLY_FALLBACK_RECEIPT = _write_early_fallback(
    _early_working, _early_challenges, DIRECT_STARTED_UNIX, 42300.0 if HIDDEN_RERUN else 3000)
'''

GUARD_SOURCE = r'''# 27B settings and source identity replace the primary-model settings/hash guards.
import hashlib
expected_runtime_hashes = {}
expected_direct_settings = {}
resolved_direct_settings = {key: SETTINGS[key] for key in expected_direct_settings}
if resolved_direct_settings != expected_direct_settings:
    raise RuntimeError("27B runtime settings differ from the builder contract")
if SETTINGS.get("no_nvarc") is not True or SETTINGS.get("fallback_stage") != "direct":
    raise RuntimeError("27B-only execution contract was disabled")
print("27B settings guard verified")
'''

SOURCE_GUARD_SOURCE = r'''# All readable source cells now exist; audit them and the complete fallback before server setup.
import hashlib
for relative_name, expected in INLINE_SOURCE_SHA256.items():
    path = INLINE_ROOT / relative_name
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"direct source hash mismatch: {relative_name}")
_bound_fallback, _bound_plan, _bound_receipt = _verify_early_fallback(
    _early_working, _load_challenges(_early_challenges), _early_challenges, DIRECT_STARTED_UNIX)
if json.loads((_early_working / "submission.json").read_text()) != _bound_fallback:
    raise RuntimeError("root submission differs from the complete fallback before server setup")
print("27B source and fallback guards verified:", len(INLINE_SOURCE_SHA256), _bound_receipt["test_outputs"])
'''

RUNTIME_HELPERS = r'''
def _direct_targets(jobs, hole_ids):
    by_id = {job["task_id"]: job for job in jobs}
    return [{"task_id": task_id, "test_index": query["test_index"],
             "empty_slots": query["empty_slots"], "replaceable_slots": []}
            for task_id in hole_ids for query in by_id[task_id]["queries"]]


def _direct_pair(direct_rows, index):
    result = {"attempt_1": [[0]], "attempt_2": [[0]]}
    if not isinstance(direct_rows, list) or index >= len(direct_rows) or not isinstance(direct_rows[index], dict):
        return result
    row = direct_rows[index]
    first, follow = row.get("attempt_1"), row.get("attempt_2")
    if _valid_grid(first):
        result["attempt_1"] = first
        if _valid_grid(follow) and follow != first:
            result["attempt_2"] = follow
    return result


def _merge_direct(primary, direct, targets, challenges):
    """First answer stays in slot 1; only a distinct follow-up may enter slot 2."""
    if not _valid_submission(primary, challenges) or primary != _empty_submission(challenges):
        raise RuntimeError("direct baseline is not the complete zero-grid fallback")
    merged = json.loads(json.dumps(primary))
    filled = 0
    for target in targets:
        task_id, index = target["task_id"], target["test_index"]
        row = _direct_pair(direct.get(task_id) if isinstance(direct, dict) else None, index)
        merged[task_id][index] = row
        filled += sum(grid != [[0]] for grid in row.values())
    if not _valid_submission(merged, challenges):
        raise RuntimeError("direct merge produced a non-full-shape submission")
    return merged, filled, 0


def _read_direct_records(challenges):
    path = WORK / "direct" / "records.jsonl"
    if not path.is_file():
        return []
    raw = path.read_bytes()
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if raw != path.read_bytes():
        raise RuntimeError("direct records changed while being audited")
    return records


def _audit_direct_submission(candidate, challenges, records):
    if not _valid_submission(candidate, challenges):
        raise RuntimeError("direct submission lost full challenge shape")
    parsed, completed, errors = {}, set(), []
    for record in records:
        if not isinstance(record, dict) or record.get("task") not in challenges:
            raise RuntimeError("direct record has an unexpected task identity")
        key, index, attempt = record["task"], record.get("test_index"), record.get("attempt")
        indices = index if isinstance(index, list) else [index]
        if not indices or any(type(i) is not int or not 0 <= i < len(challenges[key]["test"]) for i in indices) or type(attempt) is not int or attempt not in (1, 2):
            raise RuntimeError("direct record has an unexpected output or attempt identity")
        if record.get("skipped"):
            continue
        if type(index) is not int:
            raise RuntimeError("completed direct record must identify one chained output")
        if record.get("error"):
            errors.append(f"{key}_{index}:{attempt}")
            continue
        start, finish = record.get("started_unix"), record.get("finished_unix")
        if (record.get("format_version") != 1 or not isinstance(start, (int, float))
                or not isinstance(finish, (int, float)) or not math.isfinite(start) or not math.isfinite(finish)
                or not STARTED <= start <= finish <= now() + 1):
            raise RuntimeError("direct inference record is stale, future, or incomplete")
        identity = (key, index, attempt)
        if attempt == 1:
            if (key, index) in completed:
                raise RuntimeError("duplicate completed direct first-answer record")
            completed.add((key, index))
        if record.get("parsed") is True:
            grid = record.get("grid")
            if not _valid_grid(grid) or identity in parsed:
                raise RuntimeError("invalid or duplicate parsed direct record")
            if (attempt == 2) != (record.get("second_guess") is True):
                raise RuntimeError("direct record attempt does not match follow-up provenance")
            parsed[identity] = grid
    committed = {}
    for key, rows in candidate.items():
        for index, row in enumerate(rows):
            if row["attempt_2"] != [[0]] and row["attempt_2"] == row["attempt_1"]:
                raise RuntimeError("direct follow-up duplicates the first answer")
            for attempt in (1, 2):
                grid = row[f"attempt_{attempt}"]
                if grid != [[0]]:
                    if parsed.get((key, index, attempt)) != grid:
                        raise RuntimeError("published direct grid has no matching parsed inference record")
                    if attempt == 2 and parsed.get((key, index, 1)) != row["attempt_1"]:
                        raise RuntimeError("follow-up has no matching first-answer record")
                    committed[f"{key}/{index}/{attempt}"] = grid
    expected = {(key, index) for key, task in challenges.items() for index in range(len(task["test"]))}
    return {"verified": True, "committed_attempts": committed, "parsed_records": len(parsed),
            "completed_first_answers": len(completed), "expected_first_answers": len(expected),
            "inference_completed": completed == expected and not errors, "errors": errors}


def _bank_direct_checkpoint(challenges):
    path = WORK / "direct" / "submission.json"
    if not path.is_file():
        return 0, 0
    try:
        raw = path.read_bytes()
        direct = json.loads(raw)
        records = _read_direct_records(challenges)
        if raw != path.read_bytes():
            raise RuntimeError("direct submission changed while being audited")
        baseline = _empty_submission(challenges)
        plan = _direct_plan(challenges)
        targets = _direct_targets(plan["jobs"], [job["task_id"] for job in plan["jobs"]])
        merged, filled, replaced = _merge_direct(baseline, direct, targets, challenges)
        proof = _audit_direct_submission(merged, challenges, records)
        previous = STATE.get("published_direct_checkpoint", {})
        for key, grid in previous.get("committed_attempts", {}).items():
            if proof["committed_attempts"].get(key) != grid:
                raise RuntimeError("completed direct prediction removed or changed: " + key)
        _atomic_submission(merged, challenges)
        STATE["published_direct_checkpoint"] = {**proof, "submission": merged,
            "source_sha256": hashlib.sha256(raw).hexdigest(), "observed_unix": now()}
        write_json("DIRECT_CHECKPOINT.json", STATE["published_direct_checkpoint"])
        return filled, replaced
    except (OSError, ValueError, TypeError, RuntimeError, KeyError) as exc:
        errors = STATE.setdefault("checkpoint_rejections", [])
        errors.append({"path": str(path), "error": str(exc)[:300]})
        del errors[:-20]
        return len(STATE.get("published_direct_checkpoint", {}).get("committed_attempts", {})), 0


def _restore_direct_if_needed(challenges):
    fallback = _empty_submission(challenges)
    checkpoint = STATE.get("published_direct_checkpoint", {})
    expected = checkpoint.get("submission", fallback)
    for path in (ROOT_SUBMISSION, WORK / "submission.json"):
        try:
            candidate = json.loads(path.read_text())
            if _valid_submission(candidate, challenges) and candidate == expected:
                _atomic_submission(candidate, challenges)
                STATE["direct_integrity"] = {"verified": True, "complete_submission_preserved": True,
                                             "parsed_slots_checked": len(checkpoint.get("committed_attempts", {}))}
                return True
        except (OSError, ValueError, TypeError):
            pass
    candidate = checkpoint.get("submission", fallback)
    if not _valid_submission(candidate, challenges):
        candidate = fallback
    _atomic_submission(candidate, challenges)
    STATE["direct_integrity"] = {"verified": True, "restored_checkpoint": True,
                                 "complete_submission_preserved": True,
                                 "parsed_slots_checked": len(checkpoint.get("committed_attempts", {}))}
    return False


def finish_inline_acceptance(info, state, run_directory, working=Path("/kaggle/working")):
    if hidden_rerun() or not info.get("enabled"):
        return None
    panel = _load_challenges(Path(info["challenge_path"]))
    submission = json.loads((working / "submission.json").read_text())
    _, _, fallback_receipt = _verify_early_fallback(working, panel, Path(info["challenge_path"]), info["started_unix"])
    proof = _audit_direct_submission(submission, panel, _read_direct_records(panel))
    phase = state.get("phases", {}).get("competition", {})
    checks = {
        "runner_succeeded": phase.get("returncode") == 0,
        "direct_produced_parsed_answer": proof["parsed_records"] > 0,
        "all_selected_tasks_published": set(info["task_ids"]) == set(submission) and _valid_submission(submission, panel),
        "within_public_clock": time.time() - info["started_unix"] <= info["max_seconds"] + 30,
        "direct_slot_policy_and_provenance_verified": proof["verified"],
        "direct_filled_a_slot": bool(proof["committed_attempts"]),
        "early_fallback_integrity_verified": fallback_receipt["status"] == "complete_zero_grid_fallback",
        "direct_inference_completed": proof["inference_completed"],
    }
    report = {"scope": info["scope"], "checks": checks, "passed": all(checks.values()),
              "fallback_mode": "27b_only", "direct_inference": proof,
              "elapsed_seconds": time.time() - info["started_unix"], "rows": []}
    # Both processes have stopped; solutions enter only this host-side public scorer.
    solutions_path = Path(info["solutions_path"])
    if solutions_path.is_file():
        solutions = json.loads(solutions_path.read_text())
        for key in info["task_ids"]:
            for index, truth in enumerate(solutions[key]):
                row = submission[key][index]
                report["rows"].append({"task_id": key, "test_index": index,
                    "top1": row["attempt_1"] == truth, "top2": truth in row.values()})
        report["test_outputs"] = len(report["rows"])
        for column in ("top1", "top2"):
            report[column + "_count"] = sum(row[column] for row in report["rows"])
    _atomic_json(working / "INLINE_ACCEPTANCE.json", report)
    print("PUBLIC EVALUATION RESULT:", json.dumps(report, indent=2), flush=True)
    if not report["passed"]:
        raise RuntimeError("Public evaluation acceptance failed; see INLINE_ACCEPTANCE.json")
    return report
'''

MAIN_SOURCE = r'''
def main():
    challenges = None
    try:
        challenge_path = _competition_file(HIDDEN_RERUN)
        challenges = _load_challenges(challenge_path)
        working = ROOT_SUBMISSION.parent
        primary, plan, receipt = _verify_early_fallback(working, challenges, challenge_path, STARTED)
        clock = json.loads((working / "direct_only_clock.json").read_text())
        if clock["total_seconds"] != MAX_SECONDS or clock["hard_stop"] != STARTED + MAX_SECONDS:
            raise RuntimeError("27B clock differs from the runtime budget")
        if json.loads(ROOT_SUBMISSION.read_text()) != primary:
            raise RuntimeError("root submission differs from the audited early fallback")
        _atomic_submission(primary, challenges)
        jobs = plan["jobs"]
        hole_ids = [job["task_id"] for job in jobs]
        ordered_path = WORK / "ordered_challenges.json"
        _atomic_json(ordered_path, {key: challenges[key] for key in hole_ids})
        STATE["competition"] = {
            "mode": "hidden_test" if HIDDEN_RERUN else "public_evaluation_validation",
            "path": str(challenge_path), "sha256": digest(challenge_path),
            "task_count": len(challenges), "selected_task_ids": hole_ids,
            "selected_task_count": len(hole_ids), "test_outputs": receipt["test_outputs"],
            "selection": "all tasks and all outputs", "task_order_seed": None,
            "task_order_policy": "smallest-first", "ordered_challenges_sha256": digest(ordered_path),
            "query_labels_read": False, "generation_query_labels_read": False,
        }
        STATE["public_task_ids"] = [] if HIDDEN_RERUN else hole_ids
        STATE["submission_policy"] = "27b-first-and-distinct-follow-up"
        STATE["early_fallback"] = receipt
        if remaining() < (180 if INLINE_VALIDATION_INFO.get("enabled") else 4200):
            STATE["status"] = "insufficient_time_before_server_start"
            STATE["remaining_seconds_at_skip"] = remaining()
            return
        write_json("COMPETITION_INPUT.json", STATE["competition"])
        enforce_four_l4()
        unpack_embedded_bundle()
        prepare_runtime()
        model_root, site, runtime = prepare_assets()
        phase_deadline = STARTED + MAX_SECONDS - ARCHIVE_RESERVE
        start_server(model_root, site, runtime, phase_deadline)
        if remaining() < (180 if INLINE_VALIDATION_INFO.get("enabled") else 4200):
            STATE["status"] = "insufficient_time_after_server_ready"
            STATE["remaining_seconds_at_skip"] = remaining()
            return
        model_admission_request()
        budget = max(1, int(phase_deadline - now()))
        phase, phase_dir = run_direct_phase(ordered_path, primary, jobs, hole_ids, budget, challenges)
        STATE["phases"]["competition"]["prediction_bank"] = {
            "submission": str(phase_dir / "submission.json"), "records": str(phase_dir / "records.jsonl"),
            "raw_runner_log": str(phase_dir / "direct.log"),
        }
        _restore_direct_if_needed(challenges)
        STATE["status"] = "competition_predictions_banked" if phase.get("returncode") == 0 else "competition_phase_incomplete"
    except BaseException as exc:
        if challenges is not None:
            _bank_direct_checkpoint(challenges)
            _restore_direct_if_needed(challenges)
        STATE["status"] = "budget_censored" if STATE.get("watchdog_fired") else "error"
        STATE["error"] = f"{type(exc).__name__}: {exc}"
        write_json("ERROR.json", STATE)
    finally:
        archive_and_finish()
        if challenges is not None:
            _restore_direct_if_needed(challenges)
            write_json("FINAL_RECEIPT.json", STATE)
        print(json.dumps(STATE, indent=2, sort_keys=True))
        print("ARC_27B_ONLY_DIRECT_COMPLETE=true")


def require_preserved_direct_after_failure():
    challenges = _load_challenges(_competition_file(HIDDEN_RERUN))
    candidate = json.loads(ROOT_SUBMISSION.read_text())
    if not _valid_submission(candidate, challenges):
        raise RuntimeError("27B failed and no valid full-shape submission remains")
    _restore_direct_if_needed(challenges)
    write_json("FINAL_RECEIPT.json", STATE)


main()
if INLINE_VALIDATION_INFO.get("enabled"):
    finish_inline_acceptance(INLINE_VALIDATION_INFO, STATE, WORK)
elif STATE.get("status") in {"error", "competition_phase_incomplete"}:
    require_preserved_direct_after_failure()
'''


def _function(text, name):
    matches = [node for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(matches) != 1:
        raise ValueError(f"expected one frozen runtime function: {name}")
    return ast.get_source_segment(text, matches[0])


def convert(notebook, source, set_source, literal, set_literal):
    """Remove model/training/handoff payloads, retaining the notebook's stable cell indices."""
    cells = notebook["cells"]
    runtime = source(cells[35])
    acceptance = source(cells[1])
    early = ('"""Label-isolated 27B-only setup; publish a complete fallback before any model work."""\n'
             'import hashlib\nimport json\nimport os\nfrom pathlib import Path\nimport time\n'
             'DIRECT_STARTED_UNIX = time.time()\n'
             + ast.get_source_segment(acceptance, next(node for node in ast.parse(acceptance).body
                 if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PUBLIC_TASK_IDS" for t in node.targets)))
             + '\n' + _function(acceptance, "hidden_rerun") + '\n\n'
             + '\n\n'.join(_function(runtime, name) for name in (
                 "_competition_file", "_load_challenges", "_valid_grid", "_valid_submission"))
             + '\n' + EARLY_HELPERS + EARLY_FOOTER)
    early = early.replace('"attempt_1" not in row or "attempt_2" not in row',
                          'set(row) != {"attempt_1", "attempt_2"}')
    settings = literal(notebook, "SETTINGS")
    # Non-solver knobs remain for a precise diff; all serving/client knobs are inherited.
    settings.update(no_nvarc=True, direct_slot_policy="direct_only")
    old_id = settings["run_id"]
    suffix = old_id.split("_direct_chain_sg", 1)[1]
    for obsolete in ("_long27b", f'_nvarc{literal(notebook, "expected_primary_settings")["MAX_SECONDS_PER_KEY"]}'):
        suffix = suffix.replace(obsolete, "")
    settings["run_id"] = "arc2026_27b_only_direct_chain_sg" + suffix
    set_literal(notebook, "SETTINGS", settings)
    set_source(cells[0], "# ARC-2: 27B-only direct chain + second guess\n\n"
               "No primary training or inference phase. A complete zero-grid submission is written in the first "
               "execution cell; validated 27B first answers and distinct follow-ups are banked atomically. "
               "The existing hidden clock, archive and launch reserves, smallest-first order, chain prompts, "
               "minimum useful tokens, and vLLM settings are retained. Visible mode runs the reused public "
               "integration panel; hidden generation never receives test-output labels.\n")
    for index in (2, 4, 5, 10, 11, 12, 13, 14, 15, 17, 18, 21, 22, 23, 24, 27, 28, 29, 31, 32, 34):
        set_source(cells[index], "# 27B-only: primary-model, training, and ensemble handoff payload omitted.\n")
    for index, title in ((3, "## Early fallback and direct settings"), (6, "## 27B serving settings"),
                         (19, "## Frozen direct client and prompt"), (33, "## 27B execution and validated publication")):
        set_source(cells[index], title + "\n")
    # arc_eval_parse is not imported by the direct client, so its old payload is omitted too.
    set_source(cells[20], "# 27B-only: agent parser payload omitted; direct client retains its grid parser.\n")
    set_source(cells[1], early)
    set_source(cells[16], GUARD_SOURCE)
    set_source(cells[32], SOURCE_GUARD_SOURCE)
    set_literal(notebook, "INLINE_SOURCE_SHA256", {name: value for name, value in literal(notebook, "INLINE_SOURCE_SHA256").items()
                                                   if name in DIRECT_FILES})
    set_source(cells[9], source(cells[9]).replace("nvarc_opencode_l4_readable_20260922", "arc2026_27b_only"))
    for index in (25, 26):
        set_source(cells[index], source(cells[index]).replace("nvarc_opencode_l4_readable_20260922", "arc2026_27b_only"))
    # Add per-answer proof to the frozen client only in this mode. Scheduling and prompts are unchanged.
    client = source(cells[25])
    anchor = '        rec["seconds"] = round(time.time() - started, 1)'
    if client.count(anchor) != 3:
        raise ValueError("expected three direct client record-publication anchors")
    updated = []
    for line in client.splitlines(keepends=True):
        updated.append(line)
        if line.strip() == anchor.strip():
            indent = line[:len(line) - len(line.lstrip())]
            updated.append(indent + 'rec.update(format_version=1, started_unix=started, finished_unix=time.time(), grid=grid)\n')
    client = "".join(updated)
    # Each writer holds the existing lock; replace checkpoints atomically before appending its receipt.
    checkpoint = '            (out / "submission.json").write_text(json.dumps(sub))'
    if client.count(checkpoint) != 3:
        raise ValueError("expected three direct client submission-publication anchors")
    updated = []
    for line in client.splitlines(keepends=True):
        if line.strip() == checkpoint.strip():
            indent = line[:len(line) - len(line.lstrip())]
            updated.extend(indent + text + '\n' for text in (
                'temporary = out / "submission.json.tmp"', 'temporary.write_text(json.dumps(sub))',
                'temporary.replace(out / "submission.json")'))
        else:
            updated.append(line)
    client = "".join(updated)
    set_source(cells[25], client)
    keep = {"now", "remaining", "write_json", "digest", "command", "terminate_process", "_signal", "watchdog",
            "find_input", "first_named", "enforce_four_l4", "unpack_embedded_bundle", "prepare_runtime", "prepare_assets",
            "emit_runtime_progress", "prepare_cuda_linker", "start_server", "preload_weight_files",
            "model_admission_request", "_atomic_submission", "archive_and_finish", "run_direct_phase"}
    retained = []
    for node in ast.parse(runtime).body:
        if isinstance(node, ast.FunctionDef):
            if node.name in keep:
                retained.append(ast.get_source_segment(runtime, node))
        elif node.lineno < 153 or isinstance(node, ast.Import) and any(alias.name == "math" for alias in node.names):
            retained.append(ast.get_source_segment(runtime, node))
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "ROOT_SUBMISSION" for t in node.targets):
            retained.append(ast.get_source_segment(runtime, node))
    runtime = "# Run the configured ARC solver and write its final Kaggle submission.\n" + "\n\n".join(retained) + "\n"
    runtime = runtime.replace("nvarc_opencode_clock.json", "direct_only_clock.json")
    runtime = runtime.replace("opencode-kaggle-l4x4-solver3-training-public-diagnostic-v1", "27b-only-kaggle-l4x4-direct-v1")
    archive_old = ('        for phase_dir in sorted(WORK.iterdir()) if WORK.is_dir() else []:\n'
                   '            if phase_dir.is_dir() and phase_dir.name != "routing_canary":\n'
                   '                _mirror_submission(phase_dir / "submission.json", challenges)')
    if runtime.count(archive_old) != 1:
        raise ValueError("expected one final checkpoint promotion anchor")
    runtime = runtime.replace(archive_old, '        _bank_direct_checkpoint(challenges)')
    bank_node = next(node for node in ast.parse(runtime).body if isinstance(node, ast.FunctionDef) and node.name == "run_direct_phase")
    bank_body = next(node for node in bank_node.body if isinstance(node, ast.FunctionDef) and node.name == "bank")
    old = ast.get_source_segment(runtime, bank_body)
    runtime = runtime.replace(old, "def bank():\n        return _bank_direct_checkpoint(challenges)")
    runtime = runtime.replace('("direct-answers-first-then-nvarc" if SETTINGS.get("direct_slot_policy") == "direct_first" else "fill-plan-empty-slots-and-replace-admitted-attempt-2-from-direct-answers")',
                              '"27b-first-and-distinct-follow-up"')
    runtime += RUNTIME_HELPERS + MAIN_SOURCE
    set_source(cells[35], runtime)
    notebook["metadata"] = {key: value for key, value in notebook["metadata"].items()
                            if key in {"kernelspec", "language_info", "kaggle"}}
    notebook["metadata"]["arc2026_27b_only"] = {
        "source": "frozen C7/C7b builder base", "status": "CPU-validated; physical canary pending",
        "slot_policy": "27B first; distinct 27B follow-up; otherwise zero-grid fallback",
    }


def check_contract(notebook, source, runtime, inline):
    """Fail closed on reachable primary-model payloads and missing direct-only guards."""
    if runtime or set(inline) != DIRECT_FILES:
        raise ValueError("27B-only source inventory contains missing or extra solver payloads")
    forbidden = ("settings", "runtime_compat", "torch", "unsloth", "arc_loader", "arc_decoder", "arc_solver",
                 "starter", "make_submission", "run_all", "src.modules.nvarc", "scripts.arcsmith_kgmon")
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        text = source(cell)
        if text.startswith("%%writefile"):
            if not text.split("\n", 1)[0].endswith(".py"):
                continue
            text = text.split("\n", 1)[1]
        for node in ast.walk(ast.parse(text)):
            modules = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            if any(module == prefix or module.startswith(prefix + ".") for module in modules for prefix in forbidden):
                raise ValueError("27B-only notebook contains a reachable primary-model import")
    execution = source(notebook["cells"][35])
    names = {node.name for node in ast.parse(execution).body if isinstance(node, ast.FunctionDef)}
    required = {"main", "run_direct_phase", "_merge_direct", "_audit_direct_submission", "_bank_direct_checkpoint",
                "_restore_direct_if_needed", "enforce_four_l4", "prepare_assets", "start_server", "model_admission_request"}
    if not required <= names or names & {"run_runner", "run_public_routing_canary", "_retained_primary_slots"}:
        raise ValueError("27B-only runtime lacks required validation or contains an ensemble runner")
    settings_node = next(node for node in ast.parse(source(notebook["cells"][7])).body
                         if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SETTINGS" for t in node.targets))
    settings = ast.literal_eval(settings_node.value)
    if settings["direct_attempts"] != 1 or settings["direct_slot_policy"] != "direct_only" or settings["fallback_stage"] != "direct":
        raise ValueError("27B-only runtime must use one first answer and a distinct follow-up")
    early = source(notebook["cells"][1])
    if "EARLY_FALLBACK_RECEIPT = _write_early_fallback(" not in early:
        raise ValueError("27B-only notebook lacks its first-cell complete fallback")
    late_guard = source(notebook["cells"][32])
    if "for relative_name, expected in INLINE_SOURCE_SHA256.items():" not in late_guard or "_verify_early_fallback(" not in late_guard:
        raise ValueError("27B-only notebook lacks its source/fallback handoff guards")
    client = inline["scripts/direct_arm.py"].decode()
    if "rec.update(format_version=1, started_unix=started, finished_unix=time.time(), grid=grid)" not in client:
        raise ValueError("27B-only direct client lacks parsed-answer provenance receipts")
