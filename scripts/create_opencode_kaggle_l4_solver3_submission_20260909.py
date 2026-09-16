#!/usr/bin/env python3
"""Build the standalone ARC-AGI-2 Qwen3.8 OpenCode L4x4 submission.

This is a submission export, rather than the fixed-panel diagnostic.  The
notebook reads the competition attachment at runtime, never embeds task IDs or
solutions, keeps a full-shape atomic ``/kaggle/working/submission.json``
checkpoint, and uses the verified v5 L4 runtime and solver bundle.
"""

from __future__ import annotations

import base64
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
BASE_PATH = ROOT / "scripts" / "create_opencode_kaggle_l4_solver3_diagnostic_20260909.py"
PREPARED_ROOT = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_kaggle_l4_diagnostic_20260909_proot_v5_prepared"
)
BUNDLE_ROOT = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_kaggle_l4_diagnostic_20260909_proot_v2_prepared/bundle"
)
PUBLIC_SCORE_WORKER_PATH = ROOT / "scripts" / "score_opencode_public_live.py"
OUT = ROOT / "notebooks" / "arc2026-opencode-qwen38-l4x4-solver3-submission-20260909.ipynb"

MODEL_DATASET = "jcole75/qwen38-27b-nvfp4-hf-snapshot"
WHEEL_DATASET = "jcole75/qwen38-vllm0271-cu130-packs-20260822bm"
RUNTIME_DATASET = "jcole75/arc2026-qwen38-opencode-runtime"
MODEL_CONFIG_SHA256 = "1b3c71868d1299e52df6fc907deb202d5132b1ef0f72aae0ef6d15185dd53a5c"
WHEEL_MANIFEST_SHA256 = "3e3320dc0c3d3711e25662f95cf9cb7310297577af4eaab7bee373471aabde6b"


def load_base():
    spec = importlib.util.spec_from_file_location("_l4_diagnostic_base", BASE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {BASE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def compressed_b64(raw: bytes) -> str:
    import gzip
    import base64 as _base64
    return _base64.b64encode(gzip.compress(raw, compresslevel=6, mtime=0)).decode("ascii")


def submission_source(base, bundle_raw: bytes, metadata: dict) -> str:
    """Adapt the verified v5 source while keeping its runtime functions frozen."""
    source = base.source_cell("", "", compressed_b64(bundle_raw), metadata)
    # The fixed-panel source initializes these fields before our dynamic main;
    # leave them empty until the attached competition file is loaded.
    source = source.replace('"training_task_ids": META["training_task_ids"],',
                            '"training_task_ids": [],')
    source = source.replace('"public_task_ids": META["public_task_ids"],',
                            '"public_task_ids": [],')
    source = source.replace('MAX_SECONDS = 6000.0\nTRAIN_SECONDS = 1800.0\nARCHIVE_RESERVE = 180.0',
                            '_RERUN_ENV = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower()\n'
                            'if _RERUN_ENV in {"", "0", "false", "no", "off"}:\n'
                            '    HIDDEN_RERUN = False\n'
                            'elif _RERUN_ENV in {"1", "true", "yes", "on"}:\n'
                            '    HIDDEN_RERUN = True\n'
                            'else:\n'
                            '    raise RuntimeError("unknown KAGGLE_IS_COMPETITION_RERUN value; failing closed")\n'
                            'MAX_SECONDS = float(META["hidden_max_seconds"] if HIDDEN_RERUN else META["visible_max_seconds"])\n'
                            'TRAIN_SECONDS = 0.0\n'
                            'ARCHIVE_RESERVE = float(META["hidden_archive_reserve_seconds"] if HIDDEN_RERUN else META["visible_archive_reserve_seconds"])')
    source = source.replace('"--max-num-seqs", "15",', '"--max-num-seqs", "16",')
    main_start = source.index("def main():")
    main_end = source.rfind("\nmain()")
    if main_end < main_start:
        raise RuntimeError("unexpected diagnostic source layout")
    worker = PUBLIC_SCORE_WORKER_PATH.read_text(encoding="utf-8")
    dynamic = DYNAMIC_RUNTIME.replace("__PUBLIC_SCORE_WORKER_SOURCE__", repr(worker))
    return source[:main_start] + dynamic + "\n\nmain()\n"


DYNAMIC_RUNTIME = r'''
import random

# The scorer is embedded as source so this notebook is self-contained.  It is
# launched with ``python -I`` below, outside every solver PRoot workspace.
PUBLIC_SCORE_WORKER_SOURCE = __PUBLIC_SCORE_WORKER_SOURCE__
ROOT_SUBMISSION = Path("/kaggle/working/submission.json")
LAST_OBSERVED_CHECKPOINT_ID = None
PUBLIC_SCORE_CONTEXT = None


def _competition_mode_from_value(value):
    normalized = str(value).strip().lower()
    if normalized in {"", "0", "false", "no", "off"}:
        return "visible_evaluation"
    if normalized in {"1", "true", "yes", "on"}:
        return "hidden_test"
    raise RuntimeError("unknown KAGGLE_IS_COMPETITION_RERUN value; failing closed")


COMPETITION_MODE = _competition_mode_from_value(os.getenv("KAGGLE_IS_COMPETITION_RERUN", ""))
if (COMPETITION_MODE == "hidden_test") != HIDDEN_RERUN:
    raise RuntimeError("competition mode gate disagrees with the startup rerun gate")
STATE.setdefault("public_scorer", {
    "available": False,
    "mode": COMPETITION_MODE,
    "reason": "labels are unavailable until a visible evaluation solution attachment is validated",
    "generation_query_labels_read": False,
    "public_scorer_query_labels_read": False,
    "solver_query_labels_available": False,
})


def _competition_file(mode):
    if mode not in {"visible_evaluation", "hidden_test"}:
        raise RuntimeError(f"unknown competition mode: {mode!r}; failing closed")
    filename = (
        "arc-agi_test_challenges.json"
        if mode == "hidden_test"
        else "arc-agi_evaluation_challenges.json"
    )
    roots = [
        Path("/kaggle/input/competitions/arc-prize-2026-arc-agi-2"),
        Path("/kaggle/input/arc-prize-2026-arc-agi-2"),
    ]
    for root in roots:
        path = root / filename
        if path.is_file():
            if path.name != filename:
                raise RuntimeError("competition attachment filename failed the split gate")
            return path
    raise FileNotFoundError(f"required competition attachment is missing: {filename}")


def _load_challenges(path):
    challenges = json.loads(path.read_text())
    if not isinstance(challenges, dict) or not challenges:
        raise RuntimeError("competition challenge file is not a nonempty object")
    for task_id, task in challenges.items():
        if not isinstance(task, dict) or not isinstance(task.get("train"), list) or not isinstance(task.get("test"), list):
            raise RuntimeError(f"malformed challenge task: {task_id}")
        for pair in task["train"]:
            if not isinstance(pair, dict) or set(pair) != {"input", "output"}:
                raise RuntimeError(f"training pair is malformed for {task_id}")
        for pair in task["test"]:
            if not isinstance(pair, dict) or set(pair) != {"input"}:
                raise RuntimeError(f"test pair contains a label or extra field for {task_id}")
    return challenges


def _empty_submission(challenges):
    return {
        task_id: [{"attempt_1": [[0]], "attempt_2": [[0]]} for _ in task.get("test", [])]
        for task_id, task in challenges.items()
    }


def _valid_submission(payload, challenges):
    if not isinstance(payload, dict) or set(payload) != set(challenges):
        return False
    for task_id, task in challenges.items():
        rows = payload.get(task_id)
        if not isinstance(rows, list) or len(rows) != len(task.get("test", [])):
            return False
        if any(not isinstance(row, dict) or "attempt_1" not in row or "attempt_2" not in row for row in rows):
            return False
    return True


def _valid_grid(value):
    if not isinstance(value, list) or not value or len(value) > 30:
        return False
    width = None
    for row in value:
        if not isinstance(row, list) or not row or len(row) > 30:
            return False
        if width is None:
            width = len(row)
        elif len(row) != width:
            return False
        if any(isinstance(cell, bool) or not isinstance(cell, int) or not 0 <= cell <= 9 for cell in row):
            return False
    return True


def _immutable_write_bytes(destination, raw):
    """Create a content-addressed file without overwriting a receipt."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        if destination.read_bytes() != raw:
            raise RuntimeError(f"immutable checkpoint collision: {destination}")
        return destination
    temporary = destination.with_name(
        f".{destination.name}.{os.getpid()}.{int(now() * 1000000)}.tmp"
    )
    try:
        with temporary.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, destination)
        except FileExistsError:
            if destination.is_symlink() or destination.read_bytes() != raw:
                raise RuntimeError(f"immutable checkpoint collision: {destination}")
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def _atomic_submission(payload, challenges):
    if not _valid_submission(payload, challenges):
        raise RuntimeError("refusing to publish a non-full-shape submission")
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
    for destination in (ROOT_SUBMISSION, WORK / "submission.json"):
        temporary = destination.with_name(destination.name + ".tmp")
        temporary.write_text(raw)
        os.replace(temporary, destination)
    STATE["submission_checkpoint"] = {
        "path": str(ROOT_SUBMISSION), "sha256": hashlib.sha256(raw.rstrip("\n").encode()).hexdigest(),
        "task_count": len(payload), "observed_unix": now(),
    }


def _read_bound_records(path, submission_sha):
    """Read a stable records checkpoint bound to the candidate submission."""
    records_path = path.with_name("records.json")
    try:
        first_raw = records_path.read_bytes()
        first_payload = json.loads(first_raw)
        second_raw = records_path.read_bytes()
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return None
    if first_raw != second_raw or not isinstance(first_payload, dict):
        return None
    metadata = first_payload.get("metadata")
    if not isinstance(metadata, dict):
        return None
    if metadata.get("last_checkpoint_submission_sha256") != submission_sha:
        return None
    return {
        "path": records_path,
        "raw": first_raw,
        "payload": first_payload,
        "metadata": metadata,
        "sha256": hashlib.sha256(first_raw).hexdigest(),
    }


def _evaluation_solutions_file(challenge_path):
    """Resolve only the sibling solutions for visible evaluation challenges."""
    challenge_path = Path(challenge_path)
    if challenge_path.name != "arc-agi_evaluation_challenges.json":
        raise RuntimeError("public scorer requires the visible evaluation challenge filename")
    solution_path = challenge_path.with_name("arc-agi_evaluation_solutions.json")
    if not solution_path.is_file():
        raise FileNotFoundError("matching arc-agi_evaluation_solutions.json is missing")
    return solution_path


def _prepare_public_score_context(challenge_path, challenges):
    """Resolve host-only scorer inputs; only its child process reads labels."""
    if COMPETITION_MODE != "visible_evaluation" or HIDDEN_RERUN:
        raise RuntimeError("public evaluation scorer is disabled for hidden reruns")
    if Path(challenge_path).name != "arc-agi_evaluation_challenges.json":
        raise RuntimeError("public scorer challenge split is not visible evaluation")
    solution_path = _evaluation_solutions_file(challenge_path)
    directory = WORK / "score_observations"
    directory.mkdir(parents=True, exist_ok=True)
    panel_raw = json.dumps(challenges, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode() + b"\n"
    panel_path = _immutable_write_bytes(directory / "public_evaluation_challenges.json", panel_raw)
    context = {
        "mode": "visible_evaluation",
        "panel_path": str(panel_path),
        # The read-only Kaggle attachment remains outside WORK.  Only the
        # isolated scorer child opens it; no solution bytes enter STATE or the
        # solver command/environment.
        "solutions_path": str(solution_path),
        "panel_sha256": hashlib.sha256(panel_raw).hexdigest(),
        "solutions_sha256": None,
        "directory": str(directory),
    }
    STATE["public_scorer"] = {
        "available": True,
        "mode": "visible_evaluation",
        "workspace": str(directory),
        "workspace_scope": "outside all PRoot solver scratch directories",
        "panel_sha256": context["panel_sha256"],
        "solutions_path_scope": "read only by isolated scorer child",
        "solutions_sha256": None,
        "generation_query_labels_read": False,
        "public_scorer_query_labels_read": False,
        "solver_query_labels_available": False,
        "score_curve": str(directory / "score_curve.json"),
    }
    return context


def _append_observation(directory, event):
    path = directory / "observations.jsonl"
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, sort_keys=True, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _observation_seen(directory, checkpoint_id):
    global LAST_OBSERVED_CHECKPOINT_ID
    if LAST_OBSERVED_CHECKPOINT_ID == checkpoint_id:
        return True
    path = directory / "observations.jsonl"
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
            except (UnicodeDecodeError, ValueError, TypeError):
                continue
            if isinstance(item, dict) and item.get("checkpoint_id") == checkpoint_id:
                LAST_OBSERVED_CHECKPOINT_ID = checkpoint_id
                return True
    except OSError:
        pass
    return False


def _write_score_curve(directory):
    """Write the current independent score curve from append-only events."""
    points = []
    observations = directory / "observations.jsonl"
    try:
        lines = observations.read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    seen = set()
    for line in lines:
        try:
            event = json.loads(line)
        except (UnicodeDecodeError, ValueError, TypeError):
            continue
        if not isinstance(event, dict) or event.get("score_status") not in {"interim", "final"}:
            continue
        key = event.get("checkpoint_id")
        if not isinstance(key, str) or key in seen:
            continue
        seen.add(key)
        points.append({
            "checkpoint_id": key,
            "checkpoint_sequence": event.get("checkpoint_sequence"),
            "submission_sha256": event.get("submission_sha256"),
            "records_sha256": event.get("records_sha256"),
            "observed_unix": event.get("observed_unix"),
            "checkpoint_unix": event.get("checkpoint_unix"),
            "startup_inclusive_elapsed_seconds": event.get("startup_inclusive_elapsed_seconds"),
            "official_top1_points": event.get("official_top1_points"),
            "official_top2_points": event.get("official_top2_points"),
            "official_top1_rate": event.get("official_top1_rate"),
            "official_top2_rate": event.get("official_top2_rate"),
            "completed_tasks": event.get("completed_tasks"),
            "completed_queries": event.get("completed_queries"),
            "expected_tasks": event.get("expected_tasks"),
            "expected_queries": event.get("expected_queries"),
            "score_file": event.get("score_file"),
        })
    points.sort(key=lambda item: (float(item.get("observed_unix") or 0.0), item["checkpoint_id"]))
    context = PUBLIC_SCORE_CONTEXT or {}
    curve = {
        "schema": "arc-public-score-curve-v1",
        "score_scope": "visible public evaluation only",
        "panel_sha256": context.get("panel_sha256"),
        "solutions_sha256": context.get("solutions_sha256"),
        "started_unix": STARTED,
        "points": points,
        "selection": "none; every immutable checkpoint is scored independently",
        "no_oracle_union": True,
        "full_panel_denominator": "every visible evaluation task and every query; missing receives zero",
    }
    destination = directory / "score_curve.json"
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(curve, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, destination)
    return destination


def _score_checkpoint_isolated(*, directory, checkpoint_id, submission_path, records_path,
                               metadata, observed):
    """Run the label-aware scorer in a fresh host process outside solver PRoot."""
    context = PUBLIC_SCORE_CONTEXT
    if context is None or COMPETITION_MODE != "visible_evaluation" or HIDDEN_RERUN:
        return None
    score_path = directory / f"{checkpoint_id}.score.json"
    command = [
        sys.executable, "-I", "-c", PUBLIC_SCORE_WORKER_SOURCE,
        "--panel", context["panel_path"], "--solutions", context["solutions_path"],
        "--submission", str(submission_path), "--records", str(records_path),
        "--started-unix", str(STARTED), "--observed-unix", str(observed),
        "--output", str(score_path),
    ]
    sequence = metadata.get("checkpoint_sequence")
    if isinstance(sequence, int) and not isinstance(sequence, bool):
        command.extend(["--checkpoint-sequence", str(sequence)])
    worker_env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONIOENCODING": "utf-8",
        "PYTHONNOUSERSITE": "1",
    }
    try:
        completed = subprocess.run(
            command, cwd=directory, env=worker_env, capture_output=True,
            text=True, timeout=min(60, max(5, int(remaining() - 5))), check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    # The child owns the label read.  Once it returns, record that scoped fact
    # separately from the solver/generation label-safety fields.
    STATE["public_scorer"]["public_scorer_query_labels_read"] = True
    STATE["public_scorer"]["process_returncode"] = completed.returncode
    if completed.returncode != 0 or not score_path.is_file():
        return None
    try:
        score_raw = score_path.read_bytes()
        score = json.loads(score_raw)
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return None
    if not isinstance(score, dict) or score.get("score_scope") != "visible public evaluation only":
        return None
    return score_path, score_raw, score


def _observe_submission(payload, path):
    global LAST_OBSERVED_CHECKPOINT_ID
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    sha = hashlib.sha256(raw).hexdigest()
    bound = _read_bound_records(path, sha)
    # A submission without its hash-bound records checkpoint is a torn read;
    # retry on the next polling heartbeat instead of inventing progress.
    if bound is None:
        return None
    metadata = bound["metadata"]
    record_sha = bound["sha256"]
    checkpoint_id = hashlib.sha256(raw + b"\nrecords:" + record_sha.encode("ascii")).hexdigest()
    directory = WORK / "score_observations"
    directory.mkdir(parents=True, exist_ok=True)
    if _observation_seen(directory, checkpoint_id):
        return None
    observed = now()
    prediction_path = _immutable_write_bytes(directory / f"{checkpoint_id}.submission.json", raw)
    records_path = _immutable_write_bytes(directory / f"{checkpoint_id}.records.json", bound["raw"])
    checkpoint_unix = metadata.get("last_checkpoint_unix")
    if not isinstance(checkpoint_unix, (int, float)) or isinstance(checkpoint_unix, bool):
        checkpoint_unix = None
    elif not STARTED <= float(checkpoint_unix) <= observed:
        checkpoint_unix = None
    score_result = _score_checkpoint_isolated(
        directory=directory, checkpoint_id=checkpoint_id,
        submission_path=prediction_path, records_path=records_path,
        metadata=metadata, observed=observed,
    )
    event = {
        "schema": "arc-submission-observation-v2",
        "checkpoint_id": checkpoint_id,
        "submission_file": prediction_path.name,
        "submission_sha256": sha,
        "records_file": records_path.name,
        "records_sha256": record_sha,
        "observed_unix": observed,
        "startup_inclusive_observed_seconds": observed - STARTED,
        "checkpoint_unix": checkpoint_unix,
        "checkpoint_sequence": metadata.get("checkpoint_sequence"),
        "record_count": metadata.get("last_checkpoint_record_count"),
        "last_completed_task": metadata.get("last_completed_task_checkpoint"),
        "time_basis": "hash-bound runner checkpoint when valid; otherwise observation clock",
        "generation_query_labels_read": False,
        "query_labels_read": False,
        "solver_query_labels_available": False,
        "public_scorer_query_labels_read": bool(
            (STATE.get("public_scorer") or {}).get("public_scorer_query_labels_read")
        ),
        "score_status": (
            "unavailable_labels_absent"
            if PUBLIC_SCORE_CONTEXT is None
            else "unavailable_scorer_failure"
        ),
        "official_top1_points": None,
        "official_top2_points": None,
    }
    if score_result is not None:
        score_path, score_raw, score = score_result
        event.update({
            "score_file": score_path.name,
            "score_sha256": hashlib.sha256(score_raw).hexdigest(),
            "score_status": "final" if score.get("completed_tasks") == score.get("task_count") else "interim",
            "expected_tasks": score.get("task_count"),
            "expected_queries": score.get("query_count"),
            "completed_tasks": sum(item.get("status") == "complete" for item in score.get("task_scores", [])),
            "completed_queries": score.get("completed_queries"),
            "available_queries": score.get("available_queries"),
            "official_top1_points": score.get("official_top1_points"),
            "official_top2_points": score.get("official_top2_points"),
            "official_top1_rate": score.get("official_top1_rate"),
            "official_top2_rate": score.get("official_top2_rate"),
            "timing": score.get("timing"),
        })
        _append_observation(directory, event)
        _write_score_curve(directory)
        STATE["public_scorer"]["public_scorer_query_labels_read"] = True
        STATE["public_scorer"]["solutions_sha256"] = (score.get("hashes") or {}).get("solutions_sha256")
        STATE["public_scorer"]["latest"] = {
            "checkpoint_id": checkpoint_id,
            "score_file": score_path.name,
            "score_status": event["score_status"],
            "official_top1_points": event["official_top1_points"],
            "official_top2_points": event["official_top2_points"],
        }
        print("ARC_PUBLIC_SCORE_OBSERVATION " + json.dumps(event, sort_keys=True), flush=True)
    else:
        _append_observation(directory, event)
        print("ARC_SUBMISSION_OBSERVATION " + json.dumps(event, sort_keys=True), flush=True)
    LAST_OBSERVED_CHECKPOINT_ID = checkpoint_id
    return event


def _mirror_submission(path, challenges):
    try:
        if not path.is_file():
            return False
        payload = json.loads(path.read_text())
        if not _valid_submission(payload, challenges):
            return False
        _atomic_submission(payload, challenges)
        _observe_submission(payload, path)
        return True
    except (OSError, ValueError, TypeError, RuntimeError):
        return False


def run_runner(phase_name, panel, baseline, ids, concurrency, budget, challenges):
    global RUNNER
    phase_dir = WORK / phase_name
    phase_dir.mkdir(exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(STATE["bundle"]["path"])
    env["ARC_OPENCODE_SAMPLING_SEED"] = "20260909"
    env["PYTHONUNBUFFERED"] = "1"
    lib_dirs = STATE.get("wheelhouse", {}).get("cuda_library_dirs", [])
    if lib_dirs:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(lib_dirs + [env.get("LD_LIBRARY_PATH", "")])
    cmd = runner_command(panel, baseline, phase_dir, ids, concurrency, budget)
    log = (phase_dir / "runner.log").open("w")
    started = now()
    RUNNER = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                              start_new_session=True)
    phase = {"argv": cmd, "pid": RUNNER.pid, "started_unix": started,
             "budget_seconds": budget, "concurrency": concurrency,
             "task_count": len(ids), "continuous_backfill": True}
    write_json(f"{phase_name.upper()}_STARTING.json", phase)
    deadline = min(STARTED + MAX_SECONDS - ARCHIVE_RESERVE, started + budget)
    last_heartbeat = 0.0
    while RUNNER.poll() is None and now() < deadline and not STOP_EVENT.is_set():
        if now() - last_heartbeat >= 5:
            emit_runtime_progress(phase_name, RUNNER, WORK / "vllm_server.log", deadline)
            _mirror_submission(phase_dir / "submission.json", challenges)
            last_heartbeat = now()
        time.sleep(2)
    if RUNNER.poll() is None:
        terminate_process(RUNNER, grace=10)
        phase["timed_out"] = True
    phase["returncode"] = RUNNER.returncode
    phase["finished_unix"] = now()
    records = phase_dir / "records.json"
    submission = phase_dir / "submission.json"
    _mirror_submission(submission, challenges)
    phase["records_exists"] = records.is_file()
    phase["submission_exists"] = submission.is_file()
    if records.is_file():
        try:
            phase["records_sha256"] = digest(records)
            phase["record_count"] = len(json.loads(records.read_text()).get("records", []))
        except Exception as exc:
            phase["records_read_error"] = f"{type(exc).__name__}: {exc}"
    terminate_process(RUNNER, grace=5)
    phase["process_group_cleanup_checked"] = True
    if phase.get("timed_out") or STATE.get("watchdog_fired"):
        phase["outcome_class"] = "budget_censored"
    elif phase.get("returncode") != 0:
        phase["outcome_class"] = "runner_infrastructure_or_protocol_failure"
    else:
        phase["outcome_class"] = "runner_completed"
    RUNNER = None
    STATE["phases"][phase_name] = phase
    write_json(f"{phase_name.upper()}_PHASE.json", phase)
    return phase, phase_dir


def archive_and_finish():
    terminate_process(RUNNER, grace=5)
    terminate_process(SERVER, grace=20)
    STOP_EVENT.set()
    # Promote the latest valid phase checkpoint before any archive or cleanup.
    challenge_path = STATE.get("competition", {}).get("path")
    challenges = None
    if challenge_path:
        try:
            challenges = _load_challenges(Path(challenge_path))
        except Exception:
            challenges = None
    if challenges is not None:
        for phase_dir in sorted(WORK.iterdir()) if WORK.is_dir() else []:
            if phase_dir.is_dir():
                _mirror_submission(phase_dir / "submission.json", challenges)
        if ROOT_SUBMISSION.is_file():
            try:
                _atomic_submission(json.loads(ROOT_SUBMISSION.read_text()), challenges)
            except Exception:
                pass
    cache_root = STATE.get("wheelhouse", {}).get("cache_root")
    if cache_root:
        shutil.rmtree(cache_root, ignore_errors=True)
        STATE["wheelhouse"]["cache_removed_after_shutdown"] = True
    STATE["server"]["stopped_unix"] = now()
    STATE["elapsed_seconds_before_archive"] = now() - STARTED
    STATE["status"] = STATE.get("status", "finished")
    write_json("RECEIPT_PREARCHIVE.json", STATE)
    archive = WORK / "submission_artifacts.tar.gz"
    if remaining() > 20:
        cmd = ["tar", "-czf", str(archive), "--exclude", "site", "--exclude", "wheels",
               "--exclude", archive.name, "-C", str(WORK), "."]
        try:
            subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=max(5, min(120, int(remaining() - 10))))
        except (OSError, subprocess.TimeoutExpired):
            STATE["archive_error"] = "archive command failed or exceeded remaining clock"
    if archive.is_file():
        STATE["archive"] = {"path": str(archive), "bytes": archive.stat().st_size,
                             "sha256": digest(archive)}
    STATE["elapsed_seconds"] = now() - STARTED
    STATE["remaining_seconds"] = remaining()
    write_json("FINAL_RECEIPT.json", STATE)


def main():
    global PUBLIC_SCORE_CONTEXT
    try:
        challenge_path = _competition_file(COMPETITION_MODE)
        challenges = _load_challenges(challenge_path)
        # The current visible test is the full attached evaluation set.  The
        # hidden branch likewise derives its complete task list at runtime.
        ids = sorted(challenges)
        random.Random(20260909).shuffle(ids)
        ordered_path = WORK / "ordered_challenges.json"
        ordered_path.write_text(json.dumps({task_id: challenges[task_id] for task_id in ids}) + "\n")
        STATE["competition"] = {
            "mode": COMPETITION_MODE,
            "path": str(challenge_path), "sha256": digest(challenge_path),
            "task_count": len(challenges), "selected_task_ids": ids,
            "selection": "all attached tasks; sorted IDs shuffled with Python Random seed 20260909",
            "task_order_seed": 20260909,
            "ordered_challenges_sha256": digest(ordered_path),
            "query_labels_read": False,
            "generation_query_labels_read": False,
            "public_scorer_query_labels_read": False,
        }
        STATE["training_task_ids"] = []
        STATE["public_task_ids"] = ids
        if COMPETITION_MODE == "visible_evaluation":
            try:
                # Resolve the read-only matching solution attachment.  The
                # separate scorer child is the only process that reads or
                # validates those labels; this setup writes only the
                # label-free panel copy and stays outside solver PRoot scratch.
                PUBLIC_SCORE_CONTEXT = _prepare_public_score_context(challenge_path, challenges)
            except (OSError, UnicodeDecodeError, ValueError, TypeError, RuntimeError) as exc:
                PUBLIC_SCORE_CONTEXT = None
                STATE["public_scorer"] = {
                    "available": False,
                    "mode": "visible_evaluation",
                    "reason": f"matching evaluation solutions unavailable: {type(exc).__name__}: {exc}",
                    "generation_query_labels_read": False,
                    "public_scorer_query_labels_read": False,
                    "solver_query_labels_available": False,
                }
        else:
            # Never probe sibling solution names or read solution contents in
            # the hidden competition rerun, even when an attachment happens
            # to contain such files.
            PUBLIC_SCORE_CONTEXT = None
            STATE["public_scorer"] = {
                "available": False,
                "mode": "hidden_test",
                "reason": "hidden test labels are unavailable; live public score is unavailable",
                "generation_query_labels_read": False,
                "public_scorer_query_labels_read": False,
                "solver_query_labels_available": False,
            }
        baseline = WORK / "empty_baseline.json"
        baseline.write_text("{}\n")
        _atomic_submission(_empty_submission(challenges), challenges)
        write_json("COMPETITION_INPUT.json", STATE["competition"])
        enforce_four_l4()
        bundle = unpack_embedded_bundle()
        prepare_runtime()
        proot_cpu_probe(bundle)
        model_root, site, runtime = prepare_assets()
        phase_deadline = STARTED + MAX_SECONDS - ARCHIVE_RESERVE
        start_server(model_root, site, runtime, phase_deadline)
        model_admission_request()
        budget = max(1, int(phase_deadline - now()))
        phase, phase_dir = run_runner("competition", ordered_path, baseline, ids, 16, budget, challenges)
        STATE["phases"]["competition"]["prediction_bank"] = {
            "submission": str(phase_dir / "submission.json"),
            "records": str(phase_dir / "records.json"),
            "raw_runner_log": str(phase_dir / "runner.log"),
        }
        STATE["status"] = "competition_predictions_banked" if phase.get("returncode") == 0 else "competition_phase_incomplete"
    except BaseException as exc:
        STATE["status"] = "budget_censored" if STATE.get("watchdog_fired") else "error"
        STATE["error"] = f"{type(exc).__name__}: {exc}"
        write_json("ERROR.json", STATE)
    finally:
        archive_and_finish()
        print(json.dumps(STATE, indent=2, sort_keys=True))
        print("ARC_KAGGLE_L4_SOLVER3_SUBMISSION_COMPLETE=true")
'''


def notebook(source: str, metadata: dict) -> dict:
    return {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": [
                "# Standalone Qwen3.8 NVFP4 OpenCode on four L4s\n", "\n",
                "The runtime reads the attached ARC-AGI-2 challenge file dynamically. A visible notebook run processes every task in `arc-agi_evaluation_challenges.json` with a 1,800-second internal wall clock and, when the matching evaluation solutions are attached, emits host-only public score observations from immutable checkpoints. A competition rerun uses every task in `arc-agi_test_challenges.json` with a 43,200-second internal clock and never probes solution files. Both paths continuously refill 16 concurrent solver slots and atomically preserve a full-shape `submission.json`; the solver receives prompt-only test inputs and no labels or scores.\n",
            ]},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
             "source": source.splitlines(keepends=True)},
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "arc2026_standalone": metadata,
            "kaggle": {
                "accelerator": "nvidiaL4", "dataSources": [
                    {"source": "jcole75/qwen38-27b-nvfp4-hf-snapshot", "datasetId": 0},
                    {"source": "jcole75/qwen38-vllm0271-cu130-packs-20260822bm", "datasetId": 1},
                    {"source": "jcole75/arc2026-qwen38-opencode-runtime", "datasetId": 2},
                ],
                "dockerImagePinnings": ["gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"],
                "isGpuEnabled": True, "isInternetEnabled": False, "language": "python", "sourceType": "notebook",
            },
        }, "nbformat": 4, "nbformat_minor": 5,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=OUT,
        help="generated notebook path (defaults to the historical notebook path)",
    )
    args = parser.parse_args()
    if not BUNDLE_ROOT.is_dir():
        raise SystemExit(f"verified v5 solver bundle is missing: {BUNDLE_ROOT}")
    base = load_base()
    base.BUNDLE_ROOT = BUNDLE_ROOT
    bundle_raw = base.bundle_archive()
    metadata = {
        "run_id": "opencode_kaggle_l4_full_eval_c16_20260909",
        "sandbox_protocol": "hardened-proot-offline-loopback-rlm-bridge-v1",
        "model_dataset": MODEL_DATASET, "wheel_dataset": WHEEL_DATASET, "runtime_dataset": RUNTIME_DATASET,
        "model_config_sha256": MODEL_CONFIG_SHA256, "wheel_manifest_sha256": WHEEL_MANIFEST_SHA256,
        "training_task_ids": [], "public_task_ids": [],
        "hidden_max_seconds": 43200.0, "visible_max_seconds": 1800.0,
        "hidden_archive_reserve_seconds": 600.0, "visible_archive_reserve_seconds": 300.0,
        "training_panel_sha256": None, "public_panel_sha256": None,
        "bundle_archive_sha256": hashlib.sha256(bundle_raw).hexdigest(),
        "training_provenance": "no embedded training panel; attached competition challenges only",
        "public_provenance": "full attached evaluation or hidden test input; visible host scorer only",
        "competition_attachment": "arc-prize-2026-arc-agi-2",
        "competition_files_visible_to_solver": False, "embedded_query_labels_deployed": False,
        "embedded_payload_contains_query_labels": False, "solver_query_labels_available": False,
        "generation_query_labels_read": False,
        "public_scorer_query_labels_read": False,
        "public_scorer_query_labels_read_scope": "visible evaluation scorer process only",
        "official_score_available": False,
        "public_score_observation": {
            "enabled": True,
            "visible_evaluation_only": True,
            "worker": "separate python -I process outside PRoot solver scratch",
            "inputs": "immutable prediction and records checkpoints plus matching evaluation solutions",
            "missing_label_behavior": "live score unavailable; never reported as zero",
        },
        "submission_policy": "standalone_opencode_all_challenge_ids",
        "per_task_budget_policy": "verified_v5_unbounded_stage_with_outer_clock",
        "server_protocol": {
            "model_id": "qwen38-l4-tp4-context262144-v2", "tensor_parallel_size": 4,
            "server_max_model_len": 262144, "max_num_batched_tokens": 8192,
            "kv_cache_memory_bytes": 8589934592, "speculative_config": {"method": "mtp", "num_speculative_tokens": 2},
            "context_size": 65536, "reasoning_variant": "xhigh", "output_limit": 32768,
            "concurrency": 16, "dynamic_admission": True, "visible_internal_budget_seconds": 1800,
            "hidden_internal_budget_seconds": 43200,
        },
    }
    source = submission_source(base, bundle_raw, metadata)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(notebook(source, metadata), indent=1) + "\n")
    print(args.output)
    print(json.dumps({"bundle_bytes": len(bundle_raw), "bundle_sha256": metadata["bundle_archive_sha256"],
                      "notebook_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
