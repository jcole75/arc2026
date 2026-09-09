#!/usr/bin/env python3
"""Observe the single-arm Qwen3.5-9B direct-RLM training run.

The task/output layout is the same as :mod:`run_rlm_vision_pair`: the one
registered ``text`` arm lives below ``<remote-root>/text``.  Scoring and task
projection are deliberately reused from the audited vision-pair observer and
the common training observer.  This adapter only supplies a different,
receipt-gated run context; it never sends labels or scores to the runner.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import threading
import time
from typing import Any, Iterator

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "opencode_rlm_all9b_training15_20260908"
CONTROL = ROOT / "eval_out" / RUN_ID
ARCHIVE = Path("/media/jcole75/8T/arc2026-runs") / RUN_ID
EXPECTED_CHALLENGE_SHA256 = (
    "8da48cdb70c3525764b6a5ae10be0db26df0163cbe6eee60c800898ead403dc0"
)
EXPECTED_MODEL_TEXT = "qwen3.5-9b"
ARM = "text"
ARMS = (ARM,)
SCHEMA_VERSION = "opencode-rlm-all9b-training15-dashboard-v1"


def _load_private_vision_observer():
    """Load the audited pair implementation without sharing mutable globals.

    The pair observer parameterizes module-level paths and arm names.  The
    dashboard server is threaded and the managed observer can import this
    adapter in another process, so importing the ordinary pair module here
    would let one run's temporary context overwrite the other.  A private
    training-observer dependency is assigned on the private pair instance;
    the ordinary import registry entry is never replaced.
    """
    scripts = Path(__file__).resolve().parent
    training_name = "_all9b_training_observer_runtime"
    vision_name = "_all9b_vision_observer_runtime"
    training_spec = importlib.util.spec_from_file_location(
        training_name, scripts / "observe_opencode_rlm_training15.py"
    )
    if training_spec is None or training_spec.loader is None:
        raise ImportError("cannot load private RLM training observer")
    training_module = importlib.util.module_from_spec(training_spec)
    sys.modules[training_name] = training_module
    training_spec.loader.exec_module(training_module)
    vision_spec = importlib.util.spec_from_file_location(
        vision_name, scripts / "observe_opencode_rlm_vision_pair_training15.py"
    )
    if vision_spec is None or vision_spec.loader is None:
        raise ImportError("cannot load private RLM vision observer")
    vision_module = importlib.util.module_from_spec(vision_spec)
    sys.modules[vision_name] = vision_module
    vision_spec.loader.exec_module(vision_module)
    vision_module.training_observer = training_module
    return vision_module


vision_observer = _load_private_vision_observer()
_VISION_LOCK = threading.RLock()


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return {}


def _plan_path() -> Path:
    bundle = CONTROL / "bundle/PLAN.json"
    if bundle.is_file():
        return bundle
    plan = CONTROL / "PLAN.json"
    if plan.is_file():
        return plan
    # A draft is useful for provenance while it remains explicitly hidden;
    # only a matching dispatch receipt can activate it below.
    return CONTROL / "DRAFT_PLAN.json"


def _challenge_path(plan: dict[str, Any]) -> Path:
    bundle = CONTROL / "bundle/challenges.json"
    if bundle.is_file():
        return bundle
    panel = plan.get("panel") if isinstance(plan.get("panel"), dict) else {}
    declared = plan.get("challenges_path") or plan.get("panel_path") or panel.get("path")
    if isinstance(declared, str) and declared:
        candidate = Path(declared)
        if not candidate.is_absolute():
            # Frozen plans use workspace-relative paths such as
            # ``eval_out/.../bundle/challenges.json``.  Resolve those against
            # the checkout, never beneath the new run by accident.
            candidate = ROOT / candidate
        return candidate
    return CONTROL / "challenges.json"


def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _plan_hashes(path: Path) -> set[str]:
    raw = _sha256(path)
    result = {raw} if raw else set()
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        canonical = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        canonical = None
    if canonical is not None:
        result.add(hashlib.sha256(canonical).hexdigest())
    return result


def _receipt_claims(receipt: dict[str, Any]) -> set[str]:
    values: set[str] = set()
    for key in ("plan_sha256", "manifest_sha256", "plan_hash", "bundle_sha256"):
        value = receipt.get(key)
        if isinstance(value, str) and value:
            values.add(value)
    return values


def _model_value(plan: dict[str, Any]) -> str:
    candidates: list[Any] = [plan.get("model"), plan.get("model_id")]
    treatment = (plan.get("treatment_model_and_server")
                 if isinstance(plan.get("treatment_model_and_server"), dict)
                 else plan.get("treatment_model"))
    if isinstance(treatment, dict):
        candidates.extend((treatment.get("model_family"), treatment.get("model"),
                           treatment.get("root_model_id"), treatment.get("model_id")))
    for value in candidates:
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _remote_spec(plan: dict[str, Any], receipt: dict[str, Any]) -> dict[str, Any]:
    plan_remote = plan.get("remote") if isinstance(plan.get("remote"), dict) else {}
    receipt_remote = receipt.get("remote") if isinstance(receipt.get("remote"), dict) else {}

    def first(*values: Any) -> Any:
        for value in values:
            if value not in (None, ""):
                return value
        return None

    host = first(plan.get("remote_host"), plan.get("host"), plan_remote.get("host"),
                 receipt.get("remote_host"), receipt.get("host"), receipt_remote.get("host"))
    port = first(plan.get("remote_port"), plan_remote.get("port"),
                 receipt.get("remote_port"), receipt_remote.get("port"))
    key = first(plan.get("ssh_key"), plan_remote.get("ssh_key"),
                receipt.get("ssh_key"), receipt_remote.get("ssh_key"))
    root = first(plan.get("remote_output"), plan.get("remote_root"), plan_remote.get("root"),
                 plan_remote.get("output"), receipt.get("remote_output"),
                 receipt.get("remote_root"), receipt_remote.get("root"), receipt_remote.get("output"))
    return {"host": host, "port": port, "ssh_key": key, "root": root}


def _dispatch() -> tuple[dict[str, Any], dict[str, Any], str | None]:
    path = _plan_path()
    plan = _read(path)
    if not isinstance(plan, dict) or not plan:
        return {}, {}, "plan_missing"
    if plan.get("run_id") != RUN_ID:
        return plan, {}, "plan_run_id_mismatch"
    panel = plan.get("panel") if isinstance(plan.get("panel"), dict) else {}
    challenge_claim = (plan.get("challenge_sha256")
                       or plan.get("panel_challenge_sha256")
                       or panel.get("challenge_sha256"))
    challenge_path = _challenge_path(plan)
    if challenge_claim != EXPECTED_CHALLENGE_SHA256:
        return plan, {}, "challenge_hash_mismatch"
    if _sha256(challenge_path) != EXPECTED_CHALLENGE_SHA256:
        return plan, {}, "challenge_file_mismatch_or_missing"
    model = _model_value(plan).lower()
    if "qwen3.5-9b" not in model and "qwen35-9b" not in model:
        return plan, {}, "model_mismatch"
    receipt = _read(CONTROL / "DISPATCH_RECEIPT.json")
    if not isinstance(receipt, dict) or not receipt:
        return plan, {}, "dispatch_receipt_missing"
    receipt_run = receipt.get("run_id") or receipt.get("run")
    if receipt_run != RUN_ID:
        return plan, receipt, "dispatch_run_id_mismatch"
    if not (_plan_hashes(path) & _receipt_claims(receipt)):
        return plan, receipt, "dispatch_plan_hash_mismatch"
    remote = _remote_spec(plan, receipt)
    if not isinstance(remote.get("host"), str) or not remote["host"]:
        return plan, receipt, "remote_host_missing"
    if not isinstance(remote.get("root"), str) or not remote["root"].startswith("/"):
        return plan, receipt, "remote_root_missing"
    if not isinstance(remote.get("ssh_key"), str) or not remote["ssh_key"].startswith("/"):
        return plan, receipt, "ssh_key_missing"
    return plan, receipt, None


def _inactive(reason: str, plan: dict[str, Any] | None = None) -> dict[str, Any]:
    plan = plan if isinstance(plan, dict) else {}
    model = _model_value(plan) or "Qwen3.5-9B"
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "run": "rlmall9b",
        "run_id": RUN_ID,
        "title": "PUBLIC TRAINING · RLM all-Qwen3.5-9B · text · 15 tasks",
        "scope": "PUBLIC TRAINING",
        "status": "unavailable",
        "state": {"name": "unavailable", "active": False, "final": False},
        "visible": False,
        "activated": False,
        "activation_reason": reason,
        "model": model,
        "variant": "Single text arm; Qwen3.5-9B root and helper",
        "training_only": True,
        "labels_used_only_host_side": True,
        "arms": [],
        "rows": [],
        "expected_tasks": 15,
        "completed_tasks": 0,
        "expected_queries": 15,
        "completed_queries": 0,
        "score_available": False,
        "scores": None,
        "tokens": None,
        "source_asof": None,
        "source": {
            "kind": "arc2_public_training",
            "challenge_sha256": EXPECTED_CHALLENGE_SHA256,
            "archive_root": str(ARCHIVE),
            "plan_path": str(_plan_path()),
            "task_count": 15,
            "query_count": 15,
            "query_outputs_on_remote": False,
            "query_labels_used_only_host_side": True,
        },
        "provenance": (
            "PUBLIC TRAINING · Qwen3.5-9B direct RLM text arm. Hidden until a matching "
            "dispatch receipt binds the frozen plan; scores remain host-side only."
        ),
    }


def _source_asof(plan: dict[str, Any], receipt: dict[str, Any]) -> str | None:
    live = _read(CONTROL / "LIVE_STATUS.json")
    prior_sync = live.get("sync_observed_unix") if isinstance(live, dict) \
        and live.get("sync_status") == "synced" else None
    for value in (prior_sync, receipt.get("observed_unix"), receipt.get("dispatched_unix"),
                  plan.get("source_asof")):
        try:
            if value is not None:
                return datetime.fromtimestamp(float(value), timezone.utc).isoformat()
        except (TypeError, ValueError, OSError, OverflowError):
            continue
    return None


def _source_asof_domain() -> str:
    live = _read(CONTROL / "LIVE_STATUS.json")
    if isinstance(live, dict) and live.get("sync_status") == "synced":
        return "local successful sync observation"
    return "dispatch receipt fallback; no successful sync observed"


@contextmanager
def _vision_context(plan: dict[str, Any], receipt: dict[str, Any]) -> Iterator[None]:
    """Temporarily parameterize the audited pair observer for this one arm."""
    remote = _remote_spec(plan, receipt)
    ssh = ["ssh", "-i", str(remote["ssh_key"]), "-o", "BatchMode=yes",
           "-o", "ConnectTimeout=10"]
    if remote.get("port") not in (None, ""):
        ssh.extend(["-p", str(remote["port"])])
    previous = {
        "ROOT": vision_observer.ROOT,
        "CONTROL": vision_observer.CONTROL,
        "ARCHIVE": vision_observer.ARCHIVE,
        "REMOTE": vision_observer.REMOTE,
        "SSH_OPTIONS": vision_observer.SSH_OPTIONS,
        "ARMS": vision_observer.ARMS,
    }
    vision_observer.ROOT = ROOT
    vision_observer.CONTROL = CONTROL
    vision_observer.ARCHIVE = ARCHIVE
    vision_observer.REMOTE = f"{remote['host']}:{str(remote['root']).rstrip('/')}/"
    vision_observer.SSH_OPTIONS = shlex.join(ssh)
    vision_observer.ARMS = ARMS
    try:
        yield
    finally:
        for key, value in previous.items():
            setattr(vision_observer, key, value)


def _normalize(payload: dict[str, Any], plan: dict[str, Any], receipt: dict[str, Any]) -> dict[str, Any]:
    result = dict(payload)
    result.update({
        "schema_version": SCHEMA_VERSION,
        "run": "rlmall9b",
        "run_id": RUN_ID,
        "title": "PUBLIC TRAINING · RLM all-Qwen3.5-9B · text · 15 tasks",
        "scope": "PUBLIC TRAINING",
        "training_only": True,
        "labels_used_only_host_side": True,
        "visible": True,
        "activated": True,
        "activation_reason": None,
        "model": _model_value(plan) or "Qwen3.5-9B",
        "variant": "Single text arm; Qwen3.5-9B root and depth-one helper",
        "provenance": (
            "PUBLIC TRAINING · fixed ARC-AGI-2 training15 panel · Qwen3.5-9B root "
            "and same-model helper · text-only RLM. This is a single-arm comparison, "
            "not public-evaluation evidence; query labels and scores remain host-side."
        ),
    })
    result["source_asof"] = _source_asof(plan, receipt)
    result["source_asof_domain"] = _source_asof_domain()
    source = dict(result.get("source") or {})
    source.update({
        "kind": "arc2_public_training",
        "challenge_sha256": EXPECTED_CHALLENGE_SHA256,
        "task_count": result.get("expected_tasks", len(plan.get("task_ids") or [])),
        "query_count": result.get("expected_queries", 15),
        "task_ids": [str(item) for item in plan.get("task_ids") or source.get("task_ids") or []],
        "query_outputs_on_remote": False,
        "query_labels_used_only_host_side": True,
        "archive_root": str(ARCHIVE),
        "remote_run_root": _remote_spec(plan, receipt).get("root"),
        "arm": ARM,
        "vision": False,
    })
    result["source"] = source
    normalized_arms = []
    for arm in result.get("arms") or []:
        if arm.get("arm") != ARM:
            continue
        value = dict(arm)
        value.update({
            "arm": ARM,
            "vision": False,
            "run": "rlmall9b",
            "run_id": RUN_ID,
            "title": "PUBLIC TRAINING · RLM all-Qwen3.5-9B · text · 15 tasks",
            "model": _model_value(plan) or "Qwen3.5-9B",
            "variant": "Single text arm; Qwen3.5-9B root and depth-one helper",
            "provenance": (
                "PUBLIC TRAINING · Qwen3.5-9B direct RLM text arm on the fixed "
                "training15 panel; host-only training equivalents."
            ),
        })
        arm_source = dict(value.get("source") or {})
        arm_source.update({"arm": ARM, "vision": False,
                           "matched_pair": RUN_ID,
                           "challenge_sha256": EXPECTED_CHALLENGE_SHA256,
                           "archive_root": str(ARCHIVE)})
        value["source"] = arm_source
        normalized_arms.append(value)
    result["arms"] = normalized_arms
    result["rows"] = [dict(row, arm=ARM, vision=False) for row in (result.get("rows") or [])
                      if row.get("arm") in (None, ARM)]
    result["completed_tasks"] = (result.get("completed_tasks") or {}).get(ARM, 0) \
        if isinstance(result.get("completed_tasks"), dict) else result.get("completed_tasks", 0)
    result["completed_queries"] = (result.get("completed_queries") or {}).get(ARM, 0) \
        if isinstance(result.get("completed_queries"), dict) else result.get("completed_queries", 0)
    result["state"] = dict(result.get("state") or {})
    result["state"]["active"] = result.get("status") in {"queued", "running"}
    result["state"]["final"] = result.get("status") in {"complete", "unfinished", "failed"}
    return result


def snapshot() -> dict[str, Any]:
    plan, receipt, reason = _dispatch()
    if reason:
        return _inactive(reason, plan)
    with _VISION_LOCK:
        with _vision_context(plan, receipt):
            return _normalize(vision_observer.snapshot(), plan, receipt)


def _write_snapshot(payload: dict[str, Any]) -> None:
    CONTROL.mkdir(parents=True, exist_ok=True)
    temporary = CONTROL / "LIVE_STATUS.json.tmp"
    destination = CONTROL / "LIVE_STATUS.json"
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)


def sync_once() -> dict[str, Any]:
    """Synchronize one narrow, explicitly dispatched arm; never start work."""
    plan, receipt, reason = _dispatch()
    if reason:
        result = _inactive(reason, plan)
        result["sync_status"] = "not_synced"
        return result
    try:
        with _VISION_LOCK:
            with _vision_context(plan, receipt):
                vision_observer._sync()
                for arm in ARMS:
                    vision_observer._score_arm(arm)
                payload = _normalize(vision_observer.snapshot(), plan, receipt)
                observed = time.time()
                payload["source_asof"] = datetime.fromtimestamp(observed, timezone.utc).isoformat()
                payload["source_asof_domain"] = "local successful sync observation"
                payload["sync_observed_unix"] = observed
        payload["sync_status"] = "synced"
        payload["sync_error"] = None
    except Exception as exc:
        payload = snapshot()
        payload["sync_status"] = "error"
        payload["sync_error"] = f"{type(exc).__name__}: {exc}"
    _write_snapshot(payload)
    return payload


def should_keep_observing() -> bool:
    current = snapshot()
    return bool(current.get("activated") and (current.get("state") or {}).get("active"))
