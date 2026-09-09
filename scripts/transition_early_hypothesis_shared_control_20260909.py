#!/usr/bin/env python3
"""Guarded transition for the dormant early-hypothesis shared-control queue.

The default command is a read-only preflight.  ``--apply`` is intentionally
separate and requires ``--confirm-live-transition``.  The live apply path is
fail-closed: it checks exact argv/PIDs, descendants, remote lifecycle markers,
and frozen hashes before stopping anything.  A partial transition leaves a
local receipt and refuses an implicit retry.

This script does not score, launch a model, or stop a process during tests.
The root agent is the only caller authorized to run the live apply path.
"""
from __future__ import annotations

import argparse
import base64
import copy
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path("/media/jcole75/8T/arc2026-runs")
EVAL_OUT = ROOT / "eval_out"
TRANSITION_ROOT = ARCHIVE / "opencode_early_hypothesis_shared_control_transition_20260909"
TRANSITION_ID = "opencode_early_hypothesis_shared_control_transition_20260909"

REMOTE_HOST = "ubuntu@192.222.56.189"
REMOTE_KEY = Path("/home/jcole75/.ssh/tpu_key")
REMOTE_RUNS = "/lambda/nfs/east-3/arc2026-drm/runs"
REMOTE_BUNDLES = "/lambda/nfs/east-3/arc2026-drm/bundles"
REMOTE_PYTHON = "/lambda/nfs/east-3/arc2026-drm/venv/bin/python"
REMOTE_SSH_PREFIX = ("ssh", "-i", str(REMOTE_KEY), "-o", "BatchMode=yes",
                     "-o", "ConnectTimeout=10", REMOTE_HOST)

EARLY_CONTROL = "opencode_rlm_27b_early_hypothesis_control_random15_20260909_importfix1"
EARLY_TREATMENT = "opencode_rlm_27b_early_hypothesis_random15_20260909_importfix1"
NATIVE_CONTROL = "opencode_rlm_27b_native_continue_control_random15_20260909_importfix1"
NATIVE_TREATMENT = "opencode_rlm_27b_native_continue_random15_20260909_importfix1"

EARLY_CONTROL_REMOTE = f"{REMOTE_RUNS}/{EARLY_CONTROL}"
EARLY_TREATMENT_REMOTE = f"{REMOTE_RUNS}/{EARLY_TREATMENT}"
NATIVE_CONTROL_REMOTE = f"{REMOTE_RUNS}/{NATIVE_CONTROL}"
NATIVE_TREATMENT_REMOTE = f"{REMOTE_RUNS}/{NATIVE_TREATMENT}"
EARLY_TREATMENT_REMOTE_BUNDLE = f"{REMOTE_BUNDLES}/{EARLY_TREATMENT}"

EARLY_CONTROL_LOCAL = ARCHIVE / EARLY_CONTROL
EARLY_TREATMENT_LOCAL = ARCHIVE / EARLY_TREATMENT
EARLY_TREATMENT_BUNDLE = EARLY_TREATMENT_LOCAL / "bundle"
EARLY_TREATMENT_EVAL = EVAL_OUT / EARLY_TREATMENT
EARLY_CONTROL_EVAL = EVAL_OUT / EARLY_CONTROL

EARLY_CAPTURE_ROOT = ARCHIVE / "opencode_early_hypothesis_host_candidates_20260909_importfix1"
EARLY_CAPTURE_CONTROL = EARLY_CAPTURE_ROOT / "control"
EARLY_CAPTURE_TREATMENT = EARLY_CAPTURE_ROOT / "treatment"
EARLY_TREATMENT_CAPTURE_CONFIG = EARLY_CAPTURE_TREATMENT / "CONFIG.json"
EARLY_TREATMENT_CAPTURE_V2 = EARLY_CAPTURE_TREATMENT / "CONFIG.executionv2.json"

CAPTURE_SCRIPT = ROOT / "scripts/capture_registered_arc_candidates_20260909.py"
OBSERVER_SCRIPT = ROOT / "scripts/observe_opencode_eval15_pair.py"

EXPECTED_PLAN_SHA = "5d74b51dc3a24e58e58c2f179fce0ea67972899412ad98156ddc985134402cbd"
EXPECTED_COMMANDS_SHA = "55d147f64e0b922d88a115292ee42797bd041faacfce9f1eaca4fd47c33ebf53"
EXPECTED_EARLY_CONTROL_PLAN_SHA = "9da2c91467d06c304e3314d6dd2e3e67132eb33d13a090c9a47b033cb45809c6"
EXPECTED_CHALLENGE_SHA = "d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0"
EXPECTED_PANEL_SHA = "9efad2b107f94130711761b14e9d606f28d881897ec823d3e5a3b229b2385e5e"

REMOTE_EARLY_CONTROL_CONTROLLER_PID = 705011
REMOTE_EARLY_TREATMENT_CONTROLLER_PID = 705018
LOCAL_EARLY_CONTROL_WATCHER_PID = 1596844
LOCAL_EARLY_TREATMENT_WATCHER_PID = 1596845
LOCAL_EARLY_CONTROL_OBSERVER_PID = 1597020
LOCAL_EARLY_TREATMENT_OBSERVER_PID = 1597028


class TransitionError(RuntimeError):
    """A fail-closed transition admission or mutation error."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    try:
        return sha256_bytes(path.read_bytes())
    except OSError as exc:
        raise TransitionError(f"cannot hash {path}: {exc}") from exc


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TransitionError(f"cannot read JSON {path}: {exc}") from exc


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(dict(value), indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def local_argv(pid: int, *, proc_root: Path = Path("/proc")) -> list[str]:
    path = proc_root / str(pid) / "cmdline"
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise TransitionError(f"PID {pid} is not readable: {exc}") from exc
    argv = [part.decode("utf-8", errors="strict") for part in raw.split(b"\0") if part]
    if not argv:
        raise TransitionError(f"PID {pid} has an empty argv")
    return argv


def local_state(pid: int, *, proc_root: Path = Path("/proc")) -> str:
    try:
        text = (proc_root / str(pid) / "stat").read_text(encoding="ascii")
    except OSError as exc:
        raise TransitionError(f"PID {pid} state is unreadable: {exc}") from exc
    # The comm field can contain spaces/parens; the state is after the final ')'.
    try:
        return text.rsplit(")", 1)[1].split()[0]
    except (IndexError, ValueError) as exc:
        raise TransitionError(f"PID {pid} has malformed stat data") from exc


def local_children(pid: int, *, proc_root: Path = Path("/proc")) -> list[int]:
    children: list[int] = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        stat = entry / "stat"
        try:
            text = stat.read_text(encoding="ascii")
            ppid = int(text.rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        if ppid == pid:
            children.append(int(entry.name))
    return sorted(children)


@dataclasses.dataclass(frozen=True)
class LocalTarget:
    name: str
    pid: int
    argv: tuple[str, ...]


def local_targets() -> tuple[LocalTarget, ...]:
    return (
        LocalTarget(
            "early_control_capture_v1", LOCAL_EARLY_CONTROL_WATCHER_PID,
            ("/usr/bin/python3", "-u", str(CAPTURE_SCRIPT), "--config",
             str(EARLY_CAPTURE_CONTROL / "CONFIG.json")),
        ),
        LocalTarget(
            "early_treatment_capture_v1", LOCAL_EARLY_TREATMENT_WATCHER_PID,
            ("/usr/bin/python3", "-u", str(CAPTURE_SCRIPT), "--config",
             str(EARLY_CAPTURE_TREATMENT / "CONFIG.json")),
        ),
        LocalTarget(
            "early_control_observer_v1", LOCAL_EARLY_CONTROL_OBSERVER_PID,
            ("/usr/bin/python3", "-u", str(OBSERVER_SCRIPT), "--control",
             str(EARLY_CONTROL_EVAL), "--archive", str(EARLY_CONTROL_LOCAL),
             "--remote-root", EARLY_CONTROL_REMOTE, "--early-capture-config",
             str(EARLY_CAPTURE_CONTROL / "CONFIG.json")),
        ),
        LocalTarget(
            "early_treatment_observer_v1", LOCAL_EARLY_TREATMENT_OBSERVER_PID,
            ("/usr/bin/python3", "-u", str(OBSERVER_SCRIPT), "--control",
             str(EARLY_TREATMENT_EVAL), "--archive", str(EARLY_TREATMENT_LOCAL),
             "--remote-root", EARLY_TREATMENT_REMOTE, "--early-capture-config",
             str(EARLY_CAPTURE_TREATMENT / "CONFIG.json")),
        ),
    )


def remote_controller_argv(run_id: str) -> list[str]:
    bundle = f"{REMOTE_BUNDLES}/{run_id}"
    return [REMOTE_PYTHON, "-u", f"{bundle}/scripts/run_rlm_vision_pair.py",
            "--bundle", bundle]


def _require_equal(label: str, observed: Any, expected: Any) -> None:
    if observed != expected:
        raise TransitionError(f"{label} mismatch: observed={observed!r} expected={expected!r}")


def validate_local_targets(
    targets: Sequence[LocalTarget],
    *,
    argv_reader: Callable[[int], list[str]] = local_argv,
    state_reader: Callable[[int], str] = local_state,
    children_reader: Callable[[int], list[int]] = local_children,
) -> list[dict[str, Any]]:
    seen: set[int] = set()
    receipt: list[dict[str, Any]] = []
    for target in targets:
        if target.pid in seen:
            raise TransitionError(f"duplicate local PID {target.pid}")
        seen.add(target.pid)
        observed = argv_reader(target.pid)
        _require_equal(f"{target.name} argv", observed, list(target.argv))
        state = state_reader(target.pid)
        if state not in {"S", "D"}:
            raise TransitionError(f"{target.name} PID {target.pid} is not waiting: state={state!r}")
        children = children_reader(target.pid)
        if children:
            raise TransitionError(f"{target.name} owns live children: {children}")
        receipt.append({"name": target.name, "pid": target.pid, "argv": observed,
                        "state": state, "children": children})
    return receipt


def remote_probe_code(pids: Mapping[str, int]) -> str:
    roots = {"early_control": EARLY_CONTROL_REMOTE, "early_treatment": EARLY_TREATMENT_REMOTE}
    return r'''
import json, os, pathlib
pids = %s
marker_names = [
    "STARTED", "STARTED.json", "GLOBAL_STARTED_UNIX", "SERVER_READY", "SERVER_READY.json",
    "TERMINAL", "COMPLETED", "FAILED", "SKIPPED_REFERENCE.json",
    "text/STARTED", "text/STARTED.json", "text/GLOBAL_STARTED_UNIX", "text/SERVER_READY", "text/SERVER_READY.json",
    "text/TERMINAL", "text/COMPLETED", "text/FAILED",
]
roots = %s
def argv(pid):
    raw = pathlib.Path("/proc") / str(pid) / "cmdline"
    try: return [x.decode("utf-8", "strict") for x in raw.read_bytes().split(bytes([0])) if x]
    except OSError: return None
def state(pid):
    try: return pathlib.Path("/proc") .joinpath(str(pid), "stat").read_text().rsplit(")",1)[1].split()[0]
    except OSError: return None
def children(pid):
    result=[]
    for item in pathlib.Path("/proc").iterdir():
        if not item.name.isdigit(): continue
        try: ppid=int(item.joinpath("stat").read_text().rsplit(")",1)[1].split()[1])
        except (OSError,IndexError,ValueError): continue
        if ppid == pid: result.append(int(item.name))
    return sorted(result)
out={"processes":{},"markers":{}}
for name,pid in pids.items(): out["processes"][name]={"pid":pid,"argv":argv(pid),"state":state(pid),"children":children(pid)}
for name,root in roots.items():
    out["markers"][name]=[x for x in marker_names if pathlib.Path(root,x).exists()]
print(json.dumps(out, sort_keys=True))
''' % (repr(dict(pids)), repr(dict(roots)))


def run_ssh(code: str, *, runner: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> dict[str, Any]:
    result = runner(remote_python_argv(code),
                    check=False, capture_output=True, text=True, timeout=30)
    if result.returncode != 0:
        raise TransitionError(f"remote probe failed ({result.returncode}): {result.stderr[-1000:]}")
    try:
        value = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise TransitionError(f"remote probe returned invalid JSON: {result.stdout[-1000:]}") from exc
    if not isinstance(value, dict):
        raise TransitionError("remote probe returned a non-object")
    return value


def remote_python_argv(code: str) -> list[str]:
    encoded = base64.b64encode(code.encode("utf-8")).decode("ascii")
    wrapper = "import base64,sys;exec(base64.b64decode(sys.argv[1]))"
    # The remote command contains only a fixed wrapper and base64 data.  Run
    # paths/PIDs never become shell syntax in the SSH command string.
    return [*REMOTE_SSH_PREFIX, "python3", "-c", shlex.quote(wrapper), encoded]


def run_remote_command(
    code: str, *,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> subprocess.CompletedProcess:
    return runner(remote_python_argv(code), check=False, capture_output=True,
                  text=True, timeout=60)


def validate_remote_probe(probe: Mapping[str, Any]) -> dict[str, Any]:
    expected = {
        "early_control_controller": (REMOTE_EARLY_CONTROL_CONTROLLER_PID, remote_controller_argv(EARLY_CONTROL)),
        "early_treatment_controller": (REMOTE_EARLY_TREATMENT_CONTROLLER_PID, remote_controller_argv(EARLY_TREATMENT)),
    }
    processes = probe.get("processes")
    markers = probe.get("markers")
    if not isinstance(processes, Mapping) or not isinstance(markers, Mapping):
        raise TransitionError("remote probe shape is invalid")
    receipt = []
    for name, (pid, expected_argv) in expected.items():
        row = processes.get(name)
        if not isinstance(row, Mapping):
            raise TransitionError(f"remote process evidence missing for {name}")
        _require_equal(f"{name} PID", row.get("pid"), pid)
        _require_equal(f"{name} argv", row.get("argv"), expected_argv)
        if row.get("state") not in {"S", "D"}:
            raise TransitionError(f"{name} is not waiting: state={row.get('state')!r}")
        children = row.get("children")
        if children:
            raise TransitionError(f"{name} owns live children: {children}")
        receipt.append(dict(row, name=name))
    for name in ("early_control", "early_treatment"):
        found = markers.get(name)
        if not isinstance(found, list):
            raise TransitionError(f"remote marker evidence missing for {name}")
        if found:
            raise TransitionError(f"{name} already has lifecycle markers: {found}")
    return {"processes": receipt, "markers": {"early_control": [], "early_treatment": []}}


def local_bundle_paths() -> tuple[Path, ...]:
    return (
        EARLY_TREATMENT_EVAL / "PLAN.json",
        EARLY_TREATMENT_EVAL / "COMMANDS.json",
        EARLY_TREATMENT_BUNDLE / "PLAN.json",
        EARLY_TREATMENT_BUNDLE / "COMMANDS.json",
        EARLY_TREATMENT_BUNDLE / "SHA256SUMS",
    )


def backup_paths() -> tuple[Path, ...]:
    return (
        *local_bundle_paths(),
        EARLY_CONTROL_EVAL / "PLAN.json",
        EARLY_CONTROL_EVAL / "COMMANDS.json",
        EARLY_CONTROL_EVAL / "DISPATCH_RECEIPT.json",
        EARLY_CONTROL_LOCAL / "bundle/PLAN.json",
        EARLY_CONTROL_LOCAL / "bundle/COMMANDS.json",
        EARLY_CONTROL_LOCAL / "bundle/SHA256SUMS",
        EARLY_TREATMENT_EVAL / "DISPATCH_RECEIPT.json",
        EARLY_CONTROL_LOCAL / "DISPATCH_RECEIPT.json",
        EARLY_TREATMENT_LOCAL / "DISPATCH_RECEIPT.json",
        EARLY_CAPTURE_CONTROL / "CONFIG.json",
        EARLY_CAPTURE_CONTROL / "WATCH_LAUNCH.json",
        EARLY_CAPTURE_TREATMENT / "CONFIG.json",
        EARLY_CAPTURE_TREATMENT / "WATCH_LAUNCH.json",
    )


def backup_local(paths: Iterable[Path], destination: Path) -> list[str]:
    import shutil
    copied: list[str] = []
    for path in paths:
        if not path.exists():
            continue
        if path.is_symlink():
            resolved = path.resolve()
            if not resolved.is_file() or not (resolved.is_relative_to(ARCHIVE) or resolved.is_relative_to(ROOT)):
                raise TransitionError(f"refusing to back up unsafe symlink {path}")
        elif not path.is_file():
            raise TransitionError(f"refusing to back up non-regular path {path}")
        relative = Path("local") / path.as_posix().lstrip("/").replace("/", "_")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        copied.append(str(path))
    return copied


def rewrite_sums(manifest: Path, changed: Mapping[str, Path]) -> str:
    if manifest.is_symlink() or not manifest.is_file():
        raise TransitionError(f"manifest is not a regular file: {manifest}")
    rows: list[str] = []
    seen: set[str] = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        if name in seen:
            raise TransitionError(f"duplicate manifest entry {name}")
        seen.add(name)
        path = changed.get(name, manifest.parent / name)
        if not path.is_file() or path.is_symlink():
            raise TransitionError(f"manifest path is not a regular file: {path}")
        rows.append(f"{sha256_file(path)}  {name}")
    payload = ("\n".join(rows) + "\n").encode("utf-8")
    atomic_bytes(manifest, payload)
    return sha256_bytes(payload)


def update_predecessor(plan: Mapping[str, Any], *, predecessor: str) -> dict[str, Any]:
    value = copy.deepcopy(dict(plan))
    _require_equal("treatment run_id", value.get("run_id"), EARLY_TREATMENT)
    _require_equal("treatment remote_output", value.get("remote_output"), EARLY_TREATMENT_REMOTE)
    _require_equal("treatment early factor", value.get("early_runnable_hypothesis"), True)
    value["predecessor"] = predecessor
    value["predecessor_summary_path"] = f"{predecessor}/COMPLETED"
    value["predecessor_assignment"] = "required successful native treatment before the early-hypothesis treatment arm"
    value["predecessor_assignment_note"] = (
        "Early control is an exploratory shared-reference duplicate and was skipped before inference; "
        "the treatment remains chained after the native treatment."
    )
    contract = value.get("predecessor_contract")
    if isinstance(contract, dict):
        contract["path"] = predecessor
        contract["summary_path"] = f"{predecessor}/COMPLETED"
    return value


def update_commands(commands: Mapping[str, Any], *, predecessor: str) -> dict[str, Any]:
    value = copy.deepcopy(dict(commands))
    _require_equal("command run_id", value.get("run_id"), EARLY_TREATMENT)
    _require_equal("command early factor", value.get("early_runnable_hypothesis"), True)
    value["predecessor"] = predecessor
    value["transition_rebind"] = {
        "transition_id": TRANSITION_ID,
        "shared_control_reference": NATIVE_CONTROL,
        "control_status": "SKIPPED_REFERENCE",
    }
    return value


def skip_reference_receipt() -> dict[str, Any]:
    reference_plan = EVAL_OUT / NATIVE_CONTROL / "PLAN.json"
    return {
        "schema": "opencode-skipped-reference-v1",
        "status": "SKIPPED_REFERENCE",
        "run_id": EARLY_CONTROL,
        "skipped_run_id": EARLY_CONTROL,
        "reference_run_id": NATIVE_CONTROL,
        "reference_plan_sha256": sha256_file(reference_plan),
        "skipped_plan_sha256": EXPECTED_EARLY_CONTROL_PLAN_SHA,
        "treatment_run_id": EARLY_TREATMENT,
        "reason": "shared_model_facing_reference",
        "started_before_skip": False,
        "score_available": False,
        "success_marker_written": False,
        "terminal_marker_written": False,
        "transition_id": TRANSITION_ID,
    }


def v2_capture_config(plan_sha: str) -> dict[str, Any]:
    current = read_json(EARLY_TREATMENT_CAPTURE_CONFIG)
    if not isinstance(current, dict):
        raise TransitionError("current treatment capture config is not an object")
    _require_equal("capture run_id", current.get("run_id"), EARLY_TREATMENT)
    _require_equal("capture stage", current.get("stage"), "text")
    _require_equal("capture output_root", current.get("output_root"), str(EARLY_CAPTURE_TREATMENT / "capture"))
    result = dict(current)
    result["execution_id"] = "v2"
    result["config_path"] = str(EARLY_TREATMENT_CAPTURE_V2)
    result["plan_sha256"] = plan_sha
    result["plan_path"] = str(EARLY_TREATMENT_BUNDLE / "PLAN.json")
    result["transition_id"] = TRANSITION_ID
    return result


def dashboard_manual_metadata(new_plan_sha: str) -> dict[str, Any]:
    return {
        "schema": "opencode-shared-control-dashboard-binding-v1",
        "status": "SKIPPED_REFERENCE",
        "reference_run_id": NATIVE_CONTROL,
        "skipped_run_id": EARLY_CONTROL,
        "treatment_run_id": EARLY_TREATMENT,
        "reference_plan_sha256": sha256_file(EVAL_OUT / NATIVE_CONTROL / "PLAN.json"),
        "treatment_plan_sha256": new_plan_sha,
        "score_available": False,
        "started_before_skip": False,
        "treatment_predecessor": NATIVE_TREATMENT_REMOTE,
        "manual_dashboard_action": (
            "Project native control as exploratory reference, show early control as "
            "SKIPPED_REFERENCE with null score, and show early treatment waiting for "
            "native-treatment TERMINAL+COMPLETED."
        ),
        "transition_id": TRANSITION_ID,
    }


def validate_frozen_inputs() -> dict[str, Any]:
    eval_plan = EVAL_OUT / EARLY_TREATMENT / "PLAN.json"
    eval_commands = EVAL_OUT / EARLY_TREATMENT / "COMMANDS.json"
    bundle_plan = EARLY_TREATMENT_BUNDLE / "PLAN.json"
    bundle_commands = EARLY_TREATMENT_BUNDLE / "COMMANDS.json"
    for path in (eval_plan, eval_commands, bundle_plan, bundle_commands, EARLY_TREATMENT_BUNDLE / "SHA256SUMS"):
        if not path.is_file():
            raise TransitionError(f"required frozen input is missing or unsafe: {path}")
    if eval_plan.resolve() != bundle_plan.resolve() or eval_commands.resolve() != bundle_commands.resolve():
        raise TransitionError("eval_out plan/commands links do not resolve to the frozen treatment bundle")
    _require_equal("initial eval/bundle PLAN", eval_plan.read_bytes(), bundle_plan.read_bytes())
    _require_equal("initial eval/bundle COMMANDS", eval_commands.read_bytes(), bundle_commands.read_bytes())
    _require_equal("initial treatment PLAN SHA", sha256_file(bundle_plan), EXPECTED_PLAN_SHA)
    _require_equal("initial treatment COMMANDS SHA", sha256_file(bundle_commands), EXPECTED_COMMANDS_SHA)
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=EARLY_TREATMENT_BUNDLE, check=True, capture_output=True)
    plan = read_json(bundle_plan)
    commands = read_json(bundle_commands)
    _require_equal("initial treatment predecessor", plan.get("predecessor"), EARLY_CONTROL_REMOTE)
    _require_equal("initial command predecessor", commands.get("predecessor"), EARLY_CONTROL_REMOTE)
    _require_equal("initial challenge SHA", plan.get("challenge_sha256"), EXPECTED_CHALLENGE_SHA)
    _require_equal("initial panel SHA", plan.get("panel_manifest_sha256"), EXPECTED_PANEL_SHA)
    return {"plan": plan, "commands": commands,
            "plan_sha256": EXPECTED_PLAN_SHA, "commands_sha256": EXPECTED_COMMANDS_SHA}


def state_path(root: Path = TRANSITION_ROOT) -> Path:
    return root / "TRANSITION_STATE.json"


def load_existing_state(root: Path = TRANSITION_ROOT) -> dict[str, Any] | None:
    path = state_path(root)
    if not path.exists():
        return None
    state = read_json(path)
    if not isinstance(state, dict) or state.get("transition_id") != TRANSITION_ID:
        raise TransitionError(f"existing state is not a recognized {TRANSITION_ID} receipt")
    if state.get("status") != "complete":
        raise TransitionError(
            f"fail-closed recovery: existing transition state is {state.get('status')!r}; "
            f"inspect {path} and its backup before any retry"
        )
    return state


def write_state(root: Path, *, stage: str, status: str = "running", **extra: Any) -> dict[str, Any]:
    value = {
        "schema": "opencode-shared-control-transition-state-v1",
        "transition_id": TRANSITION_ID,
        "status": status,
        "stage": stage,
        "updated_unix": time.time(),
        **extra,
    }
    atomic_json(state_path(root), value)
    return value


def stop_local_targets(targets: Sequence[LocalTarget], *, kill: Callable[[int, int], None] = os.kill) -> None:
    for target in targets:
        try:
            kill(target.pid, signal.SIGTERM)
        except ProcessLookupError:
            continue
        except OSError as exc:
            raise TransitionError(f"failed to stop exact local PID {target.pid}: {exc}") from exc


def build_remote_stop_command() -> str:
    pids = [REMOTE_EARLY_CONTROL_CONTROLLER_PID, REMOTE_EARLY_TREATMENT_CONTROLLER_PID]
    return (
        "import os,signal,time\n"
        f"pids={pids!r}\n"
        "for pid in pids:\n"
        "    try: os.kill(pid, signal.SIGTERM)\n"
        "    except ProcessLookupError: pass\n"
        "print('term_sent')\n"
    )


def remote_process_probe_code(pid: int, expected_argv: Sequence[str]) -> str:
    return f'''import json, pathlib
pid = {int(pid)!r}
expected = {list(expected_argv)!r}
path = pathlib.Path("/proc") / str(pid) / "cmdline"
try:
    observed = [x.decode("utf-8", "strict") for x in path.read_bytes().split(b"\\0") if x]
except OSError:
    observed = None
print(json.dumps({{"pid": pid, "argv": observed, "expected": expected}}, sort_keys=True))
'''


def build_remote_treatment_launch_code() -> str:
    """Launch only the rebounded treatment controller and bind its receipt."""
    return f'''import hashlib, json, os, pathlib, subprocess, time
bundle = {f"{REMOTE_BUNDLES}/{EARLY_TREATMENT}"!r}
output = {EARLY_TREATMENT_REMOTE!r}
argv = {remote_controller_argv(EARLY_TREATMENT)!r}
os.makedirs(output, exist_ok=True)
log = open(os.path.join(output, "controller.log"), "ab", buffering=0)
proc = subprocess.Popen(argv, cwd=bundle, stdin=subprocess.DEVNULL,
                        stdout=log, stderr=subprocess.STDOUT,
                        start_new_session=True)
dispatch_unix = time.time()
plan_path = os.path.join(bundle, "PLAN.json")
with open(plan_path, "rb") as handle:
    plan_sha = hashlib.sha256(handle.read()).hexdigest()
receipt_path = os.path.join(output, "DISPATCH_RECEIPT.json")
try:
    with open(receipt_path, "r", encoding="utf-8") as handle:
        receipt = json.load(handle)
except (OSError, ValueError):
    receipt = {{}}
receipt.update({{
    "run_id": {EARLY_TREATMENT!r},
    "controller_pid": proc.pid,
    "pid": proc.pid,
    "plan_sha256": plan_sha,
    "challenge_sha256": {EXPECTED_CHALLENGE_SHA!r},
    "remote_output": output,
    "runtime_bundle": bundle,
    "argv": argv,
    "dispatch_unix": dispatch_unix,
    "status": "transition_rebound_queued",
    "transition_id": {TRANSITION_ID!r}
}})
tmp = receipt_path + ".transition.tmp"
with open(tmp, "w", encoding="utf-8") as handle:
    json.dump(receipt, handle, indent=2, sort_keys=True)
    handle.write("\\n")
    handle.flush()
    os.fsync(handle.fileno())
os.replace(tmp, receipt_path)
print(json.dumps({{"pid": proc.pid, "argv": argv, "plan_sha256": plan_sha,
                  "dispatch_unix": dispatch_unix,
                  "remote_output": output, "receipt_path": receipt_path}}, sort_keys=True))
'''


def update_local_dispatch_receipts(controller_pid: int, plan_sha: str,
                                   dispatch_unix: float | None = None) -> None:
    """Bind local dashboard/archive receipts to the newly launched controller."""
    for path in (EARLY_TREATMENT_EVAL / "DISPATCH_RECEIPT.json",
                 EARLY_TREATMENT_LOCAL / "DISPATCH_RECEIPT.json"):
        receipt = read_json(path)
        if not isinstance(receipt, dict):
            raise TransitionError(f"local treatment dispatch receipt is invalid: {path}")
        _require_equal("local receipt run_id", receipt.get("run_id"), EARLY_TREATMENT)
        receipt.update({
            "controller_pid": int(controller_pid),
            "pid": int(controller_pid),
            "plan_sha256": plan_sha,
            "challenge_sha256": EXPECTED_CHALLENGE_SHA,
            "remote_output": EARLY_TREATMENT_REMOTE,
            "runtime_bundle": f"{REMOTE_BUNDLES}/{EARLY_TREATMENT}",
            "status": "transition_rebound_queued",
            "transition_id": TRANSITION_ID,
        })
        if dispatch_unix is not None:
            receipt["dispatch_unix"] = float(dispatch_unix)
            receipt["dispatched_unix"] = float(dispatch_unix)
        atomic_json(path, receipt)


def validate_remote_stopped(probe: Mapping[str, Any]) -> dict[str, Any]:
    """Require both exact remote controllers to be gone, with no new markers."""
    processes = probe.get("processes")
    markers = probe.get("markers")
    if not isinstance(processes, Mapping) or not isinstance(markers, Mapping):
        raise TransitionError("post-stop remote probe shape is invalid")
    for name in ("early_control_controller", "early_treatment_controller"):
        row = processes.get(name)
        if not isinstance(row, Mapping):
            raise TransitionError(f"post-stop remote evidence missing for {name}")
        # A dead process is represented by null argv/state.  A live PID, even
        # if it has been reused by a different command, is unsafe to ignore.
        if row.get("argv") is not None or row.get("state") is not None:
            raise TransitionError(f"remote PID for {name} remains alive or was reused")
        if row.get("children"):
            raise TransitionError(f"post-stop remote child evidence for {name}: {row['children']}")
    for name in ("early_control", "early_treatment"):
        found = markers.get(name)
        if found:
            raise TransitionError(f"{name} acquired lifecycle markers during stop: {found}")
    return {"processes": processes, "markers": {"early_control": [], "early_treatment": []}}


def wait_for_local_stopped(
    targets: Sequence[LocalTarget], *,
    argv_reader: Callable[[int], list[str]] = local_argv,
    sleep: Callable[[float], None] = time.sleep,
    attempts: int = 10,
) -> None:
    for attempt in range(attempts):
        alive: list[tuple[str, int, list[str] | None]] = []
        for target in targets:
            try:
                observed = argv_reader(target.pid)
            except TransitionError:
                continue
            alive.append((target.name, target.pid, observed))
        if not alive:
            return
        if attempt + 1 < attempts:
            sleep(0.25)
    raise TransitionError(f"local targets remain alive after SIGTERM: {alive}")


def wait_for_remote_stopped(
    *,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    sleep: Callable[[float], None] = time.sleep,
    attempts: int = 10,
) -> dict[str, Any]:
    code = remote_probe_code(
        {"early_control_controller": REMOTE_EARLY_CONTROL_CONTROLLER_PID,
         "early_treatment_controller": REMOTE_EARLY_TREATMENT_CONTROLLER_PID}
    )
    last: dict[str, Any] | None = None
    for attempt in range(attempts):
        last = run_ssh(code, runner=runner)
        try:
            return validate_remote_stopped(last)
        except TransitionError:
            if attempt + 1 < attempts:
                sleep(0.25)
                continue
            raise
    raise TransitionError(f"remote stop was not verified: {last}")


def command_result(argv: Sequence[str], *, runner: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> subprocess.CompletedProcess:
    return runner(list(argv), check=False, capture_output=True, text=True, timeout=60)


def run_dry_preflight() -> dict[str, Any]:
    frozen = validate_frozen_inputs()
    return {
        "status": "dry_run",
        "transition_id": TRANSITION_ID,
        "frozen_inputs": {
            "plan_sha256": frozen["plan_sha256"],
            "commands_sha256": frozen["commands_sha256"],
            "predecessor": frozen["plan"]["predecessor"],
        },
        "would_stop_local_pids": [target.pid for target in local_targets()],
        "would_stop_remote_pids": [REMOTE_EARLY_CONTROL_CONTROLLER_PID,
                                    REMOTE_EARLY_TREATMENT_CONTROLLER_PID],
        "would_rebind_predecessor": NATIVE_TREATMENT_REMOTE,
        "would_use_capture_execution": "v2",
        "mutated": False,
    }


def apply_transition(
    *,
    root: Path = TRANSITION_ROOT,
    ssh_runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    local_kill: Callable[[int, int], None] = os.kill,
    spawn: Callable[..., subprocess.Popen] = subprocess.Popen,
) -> dict[str, Any]:
    if load_existing_state(root) is not None:
        return {"status": "already_complete", "transition_id": TRANSITION_ID}
    frozen = validate_frozen_inputs()
    local_receipt = validate_local_targets(local_targets())
    remote_probe = run_ssh(
        remote_probe_code(
            {"early_control_controller": REMOTE_EARLY_CONTROL_CONTROLLER_PID,
             "early_treatment_controller": REMOTE_EARLY_TREATMENT_CONTROLLER_PID}
        ), runner=ssh_runner,
    )
    remote_receipt = validate_remote_probe(remote_probe)
    root.mkdir(parents=True, exist_ok=True)
    write_state(root, stage="preflight_verified", local=local_receipt, remote=remote_receipt,
                old_plan_sha256=frozen["plan_sha256"], old_commands_sha256=frozen["commands_sha256"])

    backup_root = root / "backup"
    copied = backup_local(backup_paths(), backup_root)
    remote_backup = f"/lambda/nfs/east-3/arc2026-drm/runs/{TRANSITION_ID}/backup/remote"
    remote_backup_code = (
        "import os,shutil\n"
        f"dst={remote_backup!r}; os.makedirs(dst, exist_ok=True)\n"
        f"roots={ [EARLY_CONTROL_REMOTE, EARLY_TREATMENT_REMOTE, EARLY_TREATMENT_REMOTE_BUNDLE]!r}\n"
        "files=[]\n"
        "for root in roots:\n"
        "  for name in ('DISPATCH_RECEIPT.json','PLAN.json','COMMANDS.json','SHA256SUMS'):\n"
        "    p=os.path.join(root,name)\n"
        "    if os.path.isfile(p): files.append(p)\n"
        "for src in files:\n"
        "  rel=src.lstrip('/').replace('/','_'); shutil.copy2(src,os.path.join(dst,rel))\n"
        "print(json.dumps({'files':files,'destination':dst}))\n"
    )
    remote_backup_code = "import json\n" + remote_backup_code
    backup_result = run_remote_command(remote_backup_code, runner=ssh_runner)
    if backup_result.returncode != 0:
        raise TransitionError(f"remote backup failed: {backup_result.stderr[-1000:]}")
    write_state(root, stage="backups_complete", backup_root=str(backup_root),
                local_backups=copied, remote_backup=remote_backup)

    # Durable intent is written before stopping anything, but it is not the
    # final dashboard receipt.  The latter is written only after the
    # post-stop no-STARTED probe succeeds.
    skip_intent_path = root / "SKIPPED_REFERENCE_INTENT.json"
    atomic_json(skip_intent_path, {
        "schema": "opencode-skipped-reference-intent-v1",
        "status": "PENDING_STOP",
        "run_id": EARLY_CONTROL,
        "reference_run_id": NATIVE_CONTROL,
        "treatment_run_id": EARLY_TREATMENT,
        "started_before_skip": False,
        "transition_id": TRANSITION_ID,
    })
    write_state(root, stage="skip_intent_written", skip_intent=str(skip_intent_path))

    stop_local_targets(local_targets(), kill=local_kill)
    wait_for_local_stopped(local_targets())
    remote_stop = run_remote_command(build_remote_stop_command(), runner=ssh_runner)
    if remote_stop.returncode != 0:
        raise TransitionError(f"remote stop failed: {remote_stop.stderr[-1000:]}")
    stopped_remote = wait_for_remote_stopped(runner=ssh_runner)
    write_state(root, stage="waiting_processes_stopped", remote=stopped_remote)

    skip = skip_reference_receipt()
    skip_path = root / "SKIPPED_REFERENCE.json"
    atomic_json(skip_path, skip)
    atomic_json(EARLY_CONTROL_LOCAL / "SKIPPED_REFERENCE.json", skip)
    # Write on the destination filesystem and replace there.  A /tmp upload
    # followed by os.replace can fail across filesystems on the NFS mount.
    skip_payload = json.dumps(skip, sort_keys=True, allow_nan=False)
    install_code = f'''import json, os, tempfile
root = {EARLY_CONTROL_REMOTE!r}
payload = {skip_payload!r}
fd, tmp = tempfile.mkstemp(prefix=".SKIPPED_REFERENCE.", suffix=".tmp", dir=root)
try:
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(payload + "\\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, os.path.join(root, "SKIPPED_REFERENCE.json"))
finally:
    try: os.unlink(tmp)
    except FileNotFoundError: pass
'''
    installed = run_remote_command(install_code, runner=ssh_runner)
    if installed.returncode != 0:
        raise TransitionError(f"remote skip receipt install failed: {installed.stderr[-1000:]}")
    write_state(root, stage="skip_reference_written", skip_receipt=str(skip_path),
                remote_skip_receipt=f"{EARLY_CONTROL_REMOTE}/SKIPPED_REFERENCE.json")

    new_plan = update_predecessor(frozen["plan"], predecessor=NATIVE_TREATMENT_REMOTE)
    new_commands = update_commands(frozen["commands"], predecessor=NATIVE_TREATMENT_REMOTE)
    # eval_out/PLAN.json and COMMANDS.json are verified links to this frozen
    # bundle.  Replace only the bundle files so those links remain intact.
    atomic_json(EARLY_TREATMENT_BUNDLE / "PLAN.json", new_plan)
    atomic_json(EARLY_TREATMENT_BUNDLE / "COMMANDS.json", new_commands)
    new_plan_sha = sha256_file(EARLY_TREATMENT_BUNDLE / "PLAN.json")
    new_commands_sha = sha256_file(EARLY_TREATMENT_BUNDLE / "COMMANDS.json")
    rewrite_sums(EARLY_TREATMENT_BUNDLE / "SHA256SUMS", {
        "PLAN.json": EARLY_TREATMENT_BUNDLE / "PLAN.json",
        "COMMANDS.json": EARLY_TREATMENT_BUNDLE / "COMMANDS.json",
    })
    new_sums_sha = sha256_file(EARLY_TREATMENT_BUNDLE / "SHA256SUMS")
    for name in ("PLAN.json", "COMMANDS.json", "SHA256SUMS"):
        source = EARLY_TREATMENT_BUNDLE / name
        upload = command_result(["scp", "-i", str(REMOTE_KEY), str(source),
                                 f"{REMOTE_HOST}:{EARLY_TREATMENT_REMOTE_BUNDLE}/{name}"], runner=ssh_runner)
        if upload.returncode != 0:
            raise TransitionError(f"remote bundle upload failed for {name}: {upload.stderr[-1000:]}")
    config = v2_capture_config(new_plan_sha)
    atomic_json(EARLY_TREATMENT_CAPTURE_V2, config)
    write_state(root, stage="bundle_rebound", new_plan_sha256=new_plan_sha,
                new_commands_sha256=new_commands_sha, new_sums_sha256=new_sums_sha,
                predecessor=NATIVE_TREATMENT_REMOTE,
                capture_config=str(EARLY_TREATMENT_CAPTURE_V2))

    # Relaunch the treatment controller against the rebounded remote bundle;
    # merely copying PLAN/COMMANDS would otherwise strand this queue slot.
    remote_launch = run_remote_command(build_remote_treatment_launch_code(), runner=ssh_runner)
    if remote_launch.returncode != 0:
        raise TransitionError(f"remote treatment relaunch failed: {remote_launch.stderr[-1000:]}")
    try:
        launch_receipt = json.loads(remote_launch.stdout)
    except json.JSONDecodeError as exc:
        raise TransitionError(
            f"remote treatment relaunch returned invalid JSON: {remote_launch.stdout[-1000:]}"
        ) from exc
    if launch_receipt.get("plan_sha256") != new_plan_sha:
        raise TransitionError("remote treatment relaunch did not bind the new PLAN SHA")
    remote_pid = int(launch_receipt.get("pid") or 0)
    if remote_pid <= 0:
        raise TransitionError("remote treatment relaunch returned no controller PID")
    verify = run_ssh(
        remote_process_probe_code(remote_pid, remote_controller_argv(EARLY_TREATMENT)),
        runner=ssh_runner,
    )
    if verify.get("argv") != remote_controller_argv(EARLY_TREATMENT):
        raise TransitionError("restarted remote treatment controller argv was not exact")
    update_local_dispatch_receipts(remote_pid, new_plan_sha,
                                   launch_receipt.get("dispatch_unix"))
    write_state(root, stage="remote_treatment_restarted", remote_controller_pid=remote_pid,
                remote_dispatch_receipt=True, new_plan_sha256=new_plan_sha)

    config_sha = sha256_file(EARLY_TREATMENT_CAPTURE_V2)
    watcher_argv = ["/usr/bin/python3", "-u", str(CAPTURE_SCRIPT), "--config",
                    str(EARLY_TREATMENT_CAPTURE_V2)]
    watcher = spawn(watcher_argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL, start_new_session=True)
    watch_receipt = {"schema": "opencode-capture-watch-launch-v1", "pid": watcher.pid,
                     "argv": watcher_argv, "execution_id": "v2", "config_sha256": config_sha,
                     "transition_id": TRANSITION_ID}
    atomic_json(EARLY_CAPTURE_TREATMENT / "WATCH_LAUNCH.json", watch_receipt)
    observer_argv = ["/usr/bin/python3", "-u", str(OBSERVER_SCRIPT), "--control",
                     str(EARLY_TREATMENT_EVAL), "--archive", str(EARLY_TREATMENT_LOCAL),
                     "--remote-root", EARLY_TREATMENT_REMOTE, "--early-capture-config",
                     str(EARLY_TREATMENT_CAPTURE_V2)]
    observer = spawn(observer_argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                      stderr=subprocess.DEVNULL, start_new_session=True)
    observer_receipt = {"schema": "opencode-observer-launch-v1", "pid": observer.pid,
                        "argv": observer_argv, "execution_id": "v2", "transition_id": TRANSITION_ID}
    atomic_json(root / "OBSERVER_LAUNCH.json", observer_receipt)
    write_state(root, stage="capture_v2_started", capture_config=str(EARLY_TREATMENT_CAPTURE_V2),
                watcher=watch_receipt, observer=observer_receipt)

    dashboard = dashboard_manual_metadata(new_plan_sha)
    dashboard_path = root / "DASHBOARD_SHARED_CONTROL.json"
    atomic_json(dashboard_path, dashboard)
    write_state(root, stage="dashboard_metadata_emitted", dashboard_metadata=str(dashboard_path))
    final = write_state(root, stage="complete", status="complete",
                        dashboard_metadata=str(dashboard_path), capture_execution_id="v2",
                        treatment_run_id=EARLY_TREATMENT, shared_reference_run_id=NATIVE_CONTROL)
    return final


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="read-only preflight (default)")
    mode.add_argument("--apply", action="store_true", help="perform the guarded live transition")
    parser.add_argument("--confirm-live-transition", action="store_true",
                        help="required with --apply; confirms root-owned process transition")
    parser.add_argument("--self-test", action="store_true", help="run synthetic validation and exit")
    parser.add_argument("--transition-root", type=Path, default=TRANSITION_ROOT)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        test_path = ROOT / "tests/test_transition_early_hypothesis_shared_control_20260909.py"
        spec = __import__("importlib.util", fromlist=["spec_from_file_location"]).spec_from_file_location(
            "transition_shared_control_self_test", test_path,
        )
        if spec is None or spec.loader is None:
            raise SystemExit(f"cannot load self-test: {test_path}")
        module = __import__("importlib.util", fromlist=["module_from_spec"]).module_from_spec(spec)
        import sys as _sys
        _sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        run_self_test = module.run_self_test
        run_self_test()
        print(json.dumps({"status": "self_test_passed", "mutated": False}))
        return 0
    if not args.apply:
        print(json.dumps(run_dry_preflight(), indent=2, sort_keys=True))
        return 0
    if not args.confirm_live_transition:
        raise SystemExit("--apply requires --confirm-live-transition")
    result = apply_transition(root=args.transition_root)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except TransitionError as exc:
        print(f"transition refused: {exc}", file=sys.stderr)
        raise SystemExit(2)
