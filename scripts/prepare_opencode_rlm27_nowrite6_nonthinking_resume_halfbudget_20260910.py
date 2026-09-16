#!/usr/bin/env python3
"""Prepare the rescue-only native non-thinking ablation for the frozen nowrite6 arm.

This is prepare-only.  It clones the frozen seed-10 nowrite6 bundle, adds an
explicit opt-in flag that stages ``agent.build.options.chat_template_kwargs``
only around the same-session no-write rescue, and records native transport and
restoration tests.  It does not access remote hosts, launch a GPU, or read
query labels.
"""
from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
from prepare_opencode_rlm27_nowrite6_resume_halfbudget_20260910 import (  # noqa: E402
    PreparationError,
    canonical,
    changed_paths,
    read_json,
    replace_strings,
    rewrite_manifest,
    sha_bytes,
    sha_file,
    source_snapshot,
    verify_manifest,
    write_json,
)

RUNS_ROOT = Path("/media/jcole75/8T/arc2026-runs")
SOURCE_RUN_ID = "opencode_rlm27_nowrite6_resume_halfbudget_random15_20260910"
SOURCE_ROOT = RUNS_ROOT / f"{SOURCE_RUN_ID}_prepared"
SOURCE_BUNDLE = SOURCE_ROOT / "bundle"
RUN_ID = "opencode_rlm27_nowrite6_nonthinking_resume_halfbudget_random15_20260910"
OUTPUT_ROOT = RUNS_ROOT / f"{RUN_ID}_prepared"
REMOTE_ROOT = "/lambda/nfs/east-3/arc2026-drm/runs"
REMOTE_OUTPUT = f"{REMOTE_ROOT}/{RUN_ID}"
REMOTE_BUNDLE = f"{REMOTE_OUTPUT}/bundle"
PREDECESSOR = f"{REMOTE_ROOT}/opencode_rlm27_nowrite6_resume_halfbudget_seed09_random15_20260910"
CONTAINER = "arc-rlm27-nowrite6-nonthinking-resume-halfbudget-20260910"
PANEL_SHA256 = "d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0"
SEED = 20260910
TASK_COUNT = 15
QUERY_COUNT = 23
CONCURRENCY = 15
MODEL_ID = "qwen38-nvfp4"
ROOT_CONTEXT = 262144
ROOT_OUTPUT = 32768
SERVER_CONTEXT = 262144
SOLVER_CUTOFF = 990.0
ACCEPTANCE_BUDGET = 1049.0468481779099
SHUTDOWN_RESERVE = 59.04684817790985
EVAL_PATH = "scripts/eval_opencode_precommit_reconcile_arc2.py"
RUNNER_PATH = "scripts/run_rlm_vision_pair.py"
VERIFY_PATH = "scripts/verify_opencode_no_write_rescue_nonthinking.py"


def _patch_eval(path: Path) -> dict[str, Any]:
    original = path.read_text(encoding="utf-8")
    marker = "\ndef session_id_from_event_log(path: Path) -> str | None:\n"
    helper = r'''


def _atomic_replace_config_bytes(path: Path, payload: bytes) -> None:
    """Replace one task-local config atomically and fsync its directory."""
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"OpenCode config must be a regular file: {path}")
    mode = path.stat().st_mode & 0o7777
    temporary_fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    os.close(temporary_fd)
    temporary = Path(temporary_name)
    try:
        temporary.write_bytes(payload)
        os.chmod(temporary, mode)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


@contextlib.contextmanager
def stage_no_write_rescue_thinking_override(
    scratch_dir: Path, enabled: bool,
):
    """Stage native non-thinking only for one rescue process, then restore bytes."""
    path = scratch_dir / "opencode.json"
    receipt: dict[str, Any] = {
        "enabled": bool(enabled),
        "scope": "same-session no_write_rescue process only",
        "config_path": str(path),
        "override": "agent.build.options.chat_template_kwargs.enable_thinking=false",
        "exception_path_tested": False,
        "restoration_exact": None,
    }
    if not enabled:
        yield receipt
        return
    original = path.read_bytes()
    original_sha256 = hashlib.sha256(original).hexdigest()
    config = json.loads(original.decode("utf-8"))
    if not isinstance(config, dict):
        raise RuntimeError("OpenCode config must be an object")
    agents = config.get("agent")
    if agents is None:
        agents = {}
        config["agent"] = agents
    if not isinstance(agents, dict):
        raise RuntimeError("OpenCode config agent section must be an object")
    build = agents.get("build")
    if build is None:
        build = {}
        agents["build"] = build
    if not isinstance(build, dict):
        raise RuntimeError("OpenCode config agent.build section must be an object")
    options = build.get("options")
    if options is None:
        options = {}
        build["options"] = options
    if not isinstance(options, dict):
        raise RuntimeError("OpenCode config agent.build.options must be an object")
    template_kwargs = options.get("chat_template_kwargs")
    if template_kwargs is None:
        template_kwargs = {}
        options["chat_template_kwargs"] = template_kwargs
    if not isinstance(template_kwargs, dict):
        raise RuntimeError("OpenCode config chat_template_kwargs must be an object")
    old_value = template_kwargs.get("enable_thinking")
    template_kwargs["enable_thinking"] = False
    effective = (json.dumps(config, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    if effective == original:
        raise RuntimeError("non-thinking staging produced no config delta")
    _atomic_replace_config_bytes(path, effective)
    receipt.update({
        "original_sha256": original_sha256,
        "effective_sha256": hashlib.sha256(effective).hexdigest(),
        "original_enable_thinking": old_value,
        "effective_enable_thinking": False,
        "original_bytes": len(original),
        "effective_bytes": len(effective),
    })
    try:
        yield receipt
    except BaseException as exc:
        receipt["exception_path_tested"] = True
        receipt["exception_type"] = type(exc).__name__
        raise
    finally:
        _atomic_replace_config_bytes(path, original)
        restored = path.read_bytes()
        receipt["restored_sha256"] = hashlib.sha256(restored).hexdigest()
        receipt["restoration_exact"] = restored == original
        if restored != original:
            raise RuntimeError("OpenCode config restoration was not byte-exact")
'''
    if original.count(marker) != 1 or "stage_no_write_rescue_thinking_override" in original:
        raise PreparationError("unexpected eval source markers for thinking override")
    patched = original.replace(marker, helper + marker, 1)

    old_rescue = '''        no_write_rescue_stage = run_stage(
            scratch_dir,
            name="no_write_rescue",
            prompt=(NO_WRITE_RESCUE_PROMPT + ("\\n\\n" + ATOMIC_COMMIT_PROMPT_ADDENDUM if atomic_commit_tool else "")),
            session_id=solver_stage.get("session_id"),
            stop_path=solver_done_path,
            args=args,
            timeout_s=no_write_rescue_timeout,
            host_fixture=host_fixture,
            stop_on_training_pass=bool(getattr(args, "stop_on_training_pass", False)),
            variant=str(getattr(args, "no_write_rescue_variant", "xhigh") or "xhigh"),
            max_agent_steps_override=int(getattr(args, "no_write_rescue_max_steps", 8) or 0),
            max_unmodified_solver_steps_override=0,
        )
'''
    new_rescue = '''        with stage_no_write_rescue_thinking_override(
            scratch_dir,
            bool(getattr(args, "no_write_rescue_disable_thinking", False)),
        ) as no_write_rescue_thinking_receipt:
            no_write_rescue_stage = run_stage(
                scratch_dir,
                name="no_write_rescue",
                prompt=(NO_WRITE_RESCUE_PROMPT + ("\\n\\n" + ATOMIC_COMMIT_PROMPT_ADDENDUM if atomic_commit_tool else "")),
                session_id=solver_stage.get("session_id"),
                stop_path=solver_done_path,
                args=args,
                timeout_s=no_write_rescue_timeout,
                host_fixture=host_fixture,
                stop_on_training_pass=bool(getattr(args, "stop_on_training_pass", False)),
                variant=str(getattr(args, "no_write_rescue_variant", "xhigh") or "xhigh"),
                max_agent_steps_override=int(getattr(args, "no_write_rescue_max_steps", 8) or 0),
                max_unmodified_solver_steps_override=0,
            )
        no_write_rescue_stage["thinking_override"] = no_write_rescue_thinking_receipt
'''
    if patched.count(old_rescue) != 1:
        raise PreparationError("no-write rescue call was not found exactly once")
    patched = patched.replace(old_rescue, new_rescue, 1)

    old_common = '        "no_write_rescue_session_reused": no_write_rescue_session_reused,\n'
    new_common = old_common + '        "no_write_rescue_thinking_override": no_write_rescue_thinking_receipt if no_write_rescue_ran else {"enabled": False, "scope": "not_run"},\n'
    if patched.count(old_common) != 1:
        raise PreparationError("common receipt marker missing")
    patched = patched.replace(old_common, new_common, 1)

    old_setting = '            "no_write_rescue_max_steps": int(getattr(args, "no_write_rescue_max_steps", 8) or 0),\n'
    new_setting = old_setting + '            "no_write_rescue_disable_thinking": bool(getattr(args, "no_write_rescue_disable_thinking", False)),\n'
    if patched.count(old_setting) != 1:
        raise PreparationError("settings receipt marker missing")
    patched = patched.replace(old_setting, new_setting, 1)

    old_arg = '''    parser.add_argument(
        "--no-write-rescue-max-steps",
        type=int,
        default=8,
        help="Maximum completed turns in the focused no-write rescue; zero disables the cap.",
    )
'''
    new_arg = old_arg + '''    parser.add_argument(
        "--no-write-rescue-disable-thinking",
        action="store_true",
        help="Opt in to native chat_template_kwargs.enable_thinking=false only during the same-session no-write rescue.",
    )
'''
    if patched.count(old_arg) != 1:
        raise PreparationError("parser marker missing")
    patched = patched.replace(old_arg, new_arg, 1)

    old_summary = '        "no_write_rescue_max_steps": int(args.no_write_rescue_max_steps),\n'
    new_summary = old_summary + '        "no_write_rescue_disable_thinking": bool(getattr(args, "no_write_rescue_disable_thinking", False)),\n'
    if patched.count(old_summary) != 1:
        raise PreparationError("summary marker missing")
    patched = patched.replace(old_summary, new_summary, 1)
    ast.parse(patched, filename=str(path))
    path.write_text(patched, encoding="utf-8")
    return {"path": EVAL_PATH, "before_sha256": sha_bytes(original.encode()), "after_sha256": sha_file(path), "delta": "opt-in rescue-only native enable_thinking=false with atomic byte-exact restoration"}


def _patch_runner(path: Path) -> dict[str, Any]:
    original = path.read_text(encoding="utf-8")
    old8 = '''        if plan.get('no_write_rescue_timeout') is not None:
            run.extend(['--no-write-rescue-timeout', str(plan['no_write_rescue_timeout'])])
            run.extend(['--no-write-rescue-variant', str(plan.get('no_write_rescue_variant', 'xhigh'))])
            run.extend(['--no-write-rescue-max-steps', str(plan.get('no_write_rescue_max_steps', 0))])
'''
    new8 = old8 + '''            if plan.get('no_write_rescue_disable_thinking') is True:
                run.append('--no-write-rescue-disable-thinking')
'''
    old4 = old8.replace('        if', '    if').replace('            run.', '        run.').replace('            run.', '        run.')
    new4 = old4 + '''        if plan.get('no_write_rescue_disable_thinking') is True:
            run.append('--no-write-rescue-disable-thinking')
'''
    if original.count(old8) != 1 or original.count(old4) != 1:
        raise PreparationError(f"expected one runner rescue flag site at each indentation, found {original.count(old8)} and {original.count(old4)}")
    patched = original.replace(old8, new8, 1).replace(old4, new4, 1)
    ast.parse(patched, filename=str(path))
    path.write_text(patched, encoding="utf-8")
    return {"path": RUNNER_PATH, "before_sha256": sha_bytes(original.encode()), "after_sha256": sha_file(path), "delta": "propagate explicit rescue-only non-thinking flag into generated argv"}


def _update_predecessor(payloads: list[dict[str, Any]], plan: dict[str, Any]) -> None:
    for payload in payloads:
        payload.update({"predecessor": PREDECESSOR, "predecessor_success_marker": "TERMINAL", "predecessor_failure_policy": "continue_independent_after_terminal"})
    plan.update({
        "predecessor": PREDECESSOR,
        "predecessor_success_marker": "TERMINAL",
        "predecessor_failure_policy": "continue_independent_after_terminal",
        "predecessor_summary_path": f"{PREDECESSOR}/TERMINAL",
        "predecessor_terminal_marker": "TERMINAL",
        "predecessor_assignment": "wait for the nowrite6 seed-09 repeat TERMINAL marker; admit independently after terminal",
        "predecessor_assignment_note": "This is a precommitted rescue-only thinking ablation and does not require predecessor score success.",
        "gate_scope": "terminal-only independent gate followed by the frozen empty-GPU gate; no score gate",
    })
    contract = plan.get("predecessor_contract")
    if isinstance(contract, dict):
        contract.update({"schema": "opencode-rlm-halfbudget-predecessor-gate-v1", "path": PREDECESSOR, "summary_path": f"{PREDECESSOR}/TERMINAL", "success_marker": "TERMINAL", "terminal_marker": "TERMINAL", "failure_policy": "continue_independent_after_terminal", "operational_gate": "terminal_only_independent", "require_no_failed_marker": False, "require_empty_gpu_after_gate": True})


def _update_plan(plan: dict[str, Any], source_plan_sha: str, source_manifest_sha: str, eval_patch: dict[str, Any], runner_patch: dict[str, Any]) -> dict[str, Any]:
    plan = replace_strings(plan, SOURCE_RUN_ID, RUN_ID)
    plan.update({
        "run_id": RUN_ID, "experiment": RUN_ID, "container": CONTAINER,
        "remote_bundle": REMOTE_BUNDLE, "remote_output": REMOTE_OUTPUT,
        "prepared_artifact_root": str(OUTPUT_ROOT), "dispatch_status": "prepared_not_dispatched", "status_at_freeze": "prepared_not_dispatched",
        "purpose": "Rescue-only native non-thinking ablation after six unchanged solver steps; initial six-step stage remains ordinary xhigh reasoning.",
        "teacher_stage": False, "solver_tool_first": True, "terminal_artifact_recovery": False,
        "max_unmodified_solver_steps": 6, "no_write_rescue_timeout": "inf", "no_write_rescue_variant": "xhigh", "no_write_rescue_max_steps": 0,
        "no_write_rescue_disable_thinking": True,
        "no_write_rescue_disable_thinking_scope": "Only the same-session no_write_rescue OpenCode process; helper route and initial solver stage unchanged.",
        "no_write_rescue_disable_thinking_transport": "Native agent.build.options.chat_template_kwargs.enable_thinking=false; no variant=none and no output/token cap change.",
        "solver_startup_inclusive_cutoff_seconds": SOLVER_CUTOFF, "external_budget_seconds": SOLVER_CUTOFF, "startup_inclusive_budget_seconds": ACCEPTANCE_BUDGET, "shutdown_records_reserve_seconds": SHUTDOWN_RESERVE,
        "matched_pair_id": "opencode_rlm27_nowrite6_rescue_thinking_ablation_random15_20260910", "matched_control_run_id": SOURCE_RUN_ID, "matched_treatment_run_id": RUN_ID, "matched_pair_role": "treatment",
        "historical_match_status": "rescue_stage_one_factor_ablation", "official_score_claimed": False,
        "query_labels_deployed": False, "query_outputs_available": False, "query_outputs_on_remote": False, "query_solution_file_read": False,
        "source_control_bundle": str(SOURCE_BUNDLE), "source_control_plan_sha256": source_plan_sha, "source_control_manifest_sha256": source_manifest_sha, "dispatch_source_manifest_sha256": source_manifest_sha, "frozen_source_manifest_sha256": source_manifest_sha,
        "driver_patch": {"path": RUNNER_PATH, "changes": ["propagate --no-write-rescue-disable-thinking"], "treatment_sha256": runner_patch["after_sha256"]},
        "evaluator_patch": eval_patch,
        "comparison_limits": [
            "Only the opt-in no-write-rescue stage setting and identity/predecessor metadata differ from the frozen nowrite6 source.",
            "The initial six-step solver stage, model, seed, panel, prompts, RLM/helper route, context/output allowances, xhigh variant, concurrency, and 990-second global cutoff remain fixed.",
            "The rescue sends native chat_template_kwargs.enable_thinking=false while retaining the configured 32768 output allowance; no token cap or reasoning step ceiling is added.",
            "The helper /v1/arc-rlm route is not rewritten by this treatment.",
        ],
    })
    _update_predecessor([], plan)
    plan["source_ancestry"] = {"prepared_from_bundle": str(SOURCE_BUNDLE), "prepared_from_run_id": SOURCE_RUN_ID, "prepared_from_plan_sha256": source_plan_sha, "prepared_from_manifest_sha256": source_manifest_sha, "treatment": "rescue-only enable_thinking=false"}
    snap = source_snapshot(OUTPUT_ROOT / "bundle")
    plan["source_snapshot"] = snap
    plan["source_snapshot_sha256"] = snap["sha256"]
    return plan


def _update_commands(commands: dict[str, Any], plan: dict[str, Any], actual: list[str]) -> dict[str, Any]:
    commands = replace_strings(commands, SOURCE_RUN_ID, RUN_ID)
    commands.update({"run_id": RUN_ID, "remote_bundle": REMOTE_BUNDLE, "remote_output": REMOTE_OUTPUT, "predecessor": PREDECESSOR, "predecessor_success_marker": "TERMINAL", "predecessor_failure_policy": "continue_independent_after_terminal", "dispatch_status": "prepared_not_dispatched", "generated_by": Path(__file__).name, "no_write_rescue_disable_thinking": True, "actual_argv": actual, "actual_argv_sha256": canonical(actual), "root_context_size": ROOT_CONTEXT, "root_output_limit": ROOT_OUTPUT, "startup_inclusive_budget_seconds": ACCEPTANCE_BUDGET, "solver_startup_inclusive_cutoff_seconds": SOLVER_CUTOFF})
    parser = commands.setdefault("parser_receipt", {})
    parser["argv"] = actual; parser["argv_sha256"] = canonical(actual)
    if isinstance(parser.get("parser"), dict):
        parser["parser"]["no_write_rescue_disable_thinking"] = True
    return commands


def _update_budget(path: Path, plan: dict[str, Any]) -> None:
    policy = replace_strings(read_json(path, "BUDGET_POLICY.json"), SOURCE_RUN_ID, RUN_ID)
    policy.update({"run_id": RUN_ID, "source_run_id": SOURCE_RUN_ID, "no_write_rescue_disable_thinking": True, "treatment": "same-session no-write rescue only with native enable_thinking=false; initial solver remains unchanged", "acceptance_budget_seconds": ACCEPTANCE_BUDGET, "solver_startup_inclusive_cutoff_seconds": SOLVER_CUTOFF, "shutdown_records_reserve_seconds": SHUTDOWN_RESERVE, "no_write_rescue_timeout": "inf", "no_write_rescue_max_steps": 0, "no_write_rescue_variant": "xhigh", "max_unmodified_solver_steps": 6})
    write_json(path, policy)


def _server_command(plan: dict[str, Any]) -> dict[str, Any]:
    remote = [str(plan["python"]), "-u", f"{REMOTE_BUNDLE}/scripts/run_rlm_halfbudget_controller.py", "--bundle", REMOTE_BUNDLE]
    return {"schema": "opencode-rlm27-nowrite6-nonthinking-resume-halfbudget-server-command-v1", "run_id": RUN_ID, "remote_bundle": REMOTE_BUNDLE, "remote_output": REMOTE_OUTPUT, "container": CONTAINER, "controller_argv": remote + ["--run"], "validate_argv": remote, "launch_argv": remote + ["--run"], "prepared_not_dispatched": True, "predecessor": PREDECESSOR, "predecessor_success_marker": "TERMINAL", "predecessor_failure_policy": "continue_independent_after_terminal", "solver_startup_inclusive_cutoff_seconds": SOLVER_CUTOFF, "startup_inclusive_budget_seconds": ACCEPTANCE_BUDGET, "shutdown_records_reserve_seconds": SHUTDOWN_RESERVE, "no_task_timeout": True, "teacher_stage": False, "terminal_artifact_recovery": False, "solver_tool_first": True, "max_unmodified_solver_steps": 6, "no_write_rescue_timeout": "inf", "no_write_rescue_variant": "xhigh", "no_write_rescue_max_steps": 0, "no_write_rescue_disable_thinking": True, "query_labels_deployed": False, "gpu_action": False, "queue_action": False}


def _verification_script() -> str:
    return r'''#!/usr/bin/env python3
"""Synthetic native OpenCode same-session and restoration verification."""
from __future__ import annotations
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util, json, os, pathlib, re, shutil, subprocess, tempfile, threading, time, sys
BUNDLE = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BUNDLE), str(BUNDLE / "scripts")]
spec = importlib.util.spec_from_file_location("frozen_eval", BUNDLE / "scripts/eval_opencode_precommit_reconcile_arc2.py")
assert spec and spec.loader
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args): pass
    def do_GET(self):
        body = json.dumps({"object":"list","data":[{"id":"solver","object":"model"}]}).encode()
        self.send_response(200); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0")); raw = self.rfile.read(length)
        try: payload = json.loads(raw)
        except Exception: payload = {}
        self.server.calls.append(payload)
        chunks = [{"id":"synthetic","object":"chat.completion.chunk","created":int(time.time()),"model":"solver","choices":[{"index":0,"delta":{"role":"assistant","content":"synthetic done"},"finish_reason":None}]},{"id":"synthetic","object":"chat.completion.chunk","created":int(time.time()),"model":"solver","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}]
        if payload.get("stream"):
            body = b"".join(("data: "+json.dumps(chunk)+"\n\n").encode() for chunk in chunks) + b"data: [DONE]\n\n"
            self.send_response(200); self.send_header("Content-Type","text/event-stream"); self.send_header("Content-Length",str(len(body))); self.end_headers(); self.wfile.write(body); return
        body = json.dumps({"id":"synthetic","object":"chat.completion","model":"solver","choices":[{"index":0,"message":{"role":"assistant","content":"synthetic done"},"finish_reason":"stop"}]}).encode()
        self.send_response(200); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(body))); self.end_headers(); self.wfile.write(body)
class Server(ThreadingHTTPServer):
    def __init__(self): super().__init__(("127.0.0.1",0), Handler); self.calls=[]
def run():
    root = pathlib.Path(tempfile.mkdtemp(prefix="opencode-rescue-nonthinking-")); project = root / "project"; project.mkdir()
    server = Server(); threading.Thread(target=server.serve_forever, daemon=True).start()
    config = {"$schema":"https://opencode.ai/config.json","model":"fake/solver","provider":{"fake":{"npm":"@ai-sdk/openai-compatible","name":"Synthetic","options":{"baseURL":f"http://127.0.0.1:{server.server_address[1]}/v1"},"models":{"solver":{"id":"solver","name":"Synthetic","reasoning":True,"temperature":True,"tool_call":True,"limit":{"context":65536,"output":32768},"variants":{"xhigh":{"reasoningEffort":"xhigh"}}}}}},"agent":{"build":{"model":"fake/solver","variant":"xhigh","options":{"chat_template_kwargs":{"enable_thinking":True}}}},"permission":{"*":"allow"}}
    config_path = project / "opencode.json"; config_path.write_text(json.dumps(config, indent=2)+"\n")
    env = os.environ.copy();
    for name in ("XDG_CONFIG_HOME","XDG_DATA_HOME","XDG_CACHE_HOME","XDG_STATE_HOME"):
        value = root / name.lower().replace("xdg_", ""); value.mkdir(); env[name] = str(value)
    env.update({"OPENCODE_DISABLE_MODELS_FETCH":"1","NO_COLOR":"1"})
    opencode = os.environ.get("OPENCODE_BIN", "/home/jcole75/.opencode/bin/opencode")
    command = [opencode,"run","--pure","--dir",str(project),"--model","fake/solver","--variant","xhigh","--auto","--format","json","Reply briefly."]
    first = subprocess.run(command, cwd=project, env=env, text=True, capture_output=True, timeout=120)
    if first.returncode != 0: raise RuntimeError(f"first native run failed: {first.stderr[-1000:]}")
    match = re.search(r"ses_[A-Za-z0-9]+", first.stdout + "\n" + first.stderr)
    if not match: raise RuntimeError("same-session ID was not emitted")
    session_id = match.group(0)
    original = config_path.read_bytes()
    with module.stage_no_write_rescue_thinking_override(project, True) as staged:
        second_command = command[:-1] + ["--session", session_id, "Reply again briefly."]
        second = subprocess.run(second_command, cwd=project, env=env, text=True, capture_output=True, timeout=120)
    if second.returncode != 0: raise RuntimeError(f"second native run failed: {second.stderr[-1000:]}")
    restored = config_path.read_bytes()
    if restored != original or staged.get("restoration_exact") is not True: raise RuntimeError("normal config restoration failed")
    exception_original = config_path.read_bytes()
    exception_seen = False
    try:
        with module.stage_no_write_rescue_thinking_override(project, True): raise RuntimeError("synthetic exception")
    except RuntimeError as exc:
        exception_seen = str(exc) == "synthetic exception"
    if config_path.read_bytes() != exception_original: raise RuntimeError("exception-path config restoration failed")
    requests = [c for c in server.calls if isinstance(c, dict) and "chat_template_kwargs" in c]
    first_req = next((c for c in requests if c.get("chat_template_kwargs", {}).get("enable_thinking") is True), None)
    second_req = next((c for c in requests if c.get("chat_template_kwargs", {}).get("enable_thinking") is False), None)
    checks = {"first_same_session_request_thinking_true": first_req is not None, "second_same_session_request_thinking_false": second_req is not None, "same_session_id": session_id in second.stdout + second.stderr, "output_allowance_retained": bool(first_req and second_req and first_req.get("max_tokens") == 32000 and second_req.get("max_tokens") == 32000), "normal_restoration_exact": restored == original, "exception_restoration_exact": exception_seen and config_path.read_bytes() == exception_original, "synthetic_only": True}
    if not all(checks.values()): raise RuntimeError(json.dumps({"checks":checks,"requests":requests}, sort_keys=True))
    result = {"schema":"opencode-rescue-nonthinking-native-same-session-verification-v1","status":"PASS","synthetic_only":True,"query_labels_loaded":False,"gpu_calls":False,"session_id":session_id,"captured_request_count":len(server.calls),"captured_thinking_requests":[{"enable_thinking":c.get("chat_template_kwargs",{}).get("enable_thinking"),"max_tokens":c.get("max_tokens"),"reasoning_effort":c.get("reasoning_effort")} for c in requests],"checks":checks,"staged_receipt":staged}
    server.shutdown(); server.server_close(); shutil.rmtree(root, ignore_errors=True); return result
if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
'''


def _run_verification(bundle: Path, output: Path) -> dict[str, Any]:
    verification = bundle / VERIFY_PATH
    verification.parent.mkdir(parents=True, exist_ok=True)
    verification.write_text(_verification_script(), encoding="utf-8")
    verification.chmod(0o755)
    result = subprocess.run([sys.executable, str(verification)], cwd=bundle, text=True, capture_output=True, timeout=180, check=False)
    if result.returncode != 0:
        raise PreparationError(f"native same-session verification failed: {result.stdout[-2000:]} {result.stderr[-2000:]}")
    try:
        receipt = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise PreparationError(f"native verification did not return JSON: {result.stdout[-1000:]}") from exc
    if receipt.get("status") != "PASS" or not all(receipt.get("checks", {}).values()):
        raise PreparationError(f"native verification checks failed: {receipt}")
    write_json(output / "NATIVE_SAME_SESSION_VERIFICATION.json", receipt)
    return receipt


def build() -> dict[str, Any]:
    if not SOURCE_BUNDLE.is_dir(): raise PreparationError(f"source bundle missing: {SOURCE_BUNDLE}")
    if OUTPUT_ROOT.exists(): raise PreparationError(f"refusing to overwrite existing preparation: {OUTPUT_ROOT}")
    source_entries = verify_manifest(SOURCE_BUNDLE)
    source_manifest_sha = sha_file(SOURCE_BUNDLE / "SHA256SUMS")
    source_plan = read_json(SOURCE_BUNDLE / "PLAN.json", "source PLAN.json")
    expected = {"run_id": SOURCE_RUN_ID, "seed": SEED, "challenge_sha256": PANEL_SHA256, "task_count": TASK_COUNT, "query_count": QUERY_COUNT, "concurrency": CONCURRENCY, "root_context_size": ROOT_CONTEXT, "root_output_limit": ROOT_OUTPUT, "server_context_limit": SERVER_CONTEXT, "solver_startup_inclusive_cutoff_seconds": SOLVER_CUTOFF, "startup_inclusive_budget_seconds": ACCEPTANCE_BUDGET, "terminal_artifact_recovery": False, "solver_tool_first": True, "max_unmodified_solver_steps": 6, "no_write_rescue_timeout": "inf", "no_write_rescue_variant": "xhigh", "no_write_rescue_max_steps": 0, "teacher_stage": False, "query_solution_file_read": False}
    for key, value in expected.items():
        if source_plan.get(key) != value: raise PreparationError(f"source {key}={source_plan.get(key)!r}, expected {value!r}")
    prepared_utc = datetime.now(timezone.utc).isoformat()
    OUTPUT_ROOT.mkdir(parents=True)
    bundle = OUTPUT_ROOT / "bundle"
    shutil.copytree(SOURCE_BUNDLE, bundle, symlinks=False, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if set(verify_manifest(bundle)) != set(source_entries): raise PreparationError("copied bundle membership differs")
    eval_patch = _patch_eval(bundle / EVAL_PATH)
    runner_patch = _patch_runner(bundle / RUNNER_PATH)
    plan = _update_plan(read_json(bundle / "PLAN.json", "copied PLAN.json"), sha_file(SOURCE_BUNDLE / "PLAN.json"), source_manifest_sha, eval_patch, runner_patch)
    write_json(bundle / "PLAN.json", plan)
    sys.path.insert(0, str(bundle / "scripts")); sys.path.insert(0, str(bundle))
    spec = importlib.util.spec_from_file_location("frozen_pair_runner_nonthinking", bundle / RUNNER_PATH)
    if spec is None or spec.loader is None: raise PreparationError("cannot import copied pair runner")
    runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
    actual = [str(x) for x in runner.generation_command(plan, plan["arms"][0], Path(REMOTE_OUTPUT) / "text", Path(REMOTE_BUNDLE))]
    if "--no-write-rescue-disable-thinking" not in actual: raise PreparationError("generated argv omitted rescue-only non-thinking flag")
    commands = _update_commands(read_json(bundle / "COMMANDS.json", "copied COMMANDS.json"), plan, actual)
    write_json(bundle / "COMMANDS.json", commands)
    _update_budget(bundle / "BUDGET_POLICY.json", plan)
    server = _server_command(plan); write_json(bundle / "SERVER_COMMAND.json", server)
    plan.update({"generator_argv_sha256": canonical(actual), "control_generator_argv_sha256": canonical(actual), "treatment_generator_argv_sha256": canonical(actual), "generation_command_owner": {"module": RUNNER_PATH, "argv_must_match_prepared_bundle_driver": True, "patched_driver_sha256": runner_patch["after_sha256"]}})
    write_json(bundle / "PLAN.json", plan)
    verification = _run_verification(bundle, OUTPUT_ROOT)
    for cache_dir in bundle.rglob("__pycache__"):
        if cache_dir.is_dir() and not cache_dir.is_symlink():
            shutil.rmtree(cache_dir)
    changed = changed_paths(SOURCE_BUNDLE, bundle)
    expected_changed = {"PLAN.json", "COMMANDS.json", "BUDGET_POLICY.json", "SERVER_COMMAND.json", EVAL_PATH, RUNNER_PATH, VERIFY_PATH}
    if set(changed) != expected_changed: raise PreparationError(f"unexpected changed paths: {changed}")
    diff = {"schema":"opencode-rlm27-nowrite6-nonthinking-resume-halfbudget-diff-v1","status":"prepared_not_dispatched","source_run_id":SOURCE_RUN_ID,"run_id":RUN_ID,"changed_paths":changed,"exact_deltas":{"runtime_treatment":{"source":{"no_write_rescue_disable_thinking":False},"treatment":{"no_write_rescue_disable_thinking":True,"scope":"same-session rescue only","wire":"chat_template_kwargs.enable_thinking=false","output_limit":ROOT_OUTPUT,"reasoning_variant":"xhigh"}},"identity":{"container":CONTAINER,"remote_bundle":REMOTE_BUNDLE,"remote_output":REMOTE_OUTPUT},"predecessor":{"path":PREDECESSOR,"success_marker":"TERMINAL","failure_policy":"continue_independent_after_terminal"},"fixed":{"seed":SEED,"panel_sha256":PANEL_SHA256,"task_count":TASK_COUNT,"query_count":QUERY_COUNT,"concurrency":CONCURRENCY,"root_context_size":ROOT_CONTEXT,"root_output_limit":ROOT_OUTPUT,"server_context_limit":SERVER_CONTEXT,"solver_cutoff_seconds":SOLVER_CUTOFF,"acceptance_budget_seconds":ACCEPTANCE_BUDGET,"max_unmodified_solver_steps":6,"no_write_rescue_timeout":"inf","no_write_rescue_max_steps":0,"no_write_rescue_variant":"xhigh","teacher_stage":False,"solver_tool_first":True}},"patches":{"evaluator":eval_patch,"runner":runner_patch},"verification":{"path":str(OUTPUT_ROOT/"NATIVE_SAME_SESSION_VERIFICATION.json"),"status":verification["status"],"checks":verification["checks"]},"query_labels_deployed":False,"query_outputs_read":False,"remote_action":False,"queue_action":False,"gpu_action":False,"inference_executed":False}
    write_json(OUTPUT_ROOT / "NORMALIZED_DIFF_RECEIPT.json", diff)
    manifest_sha = rewrite_manifest(bundle); manifest_entries = verify_manifest(bundle)
    if sha_file(SOURCE_BUNDLE / "SHA256SUMS") != source_manifest_sha or len(verify_manifest(SOURCE_BUNDLE)) != len(source_entries): raise PreparationError("source frozen bundle changed")
    local_python = str(REPO / ".venv/bin/python") if (REPO / ".venv/bin/python").is_file() else sys.executable
    write_json(OUTPUT_ROOT / "PREPARED_COMMAND.json", {"schema":"opencode-rlm27-nowrite6-nonthinking-resume-halfbudget-command-v1","prepared_only":True,"run_id":RUN_ID,"validation_argv":[local_python,str(bundle/"scripts/run_rlm_halfbudget_controller.py"),"--bundle",str(bundle)],"remote_validation_argv":server["validate_argv"],"remote_launch_argv":server["launch_argv"],"remote_bundle":REMOTE_BUNDLE,"remote_output":REMOTE_OUTPUT,"controller_argv_requires_run":server["controller_argv"][-1]=="--run","validate_argv_excludes_run":"--run" not in server["validate_argv"],"no_write_rescue_disable_thinking":True,"no_write_rescue_timeout":"inf","no_write_rescue_variant":"xhigh","no_write_rescue_max_steps":0,"root_context_size":ROOT_CONTEXT,"root_output_limit":ROOT_OUTPUT,"solver_startup_inclusive_cutoff_seconds":SOLVER_CUTOFF,"startup_inclusive_budget_seconds":ACCEPTANCE_BUDGET,"query_labels_deployed":False})
    receipt = {"schema":"opencode-rlm27-nowrite6-nonthinking-resume-halfbudget-preparation-v1","status":"prepared_not_dispatched","run_id":RUN_ID,"source_run_id":SOURCE_RUN_ID,"source_control_bundle":str(SOURCE_BUNDLE),"source_control_plan_sha256":sha_file(SOURCE_BUNDLE/"PLAN.json"),"source_control_manifest_sha256":source_manifest_sha,"bundle":str(bundle),"remote_bundle":REMOTE_BUNDLE,"remote_output":REMOTE_OUTPUT,"predecessor":PREDECESSOR,"predecessor_success_marker":"TERMINAL","predecessor_failure_policy":"continue_independent_after_terminal","plan_sha256":sha_file(bundle/"PLAN.json"),"bundle_manifest_sha256":manifest_sha,"bundle_manifest_file_count":len(manifest_entries),"normalized_diff_receipt":str(OUTPUT_ROOT/"NORMALIZED_DIFF_RECEIPT.json"),"prepared_command":str(OUTPUT_ROOT/"PREPARED_COMMAND.json"),"native_same_session_verification":str(OUTPUT_ROOT/"NATIVE_SAME_SESSION_VERIFICATION.json"),"native_verification_status":verification["status"],"native_verification_checks":verification["checks"],"actual_argv":actual,"actual_argv_sha256":canonical(actual),"panel_sha256":PANEL_SHA256,"seed":SEED,"task_count":TASK_COUNT,"query_count":QUERY_COUNT,"model_id":MODEL_ID,"concurrency":CONCURRENCY,"root_context_size":ROOT_CONTEXT,"root_output_limit":ROOT_OUTPUT,"server_context_limit":SERVER_CONTEXT,"solver_startup_inclusive_cutoff_seconds":SOLVER_CUTOFF,"startup_inclusive_budget_seconds":ACCEPTANCE_BUDGET,"shutdown_records_reserve_seconds":SHUTDOWN_RESERVE,"max_unmodified_solver_steps":6,"no_write_rescue_timeout":"inf","no_write_rescue_variant":"xhigh","no_write_rescue_max_steps":0,"no_write_rescue_disable_thinking":True,"terminal_artifact_recovery":False,"solver_tool_first":True,"teacher_stage":False,"same_session_rescue":True,"query_labels_deployed":False,"query_outputs_available":False,"official_score_claimed":False,"remote_action":False,"queue_action":False,"gpu_action":False,"inference_executed":False,"prepared_utc":prepared_utc}
    write_json(OUTPUT_ROOT / "PREPARATION_RECEIPT.json", receipt)
    (OUTPUT_ROOT / "PREPARATION_NOTES.md").write_text("Prepared only; root owns remote validation, deployment, and queueing.\nThe initial six-step nowrite6 stage is unchanged. The explicit non-thinking switch is staged only around same-session rescue and restored byte-exactly.\nThe native fake-provider verification is synthetic and label-free.\n", encoding="utf-8")
    return {"status":"prepared_not_dispatched","run_id":RUN_ID,"bundle":str(bundle),"manifest_sha256":manifest_sha,"plan_sha256":receipt["plan_sha256"],"changed_paths":changed,"actual_argv_sha256":canonical(actual),"native_verification_status":verification["status"]}

if __name__ == "__main__":
    try:
        print(json.dumps(build(), indent=2, sort_keys=True))
    except (OSError, PreparationError, ValueError, ImportError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"preparation_error: {exc}")
