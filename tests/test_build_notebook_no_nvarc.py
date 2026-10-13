"""Execute generated 27B-only fallback, slots, receipts, and recovery on CPU."""
import ast
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_notebook as builder

PARENT = ROOT / "notebooks/arc2026-nvarc-orig4b-direct-chain-sg-long27b-offload-n24-fp8kv-nvslot2-v030-20261011.ipynb"
OPTIONS = builder.Options(no_nvarc=True, streams=24, tier=32, fp8_kv=True)


@pytest.fixture(scope="module")
def notebook():
    return builder.build_notebook(OPTIONS)[0]


@pytest.fixture
def challenges():
    return {"large": {"train": [{"input": [[1, 2]], "output": [[2, 1]]}],
                       "test": [{"input": [[1, 3]]}, {"input": [[4, 3]]}]},
            "small": {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]}}


def definitions(text):
    return "\n\n".join(ast.get_source_segment(text, node) for node in ast.parse(text).body
                        if isinstance(node, ast.FunctionDef))


def helper_scope(notebook, tmp_path):
    working = tmp_path / "working"
    run = working / "run"
    run.mkdir(parents=True)
    scope = {"json": json, "os": os, "time": time, "math": __import__("math"),
             "hashlib": __import__("hashlib"), "Path": Path, "WORK": run,
             "ROOT_SUBMISSION": working / "submission.json", "STATE": {"server": {}, "phases": {}},
             "STARTED": time.time() - 10, "now": time.time, "HIDDEN_RERUN": True,
             "INLINE_VALIDATION_INFO": {"enabled": False}}
    exec(definitions(builder.source(notebook["cells"][1])), scope)
    exec(definitions(builder.source(notebook["cells"][35])), scope)
    return scope


def record(scope, key, index, attempt, grid, **extra):
    return {"format_version": 1, "task": key, "test_index": index, "attempt": attempt,
            "started_unix": scope["STARTED"] + 1, "finished_unix": scope["STARTED"] + 2,
            "parsed": True, "grid": grid, "finish": "stop", "second_guess": attempt == 2, **extra}


def write_direct(scope, direct, records):
    directory = scope["WORK"] / "direct"
    directory.mkdir(exist_ok=True)
    (directory / "submission.json").write_text(json.dumps(direct))
    (directory / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))


def test_syntax_inventory_and_exact_settings_diff(notebook):
    parent = json.loads(PARENT.read_bytes())
    report = builder.check_notebook(notebook, parent)
    assert len(report["code_cells_checked"]) == 31 and len(report["python_cells_parsed"]) == 30
    assert [row["index"] for row in report["non_python_payloads"]] == [26]
    assert report["runtime_files_verified"] == 0 and report["inline_files_verified"] == 2
    assert "primary_settings_verified" not in report
    assert set(report["settings_diff"]) == {"run_id", "no_nvarc", "direct_slot_policy"}
    before = builder.literal(parent, "SETTINGS")
    assert builder.literal(notebook, "SETTINGS") == {**before, "no_nvarc": True, "direct_slot_policy": "direct_only",
                "run_id": "arc2026_27b_only_direct_chain_sg_offload_n24_fp8kv"}
    assert report["direct_settings_verified"]["direct_min_useful_tokens"] == 49152
    assert report["direct_settings_verified"]["direct_launch_reserve_seconds"] == 1500
    assert report["direct_settings_verified"]["server_env"] == before["server_env"]
    assert notebook["metadata"]["kaggle"] == parent["metadata"]["kaggle"]


def test_no_primary_model_code_or_handoff_can_execute(notebook):
    runtime, inline = builder.inline_files(notebook)
    assert runtime == {} and set(inline) == {"scripts/direct_arm.py", "scripts/arcprize_system_prompt.txt"}
    code = "\n".join(builder.source(cell) for cell in notebook["cells"] if cell["cell_type"] == "code")
    for forbidden in ("import settings", "import torch", "import unsloth", "arc_solver.py", "starter.py", "run_all.py",
                      "nvarc_submission.json", "nvarc_slot_report.json", "nvarc_primary_process_receipt",
                      "opencode_fallback_plan", "run_runner(", "run_public_routing_canary(", "sft139"):
        assert forbidden not in code
    for flag in ("--chain-tests", "--min-useful-tokens", "--hard-deadline-seconds"):
        assert flag in code
    assert "jobs.sort(key=lambda x: (x[2], priority[(x[0], x[1])], len(json.dumps(ch[x[0]]))))" in code


@pytest.mark.parametrize("seconds", [180, 1200, 2000])
@pytest.mark.parametrize("slot2", ["nvarc_first", "follow_up_first"])
def test_primary_knobs_do_not_change_direct_only_artifact(notebook, seconds, slot2):
    result, _ = builder.build_notebook(builder.Options(**{**OPTIONS.__dict__, "nvarc_seconds_per_key": seconds, "slot2": slot2}))
    assert builder.notebook_bytes(result) == builder.notebook_bytes(notebook)


@pytest.mark.parametrize("first,follow,expected", [
    ([[1]], [[2]], ([[1]], [[2]])), ([[1]], [[1]], ([[1]], [[0]])), ([[1]], [[0]], ([[1]], [[0]])),
    ([[0]], [[2]], ([[0]], [[2]])), (None, [[2]], ([[0]], [[0]])), ([[1]], [[10]], ([[1]], [[0]])),
    ([[True]], [[2]], ([[0]], [[0]])), ([[1], [1, 2]], [[2]], ([[0]], [[0]])), ([[1]], None, ([[1]], [[0]])),
])
def test_slot_merge_preserves_attempt_identity(notebook, challenges, tmp_path, first, follow, expected):
    scope = helper_scope(notebook, tmp_path)
    baseline = scope["_empty_submission"](challenges)
    original = copy.deepcopy(baseline)
    plan = scope["_direct_plan"](challenges)
    targets = scope["_direct_targets"](plan["jobs"], [job["task_id"] for job in plan["jobs"]])
    result, filled, replaced = scope["_merge_direct"](baseline, {"large": [{"attempt_1": first, "attempt_2": follow}]}, targets, challenges)
    assert (result["large"][0]["attempt_1"], result["large"][0]["attempt_2"]) == expected
    assert result["large"][1] == result["small"][0] == {"attempt_1": [[0]], "attempt_2": [[0]]}
    assert scope["_valid_submission"](result, challenges)
    assert filled == sum(grid != [[0]] for grid in expected)
    assert replaced == 0 and baseline == original


@pytest.mark.parametrize("damage", ["missing_task", "missing_output", "duplicate_output", "non_atomic", "reordered", "nonempty_slot"])
def test_plan_replaces_strict_primary_handoff_validation(notebook, challenges, tmp_path, damage):
    scope = helper_scope(notebook, tmp_path)
    plan = scope["_direct_plan"](challenges)
    assert scope["_validate_direct_plan"](plan, challenges) == 3
    if damage == "missing_task": plan["jobs"].pop()
    elif damage == "missing_output": plan["jobs"][-1]["queries"].pop()
    elif damage == "duplicate_output": plan["jobs"][-1]["queries"].append(plan["jobs"][-1]["queries"][0])
    elif damage == "non_atomic": plan["jobs"][-1]["all_test_indices"] = [0]
    elif damage == "reordered": plan["jobs"].reverse()
    else: plan["jobs"][0]["queries"][0]["empty_slots"] = ["attempt_2"]
    with pytest.raises(RuntimeError, match="every task and output"):
        scope["_validate_direct_plan"](plan, challenges)


@pytest.mark.parametrize("damage", ["missing_output", "hash", "stale", "clock", "usable_grid"])
def test_early_fallback_and_bound_receipt_reject_corruption(notebook, challenges, tmp_path, damage):
    scope = helper_scope(notebook, tmp_path)
    working = scope["ROOT_SUBMISSION"].parent
    path = tmp_path / "challenges.json"
    path.write_text(json.dumps(challenges))
    receipt = scope["_write_early_fallback"](working, path, scope["STARTED"], 42300)
    fallback, plan, verified = scope["_verify_early_fallback"](working, challenges, path, scope["STARTED"])
    assert receipt == verified and receipt["test_outputs"] == 3
    assert fallback == json.loads(scope["ROOT_SUBMISSION"].read_text()) and scope["_valid_submission"](fallback, challenges)
    if damage in {"missing_output", "usable_grid"}:
        damaged = copy.deepcopy(fallback)
        if damage == "missing_output": damaged["large"].pop()
        else: damaged["large"][0]["attempt_1"] = [[7]]
        (working / "direct_only_fallback.json").write_text(json.dumps(damaged))
    elif damage == "clock":
        clock = json.loads((working / "direct_only_clock.json").read_text())
        clock["start"] -= 1
        (working / "direct_only_clock.json").write_text(json.dumps(clock))
    else:
        verified["fallback_sha256" if damage == "hash" else "started_unix"] = "bad" if damage == "hash" else scope["STARTED"] - 1
        (working / "direct_only_fallback_receipt.json").write_text(json.dumps(verified))
    with pytest.raises(RuntimeError, match="invalid or stale"):
        scope["_verify_early_fallback"](working, challenges, path, scope["STARTED"])


@pytest.mark.parametrize("hidden", [True, False])
def test_first_cell_writes_complete_fallback_without_labels(notebook, tmp_path, monkeypatch, hidden):
    working, inputs = tmp_path / "working", tmp_path / "input" / "arc-prize-2026-arc-agi-2"
    inputs.mkdir(parents=True)
    ids = ["0934a4d8", "36a08778", "981571dc", "aa4ec2a5"]
    tasks = {key: {"train": [{"input": [[0]], "output": [[1]]}],
                   "test": [{"input": [[2]], **({"output": [[9]]} if not hidden else {})}]} for key in ids}
    if hidden: tasks[ids[1]]["test"].append({"input": [[3]]})
    (inputs / ("arc-agi_test_challenges.json" if hidden else "arc-agi_evaluation_challenges.json")).write_text(json.dumps(tasks))
    monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "1" if hidden else "0")
    monkeypatch.setenv("ARC_INLINE_CHALLENGES", "/stale/labels.json")
    read, reads = Path.read_text, []
    def guarded(path, *args, **kwargs):
        reads.append(str(path))
        assert "solutions" not in str(path) and "labels.json" not in str(path)
        return read(path, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", guarded)
    scope = {}
    text = builder.source(notebook["cells"][1]).replace("/kaggle/working", str(working)).replace("/kaggle/input", str(tmp_path / "input"))
    exec(compile(text, "actual-first-cell", "exec"), scope)
    panel = scope["_load_challenges"](scope["_competition_file"](hidden))
    result = json.loads(read(working / "submission.json"))
    assert scope["_valid_submission"](result, panel) and result == scope["_empty_submission"](panel)
    assert len(result[ids[1]]) == (2 if hidden else 1)
    assert scope["EARLY_FALLBACK_RECEIPT"]["test_outputs"] == (5 if hidden else 4)
    assert os.getenv("ARC_INLINE_CHALLENGES") is None
    assert scope["INLINE_VALIDATION_INFO"]["enabled"] is not hidden
    assert all(set(pair) == {"input"} for task in panel.values() for pair in task["test"])
    if hidden: assert not any("evaluation" in path for path in reads)


@pytest.mark.parametrize("damage", ["stale", "future", "missing_proof", "wrong_grid", "wrong_attempt", "duplicate", "wrong_task"])
def test_record_proof_replaces_primary_inference_receipts(notebook, challenges, tmp_path, damage):
    scope = helper_scope(notebook, tmp_path)
    result = scope["_empty_submission"](challenges)
    result["large"][0]["attempt_1"] = [[1]]
    records = [record(scope, "large", 0, 1, [[1]])]
    assert scope["_audit_direct_submission"](result, challenges, records)["verified"]
    if damage == "stale": records[0]["started_unix"] = scope["STARTED"] - 1
    elif damage == "future": records[0]["finished_unix"] = time.time() + 100
    elif damage == "missing_proof": records[0].pop("grid")
    elif damage == "wrong_grid": records[0]["grid"] = [[3]]
    elif damage == "wrong_attempt": records[0]["second_guess"] = True
    elif damage == "duplicate": records.append(records[0])
    else: records[0]["task"] = "unknown"
    with pytest.raises(RuntimeError): scope["_audit_direct_submission"](result, challenges, records)


@pytest.mark.parametrize("damage", ["malformed_direct", "partial_record", "regressed_direct", "forged_grid", "root_corruption", "root_reset"])
def test_late_failure_preserves_banked_answers(notebook, challenges, tmp_path, damage):
    scope = helper_scope(notebook, tmp_path)
    fallback = scope["_empty_submission"](challenges)
    scope["_atomic_submission"](fallback, challenges)
    direct = copy.deepcopy(fallback)
    direct["large"][0] = {"attempt_1": [[1]], "attempt_2": [[2]]}
    records = [record(scope, "large", 0, 1, [[1]]), record(scope, "large", 0, 2, [[2]])]
    write_direct(scope, direct, records)
    assert scope["_bank_direct_checkpoint"](challenges) == (2, 0)
    banked, directory = json.loads(scope["ROOT_SUBMISSION"].read_text()), scope["WORK"] / "direct"
    if damage == "malformed_direct": (directory / "submission.json").write_text("{")
    elif damage == "partial_record":
        with (directory / "records.jsonl").open("a") as handle: handle.write('{"partial":')
    elif damage == "regressed_direct": write_direct(scope, fallback, records)
    elif damage == "forged_grid":
        direct["large"][0]["attempt_2"] = [[7]]
        write_direct(scope, direct, records)
    elif damage == "root_corruption": scope["ROOT_SUBMISSION"].write_text("{")
    else: scope["ROOT_SUBMISSION"].write_text(json.dumps(fallback))
    scope["_bank_direct_checkpoint"](challenges)
    scope["_restore_direct_if_needed"](challenges)
    assert json.loads(scope["ROOT_SUBMISSION"].read_text()) == banked


@pytest.mark.parametrize("damage", ["primary_import", "extra_payload", "missing_guard", "missing_handoff_guard", "direct_settings", "slot_policy", "attempts"])
def test_dry_run_rejects_primary_payloads_and_missing_guards(notebook, damage):
    damaged = copy.deepcopy(notebook)
    if damage == "primary_import": builder.set_source(damaged["cells"][4], "import unsloth\n")
    elif damage == "extra_payload": builder.set_source(damaged["cells"][5], "%%writefile settings.py\nTTT = True\n")
    elif damage == "missing_guard":
        builder.set_source(damaged["cells"][1], builder.source(damaged["cells"][1]).replace("EARLY_FALLBACK_RECEIPT = _write_early_fallback(", "BROKEN = _write_early_fallback("))
    elif damage == "missing_handoff_guard": builder.set_source(damaged["cells"][32], "# guard removed\n")
    else:
        settings = builder.literal(damaged, "SETTINGS")
        settings[{"direct_settings": "direct_max_tokens", "slot_policy": "direct_slot_policy", "attempts": "direct_attempts"}[damage]] = {"direct_settings": 1, "slot_policy": "direct_first", "attempts": 2}[damage]
        builder._set_literal(damaged, "SETTINGS", settings)
        if damage != "direct_settings": builder.regenerate_guards(damaged)
    with pytest.raises(ValueError): builder.check_notebook(damaged)


@pytest.mark.parametrize("follow_up", ["second_guess", "verify_alt", "low"])
def test_client_chain_and_receipts_without_network(tmp_path, monkeypatch, follow_up):
    built, _ = builder.build_notebook(builder.Options(**{**OPTIONS.__dict__, "follow_up": follow_up}))
    _, files = builder.inline_files(built)
    client = ModuleType("c9_inline_direct")
    exec(compile(files["scripts/direct_arm.py"], "actual-inline-client", "exec"), client.__dict__)
    panel = {"synthetic": {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}, {"input": [[3]]}]}}
    path, out, requests = tmp_path / "challenges.json", tmp_path / "out", []
    path.write_text(json.dumps(panel))
    def urlopen(request, **kwargs):
        assert request.full_url.startswith("http://127.0.0.1:")
        requests.append(json.loads(request.data))
        grid = [[1]] if len(requests) % 2 else [[2]]
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(grid), "reasoning_content": "synthetic rule"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 100, "completion_tokens": 5}}).encode())
    monkeypatch.setattr(client.urllib.request, "urlopen", urlopen)
    argv = ["direct_arm.py", "--challenges", str(path), "--out", str(out), "--model", "synthetic", "--base-url", "http://127.0.0.1:8042", "--chain-tests", "--second-guess", "--attempts", "1", "--concurrency", "1"]
    if follow_up != "second_guess": argv += ["--follow-up", follow_up]
    monkeypatch.setattr(sys, "argv", argv)
    client.main()
    assert len(requests) == 4 and requests[2]["messages"][1]["reasoning_content"] == "synthetic rule"
    direct = json.loads((out / "submission.json").read_text())
    assert direct["synthetic"] == [{"attempt_1": [[1]], "attempt_2": [[2]]}] * 2
    records = [json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()]
    scope = helper_scope(built, tmp_path / "audit")
    proof = scope["_audit_direct_submission"](direct, panel, records)
    assert proof["inference_completed"] and len(proof["committed_attempts"]) == 4


@pytest.mark.parametrize("dry_run", [True, False])
def test_cli_comparison_and_no_write_dry_run(notebook, tmp_path, dry_run):
    output = tmp_path / "new" / "only.ipynb"
    argv = [sys.executable, str(ROOT / "scripts/build_notebook.py"), "--no-nvarc", "--streams", "24", "--tier", "32", "--fp8-kv", "--compare", str(PARENT), "--output", str(output)]
    if dry_run: argv.append("--dry-run")
    report = json.loads(subprocess.run(argv, capture_output=True, text=True, check=True).stdout)
    assert report["options"]["no_nvarc"] and report["dry_run"] is dry_run
    assert set(report["settings_diff"]) == {"run_id", "no_nvarc", "direct_slot_policy"}
    assert report["comparison_sha256"] == builder.sha256(PARENT.read_bytes())
    if dry_run: assert not output.parent.exists()
    else: assert output.read_bytes() == builder.notebook_bytes(notebook)


@pytest.mark.parametrize("hidden", [True, False])
@pytest.mark.parametrize("failure", ["none", "startup", "late", "budget_before", "budget_after"])
def test_complete_notebook_cpu_smoke_and_failure_recovery(notebook, tmp_path, monkeypatch, hidden, failure):
    """Execute every cell; replace only hardware, offline installation, HTTP, and process boundaries."""
    working, inputs = tmp_path / "working", tmp_path / "input" / "arc-prize-2026-arc-agi-2"
    inputs.mkdir(parents=True)
    ids = ["0934a4d8", "36a08778", "981571dc", "aa4ec2a5"]
    tasks = {key: {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]} for key in ids}
    tasks[ids[1]]["test"].append({"input": [[3]]})
    (inputs / ("arc-agi_test_challenges.json" if hidden else "arc-agi_evaluation_challenges.json")).write_text(json.dumps(tasks))
    if not hidden:
        (inputs / "arc-agi_evaluation_solutions.json").write_text(json.dumps({key: [[[1]]] * len(task["test"]) for key, task in tasks.items()}))
    monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "1" if hidden else "0")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(__import__("signal"), "signal", lambda *args: None)
    scope, events, launches = {}, [], []
    for cell in notebook["cells"][:-1]:
        if cell["cell_type"] != "code": continue
        text = builder.source(cell).replace("/kaggle/working", str(working)).replace("/kaggle/input", str(tmp_path / "input"))
        written = builder._writefile(text)
        if written:
            path, payload = written
            target = Path(path)
            if not target.is_absolute(): target = working / target
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
        else:
            exec(compile(text, "actual-notebook-cell", "exec"), scope)
    text = builder.source(notebook["cells"][35]).replace("/kaggle/working", str(working)).replace("/kaggle/input", str(tmp_path / "input"))
    # Define the real runtime without starting its watchdog or executing its final entry point yet.
    tree = ast.parse(text.replace("WATCHDOG.start()", "# watchdog suppressed in CPU test"))
    tree.body = tree.body[:-2]
    exec(compile(tree, "actual-runtime-cell", "exec"), scope)
    fallback = json.loads((working / "submission.json").read_text())
    assert scope["_valid_submission"](fallback, tasks) and fallback == scope["_empty_submission"](tasks)
    events.append("early_fallback")
    if failure == "budget_before": scope["remaining"] = lambda: 100

    def server(*args):
        events.append("27b_server")
        assert json.loads((working / "submission.json").read_text()) == fallback
        if failure == "startup": raise RuntimeError("synthetic startup failure")
        scope["STATE"]["server"] = {"ready_unix": time.time()}
        if failure == "budget_after": scope["remaining"] = lambda: 100

    scope["enforce_four_l4"] = lambda: events.append("gpu_check")
    scope["prepare_runtime"] = lambda: events.append("runtime_check")
    scope["prepare_assets"] = lambda: (tmp_path / "model", tmp_path / "site", {})
    scope["start_server"] = server
    scope["model_admission_request"] = lambda: events.append("model_admission")
    scope["terminate_process"] = lambda *args, **kwargs: None
    scope["subprocess"] = SimpleNamespace(STDOUT=-2, DEVNULL=-3, TimeoutExpired=subprocess.TimeoutExpired,
        run=lambda *args, **kwargs: SimpleNamespace(returncode=0))

    def response(request, **kwargs):
        body = json.loads(request.data)
        assert request.full_url.startswith("http://127.0.0.1:")
        follow = len(body["messages"]) > 1 and body["messages"][-1]["content"].startswith("Suppose your answer")
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps([[2]] if follow else [[1]]),
            "reasoning_content": "synthetic rule"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 5}}).encode())

    monkeypatch.setattr(__import__("urllib.request", fromlist=["request"]), "urlopen", response)
    def popen(argv, **kwargs):
        events.append("direct_client")
        launches.append(argv)
        assert Path(argv[2]).name == "direct_arm.py"
        client = ModuleType("cpu_full_notebook_client")
        exec(compile(Path(argv[2]).read_bytes(), "actual-direct-client", "exec"), client.__dict__)
        monkeypatch.setattr(sys, "argv", [argv[2], *argv[3:]])
        client.main()
        return SimpleNamespace(pid=123456789, returncode=1 if failure == "late" else 0, poll=lambda: 1 if failure == "late" else 0)
    scope["subprocess"].Popen = popen
    scope["main"]()
    candidate = json.loads((working / "submission.json").read_text())
    assert scope["_valid_submission"](candidate, tasks)
    if failure != "budget_before":
        assert scope["STATE"]["bundle"]["file_count"] == 2
        assert events[:4] == ["early_fallback", "gpu_check", "runtime_check", "27b_server"]
    if failure.startswith("budget_"):
        assert candidate == fallback and not launches
        assert scope["STATE"]["status"] == ("insufficient_time_before_server_start" if failure == "budget_before" else "insufficient_time_after_server_ready")
        if failure == "budget_before": assert events == ["early_fallback"]
    elif failure == "startup":
        assert candidate == fallback and not launches and scope["STATE"]["status"] == "error"
    else:
        assert all(row == {"attempt_1": [[1]], "attempt_2": [[2]]} for rows in candidate.values() for row in rows)
        argv = launches[0]
        assert "--chain-tests" in argv and "--second-guess" in argv
        assert argv[argv.index("--min-useful-tokens") + 1] == ("49152" if hidden else "1024")
        window = int(argv[argv.index("--deadline-seconds") + 1])
        assert (40190 <= window <= 40200) if hidden else (2570 <= window <= 2580)
        hard = int(argv[argv.index("--hard-deadline-seconds") + 1])
        assert (41630 <= hard <= 41640) if hidden else (2810 <= hard <= 2820)
        assert scope["STATE"]["status"] == ("competition_phase_incomplete" if failure == "late" else "competition_predictions_banked")
    if hidden:
        assert scope["finish_inline_acceptance"](scope["INLINE_VALIDATION_INFO"], scope["STATE"], scope["WORK"], working) is None
        scope["require_preserved_direct_after_failure"]()
    elif failure == "none":
        report = scope["finish_inline_acceptance"](scope["INLINE_VALIDATION_INFO"], scope["STATE"], scope["WORK"], working)
        assert report["passed"] and len(report["checks"]) == 8 and report["direct_inference"]["completed_first_answers"] == 5
        assert report["top1_count"] == report["top2_count"] == 5
    else:
        with pytest.raises(RuntimeError, match="Public evaluation acceptance failed"):
            scope["finish_inline_acceptance"](scope["INLINE_VALIDATION_INFO"], scope["STATE"], scope["WORK"], working)
