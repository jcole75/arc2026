"""C1 data isolation, complete-target, applied-adapter and scheduling regressions; CPU only."""
import copy
import gzip
import hashlib
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from scripts.opsd import gpu_guard
from scripts.opsd.check_adapter import actual_logprobs, compare_row
from scripts.opsd.common import digest, fingerprint, output_path, validate_sources
from scripts.opsd.compare import paired, score_run
from scripts.opsd.dataset import CHECKS, audit_packet, balanced, full_row, require_audit, review_packet, screen, trace_files
from scripts.opsd.prepare import select
from scripts.opsd.server_worker import deployment_gate, server_args
from scripts.rft.trace_rows import check_disjoint, no_eval_gain, read_rows

ROOT = Path(__file__).resolve().parents[1]


def task(n):
    # Distinct multi-cell official-style fixtures; never empirical ARC results.
    g = [[n // 10, n % 10]]
    return {"train": [{"input": g, "output": g}], "test": [{"input": g}]}


def sources():
    ch = {f"t{i}": task(i) for i in range(40)}
    sol = {t: [v["test"][0]["input"]] for t, v in ch.items()}
    ev = {"eval": task(99)}
    prof = {t: [{"attempt_1": [[0]] if i < 20 else sol[t][0]}] for i, t in enumerate(ch)}
    return ch, sol, ev, prof


def candidate(i=0, kind="correction", role="train"):
    c = {"task": f"t{i}", "parent_task": f"t{i}", "test_index": 0, "role": role, "kind": kind,
         "messages": [{"role": "user", "content": "Apply the training examples to [[1]]."}],
         "reasoning": "The demonstrated rule preserves the input grid, so the output contains the same cell.",
         "content": "[[1]]", "finish": "stop", "screen_errors": [], "student_prompt_sha256": "prompt"}
    c["candidate_sha256"] = digest(c)
    return c


def test_selection_balances_failed_tasks_and_has_three_disjoint_roles():
    ch, sol, ev, prof = sources()
    ids, roles, boot, stats = select(ch, sol, ev, prof, count=20, validation=4, pilot=4)
    assert len(ids) == 20 and stats["selected_failed_tasks"] == stats["selected_successful_tasks"] == 10
    assert [len(roles[r]) for r in ("train", "validation", "pilot")] == [12, 4, 4]
    assert set(boot) <= set(roles["train"])
    assert not set(roles["train"]) & set(roles["pilot"])
    assert not set(roles["validation"]) & set(roles["pilot"])
    assert select(ch, sol, ev, prof, 20, 4, 4)[0] == ids


def test_id_and_renamed_eval_leaks_are_rejected():
    ch, sol, ev, _ = sources()
    with pytest.raises(ValueError, match="overlap"):
        validate_sources(ch, sol, {"t0": ch["t0"]})
    with pytest.raises(ValueError, match="Renamed"):
        validate_sources(ch, sol, {"renamed": ch["t0"]})


def test_eval_fingerprint_ignores_pair_order_and_test_labels():
    t = task(10); t["train"].append(task(20)["train"][0])
    renamed = copy.deepcopy(t); renamed["train"].reverse(); renamed["test"][0]["output"] = [[9]]
    assert fingerprint(t) == fingerprint(renamed)


def test_unknown_profile_and_embedded_test_outputs_fail():
    ch, sol, ev, prof = sources()
    prof["foreign"] = prof["t0"]
    with pytest.raises(ValueError, match="profile"):
        select(ch, sol, ev, prof, 20, 4, 4)
    ch["t0"]["test"][0]["output"] = [[0]]
    with pytest.raises(ValueError, match="embedded"):
        validate_sources(ch, sol, ev)


@pytest.mark.parametrize("text", ["The feedback says to invert it.", "My previous answer used red.",
                                 "As mentioned above, use that rule.", "You told me the shape was wrong."])
def test_feedback_references_reject_targets(text):
    c = candidate(); c["reasoning"] = text
    assert "feedback/prior-trace reference" in screen(c)


def test_caps_missing_reasoning_and_chat_control_tokens_fail():
    c = candidate(); c["finish"] = "length"; assert screen(c)
    c = candidate(); c["reasoning"] = ""; assert screen(c)
    c = candidate(); c["content"] += "<|im_start|>user"; assert screen(c)


def packet_and_reviews():
    items = [candidate(i) for i in range(20)]
    m = {"task_ids_sha256": "panel"}
    packet = audit_packet(m, items, {})
    reviews = [{"candidate_sha256": c["candidate_sha256"], "reviewer": "unit-test fixture",
                "notes": "Fixture contains a complete rule derivation from its original input examples.",
                **{k: True for k in CHECKS}} for c in packet["sample"]]
    return m, items, packet, reviews


def test_semantic_audit_needs_20_distinct_tasks_and_explicit_review():
    m, items, packet, reviews = packet_and_reviews()
    with pytest.raises(ValueError, match="need 20"):
        audit_packet(m, items[:19], {})
    with pytest.raises(ValueError, match="unreviewed"):
        review_packet(packet, packet["reviews_template"])
    assert review_packet(packet, reviews)["targets_audited"] == 20
    reviews[0]["premises_complete"] = False
    with pytest.raises(ValueError, match="incomplete"):
        review_packet(packet, reviews)


def test_audited_target_mutation_cannot_pass_dataset_gate():
    m, items, packet, reviews = packet_and_reviews(); audit = review_packet(packet, reviews)
    require_audit(audit, m, items)
    items[0]["candidate_sha256"] = "changed"
    with pytest.raises(ValueError, match="changed"):
        require_audit(audit, m, items)


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["reasoning_effort"] == "xhigh" and messages[0]["role"] == "user"
        return messages[0]["content"] + "<think>\n"

    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(x) for x in text]}


def test_full_row_masks_only_target_and_never_drops_premises_or_answer():
    c = candidate(); r = full_row(c, Tokenizer(), 1000)
    n = r["prompt_tokens"]
    assert r["loss_mask"][:n] == [0] * n and all(r["loss_mask"][n:])
    assert "".join(chr(x) for x in r["input_ids"][n:]).endswith("[[1]]<|im_end|>\n")
    assert full_row(c, Tokenizer(), len(r["input_ids"]) - 1) is None


def test_easy_first_attempts_cannot_swamp_corrections():
    rows = balanced([candidate(i) for i in range(3)] + [candidate(i + 10, "first_correct") for i in range(30)])
    assert sum(r["kind"] == "first_correct" for r in rows) == 3
    assert sum(r["kind"] == "correction" for r in rows) == 3
    with pytest.raises(ValueError, match="both"):
        balanced([candidate()])


def test_trace_shards_cannot_silently_replace_an_attempt(tmp_path):
    a = tmp_path / "a"; b = tmp_path / "b"; a.mkdir(); b.mkdir()
    (a / "task_0_a1.json.gz").write_bytes(b"one")
    (b / "task_0_a1.json.gz").write_bytes(b"two")
    with pytest.raises(ValueError, match="Conflicting"):
        trace_files([a, b], "*_a1.json.gz")
    (b / "task_0_a1.json.gz").write_bytes(b"one")
    assert len(trace_files([a, b], "*_a1.json.gz")) == 1


def test_parent_task_split_and_row_validation(tmp_path):
    with pytest.raises(ValueError, match="overlap"):
        check_disjoint([{"task": "a", "parent_task": "p"}], [{"task": "b", "parent_task": "p"}])
    with pytest.raises(ValueError, match="metadata"):
        check_disjoint([{}], [{"task": "b"}])
    p = tmp_path / "rows.jsonl"
    p.write_text(json.dumps({"input_ids": [1, 2, 3], "loss_mask": [0, 1, 1]}) + "\n")
    with pytest.raises(ValueError, match="refusing"):
        read_rows(p, 2, True)
    p.write_text(json.dumps({"input_ids": [1, 2], "loss_mask": [0]}) + "\n")
    with pytest.raises(ValueError, match="Invalid"):
        read_rows(p, 3, True)


def test_heldout_flat_loss_is_a_stop():
    assert no_eval_gain(0.6445, 0.6445, 1e-4)
    assert no_eval_gain(float("nan"), float("nan"), 1e-4)
    assert not no_eval_gain(0.6445, 0.6300, 1e-4)


def test_actual_token_logprobs_not_first_dictionary_value():
    response = {"choices": [{"prompt_logprobs": [None, {"9": {"logprob": -0.1}, "2": {"logprob": -3.0}}]}]}
    assert actual_logprobs(response, [1, 2]) == [None, -3.0]
    with pytest.raises(ValueError, match="incomplete"):
        actual_logprobs(response, [1, 2, 3])


def test_adapter_must_change_supervised_likelihood_not_just_prompt():
    row = {"task": "a", "test_index": 0, "input_ids": [1, 2, 3], "loss_mask": [0, 0, 1]}
    base = [None, -2.0, -3.0]
    assert not compare_row(row, base, base, [None, -1.0, -3.0])["passed"]
    assert not compare_row(row, base, base, [None, -2.0, -4.0])["passed"]
    assert compare_row(row, base, base, [None, -2.0, -2.5])["passed"]
    with pytest.raises(ValueError, match="lengths"):
        compare_row(row, base, base, base[:2])


def test_adapter_delta_must_exceed_base_repeat_noise():
    r = {"task": "a", "test_index": 0, "input_ids": [1, 2], "loss_mask": [0, 1]}
    assert not compare_row(r, [None, -3], [None, -2.9], [None, -2.8])["passed"]


def test_matched_serving_flags_have_no_fp8_or_triton_override():
    args = server_args(18083, "/adapter")
    assert "--enable-lora" in args and "--mamba-ssm-cache-dtype" in args
    assert "--kv-cache-dtype" not in args and "--attention-backend" not in args
    assert json.loads(args[args.index("--speculative-config") + 1]) == {"method": "mtp", "num_speculative_tokens": 2}


def test_claim_parser_distinguishes_real_claims_from_rules_and_quotes():
    assert gpu_guard.claimed("- 2026-10-10 23:20 ARC-3: CLAIMS GPU\n")
    assert gpu_guard.claimed("- 2026-10-10T23:20:00-05:00 ARC-3: CLAIMS GPU\n")
    assert gpu_guard.claimed("ARC-3: CLAIMS GPU\n")
    assert gpu_guard.claimed("- 2026-10-10 23:20 CDT ARC-3: CLAIMS GPU\n")
    assert not gpu_guard.claimed("rule: append ARC-3: CLAIMS GPU\n")
    assert not gpu_guard.claimed("- 2026-10-10 23:20 ARC-2: note '- <date> <time> ARC-3: CLAIMS GPU'\n")


def test_any_new_claim_line_preempts_even_with_an_unfamiliar_prefix():
    before = "rule: ARC-3: CLAIMS GPU is how to preempt a job\n"
    assert not gpu_guard.claimed(before, before)
    after = before + "owner update [now]: ARC-3: CLAIMS GPU\n"
    assert gpu_guard.claimed(after, before)
    assert gpu_guard.claimed(before + before, before)


def test_standing_arc3_reservation_bounds_gpu_time():
    dt = lambda h, m: datetime(2026, 10, 10, h, m, tzinfo=ZoneInfo("America/Chicago"))
    assert gpu_guard.allowed_duration(30000, dt(18, 0)) == 600
    assert gpu_guard.allowed_duration(3600, dt(18, 11)) == 0
    assert gpu_guard.allowed_duration(30000, dt(21, 0)) == 3600
    assert gpu_guard.allowed_duration(30000, dt(8, 0)) == 30000


def test_user_release_time_reserves_cleanup_and_h100_has_no_gh200_cutoff():
    dt = lambda h, m: datetime(2026, 10, 11, h, m, tzinfo=ZoneInfo("America/Chicago"))
    assert gpu_guard.allowed_duration(3600, dt(17, 55), stop_at=dt(18, 0)) == 225
    assert gpu_guard.allowed_duration(3600, dt(18, 0), stop_at=dt(18, 0)) == 0
    assert gpu_guard.allowed_duration(30000, dt(21, 0), host_policy="h100") == 30000


def test_h100_policy_cannot_disable_the_gh200_lock_reservation(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["guard", "--job", "c1_h100", "--host-policy", "h100",
        "--receipt", "/home/ubuntu/runs/fixture.json", "--", "fake-cpu-command"])
    with pytest.raises(SystemExit) as result:
        gpu_guard.main()
    assert result.value.code == 2


def test_c1b_deployment_gate_binds_panel_purpose_and_current_adapter(tmp_path):
    adapter = tmp_path / "adapter"; adapter.mkdir()
    weights = adapter / "adapter_model.safetensors"; weights.write_bytes(b"fixture")
    proof = tmp_path / "proof.json"
    value = {"passed": True, "purpose": "deployment", "panel_task_ids_sha256": "frozen",
             "adapter_sha256": hashlib.sha256(weights.read_bytes()).hexdigest()}
    proof.write_text(json.dumps(value))
    deployment_gate({"task_ids_sha256": "frozen"}, proof, adapter)
    with pytest.raises(ValueError, match="application"):
        deployment_gate({"task_ids_sha256": "other"}, proof, adapter)
    value["purpose"] = "overfit"; proof.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="application"):
        deployment_gate({"task_ids_sha256": "frozen"}, proof, adapter)
    value["purpose"] = "deployment"; proof.write_text(json.dumps(value)); weights.write_bytes(b"different")
    with pytest.raises(ValueError, match="application"):
        deployment_gate({"task_ids_sha256": "frozen"}, proof, adapter)


def test_cleanup_cannot_touch_arc3_or_another_owner(monkeypatch):
    with pytest.raises(ValueError, match="unowned"):
        gpu_guard.cleanup_container("arc3-test")
    calls = []
    monkeypatch.setattr(gpu_guard.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or SimpleNamespace(
        returncode=0, stdout='{"arc2026.owner":"other"}'))
    with pytest.raises(ValueError, match="ownership"):
        gpu_guard.cleanup_container("opsd-c1-test")
    assert len(calls) == 1 and "rm" not in calls[0]


def test_guard_preempts_and_appends_without_editing_existing_lines(tmp_path, monkeypatch):
    schedule = tmp_path / "schedule"; original = "ARC-3 reservation fixture must be preserved\n"
    schedule.write_text(original); killed = []
    class Child:
        pid = 987654321
        returncode = None
        def poll(self): return self.returncode
        def wait(self, **kw): self.returncode = -15; return -15
    child = Child()
    def popen(cmd, **kw):
        assert kw["start_new_session"] and "OPSD_GPU_GUARD_PID" in kw["env"]
        with schedule.open("a") as f: f.write("owner update [now]: ARC-3: CLAIMS GPU\n")
        return child
    monkeypatch.setattr(gpu_guard, "output_path", lambda p: Path(p))
    monkeypatch.setattr(gpu_guard.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="", returncode=0))
    monkeypatch.setattr(gpu_guard.subprocess, "Popen", popen)
    monkeypatch.setattr(gpu_guard.os, "killpg", lambda pid, sig: killed.append(pid))
    monkeypatch.setattr(gpu_guard.signal, "signal", lambda *a: None)
    monkeypatch.setattr(sys, "argv", ["guard", "--job", "c1_test", "--schedule", str(schedule), "--lock",
        str(tmp_path / "lock"), "--receipt", str(tmp_path / "receipt.json"), "--", "fake-cpu-command"])
    with pytest.raises(SystemExit): gpu_guard.main()
    text = schedule.read_text(); assert text.startswith(original) and "START c1_test" in text and "FINISH c1_test" in text
    assert killed == [child.pid] and json.loads((tmp_path / "receipt.json").read_text())["reason"] == "ARC-3_claim"


def test_run_artifacts_cannot_be_written_in_repository():
    with pytest.raises(ValueError, match="designated"):
        output_path(ROOT / "outputs/c1")


def test_capped_score_excludes_overcap_answers_and_marks_missing(tmp_path):
    tasks = {"a": task(1), "b": task(2), "c": task(3)}
    sol = {t: [v["test"][0]["input"]] for t, v in tasks.items()}
    records = [{"task": t, "test_index": 0, "attempt": 1, "parsed": True, "finish": "stop",
                "usage": {"completion_tokens": n}} for t, n in (("a", 10), ("b", 101))]
    (tmp_path / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (tmp_path / "submission.json").write_text(json.dumps({t: [{"attempt_1": s[0]}] for t, s in sol.items()}))
    values, status = score_run(tmp_path, tasks, sol, 100)
    assert values[("a", 0)]["correct"] and not values[("b", 0)]["correct"]
    assert not status["complete"] and status["missing"] == [["c", 0]]
    assert status["capped_tokens"] == 110


def test_paired_comparison_uses_shared_outputs_and_clusters_by_task():
    base = {("a", 0): {"correct": False, "tokens": 10}, ("a", 1): {"correct": False, "tokens": 10},
            ("b", 0): {"correct": True, "tokens": 50}}
    new = {("a", 0): {"correct": True, "tokens": 10}, ("a", 1): {"correct": True, "tokens": 10}}
    r = paired(base, new, replications=100)
    assert r["shared_outputs"] == 2 and r["shared_tasks"] == 1 and r["paired_new_solves"] == 2
    assert r["solve_delta_task_bootstrap_95ci"] == [2, 2]


def test_feedback_cli_requires_solutions(tmp_path):
    p = subprocess.run([sys.executable, str(ROOT / "scripts/second_guess/replay_second_guess.py"),
        str(tmp_path), str(tmp_path / "out"), "--base-url", "http://127.0.0.1:1", "--model", "fixture",
        "--prompt", "feedback"], capture_output=True, text=True)
    assert p.returncode != 0 and "requires --solutions" in p.stderr
    assert not (tmp_path / "out").exists()


def test_replay_saves_complete_correction_and_original_prompt(tmp_path):
    received = []
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            payload = json.dumps({"choices": [{"finish_reason": "stop", "message": {
                "reasoning_content": "Derive the rule from the examples independently.", "content": "[[1]]"}}],
                "usage": {"completion_tokens": 20}}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(payload))); self.end_headers(); self.wfile.write(payload)
        def log_message(self, *a): pass
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    source = tmp_path / "traces"; source.mkdir(); path = source / "fixture_0_a1.json.gz"
    original = [{"role": "user", "content": "Original fixture prompt"}]
    with gzip.open(path, "wt") as f:
        json.dump({"task": "fixture", "test_index": 0, "messages": original, "content": "[[0]]",
                   "reasoning": "Wrong fixture reasoning", "finish": "stop"}, f)
    sol = tmp_path / "solutions.json"; sol.write_text('{"fixture":[[[1]]]}')
    try:
        subprocess.run([sys.executable, str(ROOT / "scripts/second_guess/replay_second_guess.py"), str(source),
            str(tmp_path / "out"), "--base-url", f"http://127.0.0.1:{server.server_port}", "--model", "fixture",
            "--prompt", "feedback", "--solutions", str(sol), "--max-tokens", "65536", "--save-traces"],
            check=True, capture_output=True, text=True, timeout=20)
    finally:
        server.shutdown(); server.server_close(); thread.join()
    saved = json.loads(gzip.open(tmp_path / "out/traces/fixture_0_feedback.json.gz", "rt").read())
    assert saved["original_messages"] == original and len(saved["messages"]) == 3
    assert saved["reasoning"] == "Derive the rule from the examples independently."
    assert saved["max_tokens"] == 65536 and saved["source_trace_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert received[0]["max_tokens"] == 65536
