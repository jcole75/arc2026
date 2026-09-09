import json
from pathlib import Path
import subprocess
import importlib.util
import sys

from scripts.build_qwen_pseudocode_code_distill_corpus import prompt_for_task


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "eval_out/qwen35_9b_pseudocode_distill_eval_v1_20260906"


def test_distilled_checkpoint_gate_is_label_safe_and_throughput_focused():
    plan = json.loads((BUNDLE / "PLAN.json").read_text())
    challenges = json.loads((BUNDLE / "data/challenges.json").read_text())
    split = json.loads((BUNDLE / "data/split_manifest.json").read_text())
    assert plan["checkpoints"] == [0, 5, 10]
    assert plan["outer_airv"]["concurrency"] == 120
    assert plan["budget"]["startup_inclusive_seconds_per_checkpoint"] == 462
    assert set(challenges) == set(split["development_ids"])
    assert len(challenges) == 16
    assert all(set(query) == {"input"} for task in challenges.values() for query in task["test"])


def test_distilled_checkpoint_launcher_uses_one_call_no_repair_outer_airv():
    source = (BUNDLE / "run_checkpoint.sh").read_text()
    assert "--joint-pseudocode-code" in source
    assert "--pseudocode-seed-only" in source
    assert "--airv-mode outer_airv" in source
    assert "--concurrency 120" in source
    assert "--deadline-seconds \"$remaining\"" in source
    assert "--prompt-only-test-inputs" in source
    assert 'if [[ "$update" != 0 ]]' in source
    assert "--enable-lora" in source
    assert "--lora-modules \"$served=/models/adapter\"" in source
    for script in ("run_checkpoint.sh", "run_all.sh"):
        subprocess.run(["bash", "-n", str(BUNDLE / script)], check=True)


def test_student_training_and_inference_prompts_are_identical():
    runtime = ROOT / "eval_out/opencode_pseudocode_joint_runtime_v45_9b_distill_20260906"
    path = runtime / "scripts/eval_opencode_precommit_reconcile_arc2.py"
    sys.path.insert(0, str(path.parent))
    sys.path.insert(0, str(runtime))
    spec = importlib.util.spec_from_file_location("distill_prompt_runtime_test", path)
    protocol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol)
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]}
    expected = prompt_for_task(task)
    actual = protocol.build_joint_pseudocode_code_prompt(task)
    assert actual == expected
    assert '"test":[{"input":[[2]]}]' in actual
    assert "test output" not in actual.lower()


def test_distilled_direct_mode_disables_hidden_thinking_and_keeps_answer_capacity():
    runtime = ROOT / "eval_out/opencode_pseudocode_joint_runtime_v46_9b_distill_direct_20260906"
    protocol = (runtime / "scripts/eval_opencode_precommit_reconcile_arc2.py").read_text()
    assert 'enable_thinking=int(getattr(args, "precommit_reasoning_budget", 8192)) > 0' in protocol

    bundle = ROOT / "eval_out/qwen35_9b_pseudocode_distill_direct_v1_20260906"
    plan = json.loads((bundle / "PLAN.json").read_text())
    source = (bundle / "run_checkpoint.sh").read_text()
    assert plan["generation"] == {"thinking": False, "max_completion_tokens": 8192}
    assert plan["outer_airv"]["concurrency"] == 64
    assert "--precommit-reasoning-budget 0 --precommit-output-limit 8192" in source
    assert "--concurrency 64" in source
    assert "--pseudocode-seed-only" in source


def test_epoch1_gate_compares_bounded_reasoning_with_direct_decoding():
    bundle = ROOT / "eval_out/qwen35_9b_pseudocode_distill_epoch1_eval_v1_20260906"
    plan = json.loads((bundle / "PLAN.json").read_text())
    source = (bundle / "run_checkpoint.sh").read_text()
    assert plan["checkpoint_update"] == 32
    assert plan["arms"]["epoch1think"] == {"thinking_tokens": 4096, "max_completion_tokens": 8192}
    assert plan["arms"]["epoch1direct"] == {"thinking_tokens": 0, "max_completion_tokens": 4096}
    assert plan["outer_airv"]["concurrency"] == 32
    assert "query_outputs_available_to_model" in json.dumps(plan)
    assert "checkpoint-0032" in source
    assert '--precommit-reasoning-budget "$reasoning_budget"' in source
    assert "--concurrency 32" in source
    for script in ("run_checkpoint.sh", "run_all.sh"):
        subprocess.run(["bash", "-n", str(bundle / script)], check=True)

def test_v49_runtime_exposes_joint_mode_full_slot_prefill_and_seed_offset():
    root = Path(__file__).parents[1] / "eval_out/opencode_pseudocode_joint_runtime_v49_seed_offset_fullslots_20260907/scripts"
    runner = (root / "run_nvarc_opencode_fallback.py").read_text()
    evaluator = (root / "eval_opencode_precommit_reconcile_arc2.py").read_text()
    assert '"--joint-pseudocode-code"' in runner
    assert "while len(high) + len(low) < len(endpoints)" in runner
    assert 'ARC_DIRECT_SAMPLING_SEED_OFFSET' in evaluator
    assert 'enable_thinking=int(getattr(args, "precommit_reasoning_budget", 8192)) > 0' in evaluator
    assert 'You solve ARC tasks by inferring one general executable rule.' in evaluator
    assert 'if joint_pseudocode_code else None' in evaluator

def test_v49_direct_request_preserves_system_role_and_no_thinking(monkeypatch):
    runtime = ROOT / "eval_out/opencode_pseudocode_joint_runtime_v49_seed_offset_fullslots_20260907"
    path = runtime / "scripts/eval_opencode_precommit_reconcile_arc2.py"
    spec = importlib.util.spec_from_file_location("v49_request_contract", path)
    protocol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol)
    captured = {}
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self): return b'{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}],"usage":{}}'
    def urlopen(request, timeout):
        captured.update(json.loads(request.data.decode()))
        return Response()
    monkeypatch.setattr(protocol.urllib_request, "urlopen", urlopen)
    args = type("Args", (), {"base_url":"http://localhost:1","model_id":"m","stage_timeout":5,"direct_reasoning_effort":"xhigh"})()
    result = protocol._direct_chat_stage(name="x", prompt="u", args=args, thinking_budget=0, max_tokens=9, enable_thinking=False, system_prompt="system")
    assert result["content"] == "ok"
    assert captured["messages"] == [{"role":"system","content":"system"},{"role":"user","content":"u"}]
    assert captured["chat_template_kwargs"] == {"enable_thinking":False}
    assert captured["thinking_token_budget"] == 0
