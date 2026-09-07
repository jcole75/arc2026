import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import train_qwen38_opencode_verifier_awbc_checkpoint_arm as trainer  # noqa: E402


CORPUS = ROOT / "eval_out/qwen38_opencode_verifier_awbc_shortest30_v1_20260902"
CORPUS_MANIFEST_SHA = "8787e69e0b5db5deddc190d97c472864a940f65059efa10036eb71bb1269d1bf"
WRITE_TOOL_CORPUS = ROOT / "eval_out/qwen38_opencode_write_tool_awbc_shortest30_v2_20260902"
WRITE_TOOL_CORPUS_MANIFEST_SHA = "312a798fbc7967a8f6a78a4a2587f39212b4531954885c232bd6b59704ed22be"
PLAN = ROOT / "docs/experiments/qwen38_opencode_verifier_awbc_checkpoint_plan_20260902.json"
WRITE_TOOL_PLAN = ROOT / "docs/experiments/qwen38_opencode_write_tool_awbc_checkpoint_plan_v2_20260902.json"
WRITE_TOOL_PANEL = ROOT / "docs/experiments/qwen38_opencode_write_tool_awbc_gate16_panel_20260902.json"


def test_real_awbc_corpus_contract_and_task_split():
    trainer.verify_manifest(CORPUS, CORPUS_MANIFEST_SHA)
    rows = trainer.read_rows(CORPUS)
    training = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "validation"]

    assert len(training) == 24
    assert len(validation) == 8
    train_tasks = {row["metadata"]["task_id"] for row in training}
    validation_tasks = {row["metadata"]["task_id"] for row in validation}
    assert len(train_tasks) == 17
    assert len(validation_tasks) == 4
    assert train_tasks.isdisjoint(validation_tasks)


def test_advantage_formula_rewards_full_training_pass():
    before = {
        "passed": False,
        "pair_passes": 1,
        "mean_pair_cell_accuracy": 0.5,
    }
    partial = {
        "passed": False,
        "pair_passes": 2,
        "mean_pair_cell_accuracy": 0.75,
    }
    complete = {
        "passed": True,
        "pair_passes": 2,
        "mean_pair_cell_accuracy": 1.0,
    }

    assert trainer.verifier_rank(complete) > trainer.verifier_rank(partial)
    assert trainer.expected_advantage_weight(before, complete) > (trainer.expected_advantage_weight(before, partial))


def test_real_native_write_tool_corpus_contract_and_task_split():
    trainer.verify_manifest(WRITE_TOOL_CORPUS, WRITE_TOOL_CORPUS_MANIFEST_SHA)
    rows = trainer.read_rows(WRITE_TOOL_CORPUS)
    training = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "validation"]

    assert len(training) == 14
    assert len(validation) == 4
    assert {row["metadata"]["task_id"] for row in training}.isdisjoint(
        {row["metadata"]["task_id"] for row in validation}
    )
    assert all(row["corpus_objective"] == trainer.WRITE_TOOL_CORPUS_OBJECTIVE for row in rows)
    assert all(row["messages"][2]["tool_calls"][0]["function"]["name"] == "write" for row in rows)


def test_native_write_validator_rejects_argument_drift():
    manifest = trainer.load_json(WRITE_TOOL_CORPUS / "manifest.json")
    row = trainer.read_rows(WRITE_TOOL_CORPUS)[0]
    row["messages"][2]["tool_calls"][0]["function"]["arguments"]["filePath"] = "solver.py"

    with pytest.raises(ValueError, match="native write action contract failed"):
        trainer.validate_native_write_target(
            row=row,
            messages=row["messages"],
            metadata=row["metadata"],
            manifest=manifest,
            label="tampered",
        )


def test_plan_binds_arm_hyperparameters():
    args = SimpleNamespace(learning_rate=1e-6, lora_r=8, weight_decay=0.0, checkpoints=[4, 8, 16, 32])
    plan, digest = trainer.check_plan(PLAN, "awbc_lr1e6", args)

    assert plan["status"] == "preregistered_not_queued"
    assert digest == "4bdf0c52e6812917cad43c5b96f97afd6b0a92ab44ff7f5dcc988919150205a8"


def test_native_write_plan_binds_corpus_objective_and_hyperparameters():
    args = SimpleNamespace(
        learning_rate=5e-6,
        lora_r=8,
        weight_decay=0.0,
        checkpoints=[4, 8, 16, 32],
    )
    plan, digest = trainer.check_plan(WRITE_TOOL_PLAN, "write_awbc_lr5e6", args)
    trainer.verify_plan_corpus_binding(
        plan,
        manifest_sha256=WRITE_TOOL_CORPUS_MANIFEST_SHA,
        objective=trainer.WRITE_TOOL_CORPUS_OBJECTIVE,
    )

    assert plan["token_accounting"]["maximum_tokens"] == 5150
    assert plan["token_accounting"]["assistant_maximum_tokens"] == 1688
    assert digest == "ab4f9344a63a7e34871789d56097457b5c6ae18e6400517d15dd850ee09c1f49"


def test_plan_corpus_binding_rejects_wrong_native_objective():
    plan = trainer.load_json(WRITE_TOOL_PLAN)
    with pytest.raises(RuntimeError, match="plan corpus objective mismatch"):
        trainer.verify_plan_corpus_binding(
            plan,
            manifest_sha256=WRITE_TOOL_CORPUS_MANIFEST_SHA,
            objective=trainer.COMMIT_CORPUS_OBJECTIVE,
        )


def test_native_write_gate_panel_is_deterministic_and_source_disjoint():
    challenges = trainer.load_json(ROOT / "data/arc-agi-2_evaluation_challenges.json")
    journal = trainer.load_json(
        ROOT / "eval_out/qwen38_opencode_state_action_journal_shortest30_v2_20260902/summary.json"
    )
    excluded = {row["task_id"] for row in journal["tasks"]}
    for split in ("train", "validation"):
        path = ROOT / f"eval_out/qwen38_canonical_direct_sft29_v2_20260902/{split}.jsonl"
        excluded.update(
            json.loads(line)["task_id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
        )
    ordered = sorted(
        set(challenges) - excluded,
        key=lambda task_id: hashlib.sha256(f"qwen38-write-tool-awbc-v2-gate8:{task_id}".encode()).hexdigest(),
    )
    panel = trainer.load_json(WRITE_TOOL_PANEL)
    development = panel["development_selection"]["task_ids"]
    confirmation = panel["confirmation"]["task_ids"]

    assert development == ordered[:8]
    assert confirmation == ordered[8:16]
    assert set(development + confirmation).isdisjoint(excluded)
    assert set(development).isdisjoint(confirmation)


def test_jinja30_compatible_renderer_preserves_assistant_prefix():
    class FakeTokenizer:
        bos_token = None
        eos_token = "<eos>"
        chat_template = (
            "{% for message in messages %}<|im_start|>{{ message.role }}\\n"
            "{{ message.content }}<|im_end|>\\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\\n{% endif %}"
        )

    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "answer"},
    ]
    prefix = trainer.render_chat(FakeTokenizer(), messages[:-1], add_generation_prompt=True)
    full = trainer.render_chat(FakeTokenizer(), messages, add_generation_prompt=False)

    assert full.startswith(prefix)
    assert prefix.endswith("<|im_start|>assistant\\n")
    assert full.endswith("answer<|im_end|>\\n")


def test_jinja30_renderer_preserves_tools_and_native_call_prefix():
    class FakeTokenizer:
        bos_token = None
        eos_token = "<eos>"
        chat_template = (
            "{% if tools %}TOOLS={{ tools[0].function.name }}\\n{% endif %}"
            "{% for message in messages %}<|im_start|>{{ message.role }}\\n"
            "{% if message.tool_calls %}CALL={{ message.tool_calls[0].function.name }}:"
            "{{ message.tool_calls[0].function.arguments.filePath }}"
            "{% else %}{{ message.content }}{% endif %}<|im_end|>\\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\\n{% endif %}"
        )

    row = trainer.read_rows(WRITE_TOOL_CORPUS)[0]
    prefix = trainer.render_chat(
        FakeTokenizer(),
        row["messages"][:-1],
        tools=row["tools"],
        add_generation_prompt=True,
    )
    full = trainer.render_chat(
        FakeTokenizer(),
        row["messages"],
        tools=row["tools"],
        add_generation_prompt=False,
    )

    assert full.startswith(prefix)
    assert prefix.startswith("TOOLS=write\\n")
    assert full.endswith("CALL=write:/workspace/solver.py<|im_end|>\\n")
