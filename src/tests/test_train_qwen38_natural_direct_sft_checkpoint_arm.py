import json
from pathlib import Path
import sys
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import train_qwen38_natural_direct_sft_checkpoint_arm as trainer  # noqa: E402


CORPUS = ROOT / "eval_out/qwen38_canonical_direct_sft29_v2_20260902"
CORPUS_MANIFEST_SHA = "b6bbbf3f1904f34a588a7bc89124b40e6769147c7d34e61e1fa36d53cee5a21d"
PLAN = ROOT / "docs/experiments/qwen38_natural_direct_sft_checkpoint_plan_20260902.json"
DPO_GENERATION_PLAN = (
    ROOT
    / "docs/experiments/qwen38_natural_dpo_fixed_generation_gate24_plan_20260901.json"
)
SELECTION_PLAN = (
    ROOT
    / "docs/experiments/qwen38_canonical_sft_checkpoint_selection_plan_20260902.json"
)


def test_real_compact_sft_corpus_contract_and_task_split():
    trainer.verify_manifest(CORPUS, CORPUS_MANIFEST_SHA)
    rows = trainer.read_rows(CORPUS)
    training = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "validation"]

    assert len(training) == 23
    assert len(validation) == 6
    train_tasks = {row["task_id"] for row in training}
    validation_tasks = {row["task_id"] for row in validation}
    assert len(train_tasks) == 23
    assert len(validation_tasks) == 6
    assert train_tasks.isdisjoint(validation_tasks)


def test_fresh_generation_panel_is_disjoint_from_all_sft_tasks():
    rows = trainer.read_rows(CORPUS)
    sft_tasks = {row["task_id"] for row in rows}
    sft_plan = json.loads(PLAN.read_text())
    generation_plan = json.loads(DPO_GENERATION_PLAN.read_text())
    generation_tasks = generation_plan["panel"]["task_ids"]

    gate = sft_plan["fresh_generation_gate"]
    assert gate["source_plan"] == str(DPO_GENERATION_PLAN.relative_to(ROOT))
    assert gate["source_plan_sha256"] == trainer.sha256_file(DPO_GENERATION_PLAN)
    assert gate["required_task_disjoint_from_all_sft_tasks"] is True
    assert len(generation_tasks) == 24
    assert len(set(generation_tasks)) == 24
    assert sft_tasks.isdisjoint(generation_tasks)


def test_plan_binds_arm_hyperparameters():
    args = SimpleNamespace(
        learning_rate=5e-6,
        lora_r=8,
        weight_decay=0.0,
        checkpoints=[4, 8, 16, 32],
    )
    plan, digest = trainer.check_plan(PLAN, "sft_lr5e6", args)

    assert plan["status"] == "preregistered_before_training"
    assert digest == "ed452c076ef7460a3be8c81e394662eefa1140100d1d01f26ca3521a015a294d"


def test_checkpoint_selection_is_label_safe_and_cost_bounded():
    rows = trainer.read_rows(CORPUS)
    training_tasks = {row["task_id"] for row in rows if row["split"] == "train"}
    validation_tasks = {
        row["task_id"] for row in rows if row["split"] == "validation"
    }
    selection = json.loads(SELECTION_PLAN.read_text())
    generation = json.loads(DPO_GENERATION_PLAN.read_text())

    development = selection["development_selector"]
    independent = selection["independent_generation_gate"]
    assert selection["status"] == "preregistered_before_sft_training"
    assert set(development["task_ids"]) == validation_tasks
    assert training_tasks.isdisjoint(development["task_ids"])
    assert validation_tasks.isdisjoint(generation["panel"]["task_ids"])
    assert training_tasks.isdisjoint(generation["panel"]["task_ids"])
    assert independent["required_task_disjoint_from_all_29_sft_tasks"] is True
    assert selection["candidate_grid"]["candidate_count"] == 12
    assert selection["cost_bound"] == {
        "stage_a_requests": 72,
        "stage_b_maximum_requests": 96,
        "independent_gate_maximum_requests": 192,
        "base_requests_reused": 96,
        "maximum_new_requests": 360,
    }


def test_encode_masks_user_tokens_and_keeps_assistant_target():
    class Encoding:
        def __init__(self, input_ids):
            self.input_ids = input_ids

    class FakeTokenizer:
        def apply_chat_template(
            self,
            messages,
            *,
            tokenize,
            add_generation_prompt,
            enable_thinking,
        ):
            assert tokenize is False
            assert enable_thinking is False
            rendered = "".join(
                f"<{message['role']}>{message['content']}</{message['role']}>"
                for message in messages
            )
            if add_generation_prompt:
                rendered += "<assistant>"
            return rendered

        def __call__(self, text, *, add_special_tokens):
            assert add_special_tokens is False
            return Encoding([ord(character) for character in text])

    row = {
        "task_id": "public-train-task",
        "split": "train",
        "messages": [
            {"role": "user", "content": "visible demonstrations"},
            {"role": "assistant", "content": "def transform(grid):\n    return grid"},
        ],
    }
    example = trainer.encode(FakeTokenizer(), row)

    assert example.assistant_tokens > 0
    assert example.assistant_tokens < example.token_count
    first_target = next(index for index, value in enumerate(example.labels) if value != -100)
    assert all(value == -100 for value in example.labels[:first_target])
    assert example.labels[first_target:] == example.input_ids[first_target:]
