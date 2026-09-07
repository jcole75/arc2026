from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import train_qwen38_verified_dpo_lora as dpo  # noqa: E402


def test_frozen_public_preference_corpora_and_task_split():
    mutation = ROOT / "work/preference_corpora/qwen38_verified_public_dpo_mutation_v1_20260901"
    brevity = ROOT / "work/preference_corpora/qwen38_verified_public_dpo_v4_20260901"
    dpo.verify_manifest(mutation, dpo.MUTATION_MANIFEST_SHA256)
    dpo.verify_manifest(brevity, dpo.BREVITY_MANIFEST_SHA256)
    mutation_rows = dpo.read_rows(mutation, source="mutation")
    brevity_rows = dpo.read_rows(brevity, source="brevity")
    train_ids, validation_ids = dpo.split_task_ids(mutation_rows)
    assert len(mutation_rows) == 65
    assert len(brevity_rows) == 7
    assert len(train_ids) == 52
    assert len(validation_ids) == 13
    assert set(train_ids).isdisjoint(validation_ids)
    assert validation_ids == [
        "00576224",
        "025d127b",
        "2072aba6",
        "3c9b0459",
        "5614dbcf",
        "6d0aefbc",
        "88a62173",
        "9968a131",
        "aabf363d",
        "b7256dcd",
        "d037b0a7",
        "e133d23d",
        "ed98d772",
    ]


class _NextTokenModel:
    def __call__(self, *, input_ids, attention_mask, use_cache):
        assert use_cache is False
        assert input_ids.shape == attention_mask.shape
        logits = torch.zeros((*input_ids.shape, 16), dtype=torch.float32)
        for batch in range(input_ids.shape[0]):
            for position in range(input_ids.shape[1] - 1):
                logits[batch, position, input_ids[batch, position + 1]] = 4.0
        return SimpleNamespace(logits=logits)


def test_completion_logps_exclude_prompt_and_padding():
    sequences = [
        dpo.Sequence(input_ids=[1, 2, 3, 4], prompt_tokens=2),
        dpo.Sequence(input_ids=[5, 6, 7], prompt_tokens=2),
    ]
    values = dpo.completion_logps(
        _NextTokenModel(),
        sequences,
        pad_token_id=0,
        device=torch.device("cpu"),
    )
    token_logp = 4.0 - torch.log(torch.exp(torch.tensor(4.0)) + 15.0)
    assert torch.allclose(values, torch.tensor([2 * token_logp, token_logp]))


def test_pair_key_distinguishes_multiple_preferences_for_one_task():
    sequence = dpo.Sequence(input_ids=[1, 2], prompt_tokens=1)
    mutation = dpo.Pair("task", "exact_over_wrong", sequence, sequence, "mutation")
    brevity = dpo.Pair("task", "shorter_exact", sequence, sequence, "brevity")
    assert mutation.key != brevity.key


def test_plan_is_exactly_bound_to_split(tmp_path):
    source = ROOT / "docs/experiments/qwen38_verified_public_dpo_lora_step8_plan_20260901.json"
    plan = json.loads(source.read_text())
    mutation = Path(plan["mutation_corpus"])
    brevity = Path(plan["brevity_corpus"])
    copied = tmp_path / "plan.json"
    copied.write_text(json.dumps(plan))
    checked, digest = dpo.check_plan(
        copied,
        mutation_root=mutation,
        brevity_root=brevity,
        train_ids=plan["train_task_ids"],
        validation_ids=plan["validation_task_ids"],
    )
    assert checked["schema_version"] == dpo.SCHEMA
    assert len(digest) == 64
