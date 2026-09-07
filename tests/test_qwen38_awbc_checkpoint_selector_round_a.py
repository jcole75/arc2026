from __future__ import annotations

import base64
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import run_qwen38_native_write_proposal_screen as proposal  # noqa: E402
from scripts import score_qwen38_awbc_checkpoint_selector_round_a as scorer  # noqa: E402


TASK = {
    "train": [
        {
            "input": [[1, 0], [0, 1]],
            "output": [[1, 0], [0, 1]],
        }
    ],
    "test": [{"input": [[9]], "output": [[9]]}],
}


def _canonical(value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _frozen_row() -> dict[str, object]:
    source = "def transform(grid):\n    return [row[:] for row in grid]\n"
    response = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "function": {
                                "name": "write",
                                "arguments": json.dumps(
                                    {
                                        "content": source,
                                        "filePath": "/workspace/solver.py",
                                    },
                                    separators=(",", ":"),
                                ),
                            }
                        }
                    ],
                },
            }
        ],
        "usage": {"completion_tokens": 23},
    }
    request_payload = {
        "model": "qwen38-awbc-base",
        "messages": proposal.messages_for(TASK),
        "tools": [proposal.WRITE_TOOL],
        "tool_choice": "auto",
        "max_tokens": 4096,
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 20,
        "seed": scorer.SEED,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request_bytes = json.dumps(request_payload, ensure_ascii=False, separators=(",", ":")).encode()
    response_bytes = json.dumps(response, separators=(",", ":")).encode()
    return {
        "task_id": scorer.TASK_IDS[0],
        "seed": scorer.SEED,
        "model_id": "qwen38-awbc-base",
        "request_attempts": 1,
        "request_error": None,
        "usage": response["usage"],
        "finish_reason": "tool_calls",
        "native_write": proposal.parse_native_write(response),
        "request_sha256": _canonical(request_payload),
        "response_sha256": _canonical(response),
        "request_payload": request_payload,
        "request_body_b64": base64.b64encode(request_bytes).decode(),
        "request_body_sha256": hashlib.sha256(request_bytes).hexdigest(),
        "response_body_b64": base64.b64encode(response_bytes).decode(),
        "response_body_sha256": hashlib.sha256(response_bytes).hexdigest(),
        "model_session_frozen": True,
        "training_verifier_executed": False,
        "test_inputs_in_model_messages": False,
    }


def _rehash_request(row: dict[str, object]) -> None:
    payload = row["request_payload"]
    assert isinstance(payload, dict)
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    row["request_sha256"] = _canonical(payload)
    row["request_body_b64"] = base64.b64encode(encoded).decode()
    row["request_body_sha256"] = hashlib.sha256(encoded).hexdigest()


def test_base_model_id_matches_served_base() -> None:
    assert scorer.ARM_MODELS[scorer.BASE_ARM] == "qwen38-awbc-base"


def test_frozen_native_record_accepts_exact_raw_request_and_response() -> None:
    scorer.native_record_is_frozen(_frozen_row(), arm=scorer.BASE_ARM, task=TASK)


def test_frozen_native_record_rejects_parse_tampering() -> None:
    row = _frozen_row()
    native = deepcopy(row["native_write"])
    assert isinstance(native, dict)
    native["source"] = "def transform(grid):\n    return []\n"
    native["source_sha256"] = hashlib.sha256(native["source"].encode()).hexdigest()
    row["native_write"] = native
    with pytest.raises(ValueError, match="stored native-write parse"):
        scorer.native_record_is_frozen(row, arm=scorer.BASE_ARM, task=TASK)


def test_frozen_native_record_rejects_rehashed_message_drift() -> None:
    row = _frozen_row()
    payload = row["request_payload"]
    assert isinstance(payload, dict)
    messages = deepcopy(payload["messages"])
    messages[0]["content"] += " drift"
    payload["messages"] = messages
    _rehash_request(row)
    with pytest.raises(ValueError, match="frozen training-only request"):
        scorer.native_record_is_frozen(row, arm=scorer.BASE_ARM, task=TASK)


def test_proposal_messages_never_include_test_inputs() -> None:
    rendered = json.dumps(proposal.messages_for(TASK), sort_keys=True)
    assert "[[9]]" not in rendered


def test_scorer_exposes_unambiguous_official_point_fields() -> None:
    source = Path(scorer.__file__).read_text(encoding="utf-8")
    for field in (
        "official_points_numerator",
        "official_points_denominator",
        "official_points_out_of_4",
    ):
        assert f'"{field}"' in source
