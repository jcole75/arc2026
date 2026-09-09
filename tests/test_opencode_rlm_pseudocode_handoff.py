import copy
import json

import pytest
from scripts import opencode_rlm_pseudocode_handoff as handoff
from scripts.opencode_rlm_pseudocode_handoff import (
    HandoffError,
    build_handoff,
    load_handoff,
    make_coder_binding,
    serialize_handoff,
    sha256_bytes,
    shared_coder_input_identity,
    write_handoff,
)


PANEL = {
    "task-b": {
        "train": [{"input": [[0, 1]], "output": [[1, 0]]}],
        "test": [{"input": [[1, 0]]}],
    },
    "task-a": {
        "train": [{"input": [[2]], "output": [[3]]}],
        "test": [{"input": [[4]]}],
    },
}
PANEL_BYTES = json.dumps(PANEL, sort_keys=True, separators=(",", ":")).encode()
PSEUDOCODE = {
    "task-a": "Find the non-background cell and increment its color while preserving the shape.",
    "task-b": "Reverse the horizontal order of each row; preserve dimensions and colors.",
}
HASH = "a" * 64


def make_payload():
    return build_handoff(
        PANEL_BYTES,
        PSEUDOCODE,
        teacher_model_family="Qwen3.8-27B",
        teacher_model_id="teacher-smoke",
        teacher_endpoint="http://127.0.0.1:8000",
        seed=20260909,
        prompt_sha256=HASH,
        rlm_config_sha256="b" * 64,
        helper_journal_sha256=["c" * 64, "d" * 64],
        teacher_records_sha256="e" * 64,
        query_inputs_visible_to_teacher=True,
    )


def test_frozen_pseudocode_interchange_is_deterministic_and_bound_to_panel(tmp_path):
    payload = make_payload()
    serialized = serialize_handoff(payload)
    path = tmp_path / "handoff.json"
    path.write_bytes(serialized)

    loaded = load_handoff(path, PANEL_BYTES)
    assert loaded == payload
    assert sha256_bytes(serialized) == sha256_bytes(path.read_bytes())
    assert [entry["task_id"] for entry in loaded["entries"]] == ["task-a", "task-b"]
    assert loaded["handoff_contains_query_inputs"] is False
    assert loaded["query_labels_deployed"] is False
    assert loaded["query_outputs_available"] is False

    changed = copy.deepcopy(payload)
    changed["entries"][0]["pseudocode_sha256"] = "f" * 64
    changed_path = tmp_path / "changed.json"
    changed_path.write_bytes(serialize_handoff(changed))
    with pytest.raises(HandoffError, match="pseudocode hash"):
        load_handoff(changed_path, PANEL_BYTES)


def test_both_coders_bind_identical_handoff_and_panel_bytes():
    handoff_bytes = serialize_handoff(make_payload())
    identity_27b = shared_coder_input_identity(handoff_bytes, PANEL_BYTES)
    identity_9b = shared_coder_input_identity(handoff_bytes, PANEL_BYTES)
    assert identity_27b == identity_9b

    binding_27b = make_coder_binding(
        handoff_bytes,
        PANEL_BYTES,
        coder_arm="rlm27b_pseudocode_to_27b_code",
        coder_model_id="Qwen3.8-27B",
    )
    binding_9b = make_coder_binding(
        handoff_bytes,
        PANEL_BYTES,
        coder_arm="rlm27b_pseudocode_to_9b_code",
        coder_model_id="Qwen3.5-9B",
    )
    assert binding_27b["shared_input"] == binding_9b["shared_input"]
    assert binding_27b["coder_arm"] != binding_9b["coder_arm"]
    assert binding_27b["query_labels_deployed"] is False
    assert binding_9b["query_outputs_available"] is False

    # A formatting-only byte change is intentionally a different handoff. The
    # two coders must receive the same bytes, not merely equivalent JSON.
    assert shared_coder_input_identity(handoff_bytes + b"\n", PANEL_BYTES)["handoff_sha256"] != identity_27b[
        "handoff_sha256"
    ]


@pytest.mark.parametrize(
    "bad_text",
    [
        "```python\ndef transform(grid):\n    return grid\n```",
        "def transform(grid): return grid",
        "solver.py contains the answer",
        "FINAL ANSWERS: [[1, 2]]",
        "query_outputs: [[[1]]]",
        "official_score: 1.0",
    ],
)
def test_explicit_code_query_and_score_serializations_are_rejected(bad_text):
    bad = dict(PSEUDOCODE)
    bad["task-a"] = bad_text
    with pytest.raises(HandoffError, match="marker"):
        build_handoff(
            PANEL_BYTES,
            bad,
            teacher_model_family="Qwen3.8-27B",
            teacher_model_id="teacher-smoke",
            teacher_endpoint="http://127.0.0.1:8000",
            seed=20260909,
            prompt_sha256=HASH,
            rlm_config_sha256="b" * 64,
            helper_journal_sha256=[],
            teacher_records_sha256="e" * 64,
            query_inputs_visible_to_teacher=True,
        )


def test_fenced_plain_pseudocode_is_allowed_but_fenced_python_solver_is_not():
    plain = dict(PSEUDOCODE)
    plain["task-a"] = "```text\nFor every object, copy its footprint and recolor the marked cell.\n```"
    payload = build_handoff(
        PANEL_BYTES,
        plain,
        teacher_model_family="Qwen3.8-27B",
        teacher_model_id="teacher-smoke",
        teacher_endpoint="http://127.0.0.1:8000",
        seed=20260909,
        prompt_sha256=HASH,
        rlm_config_sha256="b" * 64,
        helper_journal_sha256=[],
        teacher_records_sha256="e" * 64,
        query_inputs_visible_to_teacher=True,
    )
    assert payload["entries"][0]["pseudocode"].startswith("```text")

    python_source = dict(PSEUDOCODE)
    python_source["task-a"] = "```python\ndef transform(grid):\n    return grid\n```"
    with pytest.raises(HandoffError, match="executable"):
        build_handoff(
            PANEL_BYTES,
            python_source,
            teacher_model_family="Qwen3.8-27B",
            teacher_model_id="teacher-smoke",
            teacher_endpoint="http://127.0.0.1:8000",
            seed=20260909,
            prompt_sha256=HASH,
            rlm_config_sha256="b" * 64,
            helper_journal_sha256=[],
            teacher_records_sha256="e" * 64,
            query_inputs_visible_to_teacher=True,
        )


def test_exact_schema_rejects_source_query_score_and_label_fields(tmp_path):
    payload = make_payload()
    for extra in ("source", "query_outputs", "official_score"):
        bad = copy.deepcopy(payload)
        bad["entries"][0][extra] = "contamination"
        path = tmp_path / f"{extra}.json"
        path.write_bytes(serialize_handoff(bad))
        with pytest.raises(HandoffError, match=r"fields|schema"):
            load_handoff(path, PANEL_BYTES)

    bad_panel = copy.deepcopy(PANEL)
    bad_panel["task-a"]["test"][0]["output"] = [[5]]
    bad_panel_bytes = json.dumps(bad_panel, sort_keys=True, separators=(",", ":")).encode()
    with pytest.raises(HandoffError, match="query label"):
        build_handoff(
            bad_panel_bytes,
            PSEUDOCODE,
            teacher_model_family="Qwen3.8-27B",
            teacher_model_id="teacher-smoke",
            teacher_endpoint="http://127.0.0.1:8000",
            seed=20260909,
            prompt_sha256=HASH,
            rlm_config_sha256="b" * 64,
            helper_journal_sha256=[],
            teacher_records_sha256="e" * 64,
            query_inputs_visible_to_teacher=True,
        )


@pytest.mark.parametrize("mutation", [
    lambda panel: panel["task-a"]["train"][0].update(input={"grid": [[2]]}),
    lambda panel: panel["task-a"]["train"][0].update(output=[[3], [4, 5]]),
    lambda panel: panel["task-a"]["test"][0].update(input=[["4"]]),
    lambda panel: panel["task-a"]["test"][0].update(input={"grid": [[4]], "output": [[5]]}),
])
def test_panel_grids_are_integer_rectangular_and_nested_labels_fail_closed(mutation):
    bad_panel = copy.deepcopy(PANEL)
    mutation(bad_panel)
    bad_panel_bytes = json.dumps(bad_panel, sort_keys=True, separators=(",", ":")).encode()
    with pytest.raises(HandoffError):
        build_handoff(
            bad_panel_bytes,
            PSEUDOCODE,
            teacher_model_family="Qwen3.8-27B",
            teacher_model_id="teacher-smoke",
            teacher_endpoint="http://127.0.0.1:8000",
            seed=20260909,
            prompt_sha256=HASH,
            rlm_config_sha256="b" * 64,
            helper_journal_sha256=[],
            teacher_records_sha256="e" * 64,
            query_inputs_visible_to_teacher=True,
        )


def test_malformed_entry_is_handoff_error_not_attribute_error(tmp_path):
    bad = make_payload()
    bad["entries"] = [None, *bad["entries"][1:]]
    path = tmp_path / "malformed.json"
    path.write_bytes(serialize_handoff(bad))
    with pytest.raises(HandoffError, match="entry must be an object"):
        load_handoff(path, PANEL_BYTES)


def test_provenance_hashes_bind_panel_task_digest_and_teacher_files(tmp_path):
    payload = make_payload()
    path = tmp_path / "handoff.json"
    path.write_bytes(serialize_handoff(payload))

    changed_panel = json.dumps(
        {**PANEL, "task-a": {**PANEL["task-a"], "train": [{"input": [[2]], "output": [[4]]}]}},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    with pytest.raises(HandoffError, match="panel SHA"):
        load_handoff(path, changed_panel)

    bad_digest = copy.deepcopy(payload)
    bad_digest["task_digest"] = "f" * 64
    digest_path = tmp_path / "digest.json"
    digest_path.write_bytes(serialize_handoff(bad_digest))
    with pytest.raises(HandoffError, match="task digest"):
        load_handoff(digest_path, PANEL_BYTES)

    bad_provenance = copy.deepcopy(payload)
    bad_provenance["teacher"]["prompt_sha256"] = "not-a-hash"
    provenance_path = tmp_path / "provenance.json"
    provenance_path.write_bytes(serialize_handoff(bad_provenance))
    with pytest.raises(HandoffError, match="SHA-256"):
        load_handoff(provenance_path, PANEL_BYTES)


def test_atomic_write_once_preserves_no_final_partial_on_interruption(tmp_path, monkeypatch):
    destination = tmp_path / "handoff.json"
    payload = make_payload()
    original_link = handoff.os.link
    interrupted = True

    def fail_once(source, target):
        nonlocal interrupted
        if interrupted:
            interrupted = False
            raise OSError("simulated interrupted publication")
        return original_link(source, target)

    monkeypatch.setattr(handoff.os, "link", fail_once)
    with pytest.raises(OSError, match="interrupted"):
        write_handoff(destination, payload)
    assert not destination.exists()
    assert not list(tmp_path.glob(".*.tmp"))

    published_sha = write_handoff(destination, payload)
    assert destination.exists()
    assert published_sha == sha256_bytes(destination.read_bytes())
    assert write_handoff(destination, payload) == published_sha


def test_training_pairs_are_allowed_but_query_outputs_are_not():
    # A transformation description may mention ordinary training outputs. The
    # isolation boundary rejects query labels in the panel, not useful prose.
    pseudocode = dict(PSEUDOCODE)
    pseudocode["task-a"] = "Compare the training output grid's dimensions, then preserve that shape."
    payload = build_handoff(
        PANEL_BYTES,
        pseudocode,
        teacher_model_family="Qwen3.8-27B",
        teacher_model_id="teacher-smoke",
        teacher_endpoint="http://127.0.0.1:8000",
        seed=20260909,
        prompt_sha256=HASH,
        rlm_config_sha256="b" * 64,
        helper_journal_sha256=[],
        teacher_records_sha256="e" * 64,
        query_inputs_visible_to_teacher=True,
    )
    assert "output grid" in payload["entries"][0]["pseudocode"]
