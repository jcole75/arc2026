import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_architects_llada_ttt_curve.py"
SPEC = importlib.util.spec_from_file_location("run_architects_llada_ttt_curve", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
scoped_task_seed = MODULE.scoped_task_seed
all_query_candidates_agree = MODULE.all_query_candidates_agree


def test_panel_offset_seed_preserves_legacy_formulas() -> None:
    assert scoped_task_seed(7, "abc", 3, scope="panel_offset_v1", namespace="inference") == 3007
    assert scoped_task_seed(7, "abc", 3, scope="panel_offset_v1", namespace="training", step=4) == 300011


def test_task_id_seed_is_panel_order_invariant_and_namespaced() -> None:
    inference_a = scoped_task_seed(
        20260831,
        "53fb4810",
        0,
        scope="task_id_sha256_v1",
        namespace="inference",
    )
    inference_b = scoped_task_seed(
        20260831,
        "53fb4810",
        29,
        scope="task_id_sha256_v1",
        namespace="inference",
    )
    training = scoped_task_seed(
        20260831,
        "53fb4810",
        0,
        scope="task_id_sha256_v1",
        namespace="training",
    )
    other_task = scoped_task_seed(
        20260831,
        "7666fa5d",
        0,
        scope="task_id_sha256_v1",
        namespace="inference",
    )
    assert inference_a == inference_b
    assert len({inference_a, training, other_task}) == 3
    assert 0 <= inference_a < 2**31 - 1


def test_global_fixed_seed_ignores_task_and_panel_position() -> None:
    first = scoped_task_seed(
        20264831,
        "53fb4810",
        4,
        scope="global_fixed_v1",
        namespace="inference",
    )
    second = scoped_task_seed(
        20264831,
        "unknown-hidden-task",
        117,
        scope="global_fixed_v1",
        namespace="inference",
    )
    assert first == second == 20264831


def test_unknown_seed_scope_fails_closed() -> None:
    try:
        scoped_task_seed(1, "abc", 0, scope="unknown", namespace="inference")
    except ValueError as error:
        assert "unsupported task seed scope" in str(error)
    else:
        raise AssertionError("unknown seed scope was accepted")


def test_all_query_candidates_agree_requires_two_identical_valid_grids() -> None:
    assert all_query_candidates_agree(
        [
            {"attempt_1": [[1, 2]], "attempt_2": [[1, 2]]},
            {"attempt_1": [[3], [4]], "attempt_2": [[3], [4]]},
        ]
    )
    assert not all_query_candidates_agree([])
    assert not all_query_candidates_agree([{"attempt_1": [[1]], "attempt_2": [[2]]}])
    assert not all_query_candidates_agree([{"attempt_1": [[1]], "attempt_2": [[1]], "extra": True}])
    assert not all_query_candidates_agree([{"attempt_1": [], "attempt_2": []}])


def test_initial_adapter_must_match_frozen_plan(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"model")
    (adapter / "adapter_config.json").write_text("{}\n")
    (adapter / "checkpoint_receipt.json").write_text('{"step": 16}\n')
    identity = MODULE.initial_adapter_identity(adapter)

    assert MODULE.require_planned_initial_adapter({"initial_adapter": identity}, adapter) == identity

    drifted = {"initial_adapter": {**identity, "adapter_model_sha256": "0" * 64}}
    with pytest.raises(ValueError, match="adapter_model_sha256"):
        MODULE.require_planned_initial_adapter(drifted, adapter)


def test_initial_adapter_cannot_be_implicit(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"model")
    (adapter / "adapter_config.json").write_text("{}\n")

    with pytest.raises(ValueError, match="unplanned"):
        MODULE.require_planned_initial_adapter({}, adapter)
    with pytest.raises(ValueError, match="none was supplied"):
        MODULE.require_planned_initial_adapter(
            {"initial_adapter": {"path": str(adapter.resolve())}},
            None,
        )
