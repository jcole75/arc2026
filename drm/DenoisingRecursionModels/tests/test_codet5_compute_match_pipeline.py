from __future__ import annotations

from pathlib import Path

from scripts.codet5_compute_match_registry import by_name
from scripts.confirm_codet5_compute_match_batches import (
    microbatch_options,
    peak_reserved_gib,
)
from scripts.run_codet5_compute_match_lr_screen import LR_PRIORITY
from scripts.run_codet5_compute_matched_finals import (
    CANDIDATES,
    FINAL_HOLDOUT,
    PROBE_SPLIT,
    attention_backend,
    eval_config,
    final_steps,
    frontier_configuration,
    layer_indices,
    layer_limit,
    max_length,
    policy_finalists,
    source_checkpoint,
    train_config,
)
from scripts.run_codet5_compute_winner_pretraining import (
    POLICY_APPROVAL,
    require_policy_approval,
)
from scripts.run_codet5_compute_winner_pretraining import (
    train_config as continuation_train_config,
)
from scripts.run_codet5_policy_frontier import (
    boundary_dimensions,
    candidate_family,
    confirmation_candidates,
    frontier_shift_below_effect,
    practical_agreement,
    proposals,
    shortlist_families,
)
from scripts.run_layerdo_compute_match_pilots import batch_grid


def test_compute_match_candidates_exclude_pretrained_native_controls() -> None:
    original = {
        "large_full_edit",
        "large_fast2_edit",
        "large_fast3_edit",
        "large_fast4_edit",
        "small_edit_4096",
        "small_edit_2100",
        "small_edit_1536",
        "small_edit_1024",
        "small_noedit_2100",
    }
    layerdo = {
        *(f"code_layerdo_{suffix}_edit" for suffix in ("full", "fast2", "fast3", "fast4")),
        *(f"longt5_layerdo_{suffix}_edit" for suffix in ("full", "fast2", "fast3", "fast4")),
        "code_layerdo_anchor0_protected3_edit",
        "code_layerdo_spread4_eligible_edit",
        "code_layerdo_anchor0_protected5_edit",
        "code_layerdo_spread6_eligible_edit",
        "longt5_layerdo_spread4_edit",
        "codet5_base_v233_full_edit",
        "longt5_small_v2_full_edit",
        "longt5_base_full_edit",
    }
    assert set(CANDIDATES) == original | layerdo
    assert set(LR_PRIORITY) == set(CANDIDATES)
    assert all("control" not in name and "native" not in name for name in CANDIDATES)
    assert FINAL_HOLDOUT == PROBE_SPLIT / "final_holdout32"


def test_compute_match_candidate_routing_preserves_declared_variants() -> None:
    assert layer_limit("large_full_edit") == 0
    assert layer_limit("large_fast2_edit") == 2
    assert layer_limit("large_fast3_edit") == 3
    assert layer_limit("large_fast4_edit") == 4
    assert max_length("large_fast4_edit") == 2100
    assert max_length("small_edit_1024") == 1024
    assert max_length("small_edit_1536") == 1536
    assert max_length("small_edit_2100") == 2100
    assert max_length("small_edit_4096") == 4096
    assert "small" in train_config("small_noedit_2100")
    assert "small" in eval_config("small_noedit_2100")
    assert continuation_train_config("small_edit_1536") == train_config("small_edit_1536")
    assert train_config("large_fast2_edit") != train_config("large_fast4_edit")
    assert source_checkpoint("large_fast2_edit") != source_checkpoint("large_fast4_edit")
    assert layer_limit("code_layerdo_fast2_edit") == 2
    assert max_length("code_layerdo_full_edit") == 3000
    assert max_length("longt5_layerdo_full_edit") == 3400
    assert max_length("codet5_base_v233_full_edit") == 4096
    assert max_length("longt5_small_v2_full_edit") == 4096
    assert max_length("longt5_base_full_edit") == 4096
    assert attention_backend("code_layerdo_fast3_edit") == "xformers"
    assert attention_backend("longt5_layerdo_fast3_edit") == "eager"
    assert source_checkpoint("code_layerdo_fast2_edit") != source_checkpoint("code_layerdo_fast4_edit")
    assert continuation_train_config("longt5_layerdo_fast3_edit") == train_config("longt5_layerdo_fast3_edit")
    assert layer_indices("code_layerdo_anchor0_protected3_edit") == (0, 1, 2, 3)
    assert layer_indices("code_layerdo_spread4_eligible_edit") == (0, 7, 15, 23)
    assert layer_indices("code_layerdo_anchor0_protected5_edit") == (
        0,
        1,
        2,
        3,
        21,
        22,
    )
    assert layer_indices("code_layerdo_spread6_eligible_edit") == (
        0,
        4,
        8,
        12,
        16,
        23,
    )
    assert layer_indices("longt5_layerdo_spread4_edit") == (0, 7, 15, 23)


def test_explicit_layer_pilots_start_near_the_matched_prefix_frontier() -> None:
    assert batch_grid(by_name("code_layerdo_spread4_eligible_edit")) == (
        128,
        140,
        160,
    )


def test_policy_frontier_uses_paired_independent_proposal_halves() -> None:
    rows = proposals()
    assert len(rows) == 16
    assert len({row["id"] for row in rows}) == 16
    assert {row["proposal_half"] for row in rows} == {"a", "b"}
    assert all(0.0 < float(value) < 1.0 for row in rows for value in row["normalized_coordinates"].values())
    assert rows == proposals()


def test_policy_frontier_boundary_expansion_preserves_original_proposals() -> None:
    original = proposals()
    expanded = proposals(expand_lr_min_boundary=True)
    assert expanded[:16] == original
    assert len(expanded) == 32
    assert len({row["id"] for row in expanded}) == 32
    assert {row["proposal_half"] for row in expanded[16:]} == {"c", "d"}
    assert all(0.01 < float(row["lr_min_ratio"]) < 0.15 for row in expanded[16:])


def test_policy_frontier_expansion_rebases_old_lr_boundary_to_combined_domain() -> None:
    original_edge = {
        "proposal": {
            "lr_min_ratio": 0.10174134869095464,
            "normalized_coordinates": {
                "peak_lr": 0.5,
                "warmup_fraction": 0.5,
                "lr_min_ratio": 0.008302041304561386,
                "weight_decay": 0.5,
            },
        }
    }
    assert boundary_dimensions(original_edge, expanded_lr_min_boundary=False) == ["lr_min_ratio"]
    assert boundary_dimensions(original_edge, expanded_lr_min_boundary=True) == []

    expanded_edge = {
        "proposal": {
            "lr_min_ratio": 0.0101,
            "normalized_coordinates": {
                "peak_lr": 0.5,
                "warmup_fraction": 0.5,
                "lr_min_ratio": 0.5,
                "weight_decay": 0.5,
            },
        }
    }
    assert boundary_dimensions(expanded_edge, expanded_lr_min_boundary=True) == ["lr_min_ratio"]


def test_policy_frontier_shortlists_one_best_candidate_per_family() -> None:
    selected = {name: {"rank": [0.0, 0.0, 0.0, index / 100.0, -1.0]} for index, name in enumerate(CANDIDATES)}
    winners = shortlist_families({"selected": selected})
    assert len(winners) == 6
    assert {candidate_family(name) for name in winners} == {
        "codet5_large",
        "codet5_layerdrop",
        "codet5_intermediate",
        "codet5_small",
        "longt5_intermediate",
        "longt5_layerdrop",
    }


def test_policy_frontier_practical_tie_requires_exact_tie_and_small_cell_gap() -> None:
    left = {
        "candidate": "left",
        "pass_at_1": 0.0,
        "pass_at_2": 0.0,
        "pass_at_10": 0.0,
        "cell_accuracy": 0.40,
        "lm_loss": 2.0,
    }
    right = {**left, "candidate": "right", "cell_accuracy": 0.41}
    assert practical_agreement(left, right)
    assert not practical_agreement(left, {**right, "pass_at_2": 0.1})
    assert not practical_agreement(left, {**right, "cell_accuracy": 0.43})
    assert frontier_shift_below_effect(left, right)
    assert not frontier_shift_below_effect(left, {**right, "cell_accuracy": 0.43})
    assert not frontier_shift_below_effect(left, {**right, "pass_at_2": 0.1})
    assert frontier_shift_below_effect(left, {**right, "cell_accuracy": 0.20})
    assert frontier_shift_below_effect({**left, "pass_at_2": 0.1}, {**right, "cell_accuracy": 0.80})
    assert batch_grid(by_name("code_layerdo_spread6_eligible_edit")) == (
        96,
        112,
        128,
        140,
        160,
    )


def test_final_steps_subtract_measured_setup_from_wall_budget() -> None:
    payload = {
        "selected": {"small_edit_2100": {"peak_lr": 2.0e-5}},
        "rows": [
            {
                "candidate": "small_edit_2100",
                "peak_lr": 2.0e-5,
                "training_seconds": 100,
                "wall_seconds": 120,
                "examples": 6400,
                "batch": 64,
                "steps": 100,
            }
        ],
    }
    # 900 seconds total minus 20 seconds setup gives 880 train seconds.
    assert final_steps("small_edit_2100", payload) == 880


def test_winner_continuation_contract_is_optimizer_preserving() -> None:
    source = Path("scripts/run_codet5_compute_winner_pretraining.py").read_text()
    assert '"resume_checkpoint_state=true"' in source
    assert '"resume_optimizer_allow_appended_params=false"' in source
    assert '"save_optimizer_state=true"' in source
    assert "require_data_mix_decision" in source
    assert "data_weights_override" in source
    assert "parent-clean-encoder-clean-v1" in source
    assert '"data_sampling_weight_unit=example"' in source
    assert "canonical_continuation_checkpoint" in source
    assert "inherited_weights_reinitialized" in source
    assert "explicit_single_scale_risk_exception" in source
    assert "architecture_scaling_claim" in source


def test_winner_continuation_requires_explicit_policy_exception(tmp_path: Path, monkeypatch) -> None:
    winner_path = tmp_path / "winner.json"
    approval_path = tmp_path / "pretraining_approval.json"
    payload = {"winner": {"candidate": "code_layerdo_full_edit"}}
    approval_path.write_text(
        "{\n"
        '  "policy_version": "architecture-frontier-v1",\n'
        '  "track": "B",\n'
        '  "decision": "explicit_single_scale_risk_exception",\n'
        '  "pretraining_authorized": true,\n'
        '  "architecture_scaling_claim": false,\n'
        '  "inherited_weights_reinitialized": false,\n'
        '  "candidate": "code_layerdo_full_edit",\n'
        f'  "winner_manifest": "{winner_path}"\n'
        "}\n"
    )
    import scripts.run_codet5_compute_winner_pretraining as launcher

    monkeypatch.setattr(launcher, "POLICY_APPROVAL", approval_path)
    monkeypatch.setattr(launcher, "FINALS", tmp_path)
    assert require_policy_approval(payload)["pretraining_authorized"] is True
    assert POLICY_APPROVAL.name == "pretraining_approval.json"


def test_finals_replicate_policy_primary_and_backup() -> None:
    source = Path("scripts/run_codet5_compute_matched_finals.py").read_text()
    assert "replication_candidates = list(finalists)" in source
    assert '"replications_per_candidate": 2' in source
    payload = {
        "policy_version": "architecture-frontier-v1",
        "track": "B",
        "architecture_scaling_claim": False,
        "finalists": ["code_layerdo_full_edit", "longt5_layerdo_full_edit"],
        "best_by_family": [
            {
                "candidate": "code_layerdo_full_edit",
                "proposal": {
                    "peak_lr": 4.0e-5,
                    "warmup_fraction": 0.2,
                    "lr_min_ratio": 0.3,
                    "weight_decay": 0.1,
                },
            }
        ],
    }
    assert policy_finalists(payload) == (
        "code_layerdo_full_edit",
        "longt5_layerdo_full_edit",
    )
    assert frontier_configuration("code_layerdo_full_edit", payload)["peak_lr"] == 4.0e-5


def test_expanded_confirmation_retains_previous_incumbent() -> None:
    def row(candidate: str, proposal: str, cell: float) -> dict[str, object]:
        return {
            "candidate": candidate,
            "proposal": {"id": proposal},
            "pass_at_1": 0.0,
            "pass_at_2": 0.0,
            "pass_at_10": 0.0,
            "cell_accuracy": cell,
            "lm_loss": 1.0,
        }

    discovery = [
        row("small_edit_1024", "d_00", 0.7),
        row("small_edit_1024", "d_01", 0.6),
        row("small_edit_1024", "a_00", 0.5),
    ]
    previous = [row("small_edit_1024", "a_00", 0.8)]
    selected = confirmation_candidates(discovery, previous, "small_edit_1024")
    assert {item["proposal"]["id"] for item in selected} == {"d_00", "d_01", "a_00"}


def test_expanded_confirmation_recovers_incumbent_from_saved_artifacts() -> None:
    def row(proposal: str, cell: float) -> dict[str, object]:
        return {
            "candidate": "large_full_edit",
            "proposal": {"id": proposal},
            "pass_at_1": 0.0,
            "pass_at_2": 0.0,
            "pass_at_10": 0.0,
            "cell_accuracy": cell,
            "lm_loss": 1.0,
        }

    discovery = [row("d_00", 0.7), row("a_07", 0.6), row("a_00", 0.4)]
    selected = confirmation_candidates(discovery, [], "large_full_edit", {"a_00"})
    assert {item["proposal"]["id"] for item in selected} == {
        "d_00",
        "a_07",
        "a_00",
    }


def test_confirmation_parses_actual_cuda_peak_format(tmp_path: Path) -> None:
    log = tmp_path / "train.log"
    log.write_text("CUDA peak memory: allocated=70.69 GiB, reserved=73.39 GiB\n")
    assert peak_reserved_gib(log) == 73.39


def test_confirmation_expands_only_fast_encoder_microbatches() -> None:
    assert microbatch_options("large_full_edit", 112, 16) == (16,)
    assert microbatch_options("large_fast2_edit", 112, 32) == (32, 64)
    assert microbatch_options("small_edit_1024", 80, 64) == (64, 80)
