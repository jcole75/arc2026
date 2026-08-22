from scripts.render_parent_clean_nvarc_results import END, START, render


def test_render_replaces_existing_generated_section() -> None:
    row = {
        "cell_accuracy": 0.8,
        "lm_loss": 0.6,
        "pass_at_1": 0.0,
        "pass_at_2": 0.0,
        "pass_at_10": 0.0,
    }
    pairs = [
        {"seed": 1, "v2": row, "original": row, "cell_gain": 0.0, "loss_gain": 0.0},
        {"seed": 2, "v2": row, "original": row, "cell_gain": 0.0, "loss_gain": 0.0},
    ]
    decision = {
        "decision": "retain_nvarc_v2_only",
        "data_paths": ["nvarc_v2", "arc_mega_8m", "arc_gen_v2", "concept_forge_train_safe"],
        "data_sampling_weights": [0.72, 0.135, 0.045, 0.1],
    }
    once = render("# Report\n", pairs, decision)
    twice = render(once, pairs, decision)
    assert twice.count(START) == 1
    assert twice.count(END) == 1
    assert "Parent-clean two-seed result" in twice
