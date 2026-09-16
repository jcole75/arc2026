from scripts.prepare_opencode_rescue_three_seed_pro_review_20260915 import build_prompt


def test_prompt_preserves_exposed_and_label_safe_limits():
    prompt = build_prompt({
        'treatment_name': 'on',
        'control_name': 'off',
        'seeds': [1, 2, 3],
        'aggregate': {
            'official_point_deltas_by_seed': [1.0, -1.0, 0.0],
            'treatment_official_top2_points': 10.0,
            'control_official_top2_points': 9.0,
            'treatment_top2_outputs_per_charged_hour': 4.5,
            'control_top2_outputs_per_charged_hour': 4.0,
            'total_point_delta_without_largest_task': -0.5,
        },
    }, capacity={
        'strict_remaining_count': 12,
        'prior_direct_generated_and_scored_public120': True,
    })
    assert 'exposed-development' in prompt
    assert 'retrospective host-only' in prompt
    assert 'Do not promote exposed-panel evidence by itself' in prompt
    assert 'single next action' in prompt
    assert 'Total point delta without the largest' in prompt
    assert 'Paired output-rate differences by seed' in prompt
    assert 'completed tasks' in prompt
    assert 'captured total tokens' in prompt
    assert 'at most 12' in prompt
    assert 'unexposed public confirmation30 is unavailable' in prompt
    assert 'cannot satisfy independent confirmation' in prompt
