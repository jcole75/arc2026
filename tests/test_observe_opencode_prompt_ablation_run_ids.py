from scripts.observe_opencode_prompt_ablation_20260913 import is_rescue_replication_run_id


def test_all_frozen_rescue_replication_id_shapes_are_allowed():
    for branch, arm in (
        ('r0on', 'on'), ('r0on', 'rescue_only'),
        ('onoff', 'on'), ('onoff', 'off'),
    ):
        for seed in (20260915, 20260916):
            run_id = (
                f'opencode_rlm27_ctx65k_n30_c15_{branch}_{arm}_seed{seed}'
                '_replication_20260915_v1'
            )
            assert is_rescue_replication_run_id(run_id)


def test_frozen_transfer_pair_ids_are_allowed():
    for arm in ('on', 'off'):
        for seed in (20260917, 20260918):
            assert is_rescue_replication_run_id(
                f'opencode_rlm27_ctx65k_n30_c15_transfer_{arm}_seed{seed}'
                '_pair_20260915_v1'
            )


def test_frozen_task_allocation_ids_are_allowed():
    for role, seed in (
        ('challenge', 20260917), ('random', 20260917),
        ('reverse_random', 20260918), ('challenge', 20260918),
    ):
        assert is_rescue_replication_run_id(
            f'opencode_rlm27_ctx65k_n30_c15_allocation_{role}_seed{seed}_20260915_v1'
        )


def test_user_system_prompt_treatment_id_is_allowed():
    assert is_rescue_replication_run_id(
        'opencode_rlm27_ctx65k_n30_c15_user_system_prompt_seed20260918_20260915_v1'
    )


def test_frozen_all_multi_test_successor_id_is_allowed():
    for seed in (20260918, 20260919):
        assert is_rescue_replication_run_id(
            'opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_'
            f'seed{seed}_20260915_v1'
        )


def test_frozen_second_guess_versions_are_allowed():
    for version in range(1, 6):
        assert is_rescue_replication_run_id(
            'opencode_rlm27_ctx65k_n30_c15_second_guess_diff_30min_'
            f'seed20260920_20260915_v{version}'
        )


def test_frozen_first_candidate_receipt_versions_are_allowed():
    for arm in ("control", "treatment"):
        for version in (4, 5, 6):
            assert is_rescue_replication_run_id(
                "opencode_rlm27_ctx65k_n30_c15_first_candidate_receipt_"
                f"{arm}_seed20260919_20260915_v{version}"
            )
    for arm in ("control", "treatment"):
        assert is_rescue_replication_run_id(
            "opencode_rlm27_ctx65k_n30_c15_first_candidate_receipt_"
            f"{arm}_replication_seed20260920_20260915_v1"
        )


def test_nearby_unfrozen_ids_are_rejected():
    assert not is_rescue_replication_run_id(
        'opencode_rlm27_ctx65k_n30_c15_onoff_off_seed20260917_replication_20260915_v1'
    )
    assert not is_rescue_replication_run_id(
        'opencode_rlm27_ctx65k_n30_c15_onoff_rescue_only_seed20260915_replication_20260915_v1'
    )
    assert not is_rescue_replication_run_id(
        'opencode_rlm27_ctx65k_n30_c15_onoff_off_seed20260915_replication_20260915_v2'
    )
    assert not is_rescue_replication_run_id(
        'opencode_rlm27_ctx65k_n30_c15_transfer_on_seed20260919_pair_20260915_v1'
    )
    assert not is_rescue_replication_run_id(
        'opencode_rlm27_ctx65k_n30_c15_allocation_random_seed20260918_20260915_v1'
    )
    assert not is_rescue_replication_run_id(
        'opencode_rlm27_ctx65k_n30_c15_second_guess_diff_30min_'
        'seed20260920_20260915_v6'
    )
