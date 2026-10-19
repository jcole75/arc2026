from pathlib import Path

from scripts.rlvr_harness_contract import (
    BASE_MODEL_ID,
    HARNESS_MODEL_ID,
    vllm_identity_args,
)


def test_current_adapter_is_served_under_harness_pinned_identity():
    adapter = Path("/frozen/update/policy_adapter")
    args = vllm_identity_args(adapter)
    assert HARNESS_MODEL_ID == "qwen38-nvfp4"
    assert BASE_MODEL_ID != HARNESS_MODEL_ID
    assert args == [
        "--served-model-name", BASE_MODEL_ID,
        "--lora-modules", f"{HARNESS_MODEL_ID}={adapter}",
    ]
# The fixed budget must survive freezing a new harness bundle.
def test_frozen_scheduler_preserves_rescue_budget():
    from pathlib import Path
    from scripts.rlvr_harness_contract import validate_scheduler_contract
    validate_scheduler_contract(Path(__file__).resolve().parents[1])


def test_frozen_scheduler_rejects_silent_disabled_rescue(tmp_path):
    import pytest
    from scripts.rlvr_harness_contract import validate_scheduler_contract
    (tmp_path / 'scripts').mkdir()
    (tmp_path / 'scripts/run_nvarc_opencode_fallback.py').write_text('''
def _bounded_worker_args(args, endpoint):
    args.stage_timeout = 300
    args.no_write_rescue_timeout = 0
    return args
''')
    with pytest.raises(ValueError, match='disables rescue'):
        validate_scheduler_contract(tmp_path)


def test_frozen_gate_rejects_evaluator_that_bypasses_late_worker_validation(tmp_path):
    import pytest
    from scripts.rlvr_harness_contract import validate_scheduler_contract
    root = Path(__file__).resolve().parents[1]
    (tmp_path / 'scripts').mkdir()
    for name in ('run_nvarc_opencode_fallback.py', 'eval_opencode_precommit_reconcile_arc2.py'):
        text = (root / 'scripts' / name).read_text()
        if name.startswith('eval_'):
            text = text.replace('task_budget_seconds = validated_code_only_task_budget(args)',
                                'task_budget_seconds = args.task_budget_seconds')
        (tmp_path / 'scripts' / name).write_text(text)
    with pytest.raises(ValueError, match='bypasses late-dispatch'):
        validate_scheduler_contract(tmp_path)
