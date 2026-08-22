from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
NOTEBOOK = PROJECT_ROOT / "notebooks/arc-2026-drm-w1280-best-kaggle.ipynb"
PUSHER = PROJECT_ROOT / "scripts/push_drm_w1280_best_kernel.py"


def _source() -> str:
    payload = json.loads(NOTEBOOK.read_text())
    assert len(payload["cells"]) == 1
    return "".join(payload["cells"][0]["source"])


def test_notebook_freezes_proven_w1280_protocol() -> None:
    source = _source()
    required = (
        '"DRM_CONFIG_NAME": "cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval"',
        '"DRM_TTT_TASK_EPOCHS_PER_PARENT": "3500"',
        '"DRM_TTT_MAX_STEPS": "3500"',
        '"DRM_TTT_SAMPLING_MODE": "materialized_epochs"',
        '"DRM_TTT_BUDGET_MODE": "per-cohort"',
        '"DRM_TTT_BATCH_SIZE": "32"',
        '"DRM_TTT_AUGMENTATION_POOL_PER_PARENT": "300"',
        '"DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM": "128"',
        '"DRM_EVAL_BATCH_SIZE": "128"',
        '"DRM_SEED": "0"',
        '"DRM_EVAL_SEED": "20260803"',
        '"DRM_TTT_EMA_RATE": "0.999"',
        '"DRM_LR_WARMUP_FRACTION": "0.14285714285714285"',
        '"DRM_AUTO_COHORTS_PER_GPU": "1"',
        '"DRM_NUM_GPUS": "auto"',
    )
    for text in required:
        assert text in source
    assert (
        '"DRM_CONFIG_NAME": '
        '"cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval"'
        not in source
    )


def test_notebook_and_pusher_use_dedicated_private_assets() -> None:
    source = _source()
    assert "arc2026-drm-w1280-code-20260814" in source
    assert "arc2026-drm-w1280-step1600k" in source
    pusher = PUSHER.read_text()
    assert "jcole75/arc-2026-drm-w1280-best-3500-airv128" in pusher
    assert '"NvidiaL4"' in pusher
    assert '"--offline"' in pusher
    assert '"--no-default-datasets"' in pusher
