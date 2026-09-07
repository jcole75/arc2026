from __future__ import annotations

from scripts.push_qwen93k_item_fallback_kernels import (
    DRM_DATASETS,
    NVARC_MODEL,
    VARIANTS,
    command_for,
)


def test_all_item_fallback_variants_are_offline_l4x4_with_exact_primary_model():
    for variant in VARIANTS.values():
        command = command_for(variant, public=False, timeout=43200)
        assert "--offline" in command
        assert command[command.index("--machine-shape") + 1] == "NvidiaL4"
        assert command[command.index("--accelerator") + 1] == "NvidiaL4"
        assert command[command.index("--model-source") + 1] == NVARC_MODEL
        assert "--no-default-datasets" in command
        assert "--no-default-models" in command
        assert "--public" not in command


def test_drm_followup_variants_attach_every_drm_runtime_dataset():
    for name in ("codet5", "architects", "drm"):
        command = command_for(VARIANTS[name], public=False, timeout=43200)
        for dataset in DRM_DATASETS:
            assert dataset in command


def test_secondary_variants_attach_current_solution_code_and_models():
    codet5 = command_for(VARIANTS["codet5"], public=False, timeout=43200)
    giotto = command_for(VARIANTS["giotto"], public=False, timeout=43200)
    architects = command_for(VARIANTS["architects"], public=False, timeout=43200)
    assert "jcole75/arc2026-solution-code" in codet5
    assert "jcole75/codet5-large" in codet5
    assert "jcole75/arc2026-solution-code" in giotto
    assert "jcole75/giotto-longt5-arc-model" in giotto
    assert "jcole75/arc2026-solution-code" in architects
    assert "dfranzen/arc-2025-updated" in architects
    assert "dfranzen/env-offline-fa274-fixed" in architects
    assert (
        "dfranzen/lladamix1400k-l45-m20-k1-gg2m-3uof4lei-s175k-4bit/Transformers/default/1"
        in architects
    )
    assert (
        "dfranzen/lladamix1400k-l45-m20-k1-gg2m-3uof4lei-size230k-4b/Transformers/default/1"
        in architects
    )
    assert VARIANTS["architects"].kernel_id == (
        "jcole75/arc-2026-nvarc4b-architects-2025-drm-item-fallback"
    )
