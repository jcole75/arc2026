from __future__ import annotations

import json
from pathlib import Path

from scripts.run_rma_arc1_alignment_screen import (
    ARCH,
    ARMS,
    _evaluation_specs,
    _parse_args,
    _training_complete,
)


def test_alignment_screen_defaults_to_bounded_interleaved_protocol() -> None:
    args = _parse_args([])

    assert args.steps == 400
    assert args.batch_size == 16
    assert args.eval_batch_size == 64
    assert args.eval_data.name == "arc1_smallest20_aug32_interleaved"
    assert args.source_checkpoint.name == "step_800"


def test_alignment_eval_specs_cover_all_strict_c0_controls() -> None:
    args = _parse_args([])
    checkpoints = {
        name: Path(f"checkpoint-{name}") for name in ARMS
    }

    specs = _evaluation_specs(args, list(ARMS.values()), checkpoints)

    assert len(specs) == 8
    assert {spec.name for spec in specs} == {
        f"{arm}_{suffix}"
        for arm in ARMS
        for suffix in ("correct", "shuffled", "no_read", "constant")
    }
    for spec in specs:
        assert spec.arch == ARCH
        assert "arch.num_heads=8" in spec.overrides
        assert "arch.refinement_memory_suppress_support_prefix=true" in (
            spec.overrides
        )
        assert "arch.refinement_memory_freeze_updates_at_eval=true" in (
            spec.overrides
        )
    constant = next(spec for spec in specs if spec.name == "aligned_constant")
    shuffled = next(spec for spec in specs if spec.name == "aligned_shuffled")
    assert "arch.refinement_memory_constant_code_at_eval=true" in (
        constant.overrides
    )
    assert "arch.refinement_memory_shuffle_code_at_eval=true" in (
        shuffled.overrides
    )


def test_training_reuse_checks_alignment_protocol(tmp_path: Path) -> None:
    output = tmp_path / "aligned"
    output.mkdir()
    (output / "step_400").write_bytes(b"checkpoint")
    report = {
        "adaptation": {
            "optimizer_steps": 400,
            "config": {
                "arch": {
                    "num_heads": 8,
                    "refinement_memory_alignment_duplicate_wrong_stream": True,
                    "refinement_memory_alignment_weight": 1.0,
                    "refinement_memory_support_prefix_dropout": 1.0,
                }
            },
        }
    }
    (output / "finetune_report.json").write_text(
        json.dumps(report),
        encoding="utf-8",
    )

    assert _training_complete(output, steps=400, margin_weight=1.0)
    assert not _training_complete(output, steps=400, margin_weight=0.0)
