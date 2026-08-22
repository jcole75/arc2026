#!/usr/bin/env python3
"""Canonical candidate registry for the CodeT5/LongT5 DRM compute match."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path


BASE = Path(os.environ.get("DRM_BASE", "/lambda/nfs/east-3/arc2026-drm"))
ORIGINAL_PILOTS = BASE / "runs/drm_w1280_codet5_compute_match_batch_pilots_20260816"
EXPANDED_PILOTS = BASE / "runs/drm_w1280_codet5_layerdo_compute_match_pilots_20260816"
START_STEP = 1_600_000


@dataclass(frozen=True)
class Candidate:
    name: str
    model_path: Path
    train_config: str
    eval_config: str
    source_checkpoint: Path
    encoder_layer_limit: int
    max_prompt_tokens: int
    attention_backend: str
    default_encoder_microbatch: int
    encoder_layer_indices: tuple[int, ...] = ()
    edit_prior: bool = True
    provenance: str = "original_screen"

    def serializable(self) -> dict[str, object]:
        payload = asdict(self)
        payload["model_path"] = str(self.model_path)
        payload["source_checkpoint"] = str(self.source_checkpoint)
        return payload


def _large_train(layers: int) -> str:
    if layers == 0:
        return "cfg_pretrain_support_idfree_w1280_c4_edit_codet5_large_forge_continuation"
    if layers not in {2, 3, 4}:
        return "cfg_pretrain_support_idfree_w1280_c4_edit_codet5_large_shallow_compute_match"
    return f"cfg_pretrain_support_idfree_w1280_c4_edit_codet5_large_fast{layers}_compute_match"


def _large_eval(layers: int) -> str:
    if layers == 0:
        return "cfg_eval_support_w1280_edit_codet5_large_forge_probe"
    return "cfg_eval_support_w1280_edit_codet5_large_shallow_forge_probe"


def _layerdo(
    name: str,
    *,
    model_path: Path,
    layers: int,
    max_tokens: int,
    attention: str,
    microbatch: int,
    provenance: str,
    indices: tuple[int, ...] = (),
) -> Candidate:
    selected_depth = layers or len(indices)
    return Candidate(
        name=name,
        model_path=model_path,
        train_config=_large_train(selected_depth),
        eval_config=_large_eval(selected_depth),
        source_checkpoint=EXPANDED_PILOTS / "sources" / name / f"step_{START_STEP}",
        encoder_layer_limit=layers,
        max_prompt_tokens=max_tokens,
        attention_backend=attention,
        default_encoder_microbatch=microbatch,
        encoder_layer_indices=indices,
        provenance=provenance,
    )


def candidates() -> tuple[Candidate, ...]:
    large = BASE / "models/codet5_large_20260815"
    small = BASE / "models/codet5_small_exact_kaggle_input_20260816"
    code_layerdo = BASE / "models/codet5_large_layerdo_gcs_20260816"
    long_layerdo = BASE / "models/longt5_large_layerdo_gcs_20260816"
    code_base_v233 = BASE / "models/codet5_base_kaggle_v233_rearc_swp_20260817"
    long_small_v2 = BASE / "models/longt5_small_v2_gcs_20260816"
    long_base = BASE / "models/longt5_base_gcs_20260816"
    full_large_source = (
        BASE
        / "runs/drm_w1280_hybrid_forge_pretrain_sweep_20260816"
        / "source_codet5_large_edit"
        / f"step_{START_STEP}"
    )
    original = (
        Candidate(
            "large_full_edit",
            large,
            _large_train(0),
            _large_eval(0),
            full_large_source,
            0,
            4096,
            "xformers",
            16,
        ),
        *(
            Candidate(
                f"large_fast{layers}_edit",
                large,
                _large_train(layers),
                _large_eval(layers),
                ORIGINAL_PILOTS
                / "sources"
                / f"large_fast{layers}_edit"
                / f"step_{START_STEP}",
                layers,
                2100,
                "xformers",
                32,
            )
            for layers in (2, 3, 4)
        ),
        *(
            Candidate(
                f"small_edit_{tokens}",
                small,
                "cfg_pretrain_support_idfree_w1280_c4_edit_codet5_small_compute_match",
                "cfg_eval_support_w1280_edit_codet5_small_forge_probe",
                ORIGINAL_PILOTS / "sources/small_edit" / f"step_{START_STEP}",
                0,
                tokens,
                "xformers",
                64,
            )
            for tokens in (4096, 2100, 1536, 1024)
        ),
        Candidate(
            "small_noedit_2100",
            small,
            "cfg_pretrain_support_idfree_w1280_c4_codet5_small_compute_match",
            "cfg_eval_support_w1280_codet5_small_forge_probe",
            ORIGINAL_PILOTS / "sources/small_noedit" / f"step_{START_STEP}",
            0,
            2100,
            "xformers",
            64,
            edit_prior=False,
        ),
    )
    layerdo = (
        *(
            _layerdo(
                f"code_layerdo_{'full' if layers == 0 else f'fast{layers}'}_edit",
                model_path=code_layerdo,
                layers=layers,
                max_tokens=3000 if layers == 0 else 2100,
                attention="xformers",
                microbatch=16 if layers == 0 else 32,
                provenance="gs://arc-models/arc-codet5-large-layerdo",
            )
            for layers in (0, 2, 3, 4)
        ),
        # CodeT5 layer-dropout excluded 1,2,3,-3,-2. Layer zero is shared
        # across both matched hypotheses because it owns T5 relative-position
        # bias; the comparison therefore isolates three/five protected cores
        # against equal-depth, dropout-eligible, depth-spread alternatives.
        _layerdo(
            "code_layerdo_anchor0_protected3_edit",
            model_path=code_layerdo,
            layers=0,
            indices=(0, 1, 2, 3),
            max_tokens=2100,
            attention="xformers",
            microbatch=32,
            provenance="gs://arc-models/arc-codet5-large-layerdo",
        ),
        _layerdo(
            "code_layerdo_spread4_eligible_edit",
            model_path=code_layerdo,
            layers=0,
            indices=(0, 7, 15, 23),
            max_tokens=2100,
            attention="xformers",
            microbatch=32,
            provenance="gs://arc-models/arc-codet5-large-layerdo",
        ),
        _layerdo(
            "code_layerdo_anchor0_protected5_edit",
            model_path=code_layerdo,
            layers=0,
            indices=(0, 1, 2, 3, 21, 22),
            max_tokens=2100,
            attention="xformers",
            microbatch=16,
            provenance="gs://arc-models/arc-codet5-large-layerdo",
        ),
        _layerdo(
            "code_layerdo_spread6_eligible_edit",
            model_path=code_layerdo,
            layers=0,
            indices=(0, 4, 8, 12, 16, 23),
            max_tokens=2100,
            attention="xformers",
            microbatch=16,
            provenance="gs://arc-models/arc-codet5-large-layerdo",
        ),
        *(
            _layerdo(
                f"longt5_layerdo_{'full' if layers == 0 else f'fast{layers}'}_edit",
                model_path=long_layerdo,
                layers=layers,
                max_tokens=3400 if layers == 0 else 2100,
                attention="eager",
                microbatch=4 if layers == 0 else 16,
                provenance="gs://arc-models/arc-lt5-large-layerdo",
            )
            for layers in (0, 2, 3, 4)
        ),
        _layerdo(
            "longt5_layerdo_spread4_edit",
            model_path=long_layerdo,
            layers=0,
            indices=(0, 7, 15, 23),
            max_tokens=2100,
            attention="eager",
            microbatch=16,
            provenance="gs://arc-models/arc-lt5-large-layerdo",
        ),
        _layerdo(
            "codet5_base_v233_full_edit",
            model_path=code_base_v233,
            layers=0,
            max_tokens=4096,
            attention="xformers",
            microbatch=16,
            provenance="kaggle:jcole75/arc-code-t5:version-233",
        ),
        _layerdo(
            "longt5_small_v2_full_edit",
            model_path=long_small_v2,
            layers=0,
            max_tokens=4096,
            attention="eager",
            microbatch=16,
            provenance="gs://arc-models/arc-lt5-small-v2",
        ),
        _layerdo(
            "longt5_base_full_edit",
            model_path=long_base,
            layers=0,
            max_tokens=4096,
            attention="eager",
            microbatch=8,
            provenance="gs://arc-models/arc-lt5",
        ),
    )
    return original + layerdo


def encoder_selection_overrides(candidate: Candidate) -> tuple[str, str]:
    indices = ",".join(str(index) for index in candidate.encoder_layer_indices)
    return (
        f"arch.support_codet5_encoder_layer_limit={candidate.encoder_layer_limit}",
        f"arch.support_codet5_encoder_layer_indices=[{indices}]",
    )


def by_name(name: str) -> Candidate:
    matches = [candidate for candidate in candidates() if candidate.name == name]
    if len(matches) != 1:
        raise KeyError(name)
    return matches[0]


def original_candidates() -> tuple[Candidate, ...]:
    return tuple(candidate for candidate in candidates() if candidate.provenance == "original_screen")


def layerdo_candidates() -> tuple[Candidate, ...]:
    return tuple(candidate for candidate in candidates() if candidate.provenance != "original_screen")


if __name__ == "__main__":
    print(json.dumps([candidate.serializable() for candidate in candidates()], indent=2))
