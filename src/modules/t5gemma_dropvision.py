"""Runtime patch for text-only T5Gemma2 exports with dropped vision weights."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


_PATCH_FLAG = "_arc_dropvision_text_only_patched"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open() as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _adapter_base_path(path: Path) -> Path | None:
    cfg = _read_json(path / "adapter_config.json")
    base = cfg.get("base_model_name_or_path")
    if not base:
        return None
    return Path(str(base))


def is_dropvision_t5gemma2_path(model_source: str | os.PathLike[str] | None) -> bool:
    if not model_source:
        return False
    text = str(model_source).lower()
    if "t5gemma2" not in text and "t5gemma-2" not in text:
        return False
    if "dropvision" in text:
        return True

    path = Path(str(model_source))
    candidates = [path]
    base = _adapter_base_path(path) if path.is_dir() else None
    if base is not None:
        candidates.append(base)

    for candidate in candidates:
        if not candidate.is_dir():
            continue
        meta = _read_json(candidate / "nvarc_export_metadata.json")
        if bool(meta.get("vision_tower_dropped")):
            return True
        cfg = _read_json(candidate / "config.json")
        if str(cfg.get("model_type") or "").lower() != "t5gemma2":
            continue
        encoder = cfg.get("encoder") if isinstance(cfg.get("encoder"), dict) else {}
        # The text-only export keeps top-level vision_config absent/null, but
        # older nested encoder configs may still describe the original SigLIP tower.
        if cfg.get("vision_config") is None and isinstance(encoder.get("vision_config"), dict):
            return True
    return False


def configure_t5gemma2_dropvision_config(config: Any) -> bool:
    """Mark a T5Gemma2 config as text-only and disable invalid weight tying."""
    if str(getattr(config, "model_type", "") or "").lower() != "t5gemma2":
        return False
    changed = False
    for obj in (config, getattr(config, "encoder", None), getattr(config, "decoder", None)):
        if obj is None:
            continue
        if getattr(obj, "tie_word_embeddings", None) is not False:
            try:
                setattr(obj, "tie_word_embeddings", False)
                changed = True
            except Exception:
                pass
    try:
        setattr(config, "arc_dropvision_text_only", True)
    except Exception:
        pass
    return changed


def apply_t5gemma2_dropvision_patch(model_source: str | os.PathLike[str] | None = None) -> bool:
    """Patch T5Gemma2Encoder so dropped-vision checkpoints do not allocate random vision modules."""
    if str(os.environ.get("ARC_DISABLE_T5GEMMA2_DROPVISION_PATCH") or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return False
    if not is_dropvision_t5gemma2_path(model_source):
        return False

    try:
        from transformers.models.t5gemma2 import modeling_t5gemma2 as modeling
    except Exception:
        return False

    encoder_cls = getattr(modeling, "T5Gemma2Encoder", None)
    text_encoder_cls = getattr(modeling, "T5Gemma2TextEncoder", None)
    if encoder_cls is None or text_encoder_cls is None:
        return False
    if getattr(encoder_cls, _PATCH_FLAG, False):
        return True

    def _text_only_init(self, config, eoi_token_index: int = 256_000):
        super(encoder_cls, self).__init__(config)
        self.text_model = text_encoder_cls._from_config(config.text_config, eoi_token_index=eoi_token_index)
        self.vision_tower = None
        self.multi_modal_projector = None
        self.post_init()

    encoder_cls.__init__ = _text_only_init
    setattr(encoder_cls, _PATCH_FLAG, True)
    return True
