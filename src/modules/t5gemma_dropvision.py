"""Runtime patch for text-only T5Gemma2 exports with dropped vision weights."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from collections.abc import Iterator
from typing import Any


_PATCH_FLAG = "_arc_dropvision_text_only_patched"
_MISSING_KEYS_PATCH_FLAG = "_arc_dropvision_missing_keys_patched"
_VISION_MISSING_PATTERNS = [
    r"model\.encoder\.vision_tower\..*",
    r"model\.encoder\.multi_modal_projector\..*",
    r"encoder\.vision_tower\..*",
    r"encoder\.multi_modal_projector\..*",
    r"vision_tower\..*",
    r"multi_modal_projector\..*",
]
_ENCODER_TEXT_LAYERS_FRAGMENT = ".encoder.text_model.layers."
_ENCODER_DIRECT_LAYERS_FRAGMENT = ".encoder.layers."


def _env_truthy(name: str) -> bool:
    return str(os.environ.get(name) or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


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
    if _env_truthy("ARC_FORCE_T5GEMMA2_DROPVISION_PATCH"):
        return True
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
    for key, value in {
        "arc_dropvision_text_only": True,
        "tie_word_embeddings": False,
    }.items():
        if getattr(config, key, None) != value:
            try:
                setattr(config, key, value)
                changed = True
            except Exception:
                pass
    for obj in (config, getattr(config, "encoder", None), getattr(config, "decoder", None)):
        if obj is None:
            continue
        for key, value in {
            "arc_dropvision_text_only": True,
            "tie_word_embeddings": False,
        }.items():
            if getattr(obj, key, None) != value:
                try:
                    setattr(obj, key, value)
                    changed = True
                except Exception:
                    pass
        text_config = getattr(obj, "text_config", None)
        if text_config is not None and getattr(text_config, "tie_word_embeddings", None) is not False:
            try:
                setattr(text_config, "tie_word_embeddings", False)
                changed = True
            except Exception:
                pass
        if getattr(obj, "tie_word_embeddings", None) is not False:
            try:
                setattr(obj, "tie_word_embeddings", False)
                changed = True
            except Exception:
                pass
    return changed


def sanitize_t5gemma2_dropvision_config_dict(config: dict[str, Any]) -> bool:
    """Mutate a serialized T5Gemma2 config for text-only loads.

    Keep ``encoder.vision_config`` present: current T5Gemma2Config propagates
    ``attn_implementation`` into that nested object during ``from_pretrained``.
    The runtime encoder monkeypatch is responsible for not constructing the
    actual vision tower.
    """
    if not isinstance(config, dict):
        return False
    if str(config.get("model_type") or "").lower() != "t5gemma2":
        return False

    changed = False

    def _set(mapping: dict[str, Any], key: str, value: Any) -> None:
        nonlocal changed
        if key not in mapping or mapping.get(key) != value:
            mapping[key] = value
            changed = True

    _set(config, "arc_dropvision_text_only", True)
    _set(config, "tie_word_embeddings", False)

    for section_name in ("encoder", "decoder"):
        section = config.get(section_name)
        if not isinstance(section, dict):
            continue
        _set(section, "arc_dropvision_text_only", True)
        _set(section, "tie_word_embeddings", False)
        text_config = section.get("text_config")
        if isinstance(text_config, dict):
            _set(text_config, "tie_word_embeddings", False)

    return changed


def apply_t5gemma2_dropvision_patch(model_source: str | os.PathLike[str] | None = None) -> bool:
    """Patch T5Gemma2Encoder so dropped-vision checkpoints do not allocate random vision modules."""
    if _env_truthy("ARC_DISABLE_T5GEMMA2_DROPVISION_PATCH"):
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
    patched = bool(getattr(encoder_cls, _PATCH_FLAG, False))

    for cls_name in ("T5Gemma2ForConditionalGeneration", "T5Gemma2Model", "T5Gemma2Encoder"):
        cls = getattr(modeling, cls_name, None)
        if cls is None or getattr(cls, _MISSING_KEYS_PATCH_FLAG, False):
            continue
        existing = list(getattr(cls, "_keys_to_ignore_on_load_missing", None) or [])
        for pattern in _VISION_MISSING_PATTERNS:
            if pattern not in existing:
                existing.append(pattern)
        try:
            setattr(cls, "_keys_to_ignore_on_load_missing", existing)
            setattr(cls, _MISSING_KEYS_PATCH_FLAG, True)
        except Exception:
            pass

    if patched:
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


def finalize_t5gemma2_dropvision_model(model: Any) -> bool:
    """Strip unused vision modules and mark T5Gemma2 configs as text-only."""
    changed = False
    root = getattr(model, "model", model)
    encoder = getattr(root, "encoder", None)
    if encoder is not None:
        if hasattr(encoder, "vision_tower") and getattr(encoder, "vision_tower", None) is not None:
            try:
                encoder.vision_tower = None
                changed = True
            except Exception:
                pass
        if (
            hasattr(encoder, "multi_modal_projector")
            and getattr(encoder, "multi_modal_projector", None) is not None
        ):
            try:
                encoder.multi_modal_projector = None
                changed = True
            except Exception:
                pass
    for obj in (
        getattr(model, "config", None),
        getattr(getattr(model, "config", None), "encoder", None),
        getattr(getattr(model, "config", None), "decoder", None),
    ):
        if obj is None:
            continue
        for key, value in {
            "arc_dropvision_text_only": True,
            "tie_word_embeddings": False,
        }.items():
            if getattr(obj, key, None) != value:
                try:
                    setattr(obj, key, value)
                    changed = True
                except Exception:
                    pass
    return changed


def _loaded_model_encoder_lora_fragment(model: Any) -> str | None:
    """Return the encoder LoRA key fragment expected by the loaded T5Gemma2 model."""
    try:
        modules = model.named_modules()
    except Exception:
        return None

    has_text_layers = False
    has_direct_layers = False
    for name, _module in modules:
        dotted = f".{name}."
        if _ENCODER_TEXT_LAYERS_FRAGMENT in dotted:
            has_text_layers = True
        elif _ENCODER_DIRECT_LAYERS_FRAGMENT in dotted:
            has_direct_layers = True
        if has_text_layers and has_direct_layers:
            break
    if has_text_layers:
        return _ENCODER_TEXT_LAYERS_FRAGMENT
    if has_direct_layers:
        return _ENCODER_DIRECT_LAYERS_FRAGMENT
    return None


def _adapter_safetensors_path(adapter_path: Path) -> Path | None:
    candidate = adapter_path / "adapter_model.safetensors"
    return candidate if candidate.is_file() else None


def _adapter_encoder_fragment_counts(adapter_weight_path: Path) -> tuple[int, int]:
    try:
        from safetensors import safe_open  # type: ignore
    except Exception:
        return 0, 0

    text_count = 0
    direct_count = 0
    try:
        with safe_open(str(adapter_weight_path), framework="pt", device="cpu") as fh:
            for key in fh.keys():
                if _ENCODER_TEXT_LAYERS_FRAGMENT in key:
                    text_count += 1
                elif _ENCODER_DIRECT_LAYERS_FRAGMENT in key:
                    direct_count += 1
    except Exception:
        return 0, 0
    return text_count, direct_count


def _rewrite_adapter_safetensors_namespace(
    source_weight_path: Path,
    dest_weight_path: Path,
    source_fragment: str,
    dest_fragment: str,
) -> int:
    from safetensors import safe_open  # type: ignore
    from safetensors.torch import load_file, save_file  # type: ignore

    metadata = None
    with safe_open(str(source_weight_path), framework="pt", device="cpu") as fh:
        metadata = fh.metadata()

    tensors = load_file(str(source_weight_path), device="cpu")
    rewritten: dict[str, Any] = {}
    changed = 0
    for key, tensor in tensors.items():
        new_key = key.replace(source_fragment, dest_fragment)
        if new_key != key:
            changed += 1
        rewritten[new_key] = tensor
    save_file(rewritten, str(dest_weight_path), metadata=metadata)
    return changed


@contextmanager
def t5gemma2_lora_adapter_namespace_for_model(
    model: Any,
    adapter_path: str | os.PathLike[str] | None,
) -> Iterator[str | os.PathLike[str] | None]:
    """Yield an adapter path whose encoder LoRA keys match the loaded model.

    Transformers versions disagree on whether text-only T5Gemma2 exposes encoder
    layers as ``encoder.text_model.layers`` or ``encoder.layers``. PEFT silently
    initializes missing LoRA weights when those namespaces differ, which looks
    like a successful load but destroys the trained encoder adapter. To avoid a
    static environment-specific flag, inspect the loaded model and rewrite a
    temporary adapter copy only when the on-disk adapter namespace disagrees.
    """
    if adapter_path is None:
        yield adapter_path
        return

    path = Path(str(adapter_path))
    weight_path = _adapter_safetensors_path(path) if path.is_dir() else None
    expected_fragment = _loaded_model_encoder_lora_fragment(model)
    if weight_path is None or expected_fragment is None:
        yield adapter_path
        return

    text_count, direct_count = _adapter_encoder_fragment_counts(weight_path)
    source_fragment: str | None = None
    if expected_fragment == _ENCODER_TEXT_LAYERS_FRAGMENT:
        if text_count > 0:
            yield adapter_path
            return
        if direct_count > 0:
            source_fragment = _ENCODER_DIRECT_LAYERS_FRAGMENT
    elif expected_fragment == _ENCODER_DIRECT_LAYERS_FRAGMENT:
        if direct_count > 0:
            yield adapter_path
            return
        if text_count > 0:
            source_fragment = _ENCODER_TEXT_LAYERS_FRAGMENT

    if source_fragment is None:
        yield adapter_path
        return

    with tempfile.TemporaryDirectory(prefix="arc_t5gemma2_lora_ns_") as tmp_dir:
        temp_adapter = Path(tmp_dir) / path.name
        shutil.copytree(path, temp_adapter, symlinks=True)
        changed = _rewrite_adapter_safetensors_namespace(
            weight_path,
            temp_adapter / weight_path.name,
            source_fragment,
            expected_fragment,
        )
        print(
            "T5Gemma2 LoRA adapter namespace rewritten for loaded model: "
            f"{source_fragment} -> {expected_fragment} ({changed} tensors) "
            f"from {path}",
            flush=True,
        )
        yield str(temp_adapter)
