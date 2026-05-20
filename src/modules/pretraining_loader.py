from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

try:
    from .config import env as env_mod
except Exception:  # pragma: no cover - defensive import guard
    env_mod = None

from .pretraining_data import (
    PretrainingDataError,
    read_records_from_path,
    sample_file_records,
    sample_directory_records,
)

try:
    from .rearc_pretraining import build_rearc_pretrain_records
except ImportError:  # pragma: no cover - optional dependency
    build_rearc_pretrain_records = None  # type: ignore

try:
    from .hf_pretraining import HuggingFacePretrainError, load_hf_pretraining_records
except ImportError:  # pragma: no cover - optional dependency
    HuggingFacePretrainError = RuntimeError  # type: ignore
    load_hf_pretraining_records = None  # type: ignore


__all__ = [
    "PretrainingLoadError",
    "load_pretraining_records",
]


REARC_CONFIG_KEYS = {
    "include",
    "exclude",
    "repo_path",
    "shuffle",
    "use_generators",
    "augment",
    "seed",
    "limit",
    "record_limit",
    "max_examples_per_puzzle",
    "min_examples_per_puzzle",
    "train_only",
    "epochs",
}


def _env_lookup(name: str) -> Any:
    value = os.environ.get(name)
    if value is not None:
        return value
    if env_mod is not None and hasattr(env_mod, "_lookup_env"):
        try:
            return env_mod._lookup_env(name)
        except Exception:
            return None
    return None

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class PretrainingLoadError(RuntimeError):
    """Raised when pretraining data cannot be produced for the configured model."""


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _split_list(value: Any) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        items = [part.strip() for part in value.replace(";", ",").split(",")]
        cleaned = [item for item in items if item]
        return cleaned or None
    return None


def _coerce_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except Exception as exc:
        raise PretrainingLoadError(f"Expected integer value for pretraining configuration, received {value!r}") from exc


def _resolve_path(path_like: str | os.PathLike[str] | None) -> Path | None:
    if not path_like:
        return None
    candidate = Path(path_like)
    if candidate.is_absolute() and candidate.exists():
        return candidate
    for root in (Path.cwd(), PROJECT_ROOT):
        resolved = (root / candidate).expanduser().resolve()
        if resolved.exists():
            return resolved
    return None


def _normalise_limit(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        limit = int(value)
    except Exception as exc:
        raise PretrainingLoadError(f"Invalid pretraining record limit: {value!r}") from exc
    if limit < 0:
        if limit == -1:
            return None
        raise PretrainingLoadError(f"Pretraining record limit must be >= 0 (received {value!r})")
    return limit


def _merge_rearc_config(training_cfg: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(training_cfg.get("rearc_pretraining") or {})
    env_enabled = _truthy(_env_lookup("RE_ARC_PRETRAIN"))
    if env_enabled:
        cfg["enabled"] = True
    if not _truthy(cfg.get("enabled")):
        return {}

    env_overrides = {
        "include": _env_lookup("RE_ARC_INCLUDE_DATASETS"),
        "exclude": _env_lookup("RE_ARC_EXCLUDE_DATASETS"),
        "limit": _env_lookup("RE_ARC_PUZZLE_LIMIT"),
        "record_limit": _env_lookup("RE_ARC_RECORD_LIMIT"),
        "seed": _env_lookup("RE_ARC_SEED"),
        "use_generators": _env_lookup("RE_ARC_USE_GENERATORS"),
        "augment": _env_lookup("RE_ARC_AUGMENT"),
        "shuffle": _env_lookup("RE_ARC_SHUFFLE"),
        "train_only": _env_lookup("RE_ARC_TRAIN_ONLY"),
        "max_examples_per_puzzle": _env_lookup("RE_ARC_MAX_EXAMPLES"),
        "min_examples_per_puzzle": _env_lookup("RE_ARC_MIN_EXAMPLES"),
        "epochs": _env_lookup("RE_ARC_EPOCHS"),
        "repo_path": _env_lookup("RE_ARC_REPO_PATH") or _env_lookup("REARC_REPO_PATH"),
    }
    for key, env_value in env_overrides.items():
        if env_value not in (None, ""):
            cfg[key] = env_value
    return cfg


def load_pretraining_records(
    training_cfg: dict[str, Any],
    *,
    limit: int | None = None,
    puzzle_limit: int | None = None,
    rng: random.Random | None = None,
    verbose: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Resolve and load pretraining data for a model."""
    rng = rng or random.Random()
    record_limit = _normalise_limit(limit)
    puzzle_limit = _normalise_limit(puzzle_limit)

    rearc_cfg = _merge_rearc_config(training_cfg)
    if rearc_cfg:
        if build_rearc_pretrain_records is None:
            raise PretrainingLoadError("RE-ARC support unavailable; missing optional dependency.")

        kwargs: dict[str, Any] = {}
        for key in REARC_CONFIG_KEYS:
            if key not in rearc_cfg:
                continue
            value = rearc_cfg[key]
            if key in {"include", "exclude"}:
                parsed = _split_list(value)
                if parsed:
                    kwargs[key] = parsed
            elif key in {"use_generators", "augment", "shuffle", "train_only"}:
                kwargs[key] = _truthy(value)
            elif key in {"limit", "record_limit", "max_examples_per_puzzle", "min_examples_per_puzzle", "epochs", "seed"}:
                coerced = _coerce_int(value)
                if coerced is not None:
                    kwargs[key] = coerced
            elif key == "repo_path":
                kwargs[key] = value
            else:
                kwargs[key] = value

        if puzzle_limit is not None:
            current = kwargs.get("limit")
            kwargs["limit"] = puzzle_limit if current is None else min(int(current), puzzle_limit)

        config_record_cap = kwargs.pop("record_limit", None)
        target_records = record_limit if record_limit is not None else config_record_cap

        if verbose:
            print("Loading RE-ARC pretraining data with arguments:")
            for k, v in kwargs.items():
                print(f"  - {k}: {v}")
            if target_records is not None:
                print(f"  - target_records: {target_records}")

        try:
            all_records = build_rearc_pretrain_records(target_records=target_records, **kwargs)
        except FileNotFoundError as exc:
            raise PretrainingLoadError(
                "RE-ARC dataset not found. Initialise external/re-arc-2 or set RE_ARC_REPO_PATH."
            ) from exc
        if not all_records:
            raise PretrainingLoadError("RE-ARC pretraining produced no records.")

        rng.shuffle(all_records)
        if record_limit is not None:
            sampled = all_records[:record_limit]
        else:
            sampled = all_records
        meta = {
            "source": "rearc_pretraining",
            "records_requested": record_limit or len(sampled),
            "records_generated": len(all_records),
            "records_sampled": len(sampled),
            "sampling_kwargs": {
                **{k: v for k, v in kwargs.items() if k != "limit"},
                **({"limit": kwargs["limit"]} if "limit" in kwargs else {}),
                **({"record_limit": config_record_cap} if config_record_cap is not None else {}),
                **({"target_records": target_records} if target_records is not None else {}),
            },
        }
        return sampled, meta

    hf_cfg = training_cfg.get("hf_pretraining")
    if isinstance(hf_cfg, dict) and _truthy(hf_cfg.get("enabled", True)):
        if load_hf_pretraining_records is None:
            raise PretrainingLoadError("HuggingFace pretraining requested but datasets loader is unavailable.")
        target_records = record_limit or _coerce_int(hf_cfg.get("record_limit")) or None
        if target_records is None:
            raise PretrainingLoadError(
                "HuggingFace pretraining requires PRETRAINING_EXAMPLES or hf_pretraining.record_limit."
            )
        try:
            records, meta = load_hf_pretraining_records(
                hf_cfg,
                record_limit=target_records,
                rng=rng,
                verbose=verbose,
            )
        except HuggingFacePretrainError as exc:
            raise PretrainingLoadError(str(exc)) from exc
        record_limit = target_records
        return records, meta

    pretrain_dir = training_cfg.get("pretrain_dir") or _env_lookup("PRETRAINING_DATA_DIR")
    if pretrain_dir:
        directory = _resolve_path(pretrain_dir)
        if not directory:
            raise PretrainingLoadError(f"Configured pretrain_dir not found: {pretrain_dir}")
        try:
            records, detail = sample_directory_records(directory, record_limit, rng=rng, verbose=verbose)
        except PretrainingDataError as exc:
            raise PretrainingLoadError(str(exc)) from exc
        meta = {
            "source": "pretrain_dir",
            "directory": detail.get("directory"),
            "files_used": detail.get("files_used"),
            "records_requested": detail.get("records_requested"),
            "records_loaded": detail.get("records_loaded"),
        }
        return records, meta

    pretrain_file = (
        training_cfg.get("pretrain_file")
        or training_cfg.get("pretraining_file")
        or _env_lookup("PRETRAINING_DATA_FILE")
    )
    if pretrain_file:
        file_path = _resolve_path(pretrain_file)
        if not file_path:
            raise PretrainingLoadError(f"Configured pretraining file not found: {pretrain_file}")
        sample_mode = str(
            training_cfg.get("pretraining_sample_mode")
            or _env_lookup("PRETRAINING_SAMPLE_MODE")
            or "reservoir"
        ).strip().lower()
        try:
            if sample_mode in {"head", "first", "prefix"}:
                records = read_records_from_path(file_path, record_limit)
                rng.shuffle(records)
                detail = {
                    "source": "pretrain_file",
                    "file": str(file_path),
                    "records_requested": record_limit or len(records),
                    "records_loaded": len(records),
                    "sample_mode": "head",
                }
            else:
                records, file_detail = sample_file_records(file_path, record_limit, rng=rng, verbose=verbose)
                detail = {
                    "source": "pretrain_file",
                    **file_detail,
                }
        except PretrainingDataError as exc:
            raise PretrainingLoadError(str(exc)) from exc
        if not records:
            raise PretrainingLoadError(f"No usable pretraining records found in file: {file_path}")
        return records, detail

    raise PretrainingLoadError("Config does not specify a pretraining source.")
