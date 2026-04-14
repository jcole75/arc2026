from __future__ import annotations

from typing import Any


# Shared scoring thresholds
Z_SCORE_THRESHOLD = 999999
MIN_VOTES_SINGLE_PRED = 999999
MIN_VOTES_AMBIGUOUS = 999999

# Grid constraints
MAX_GRID_SIZE = 100
MAX_SYMBOLS = 10
MAX_PERMUTATIONS_TO_SAMPLE = 500

# Symbol encoding configuration
SYMBOL_ENCODING: dict[str, Any] = {
    "enabled": False,
    "scheme": "letters",  # currently supports 'letters' for a-j
}


def env_lookup(env_mod: Any, name: str) -> Any:
    env_map = getattr(env_mod, "_ENV", {}) if hasattr(env_mod, "_ENV") else {}
    return __import__("os").environ.get(name, env_map.get(name))


def env_bool(env_mod: Any, name: str, default: bool) -> bool:
    raw = env_lookup(env_mod, name)
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower()
    if text in {"1", "true", "yes", "on", "enabled"}:
        return True
    if text in {"0", "false", "no", "off", "disabled"}:
        return False
    return default


def env_str(env_mod: Any, name: str, default: str) -> str:
    raw = env_lookup(env_mod, name)
    text = str(raw if raw is not None else default).strip()
    return text or default


def apply_unsloth_config_defaults(
    model_config: dict[str, Any],
    env_mod: Any,
    *,
    fast_backend_env: str = "ARC_FAST_BACKEND",
    use_rslora_env: str = "ARC_UNSLOTH_USE_RSLORA",
    temp_env: str = "ARC_UNSLOTH_TEMP",
    local_files_only_env: str = "ARC_UNSLOTH_LOCAL_FILES_ONLY",
) -> dict[str, Any]:
    general = model_config.setdefault("general", {})
    general.setdefault("fast_backend", env_str(env_mod, fast_backend_env, "transformers").lower())
    unsloth_cfg = general.setdefault("unsloth", {})
    unsloth_cfg.setdefault("use_rslora", env_bool(env_mod, use_rslora_env, True))
    unsloth_cfg.setdefault("temporary_location", env_str(env_mod, temp_env, "/tmp/unsloth_offload"))
    unsloth_cfg.setdefault("local_files_only", env_bool(env_mod, local_files_only_env, True))
    return model_config
