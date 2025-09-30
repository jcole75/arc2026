from __future__ import annotations

import copy
import itertools
from typing import Any


def detect_list_parameters(model_settings: dict[str, Any]) -> dict[str, dict[str, dict[str, list[Any]]]]:
    list_parameters: dict[str, dict[str, dict[str, list[Any]]]] = {}
    # Some model config fields are intrinsically lists (collections) and should not be swept.
    DO_NOT_SWEEP_FULL_KEYS = {
        "ensembling.iterative_ensemble_mode",
    }
    for model_path, model_cfg in model_settings.items():
        if not isinstance(model_cfg, dict):
            continue
        model_list: dict[str, dict[str, list[Any]]] = {}
        for section_name, section_cfg in model_cfg.items():
            if not isinstance(section_cfg, dict):
                continue
            sec_list: dict[str, list[Any]] = {}
            for k, v in section_cfg.items():
                if (
                    isinstance(v, list)
                    and len(v) > 1
                    and f"{section_name}.{k}" not in DO_NOT_SWEEP_FULL_KEYS
                ):
                    sec_list[k] = v
            for k, v in section_cfg.items():
                if isinstance(v, dict):
                    for sk, sv in v.items():
                        if (
                            isinstance(sv, list)
                            and len(sv) > 1
                            and f"{section_name}.{k}.{sk}" not in DO_NOT_SWEEP_FULL_KEYS
                        ):
                            sec_list[f"{k}.{sk}"] = sv
            if sec_list:
                model_list[section_name] = sec_list
        if model_list:
            list_parameters[model_path] = model_list
    return list_parameters


def expand_model_configurations(model_settings: dict[str, Any]) -> list[dict[str, Any]]:
    detected = detect_list_parameters(model_settings)
    if not detected:
        return [
            {
                "combination_id": 0,
                "model_settings": copy.deepcopy(model_settings),
                "parameters_used": {},
            }
        ]

    target_model = next(iter(detected.keys()))
    per_section = detected[target_model]

    flat_params: dict[str, list[Any]] = {}
    for section, params in per_section.items():
        for name, values in params.items():
            flat_params[f"{section}.{name}"] = list(values)

    keys = list(flat_params.keys())
    value_lists = [flat_params[k] for k in keys]
    combos = list(itertools.product(*value_lists)) if value_lists else [()]

    results: list[dict[str, Any]] = []
    base_cfg = copy.deepcopy(model_settings)

    for idx, combo in enumerate(combos):
        cfg = copy.deepcopy(base_cfg)
        used: dict[str, Any] = {}
        for k, val in zip(keys, combo, strict=False):
            section, name = k.split(".", 1)
            if "." in name:
                parent, child = name.split(".", 1)
                cfg[target_model].setdefault(section, {}).setdefault(parent, {})[child] = val
            else:
                cfg[target_model].setdefault(section, {})[name] = val
            used[k] = val
        results.append(
            {
                "combination_id": idx,
                "model_settings": cfg,
                "parameters_used": used,
            }
        )
    return results


# ----------------------- Augmentation sweeping -----------------------


def detect_list_parameters_in_augmentations(augmentation_config: dict[str, Any]) -> dict[str, list[Any]]:
    """Return a flat mapping of aug.param -> values for any list-valued entries (len>1).

    Example: {'combine.use_for_inference': [True, False], 'combine.weight': [0.1, 0.2]}
    """
    flat: dict[str, list[Any]] = {}
    # Some augmentation fields are intrinsically lists (collections), not sweep dimensions.
    # Keep these lists intact and do NOT expand/sweep them.
    DO_NOT_SWEEP_KEYS = {
        "test_board_combination_methods",  # combine: list of allowed methods used at runtime
    }
    for aug_name, cfg in (augmentation_config or {}).items():
        if not isinstance(cfg, dict):
            continue
        for k, v in cfg.items():
            if isinstance(v, list) and len(v) > 1 and k not in DO_NOT_SWEEP_KEYS:
                flat[f"{aug_name}.{k}"] = v
            elif isinstance(v, dict):
                # Future-proofing: nested dict support
                for nk, nv in v.items():
                    if (
                        isinstance(nv, list)
                        and len(nv) > 1
                        and nk not in DO_NOT_SWEEP_KEYS
                        and k not in DO_NOT_SWEEP_KEYS
                    ):
                        flat[f"{aug_name}.{k}.{nk}"] = nv
    return flat


def expand_augmentation_configurations(augmentation_config: dict[str, Any]) -> list[dict[str, Any]]:
    """Produce a list of concrete AUGMENTATION_CONFIG variants by selecting a single
    value for each list-valued parameter. Returns a list of dicts with keys:
      - 'combination_id'
      - 'augmentation_config' (fully-resolved config dict)
      - 'parameters_used' (flat mapping of 'aug.<aug_name>.<param>' -> chosen value)

    If no list-valued params found, returns a single-item list with the input config.
    """
    import copy

    flat = detect_list_parameters_in_augmentations(augmentation_config)
    if not flat:
        return [
            {
                "combination_id": 0,
                "augmentation_config": copy.deepcopy(augmentation_config),
                "parameters_used": {},
            }
        ]

    keys = list(flat.keys())
    values = [flat[k] for k in keys]
    combos = list(itertools.product(*values)) if values else [()]

    results: list[dict[str, Any]] = []
    base = copy.deepcopy(augmentation_config)
    for idx, combo in enumerate(combos):
        cfg = copy.deepcopy(base)
        used: dict[str, Any] = {}
        for k, val in zip(keys, combo, strict=False):
            parts = k.split(".")
            aug_name = parts[0]
            # Ensure aug exists
            cfg.setdefault(aug_name, {})
            target = cfg[aug_name]
            if len(parts) == 2:
                target[parts[1]] = val
            elif len(parts) == 3:
                target.setdefault(parts[1], {})
                target[parts[1]][parts[2]] = val
            else:
                # Unexpected depth; set as best-effort flat
                target[parts[-1]] = val
            used[f"aug.{k}"] = val
        results.append(
            {
                "combination_id": idx,
                "augmentation_config": cfg,
                "parameters_used": used,
            }
        )
    return results


# Note: legacy explicit grid search helpers (STANDARD_PARAMETER_GRIDS, create_grid_search)
# have been removed in favor of implicit (list-based) grid search.
