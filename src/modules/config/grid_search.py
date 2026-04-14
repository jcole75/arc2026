from __future__ import annotations

import copy
import itertools
from typing import Any, Iterable, Tuple

GRID_ZIP_KEY = "_grid_zip_groups"


def detect_list_parameters(model_settings: dict[str, Any]) -> dict[str, dict[str, dict[str, list[Any]]]]:
    list_parameters: dict[str, dict[str, dict[str, list[Any]]]] = {}
    # Some model config fields are intrinsically lists (collections) and should not be swept.
    DO_NOT_SWEEP_FULL_KEYS = {
        "general.notes",
        "ensembling.iterative_ensemble_mode",
        "scaling.phase_order",
        "training.lora.target_modules",
        "training.lora.modules_to_save",
        "training.mini_lr_grid.metric",
        "training.mini_lr_grid.metrics",
        "training.power_sampling.targets",
    }

    def _collect_lists(section_name: str, node: dict[str, Any], prefix: list[str], sink: dict[str, list[Any]]):
        for key, value in node.items():
            if isinstance(key, str) and key.startswith("_"):
                # Reserved / helper keys like _grid_zip_groups should not trigger sweeps
                continue
            path_parts = prefix + [key]
            full_path = ".".join([section_name, *path_parts])
            if isinstance(value, list):
                if len(value) > 1 and full_path not in DO_NOT_SWEEP_FULL_KEYS:
                    sink[".".join(path_parts)] = value
            elif isinstance(value, dict):
                _collect_lists(section_name, value, path_parts, sink)

    for model_path, model_cfg in model_settings.items():
        if not isinstance(model_cfg, dict):
            continue
        model_list: dict[str, dict[str, list[Any]]] = {}
        for section_name, section_cfg in model_cfg.items():
            if not isinstance(section_cfg, dict):
                continue
            sec_list: dict[str, list[Any]] = {}
            _collect_lists(section_name, section_cfg, [], sec_list)
            if sec_list:
                model_list[section_name] = sec_list
        if model_list:
            list_parameters[model_path] = model_list
    return list_parameters


def _get_nested(node: dict[str, Any], parts: Iterable[str]) -> Any:
    current: Any = node
    parts = list(parts)
    for part in parts:
        if not isinstance(current, dict):
            raise KeyError(f"Path component '{part}' is not a dict in {_format_path(parts)}")
        if part not in current:
            raise KeyError(f"Path '{_format_path(parts)}' not found in configuration")
        current = current[part]
    return current


def _format_path(parts: Iterable[str]) -> str:
    return ".".join(parts)


def _set_nested(node: dict[str, Any], parts: Iterable[str], value: Any) -> None:
    current = node
    parts = list(parts)
    for key in parts[:-1]:
        if key not in current or not isinstance(current[key], dict):
            current[key] = {}
        current = current[key]
    current[parts[-1]] = value


def _prune_reserved_keys(node: Any) -> Any:
    if isinstance(node, dict):
        if GRID_ZIP_KEY in node:
            node = dict(node)  # avoid mutating original reference unnecessarily
        for key in list(node.keys()):
            if key == GRID_ZIP_KEY:
                node.pop(key, None)
                continue
            node[key] = _prune_reserved_keys(node[key])
    elif isinstance(node, list):
        node = [_prune_reserved_keys(item) for item in node]
    return node


def _collect_dimensions(
    node: dict[str, Any],
    path_prefix: list[str],
    allowed_paths: set[str],
    inherited_zipped: set[Tuple[str, ...]] | None = None,
) -> tuple[list[list[dict[str, Any]]], set[Tuple[str, ...]]]:
    dimensions: list[list[dict[str, Any]]] = []
    zipped_paths: set[Tuple[str, ...]] = set(inherited_zipped or ())

    zip_groups = node.get(GRID_ZIP_KEY)
    if isinstance(zip_groups, Iterable) and not isinstance(zip_groups, (str, bytes)):
        for group in zip_groups:
            if not isinstance(group, Iterable) or isinstance(group, (str, bytes)):
                raise ValueError(f"{GRID_ZIP_KEY} entries must be iterable collections of parameter names")
            entry_paths: list[Tuple[str, ...]] = []
            value_lists: list[list[Any]] = []
            for raw_key in group:
                if not isinstance(raw_key, str):
                    raise ValueError(f"{GRID_ZIP_KEY} parameter names must be strings")
                parts = raw_key.split(".")
                full_path = tuple(path_prefix + parts)
                path_str = ".".join(full_path)
                value = _get_nested(node, parts)
                if not isinstance(value, list):
                    raise ValueError(f"{GRID_ZIP_KEY} target '{_format_path(full_path)}' must be a list")
                if not value:
                    raise ValueError(f"{GRID_ZIP_KEY} target '{_format_path(full_path)}' cannot be an empty list")
                if path_str not in allowed_paths:
                    raise ValueError(
                        f"{GRID_ZIP_KEY} target '{_format_path(full_path)}' is not eligible for grid search"
                    )
                entry_paths.append(full_path)
                value_lists.append(list(value))
            lengths = {len(v) for v in value_lists}
            if len(lengths) != 1:
                raise ValueError(
                    f"All parameters in {GRID_ZIP_KEY} group {group} must have the same length (got {sorted(lengths)})"
                )
            zipped_paths.update(entry_paths)
            group_assignments: list[dict[str, Any]] = []
            num_entries = next(iter(lengths))
            for idx in range(num_entries):
                assignment: dict[str, Any] = {}
                for full_path, values in zip(entry_paths, value_lists, strict=False):
                    assignment[".".join(full_path)] = values[idx]
                group_assignments.append(assignment)
            dimensions.append(group_assignments)

    for key, value in node.items():
        if key == GRID_ZIP_KEY:
            continue
        entry_path = tuple(path_prefix + [key])
        if entry_path in zipped_paths:
            continue
        entry_path_str = ".".join(entry_path)
        if isinstance(value, list):
            if len(value) > 1:
                if entry_path_str not in allowed_paths:
                    continue
                dimensions.append([{entry_path_str: item} for item in value])
        elif isinstance(value, dict):
            child_dims, child_zipped = _collect_dimensions(value, list(entry_path), allowed_paths, zipped_paths)
            if child_dims:
                dimensions.extend(child_dims)
            zipped_paths.update(child_zipped)
    return dimensions, zipped_paths


def expand_model_configurations(model_settings: dict[str, Any]) -> list[dict[str, Any]]:
    detected = detect_list_parameters(model_settings)
    if not detected:
        clean_cfg = _prune_reserved_keys(copy.deepcopy(model_settings))
        return [
            {
                "combination_id": 0,
                "model_settings": clean_cfg,
                "parameters_used": {},
            }
        ]

    target_model = next(iter(detected.keys()))
    base_cfg = copy.deepcopy(model_settings)
    target_cfg = base_cfg.get(target_model, {})

    target_detected = detected[target_model]
    allowed_paths: set[str] = set()
    for section_name, params in target_detected.items():
        for name in params.keys():
            allowed_paths.add(f"{section_name}.{name}")

    dimensions, _ = _collect_dimensions(target_cfg, [], allowed_paths)

    if not dimensions:
        clean_cfg = _prune_reserved_keys(copy.deepcopy(model_settings))
        return [
            {
                "combination_id": 0,
                "model_settings": clean_cfg,
                "parameters_used": {},
            }
        ]

    base_pruned = _prune_reserved_keys(base_cfg)

    results: list[dict[str, Any]] = []
    for idx, choice_tuple in enumerate(itertools.product(*dimensions)):
        cfg = copy.deepcopy(base_pruned)
        used: dict[str, Any] = {}
        for selection in choice_tuple:
            for path_str, val in selection.items():
                path_parts = path_str.split(".")
                _set_nested(cfg[target_model], path_parts, val)
                used[path_str] = val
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
            if isinstance(k, str) and k.startswith("_"):
                continue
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
                        and not (isinstance(nk, str) and nk.startswith("_"))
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
        clean_aug = _prune_reserved_keys(copy.deepcopy(augmentation_config))
        return [
            {
                "combination_id": 0,
                "augmentation_config": clean_aug,
                "parameters_used": {},
            }
        ]

    allowed_paths: set[str] = set(flat.keys())
    base_cfg = copy.deepcopy(augmentation_config)
    dimensions, _ = _collect_dimensions(base_cfg, [], allowed_paths)
    if not dimensions:
        clean_aug = _prune_reserved_keys(copy.deepcopy(base_cfg))
        return [
            {
                "combination_id": 0,
                "augmentation_config": clean_aug,
                "parameters_used": {},
            }
        ]

    base_pruned = _prune_reserved_keys(copy.deepcopy(base_cfg))
    results: list[dict[str, Any]] = []
    for idx, choice_tuple in enumerate(itertools.product(*dimensions)):
        cfg = copy.deepcopy(base_pruned)
        used: dict[str, Any] = {}
        for selection in choice_tuple:
            for path_str, val in selection.items():
                path_parts = path_str.split(".")
                _set_nested(cfg, path_parts, val)
                used[f"aug.{path_str}"] = val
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
