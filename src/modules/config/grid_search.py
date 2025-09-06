from __future__ import annotations

import itertools
import copy
from typing import Any, Dict, List, Optional


def detect_list_parameters(model_settings: Dict[str, Any]) -> Dict[str, Dict[str, Dict[str, List[Any]]]]:
    list_parameters: Dict[str, Dict[str, Dict[str, List[Any]]]] = {}
    for model_path, model_cfg in model_settings.items():
        if not isinstance(model_cfg, dict):
            continue
        model_list: Dict[str, Dict[str, List[Any]]] = {}
        for section_name, section_cfg in model_cfg.items():
            if not isinstance(section_cfg, dict):
                continue
            sec_list: Dict[str, List[Any]] = {}
            for k, v in section_cfg.items():
                if isinstance(v, list) and len(v) > 1:
                    sec_list[k] = v
            for k, v in section_cfg.items():
                if isinstance(v, dict):
                    for sk, sv in v.items():
                        if isinstance(sv, list) and len(sv) > 1:
                            sec_list[f"{k}.{sk}"] = sv
            if sec_list:
                model_list[section_name] = sec_list
        if model_list:
            list_parameters[model_path] = model_list
    return list_parameters


def expand_model_configurations(model_settings: Dict[str, Any]) -> List[Dict[str, Any]]:
    detected = detect_list_parameters(model_settings)
    if not detected:
        return [{
            'combination_id': 0,
            'model_settings': copy.deepcopy(model_settings),
            'parameters_used': {},
        }]

    target_model = next(iter(detected.keys()))
    per_section = detected[target_model]

    flat_params: Dict[str, List[Any]] = {}
    for section, params in per_section.items():
        for name, values in params.items():
            flat_params[f"{section}.{name}"] = list(values)

    keys = list(flat_params.keys())
    value_lists = [flat_params[k] for k in keys]
    combos = list(itertools.product(*value_lists)) if value_lists else [()]

    results: List[Dict[str, Any]] = []
    base_cfg = copy.deepcopy(model_settings)

    for idx, combo in enumerate(combos):
        cfg = copy.deepcopy(base_cfg)
        used: Dict[str, Any] = {}
        for k, val in zip(keys, combo):
            section, name = k.split('.', 1)
            if '.' in name:
                parent, child = name.split('.', 1)
                cfg[target_model].setdefault(section, {}).setdefault(parent, {})[child] = val
            else:
                cfg[target_model].setdefault(section, {})[name] = val
            used[k] = val
        results.append({
            'combination_id': idx,
            'model_settings': cfg,
            'parameters_used': used,
        })
    return results


STANDARD_PARAMETER_GRIDS: Dict[str, Dict[str, List[Any]]] = {
    'learning_rate_sweep': {
        'learning_rate': [1e-5, 3e-5, 5e-5],
    },
    'beam_search_sweep': {
        'num_beams': [1, 2, 4],
        'num_return_sequences': [1, 2, 4],
    },
    'generation_params_sweep': {
        'temperature': [0.0, 0.3, 0.7],
        'top_p': [0.9, 0.95],
    },
    'ttt_inference_items_sweep': {
        'target_total_ttt_items': [500, 2000],
        'target_total_inference_items': [200, 1000],
    },
    'mixed_precision_sweep': {
        'use_bf16': [True, False],
    },
}


class _GridSearch:
    def __init__(self, grid_names: Optional[List[str]] = None, custom_grids: Optional[Dict[str, Dict[str, List[Any]]]] = None, test_mode_overrides: Optional[Dict[str, Any]] = None):
        self.grid_names = grid_names or []
        self.custom_grids = custom_grids or {}
        self.fixed: Dict[str, Any] = {}
        self.test_overrides = test_mode_overrides or {}

    def add_fixed_parameters(self, params: Dict[str, Any]):
        self.fixed.update(params)

    def generate_combinations(self) -> List[Dict[str, Any]]:
        space: Dict[str, List[Any]] = {}
        for name in self.grid_names:
            for k, v in STANDARD_PARAMETER_GRIDS.get(name, {}).items():
                space.setdefault(k, []).extend([x for x in v if x not in space.get(k, [])])
        if self.custom_grids:
            first = next(iter(self.custom_grids))
            for k, v in self.custom_grids[first].items():
                space.setdefault(k, []).extend([x for x in v if x not in space.get(k, [])])
        if not space:
            return []
        keys = list(space.keys())
        values = [space[k] for k in keys]
        combos = []
        for vals in itertools.product(*values):
            combo = {'grid_name': '+'.join(self.grid_names) if self.grid_names else 'custom', 'parameters': {k: v for k, v in zip(keys, vals)}}
            if self.fixed:
                combo['parameters'].update(self.fixed)
            if self.test_overrides:
                combo['parameters'].update({
                    'num_tasks': self.test_overrides.get('num_tasks'),
                    'ttt_items': self.test_overrides.get('ttt_items'),
                    'inference_items': self.test_overrides.get('inference_items'),
                })
            combos.append(combo)
        return combos


def create_grid_search(grid_names: Optional[List[str]] = None, custom_grids: Optional[Dict[str, Dict[str, List[Any]]]] = None, test_mode_overrides: Optional[Dict[str, Any]] = None) -> _GridSearch:
    return _GridSearch(grid_names=grid_names, custom_grids=custom_grids, test_mode_overrides=test_mode_overrides)

