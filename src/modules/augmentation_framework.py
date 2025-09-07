"""
Flexible augmentation framework for ARC Prize 2025 solution (refactored).

Goals of this refactor
- Preserve existing public API and behavior.
- Reduce duplication and module length via shared helpers.
- Harden edge cases (dimension checks, None handling, invalid tasks).
- Fix clear bugs noted in the original implementation (see notes below).

Key public objects (unchanged):
- Classes: AugmentationBase, GeometricAugmentation, ColorAugmentation, OrderAugmentation,
          NoiseAugmentation, CropAugmentation, DuplicateAugmentation, MixupAugmentation,
          InputOutputSwapAugmentation, CombinedAugmentation, CombineAugmentation,
          AugmentationManager.
- Functions: get_n_augs_flexible, apply_decoder_description_flexible

Notable bug fixes:
1) CombineAugmentation._create_combined_task could return only two values on failure; now always returns a triple.
2) Dimension logic for vertical/horizontal + separator combinations fixed and centralized.
3) _parse_combined_grid_from_text now computes expected dims per method explicitly and validates robustly.
4) Safer list copies and uniform validation across all augmentations.
"""

from typing import Any, Dict, List, Tuple, Optional
from random import choice, randint, shuffle, uniform
from collections import Counter
import ast
import re

try:
    from .grid_utils import is_grid
    from .config import AUGMENTATION_CONFIG, MAX_SYMBOLS, debug_print
    from .transformations import (
        identity, rot90, rot180, rot270, hmirror, vmirror, dmirror, cmirror,
        GEOM_FUNCTIONS, GEOM_FUNCTION_NAMES, get_symbols, get_colormaps,
    )
except ImportError:  # local, script-style usage
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from grid_utils import is_grid
    from config import AUGMENTATION_CONFIG, MAX_SYMBOLS, debug_print
    from transformations import (
        identity, rot90, rot180, rot270, hmirror, vmirror, dmirror, cmirror,
        GEOM_FUNCTIONS, GEOM_FUNCTION_NAMES, get_symbols, get_colormaps,
    )

# -----------------------------------------------------------------------------
# Shared helpers (minimize duplication)
# -----------------------------------------------------------------------------

_GEOM_ENCODERS = [identity, rot90, rot180, rot270, hmirror, vmirror, dmirror, cmirror]
_GEOM_DECODERS = [identity, rot270, rot180, rot90, hmirror, vmirror, dmirror, cmirror]
_GEOM_PAIRS = list(zip(_GEOM_ENCODERS, _GEOM_DECODERS))


def _valid_task(task: Dict) -> bool:
    test = task.get("test", [])
    return (
        isinstance(test, list)
        and len(test) > 0
        and isinstance(test[0], dict)
        and "input" in test[0]
        and is_grid(test[0]["input"])
    )


def _valid_example(ex: Dict) -> bool:
    return (
        isinstance(ex, dict)
        and "input" in ex
        and "output" in ex
        and is_grid(ex["input"]) and is_grid(ex["output"])
    )


def _deepcopy_grid(g: List[List[int]]) -> List[List[int]]:
    return [row[:] for row in g] if g else g


def _map_grid_colors(g: List[List[int]], cmap: Dict[int, int]) -> List[List[int]]:
    return [[cmap.get(v, v) for v in row] for row in g]


def _dominant_color(g: List[List[int]]) -> int:
    if not g:
        return 0
    counts: Dict[int, int] = {}
    for row in g:
        for v in row:
            counts[v] = counts.get(v, 0) + 1
    return max(counts, key=counts.get) if counts else 0


def _pad_to(grid: List[List[int]], h: int, w: int, fill: Optional[int] = None) -> List[List[int]]:
    """Pad grid to (h, w) with fill (defaults to grid dominant color)."""
    if not grid:
        return [[0] * w for _ in range(h)]
    fill = _dominant_color(grid) if fill is None else fill
    gh, gw = len(grid), len(grid[0])
    out = []
    for r in range(max(h, gh)):
        if r < gh:
            row = grid[r][:]
        else:
            row = [fill] * gw
        if len(row) < w:
            row = row + [fill] * (w - len(row))
        out.append(row)
    return [row[:w] for row in out[:h]]


def _apply_to_task(task: Dict, fn) -> Dict:
    """Apply fn(grid) to every grid in train/test of the task; return new task."""
    out: Dict[str, Any] = {"train": [], "test": []}
    for split in ("train",):
        for ex in task.get(split, []) or []:
            new_ex = {}
            if "input" in ex:
                new_ex["input"] = fn(ex["input"]) if is_grid(ex["input"]) else ex["input"]
            if "output" in ex:
                new_ex["output"] = fn(ex["output"]) if is_grid(ex["output"]) else ex["output"]
            out["train"].append(new_ex)
    for ex in task.get("test", []) or []:
        new_ex = {}
        if "input" in ex:
            new_ex["input"] = fn(ex["input"]) if is_grid(ex["input"]) else ex["input"]
        if "output" in ex:
            new_ex["output"] = fn(ex["output"]) if is_grid(ex["output"]) else ex["output"]
        out["test"].append(new_ex)
    return out


# -----------------------------------------------------------------------------
# Base class
# -----------------------------------------------------------------------------

class AugmentationBase:
    """Base class for all augmentation types."""

    def __init__(self, name: str, reversible: bool = True):
        self.name = name
        self.reversible = reversible

    # Interface
    def augment(self, task: Dict, num_variants: int) -> Tuple[List[Dict], List[Dict]]:  # pragma: no cover
        raise NotImplementedError

    def apply_decoder(self, grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:  # pragma: no cover
        raise NotImplementedError

    # Shared validation helpers (available to subclasses)
    @staticmethod
    def valid_task(task: Dict) -> bool:
        return _valid_task(task)

    @staticmethod
    def valid_example(ex: Dict) -> bool:
        return _valid_example(ex)


# -----------------------------------------------------------------------------
# Simple, reversible geometric/color augs
# -----------------------------------------------------------------------------

class GeometricAugmentation(AugmentationBase):
    def __init__(self):
        super().__init__("geometric", reversible=True)
        self.transform_pairs = _GEOM_PAIRS

    def augment(self, task: Dict, num_variants: int) -> Tuple[List[Dict], List[Dict]]:
        if not self.valid_task(task):
            return [], []
        train = task.get("train", [])
        augmented, decs = [], []
        pairs = self.transform_pairs[:]
        shuffle(pairs)
        for i in range(num_variants):
            try:
                enc, dec = pairs[i % len(pairs)]
                t_train = [
                    {"input": enc(ex["input"]), "output": enc(ex["output"])}
                    for ex in train if self.valid_example(ex)
                ]
                if not t_train:
                    continue
                shuffle(t_train)
                t_test_in = enc(task["test"][0]["input"])  # validated above
                if not is_grid(t_test_in):
                    continue
                augmented.append({"train": t_train, "test": [{"input": t_test_in}]})
                decs.append({
                    "type": "geometric",
                    "geom_name": GEOM_FUNCTION_NAMES.get(dec, "identity"),
                    "colmap_inv": {},
                })
            except Exception as e:
                debug_print(f"Error in geometric augmentation {i}: {e}")
        return augmented, decs

    def apply_decoder(self, grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:
        try:
            geom = decoder_desc.get("geom_name", "identity")
            return GEOM_FUNCTIONS.get(geom, identity)(grid)
        except Exception as e:
            debug_print(f"Error applying geometric decoder: {e}")
            return [[0]]


class ColorAugmentation(AugmentationBase):
    def __init__(self):
        super().__init__("color", reversible=True)

    def augment(self, task: Dict, num_variants: int) -> Tuple[List[Dict], List[Dict]]:
        if not self.valid_task(task):
            return [], []
        task_symbols = get_symbols(task)
        color_maps = get_colormaps(len(task_symbols), max(1, num_variants))
        augmented, decs = [], []
        for i, cmap in enumerate(color_maps[:num_variants]):
            try:
                forward = {orig: cmap[orig] for orig in range(MAX_SYMBOLS)}
                inverse = {v: k for k, v in forward.items()}
                def apply_map(g): return _map_grid_colors(g, forward)
                t_train = [
                    {"input": apply_map(ex["input"]), "output": apply_map(ex["output"]) }
                    for ex in task.get("train", []) if self.valid_example(ex)
                ]
                if not t_train:
                    continue
                shuffle(t_train)
                t_test_in = apply_map(task["test"][0]["input"])  # validated above
                augmented.append({"train": t_train, "test": [{"input": t_test_in}]})
                decs.append({"type": "color", "geom_name": "identity", "colmap_inv": inverse})
            except Exception as e:
                debug_print(f"Error in color augmentation {i}: {e}")
        return augmented, decs

    def apply_decoder(self, grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:
        try:
            inv = decoder_desc.get("colmap_inv", {})
            return _map_grid_colors(grid, inv)
        except Exception as e:
            debug_print(f"Error applying color decoder: {e}")
            return [[0]]


# -----------------------------------------------------------------------------
# Non-reversible simple augs
# -----------------------------------------------------------------------------

class OrderAugmentation(AugmentationBase):
    def __init__(self):
        super().__init__("order", reversible=False)

    def augment(self, task: Dict, num_variants: int) -> Tuple[List[Dict], List[Dict]]:
        train = task.get("train", [])
        if not train or not self.valid_task(task):
            return [], []
        augmented, decs = [], []
        base = list(range(len(train)))
        seen = set()
        for _ in range(num_variants * 2):  # extra variety
            shuffle(base)
            key = tuple(base)
            if key in seen:
                continue
            seen.add(key)
            reordered = [train[i] for i in base if i < len(train)]
            if not reordered:
                continue
            augmented.append({"train": reordered, "test": task["test"][:]})
            decs.append({"type": "order", "permutation": list(key)})
            if len(augmented) >= num_variants:
                break
        return augmented, decs

    def apply_decoder(self, grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:
        return grid


class NoiseAugmentation(AugmentationBase):
    def __init__(self):
        super().__init__("noise", reversible=False)

    def _noisify(self, g: List[List[int]], p: float) -> List[List[int]]:
        return [[(randint(0, 9) if uniform(0, 1) < p else v) for v in row] for row in g]

    def augment(self, task: Dict, num_variants: int) -> Tuple[List[Dict], List[Dict]]:
        if not self.valid_task(task):
            return [], []
        augmented, decs = [], []
        for i in range(num_variants):
            try:
                p = uniform(0.01, 0.05)
                t_train = [
                    {"input": self._noisify(ex["input"], p), "output": ex["output"]}
                    for ex in task.get("train", []) if self.valid_example(ex)
                ]
                if not t_train:
                    continue
                shuffle(t_train)
                t_test_in = self._noisify(task["test"][0]["input"], p)
                augmented.append({"train": t_train, "test": [{"input": t_test_in}]})
                decs.append({"type": "noise", "noise_prob": p})
            except Exception as e:
                debug_print(f"Error in noise augmentation {i}: {e}")
        return augmented, decs

    def apply_decoder(self, grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:
        return grid


class CropAugmentation(AugmentationBase):
    def __init__(self):
        super().__init__("crop", reversible=False)

    def _min_dims(self, task: Dict) -> Tuple[int, int]:
        mh, mw = 10**9, 10**9
        for ex in task.get("train", []) or []:
            if self.valid_example(ex):
                mh = min(mh, len(ex["input"]), len(ex["output"]))
                mw = min(mw, len(ex["input"][0]), len(ex["output"][0]))
        ti = task["test"][0]["input"]
        mh, mw = min(mh, len(ti)), min(mw, len(ti[0]))
        return int(mh), int(mw)

    def _crop(self, g: List[List[int]], h: int, w: int) -> Optional[List[List[int]]]:
        if len(g) < h or len(g[0]) < w:
            return None
        r0 = randint(0, len(g) - h)
        c0 = randint(0, len(g[0]) - w)
        return [row[c0:c0 + w] for row in g[r0:r0 + h]]

    def augment(self, task: Dict, num_variants: int) -> Tuple[List[Dict], List[Dict]]:
        if not self.valid_task(task):
            return [], []
        augmented, decs = [], []
        for i in range(num_variants):
            try:
                mh, mw = self._min_dims(task)
                if mh < 3 or mw < 3:
                    continue
                ch = randint(max(2, mh - 2), mh)
                cw = randint(max(2, mw - 2), mw)
                t_train = []
                for ex in task.get("train", []) or []:
                    if self.valid_example(ex):
                        ci, co = self._crop(ex["input"], ch, cw), self._crop(ex["output"], ch, cw)
                        if ci and co:
                            t_train.append({"input": ci, "output": co})
                if not t_train:
                    continue
                shuffle(t_train)
                t_test_in = self._crop(task["test"][0]["input"], ch, cw)
                if not t_test_in:
                    continue
                augmented.append({"train": t_train, "test": [{"input": t_test_in}]})
                decs.append({"type": "crop", "crop_height": ch, "crop_width": cw})
            except Exception as e:
                debug_print(f"Error in crop augmentation {i}: {e}")
        return augmented, decs

    def apply_decoder(self, grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:
        return grid


class DuplicateAugmentation(AugmentationBase):
    def __init__(self):
        super().__init__("duplicate", reversible=False)

    def augment(self, task: Dict, num_variants: int) -> Tuple[List[Dict], List[Dict]]:
        if not self.valid_task(task):
            return [], []
        augmented, decs = [], []
        for i in range(num_variants):
            try:
                train_copy = [ex.copy() for ex in task.get("train", [])]
                shuffle(train_copy)
                augmented.append({"train": train_copy, "test": [ex.copy() for ex in task.get("test", [])]})
                decs.append({"type": "duplicate", "copy_number": i + 1})
            except Exception as e:
                debug_print(f"Error in duplicate augmentation {i}: {e}")
        return augmented, decs

    def apply_decoder(self, grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:
        return grid


class MixupAugmentation(AugmentationBase):
    def __init__(self):
        super().__init__("mixup", reversible=False)
        self.other_tasks: List[Dict] = []

    def set_task_pool(self, tasks: List[Dict]):
        self.other_tasks = tasks or []

    def _mix(self, g1: List[List[int]], g2: List[List[int]]) -> Optional[List[List[int]]]:
        try:
            H = max(len(g1), len(g2))
            W = max(len(g1[0]) if g1 else 0, len(g2[0]) if g2 else 0)
            p1, p2 = _pad_to(g1, H, W), _pad_to(g2, H, W)
            return [[(a + b) % 10 for a, b in zip(r1, r2)] for r1, r2 in zip(p1, p2)]
        except Exception as e:
            debug_print(f"Error mixing grids: {e}")
            return None

    def augment(self, task: Dict, num_variants: int) -> Tuple[List[Dict], List[Dict]]:
        if not self.valid_task(task) or not self.other_tasks:
            return [], []
        augmented, decs = [], []
        for i in range(num_variants):
            try:
                # Try to select an 'other' task different from the current task (by test grid)
                other = None
                attempts = 0
                base_test = (task.get('test') or [{}])[0].get('input')
                while attempts < 10 and self.other_tasks:
                    candidate = choice(self.other_tasks)
                    other_test = (candidate.get('test') or [{}])[0].get('input')
                    if other_test != base_test:
                        other = candidate
                        break
                    attempts += 1
                if other is None:
                    other = choice(self.other_tasks)
                if not self.valid_task(other):
                    continue
                mixed_train = []
                for j, ex in enumerate(task.get("train", [])):
                    if not self.valid_example(ex) or j >= len(other.get("train", [])):
                        continue
                    oex = other["train"][j]
                    if not self.valid_example(oex):
                        continue
                    mi, mo = self._mix(ex["input"], oex["input"]), self._mix(ex["output"], oex["output"])
                    if mi and mo:
                        mixed_train.append({"input": mi, "output": mo})
                if not mixed_train:
                    continue
                shuffle(mixed_train)
                ti = self._mix(task["test"][0]["input"], other.get("test", [{}])[0].get("input", task["test"][0]["input"]))
                if not ti:
                    continue
                augmented.append({"train": mixed_train, "test": [{"input": ti}]})
                decs.append({"type": "mixup", "mix_ratio": 0.5})
            except Exception as e:
                debug_print(f"Error in mixup augmentation {i}: {e}")
        return augmented, decs

    def apply_decoder(self, grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:
        return grid


class InputOutputSwapAugmentation(AugmentationBase):
    def __init__(self, swap_probability: float = 0.5):
        super().__init__("input_output_swap", reversible=False)
        self.swap_probability = swap_probability

    def augment(self, task: Dict, num_variants: int) -> Tuple[List[Dict], List[Dict]]:
        if not self.valid_task(task):
            return [], []
        augmented, decs = [], []
        for _ in range(num_variants):
            try:
                swapped, decisions = [], []
                for ex in task.get("train", []) or []:
                    if not self.valid_example(ex):
                        continue
                    do_swap = uniform(0, 1) < self.swap_probability
                    decisions.append(do_swap)
                    if do_swap:
                        swapped.append({"input": _deepcopy_grid(ex["output"]), "output": _deepcopy_grid(ex["input"])})
                    else:
                        swapped.append({"input": _deepcopy_grid(ex["input"]), "output": _deepcopy_grid(ex["output"])})
                if not swapped:
                    continue
                shuffle(swapped)
                ti = _deepcopy_grid(task["test"][0]["input"])  # unchanged test
                augmented.append({"train": swapped, "test": [{"input": ti}]})
                decs.append({"type": "input_output_swap", "swap_probability": self.swap_probability, "swap_decisions": decisions})
            except Exception as e:
                debug_print(f"Error in input-output swap augmentation: {e}")
        return augmented, decs

    def apply_decoder(self, grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:
        return grid


# -----------------------------------------------------------------------------
# Combined (color+geom) reversible aug
# -----------------------------------------------------------------------------

class CombinedAugmentation(AugmentationBase):
    def __init__(self):
        super().__init__("geometric_color", reversible=True)
        self.geom_pairs = _GEOM_PAIRS

    def augment(self, task: Dict, num_variants: int) -> Tuple[List[Dict], List[Dict]]:
        if not self.valid_task(task):
            debug_print("  Task validation failed for combined augmentation")
            return [], []
        augmented, decs = [], []
        pairs = self.geom_pairs[:]
        shuffle(pairs)
        maps = get_colormaps(len(get_symbols(task)), max(1, num_variants))
        shuffle(maps)
        for i in range(num_variants):
            try:
                enc, dec = pairs[i % len(pairs)]
                cmap = maps[i % len(maps)]
                forward = {orig: cmap[orig] for orig in range(MAX_SYMBOLS)}
                inverse = {v: k for k, v in forward.items()}
                def color(g): return _map_grid_colors(g, forward)
                t_train = []
                for ex in task.get("train", []) or []:
                    if self.valid_example(ex):
                        t_train.append({"input": enc(color(ex["input"])), "output": enc(color(ex["output"]))})
                if not t_train:
                    continue
                shuffle(t_train)
                ti = enc(color(task["test"][0]["input"]))
                if not is_grid(ti):
                    continue
                augmented.append({"train": t_train, "test": [{"input": ti}]})
                decs.append({"type": "geometric_color", "geom_name": GEOM_FUNCTION_NAMES.get(dec, "identity"), "colmap_inv": inverse})
            except Exception as e:
                debug_print(f"Error in combined augmentation {i}: {e}")
        return augmented, decs

    def apply_decoder(self, grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:
        try:
            grid = _map_grid_colors(grid, decoder_desc.get("colmap_inv", {}))
            geom = decoder_desc.get("geom_name", "identity")
            return GEOM_FUNCTIONS.get(geom, identity)(grid)
        except Exception as e:
            debug_print(f"Error applying combined decoder: {e}")
            return [[0]]


# -----------------------------------------------------------------------------
# Combine multiple tasks into one mega-task (reversible via split + reverse)
# -----------------------------------------------------------------------------

class CombineAugmentation(AugmentationBase):
    def __init__(self):
        super().__init__("combine", reversible=True)

    # ---- Public API ----

    def augment(self, task: Dict, num_variants: int, method: str = None, num_to_combine: int = None) -> Tuple[List[Dict], List[Dict]]:
        if not self.valid_task(task):
            debug_print("  Task validation failed for combine augmentation")
            return [], []
        cfg = AUGMENTATION_CONFIG.get("combine", {})
        max_combine = cfg.get("max_tasks_to_combine", 3)
        methods = cfg.get("test_board_combination_methods", ["horizontal", "vertical", "color_separator_horizontal", "color_separator_vertical"])
        augment_train_pairs = cfg.get("augment_train_pairs", True)

        augmented, decs = [], []
        attempts = 5
        for i in range(num_variants):
            success = False
            for _ in range(attempts):
                try:
                    m = method or choice(methods)
                    k = num_to_combine or randint(2, min(max_combine, 3))
                    result = self._create_combined_task(task, k, m, augment_train_pairs)
                    if not result or result[0] is None:
                        continue
                    combined_task, original_sizes, variant_transforms = result
                    if not combined_task or not combined_task.get("test") or not original_sizes:
                        continue
                    decs.append({
                        "type": "combine",
                        "method": m,
                        "num_combined": k,
                        "original_sizes": original_sizes,
                        "separator_color": 9 if m.startswith("color_separator") else None,
                        "variant_transformations": variant_transforms,
                    })
                    augmented.append(combined_task)
                    success = True
                    break
                except Exception as e:
                    debug_print(f"Error in combine augmentation variant {i+1}: {e}")
            if not success:
                debug_print(f"  Failed to generate combine variant {i+1} after {attempts} attempts - excluding this item")
        return augmented, decs

    def apply_decoder(self, grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:
        try:
            candidates, _ = self.apply_decoder_multi_task(grid, decoder_desc)
            valid = [g for g in candidates if is_grid(g)]
            if not valid:
                return grid
            votes = Counter(str(g) for g in valid)
            best_s, _ = votes.most_common(1)[0]
            try:
                best = ast.literal_eval(best_s)
                return best if is_grid(best) else valid[0]
            except Exception:
                return valid[0]
        except Exception as e:
            debug_print(f"Error applying combine decoder with voting: {e}")
            return grid

    def apply_decoder_multi_task(self, model_output: Any, decoder_desc: Dict) -> Tuple[List[List[List[int]]], Optional[List[List[int]]]]:
        try:
            combined = model_output
            if isinstance(model_output, str):
                combined = self._parse_combined_grid_from_text(model_output, decoder_desc)
            if not combined:
                debug_print("Could not parse or obtain a valid combined grid from model output.")
                return [], None
            method = decoder_desc.get("method", "horizontal")
            sizes = decoder_desc.get("original_sizes", [])
            sep = decoder_desc.get("separator_color", 9)
            transforms = decoder_desc.get("variant_transformations", [])
            # If dimensions mismatch, attempt lenient adjustment to expected dims
            exp_h, exp_w = self._expected_dims(method, sizes)
            act_h, act_w = (len(combined), len(combined[0]) if combined else 0)
            if exp_h and exp_w and (act_h != exp_h or act_w != exp_w):
                # Adjust by padding or cropping to expected dims (best-effort salvage)
                combined = self._fit_to_dims(combined, exp_h, exp_w)
            split, ok = self._split_combined_grid(combined, method, sizes, sep)
            if not ok and method.startswith('color_separator'):
                # Fallback: ignore separators and split by expected sizes directly
                split, ok = self._fallback_split_without_separators(combined, method, sizes)
            if not ok or not split:
                return [combined], combined
            if len(split) != len(transforms):
                debug_print("Warning: Mismatch between split grids and transform info; returning raw splits.")
                return split, combined
            decoded = [self._reverse_transformation(g, t) if is_grid(g) else g for g, t in zip(split, transforms)]
            return decoded, combined
        except Exception as e:
            debug_print(f"Error applying multi-task combine decoder: {e}")
            return ([model_output] if isinstance(model_output, list) else []), None

    # ---- Internal helpers ----

    @staticmethod
    def _fit_to_dims(grid: List[List[int]], h: int, w: int) -> List[List[int]]:
        """Best-effort adjust grid to exact (h, w) via crop/pad."""
        if not grid:
            return [[0]*w for _ in range(h)]
        gh, gw = len(grid), len(grid[0])
        # Crop if too large
        g2 = [row[:min(gw, w)] for row in grid[:min(gh, h)]]
        # Pad if too small
        return _pad_to(g2, h, w)

    @staticmethod
    def _fallback_split_without_separators(grid: List[List[int]], method: str, sizes: List[Dict]) -> Tuple[List[List[List[int]]], bool]:
        """Split combined grid by expected sizes ignoring separators (lenient mode)."""
        if not grid or not sizes:
            return [], False
        H, W = len(grid), len(grid[0])
        parts: List[List[List[int]]] = []
        try:
            if method.endswith('horizontal'):  # stacked vertically
                r = 0
                for s in sizes:
                    h = int(s.get('height', 0))
                    if h <= 0:
                        return [], False
                    parts.append(grid[r:min(r+h, H)])
                    r += h
                # Pad/crop each part to its expected width using dominant color
                for i, s in enumerate(sizes):
                    w = int(s.get('width', 0))
                    parts[i] = _pad_to([row[:min(len(row), w)] for row in parts[i]], len(parts[i]), w)
            else:  # vertical side-by-side
                c = 0
                for s in sizes:
                    w = int(s.get('width', 0))
                    if w <= 0:
                        return [], False
                    seg = [row[c:min(c+w, W)] for row in grid]
                    h = int(s.get('height', 0))
                    seg = _pad_to(seg, h, len(seg[0]) if seg and seg[0] else w)
                    parts.append(seg)
                    c += w
            return parts, True
        except Exception:
            return [], False

    def _parse_combined_grid_from_text(self, text: str, decoder_desc: Dict) -> Optional[List[List[int]]]:
        try:
            # Allow letter-encoded symbols by decoding them back to digits first
            try:
                from .grid_utils import decode_symbols_in_text
                text = decode_symbols_in_text(text)
            except Exception:
                pass
            cleaned = re.sub(r"[^0-9 .]", "", text)
            parts = [p for p in cleaned.split(".")[0].strip().split(" ") if p]
            if len(parts) <= 4:
                debug_print(f"Strict parse failed: Not enough parts in output ({len(parts)} <= 4).")
                return None
            row_tokens = parts[4:]
            grid = [[int(d) for d in row] for row in row_tokens if row.isdigit()]
            if not is_grid(grid):
                debug_print("Strict parse failed: Parsed grid invalid.")
                return None
            method = decoder_desc.get("method", "horizontal")
            sizes = decoder_desc.get("original_sizes", [])
            if not sizes:
                debug_print("Strict parse failed: Decoder has no original_sizes.")
                return None
            exp_h, exp_w = self._expected_dims(method, sizes)
            act_h, act_w = (len(grid), len(grid[0]) if grid else 0)
            if (act_h, act_w) != (exp_h, exp_w):
                debug_print(f"Strict parse failed: Dimension mismatch. Expected {exp_w}x{exp_h}, got {act_w}x{act_h}.")
                return None
            return grid
        except Exception as e:
            debug_print(f"Exception in _parse_combined_grid_from_text: {e}")
            return None

    @staticmethod
    def _expected_dims(method: str, sizes: List[Dict]) -> Tuple[int, int]:
        n = len(sizes)
        if method == "horizontal":
            h = max(s.get("height", 0) for s in sizes)
            w = sum(s.get("width", 0) for s in sizes)
        elif method == "vertical":
            h = sum(s.get("height", 0) for s in sizes)
            w = max(s.get("width", 0) for s in sizes)
        elif method == "color_separator_horizontal":  # stacked vertically with separator rows
            h = sum(s.get("height", 0) for s in sizes) + (n - 1)
            w = max(s.get("width", 0) for s in sizes)
        elif method == "color_separator_vertical":  # side-by-side with separator cols
            h = max(s.get("height", 0) for s in sizes)
            w = sum(s.get("width", 0) for s in sizes) + (n - 1)
        else:  # fallback to horizontal
            h = max(s.get("height", 0) for s in sizes)
            w = sum(s.get("width", 0) for s in sizes)
        return h, w

    def _create_combined_task(self, task: Dict, num_to_combine: int, method: str, augment_train_pairs: bool = True) -> Tuple[Optional[Dict], List[Dict], List[Dict]]:
        import copy
        original_train = task.get("train", [])
        variation = choice(["train_more", "test_more", "same"])  # variety strategy
        train_k = num_to_combine if variation != "test_more" else max(2, num_to_combine - 1)
        test_k = num_to_combine if variation != "train_more" else max(2, num_to_combine - 1)

        # Build training variants
        train_variants = []
        for i in range(train_k):
            v = copy.deepcopy(task) if i == 0 else self._create_task_variant(task, i, "enhanced")
            train_variants.append(v)

        # Build test variants + transform info
        test_variants, transforms, sizes = [], [], []
        for i in range(test_k):
            if i == 0:
                v, info = copy.deepcopy(task), {"type": "original", "params": None, "variant_index": 0}
            else:
                v, info = self._create_task_variant_with_transform_info(task, i, "enhanced")
            test_variants.append(v)
            transforms.append(info)
            ti = v.get("test", [{}])[0].get("input", [])
            if ti:
                sizes.append({"width": len(ti[0]) if ti and ti[0] else 1, "height": len(ti)})

        # Build combined training pairs if requested
        combined_train: List[Dict] = []
        if augment_train_pairs and train_variants:
            # gather aligned examples across variants
            cols = [tv.get("train", []) for tv in train_variants]
            max_n = max((len(c) for c in cols), default=0)
            for idx in range(max_n):
                in_boards, out_boards = [], []
                for col in cols:
                    ex = col[idx] if idx < len(col) else (col[-1] if col else {})
                    if ex:
                        in_boards.append(ex.get("input", []))
                        out_boards.append(ex.get("output", []))
                ci, sizes_i, ok_i = self._validate_and_combine_grids(in_boards, method, 9)
                co, _, ok_o = self._validate_and_combine_grids(out_boards, method, 9)
                if ok_i and ok_o:
                    combined_train.append({"input": ci, "output": co})
        else:
            combined_train = original_train.copy() if original_train else []

        # Combine test input/output
        test_inputs = [tv.get("test", [{}])[0].get("input", []) for tv in test_variants]
        test_outputs = [tv.get("test", [{}])[0].get("output", []) for tv in test_variants if tv.get("test", [{}])[0].get("output") is not None]

        cti, sizes_checked, ok = self._validate_and_combine_grids(test_inputs, method, 9)
        if not ok:
            return None, [], []  # always return triple
        cto, _, ok_o = (None, [], False)
        if test_outputs and len(test_outputs) == len(test_inputs):
            cto, _, ok_o = self._validate_and_combine_grids(test_outputs, method, 9)
            if not ok_o:
                debug_print(f"Failed to combine test outputs for method {method}; proceeding without output")
                cto = None

        shuffle(combined_train)
        test_case = {"input": cti}
        if cto is not None:
            test_case["output"] = cto
        combined_task = {"train": combined_train, "test": [test_case]}
        return combined_task, sizes_checked, transforms

    # Transform variants (kept compatible with original)
    def _create_task_variant(self, task: Dict, variant_index: int, mode: str = "simple") -> Dict:
        import copy
        variant = copy.deepcopy(task)
        if mode == "enhanced":
            transformations = [
                ("color_shift", 1), ("color_shift", 2), ("color_shift", 3),
                ("mirror_horizontal", None), ("mirror_vertical", None), ("rotate_90", None),
                ("color_invert", None), ("color_swap", (1, 2)), ("color_swap", (0, 3)),
            ]
            if 1 <= variant_index <= len(transformations):
                t, p = transformations[variant_index - 1]
                return self._apply_transformation(variant, t, p)
        else:
            if variant_index == 1:
                return self._apply_color_shift(variant, 1)
            if variant_index == 2:
                return self._apply_color_shift(variant, 2)
        return variant

    def _create_task_variant_with_transform_info(self, task: Dict, variant_index: int, mode: str = "simple") -> Tuple[Dict, Dict]:
        v = self._create_task_variant(task, variant_index, mode)
        if mode == "enhanced" and variant_index > 0:
            transformations = [
                ("color_shift", 1), ("color_shift", 2), ("color_shift", 3),
                ("mirror_horizontal", None), ("mirror_vertical", None), ("rotate_90", None),
                ("color_invert", None), ("color_swap", (1, 2)), ("color_swap", (0, 3)),
            ]
            t, p = transformations[min(variant_index - 1, len(transformations) - 1)]
            return v, {"type": t, "params": p, "variant_index": variant_index}
        if variant_index in (1, 2):
            return v, {"type": "color_shift", "params": variant_index, "variant_index": variant_index}
        return v, {"type": "original", "params": None, "variant_index": variant_index}

    def _apply_transformation(self, task: Dict, ttype: str, param) -> Dict:
        if ttype == "color_shift":
            return self._apply_color_shift(task, param or 0)
        if ttype == "mirror_horizontal":
            return self._apply_grid_xform(task, lambda g: [row[::-1] for row in g])
        if ttype == "mirror_vertical":
            return self._apply_grid_xform(task, lambda g: g[::-1])
        if ttype == "rotate_90":
            def rot(g):
                if not g: return g
                r, c = len(g), len(g[0])
                out = [[0]*r for _ in range(c)]
                for i in range(r):
                    for j in range(c):
                        out[j][r-1-i] = g[i][j]
                return out
            return self._apply_grid_xform(task, rot)
        if ttype == "color_invert":
            return self._apply_grid_xform(task, lambda g: [[(9 - v) % 10 for v in row] for row in g])
        if ttype == "color_swap":
            a, b = param
            def swap(g):
                def f(v): return b if v == a else (a if v == b else v)
                return [[f(v) for v in row] for row in g]
            return self._apply_grid_xform(task, swap)
        return task

    def _apply_color_shift(self, task: Dict, shift: int) -> Dict:
        def s(g): return [[(v + shift) % 10 for v in row] for row in g]
        return self._apply_grid_xform(task, s)

    @staticmethod
    def _apply_grid_xform(task: Dict, fn) -> Dict:
        return _apply_to_task(task, fn)

    # Reverse individual transform for each split grid
    def _reverse_transformation(self, grid: List[List[int]], info: Dict) -> List[List[int]]:
        t = (info or {}).get("type", "original")
        p = (info or {}).get("params")
        try:
            if t == "original":
                return grid
            if t == "color_shift":
                shift = (-(p or 0)) % 10
                return [[(v + shift) % 10 for v in row] for row in grid]
            if t == "mirror_horizontal":
                return [row[::-1] for row in grid]
            if t == "mirror_vertical":
                return grid[::-1]
            if t == "rotate_90":
                # rotate 270 (3x 90)
                def rot90(g):
                    if not g: return g
                    r, c = len(g), len(g[0])
                    out = [[0]*r for _ in range(c)]
                    for i in range(r):
                        for j in range(c):
                            out[j][r-1-i] = g[i][j]
                    return out
                out = grid
                for _ in range(3):
                    out = rot90(out)
                return out
            if t == "color_invert":
                return [[(9 - v) % 10 for v in row] for row in grid]
            if t == "color_swap":
                if p and len(p) == 2:
                    a, b = p
                    def swap(v): return b if v == a else (a if v == b else v)
                    return [[swap(v) for v in row] for row in grid]
                return grid
            debug_print(f"Unknown transformation type for reversal: {t}")
            return grid
        except Exception as e:
            debug_print(f"Error reversing transformation {t}: {e}")
            return grid

    # ---- Safe combine/split primitives ----

    def _validate_and_combine_grids(self, grids: List[List[List[int]]], method: str, sep_color: int = 9) -> Tuple[List[List[int]], List[Dict], bool]:
        if not grids or len(grids) < 2:
            debug_print(f"Combine validation failed: Need >=2 grids, got {len(grids) if grids else 0}")
            return [], [], False
        valid, sizes = [], []
        for i, g in enumerate(grids):
            if not g or not isinstance(g, list) or not all(isinstance(r, list) and r for r in g):
                debug_print(f"Combine validation failed: Grid {i} invalid/empty")
                continue
            w = len(g[0])
            if not all(len(r) == w for r in g):
                debug_print(f"Combine validation failed: Grid {i} row length mismatch")
                continue
            h = len(g)
            if w > 100 or h > 100:
                debug_print(f"Combine validation failed: Grid {i} too large ({w}x{h})")
                continue
            valid.append(g)
            sizes.append({"width": w, "height": h})
        if len(valid) < 2:
            debug_print(f"Combine validation failed: Only {len(valid)} valid grids after filtering")
            return [], [], False

        # pre-limit checks
        if method == "horizontal":
            W, H = sum(s["width"] for s in sizes), max(s["height"] for s in sizes)
            if W > 200 or H > 100:
                debug_print(f"Combine validation failed: Combined horizontal too large ({W}x{H})")
                return [], [], False
        elif method == "vertical":
            W, H = max(s["width"] for s in sizes), sum(s["height"] for s in sizes)
            if W > 100 or H > 200:
                debug_print(f"Combine validation failed: Combined vertical too large ({W}x{H})")
                return [], [], False
        elif method == "color_separator_horizontal":
            W, H = max(s["width"] for s in sizes), sum(s["height"] for s in sizes) + (len(valid) - 1)
            if W > 100 or H > 200:
                debug_print(f"Combine validation failed: Combined sep-horiz too large ({W}x{H})")
                return [], [], False
        elif method == "color_separator_vertical":
            W, H = sum(s["width"] for s in sizes) + (len(valid) - 1), max(s["height"] for s in sizes)
            if W > 200 or H > 100:
                debug_print(f"Combine validation failed: Combined sep-vert too large ({W}x{H})")
                return [], [], False
        else:
            debug_print(f"Combine validation failed: Unknown method '{method}'")
            return [], [], False

        # actual combine
        if method == "horizontal":
            out = self._combine_h(valid)
        elif method == "vertical":
            out = self._combine_v(valid)
        elif method == "color_separator_horizontal":
            out = self._combine_with_sep(valid, sep_color, direction="horizontal")
        else:  # color_separator_vertical
            out = self._combine_with_sep(valid, sep_color, direction="vertical")

        if not out or not all(isinstance(r, list) and r for r in out):
            debug_print("Combine failed: Invalid combined grid structure")
            return [], [], False
        W0 = len(out[0])
        if not all(len(r) == W0 for r in out):
            debug_print("Combine failed: Combined grid has inconsistent row lengths")
            return [], [], False
        return out, sizes, True

    def _combine_h(self, grids: List[List[List[int]]]) -> List[List[int]]:
        H = max(len(g) for g in grids)
        out: List[List[int]] = []
        for r in range(H):
            row: List[int] = []
            for g in grids:
                dom = _dominant_color(g)
                if r < len(g):
                    row.extend(g[r])
                else:
                    row.extend([dom] * (len(g[0]) if g else 1))
            out.append(row)
        return out

    def _combine_v(self, grids: List[List[List[int]]]) -> List[List[int]]:
        W = max(len(g[0]) if g else 0 for g in grids)
        out: List[List[int]] = []
        for g in grids:
            dom = _dominant_color(g)
            for row in g:
                out.append(row + [dom] * (W - len(row)))
        return out

    def _combine_with_sep(self, grids: List[List[List[int]]], sep: int, direction: str) -> List[List[int]]:
        if direction == "horizontal":  # stack vertically with separator rows
            W = max(len(g[0]) if g else 0 for g in grids)
            out: List[List[int]] = []
            for i, g in enumerate(grids):
                if i > 0:
                    out.append([sep] * W)
                dom = _dominant_color(g)
                for row in g:
                    out.append(row + [dom] * (W - len(row)))
            return out
        else:  # vertical separators between side-by-side blocks
            H = max(len(g) if g else 0 for g in grids)
            out: List[List[int]] = [[ ] for _ in range(H)]
            def pad_row(row, W):
                return row + [_dominant_color([row])] * (W - len(row))
            # seed with first grid
            first = grids[0]
            dom0 = _dominant_color(first)
            W0 = len(first[0]) if first else 1
            for r in range(H):
                if r < len(first):
                    out[r] = first[r][:]
                else:
                    out[r] = [dom0] * W0
            # append others with sep
            for g in grids[1:]:
                for r in range(H):
                    out[r].append(sep)
                dom = _dominant_color(g)
                W = len(g[0]) if g else 1
                for r in range(H):
                    if r < len(g):
                        out[r].extend(g[r])
                    else:
                        out[r].extend([dom] * W)
            return out

    def _split_combined_grid(self, grid: List[List[int]], method: str, sizes: List[Dict], sep_color: int = 9) -> Tuple[List[List[List[int]]], bool]:
        if not grid or not sizes:
            debug_print("Split failed: Empty grid or missing sizes")
            return [], False
        if method == "horizontal":
            return self._split_h(grid, sizes)
        if method == "vertical":
            return self._split_v(grid, sizes)
        if method == "color_separator_horizontal":
            return self._split_sep(grid, sizes, sep_color, direction="horizontal")
        if method == "color_separator_vertical":
            return self._split_sep(grid, sizes, sep_color, direction="vertical")
        debug_print(f"Split failed: Unknown method '{method}'")
        return [], False

    def _split_h(self, grid: List[List[int]], sizes: List[Dict]) -> Tuple[List[List[List[int]]], bool]:
        parts, c = [], 0
        Wtot = len(grid[0])
        for s in sizes:
            w = s.get("width", 0)
            if w <= 0 or c + w > Wtot:
                debug_print(f"Split horizontal failed at col {c} width {w}")
                return [], False
            parts.append([row[c:c + w] for row in grid])
            c += w
        return parts, True

    def _split_v(self, grid: List[List[int]], sizes: List[Dict]) -> Tuple[List[List[List[int]]], bool]:
        parts, r = [], 0
        Htot = len(grid)
        for s in sizes:
            h = s.get("height", 0)
            if h <= 0 or r + h > Htot:
                debug_print(f"Split vertical failed at row {r} height {h}")
                return [], False
            parts.append(grid[r:r + h])
            r += h
        return parts, True

    def _split_sep(self, grid: List[List[int]], sizes: List[Dict], sep: int, direction: str) -> Tuple[List[List[List[int]]], bool]:
        if direction == "horizontal":  # stacked vertically with separator rows
            parts, r = [], 0
            for i, s in enumerate(sizes):
                if i > 0:
                    if r >= len(grid):
                        debug_print("Split sep-horiz failed: missing separator row")
                        return [], False
                    if not all(v == sep for v in grid[r]):
                        debug_print(f"Split sep-horiz warn: row {r} not all sep color {sep}")
                    r += 1
                h = s.get("height", 0)
                if h <= 0 or r + h > len(grid):
                    debug_print("Split sep-horiz failed: invalid height")
                    return [], False
                parts.append(grid[r:r + h])
                r += h
            return parts, True
        else:  # vertical separators between blocks
            parts, c = [], 0
            Wtot = len(grid[0]) if grid else 0
            for i, s in enumerate(sizes):
                if i > 0:
                    if c >= Wtot:
                        debug_print("Split sep-vert failed: missing separator col")
                        return [], False
                    for row in grid:
                        if row[c] != sep:
                            debug_print(f"Split sep-vert warn: col {c} not sep {sep}")
                            break
                    c += 1
                w = s.get("width", 0)
                if w <= 0 or c + w > Wtot:
                    debug_print("Split sep-vert failed: invalid width")
                    return [], False
                parts.append([row[c:c + w] for row in grid])
                c += w
            return parts, True


# -----------------------------------------------------------------------------
# Manager & convenience wrappers
# -----------------------------------------------------------------------------

class AugmentationManager:
    def __init__(self):
        swap_prob = AUGMENTATION_CONFIG.get("input_output_swap", {}).get("swap_probability", 0.5)
        self.augmentations: Dict[str, AugmentationBase] = {
            "geometric": GeometricAugmentation(),
            "color": ColorAugmentation(),
            "geometric_color": CombinedAugmentation(),
            "order": OrderAugmentation(),
            "noise": NoiseAugmentation(),
            "crop": CropAugmentation(),
            "duplicate": DuplicateAugmentation(),
            "mixup": MixupAugmentation(),
            "input_output_swap": InputOutputSwapAugmentation(swap_prob),
            "combine": CombineAugmentation(),
        }

    def get_augmentations_for_use_case(self, use_case: str) -> List[AugmentationBase]:
        enabled: List[AugmentationBase] = []
        for name, cfg in AUGMENTATION_CONFIG.items():
            if not cfg.get("enabled", False):
                continue
            if not cfg.get(f"use_for_{use_case}", False):
                continue
            aug = self.augmentations.get(name)
            if aug is not None:
                enabled.append(aug)
        return enabled

    @staticmethod
    def _weight_for(name: str, use_case: str) -> float:
        cfg = AUGMENTATION_CONFIG.get(name, {})
        return float(cfg.get(f"weight_{use_case}", cfg.get("weight", 1.0)))

    def set_task_pool_for_mixup(self, tasks: List[Dict]):
        aug = self.augmentations.get("mixup")
        if isinstance(aug, MixupAugmentation):
            aug.set_task_pool(tasks)

    def generate_augmentations(self, task: Dict, n: int, use_case: str, task_pool: Optional[List[Dict]] = None) -> Tuple[List[Dict], List[Dict], Dict]:
        stats = {"total_requested": n, "total_generated": 0, "successful": 0, "failed": 0, "by_type": {}}
        if task_pool:
            self.set_task_pool_for_mixup(task_pool)
        enabled = self.get_augmentations_for_use_case(use_case)
        if not enabled:
            debug_print(f"No augmentations enabled for use case: {use_case}")
            return [], [], stats
        # Improved stochastic allocation: floor + highest fractional remainder
        raw = [self._weight_for(a.name, use_case) for a in enabled]
        s = sum(raw) or 1.0
        probs = [w / s for w in raw]
        base = [int(n * p) for p in probs]
        rem = n - sum(base)
        fracs = [(i, (n * probs[i]) - base[i]) for i in range(len(enabled))]
        fracs.sort(key=lambda x: x[1], reverse=True)
        counts = base[:]
        for i in range(rem):
            counts[fracs[i % len(fracs)][0]] += 1

        all_tasks, all_decs = [], []
        for aug, k in zip(enabled, counts):
            if k <= 0:
                continue
            aug_stat = {"requested": k, "generated": 0, "failed": 0}
            try:
                cfg = AUGMENTATION_CONFIG.get(aug.name, {})
                pre_name = cfg.get('aug_before_with')
                if pre_name:
                    pre_aug = self.augmentations.get(pre_name)
                    if not pre_aug:
                        tasks, decs = aug.augment(task, k)
                    else:
                        # Generate k pre-augmentations, then apply current aug to each
                        pre_tasks, pre_decs = pre_aug.augment(task, k)
                        tasks, decs = [], []
                        for pt, pd in zip(pre_tasks, pre_decs):
                            t2, d2 = aug.augment(pt, 1)
                            if t2:
                                tasks.append(t2[0])
                                # Compose decoder chain: apply current decoder then pre decoder
                                if d2:
                                    decs.append({
                                        'type': 'chain',
                                        'sequence': [d2[0], pd]  # decode in order
                                    })
                                else:
                                    decs.append(pd)
                else:
                    tasks, decs = aug.augment(task, k)
                aug_stat["generated"] = len(tasks)
                stats["successful"] += len(tasks)
                all_tasks.extend(tasks)
                all_decs.extend(decs)
            except Exception as e:
                debug_print(f"Error in {aug.name} augmentation: {e}")
                aug_stat["failed"] = k
                stats["failed"] += k
            stats["by_type"][aug.name] = aug_stat
        stats["total_generated"] = len(all_tasks)

        paired = list(zip(all_tasks, all_decs))
        shuffle(paired)
        if paired:
            t, d = zip(*paired)
            return list(t), list(d), stats
        return [], [], stats

    def apply_decoder(self, grid: List[List[int]], desc: Dict) -> List[List[int]]:
        t = desc.get("type", "geometric")
        if t == 'chain':
            out = grid
            for sub in desc.get('sequence', []):
                out = self.apply_decoder(out, sub)
            return out
        aug = self.augmentations.get(t)
        return aug.apply_decoder(grid, desc) if aug else grid

    @staticmethod
    def _distribute(total: int, weights: List[float]) -> List[int]:
        if not weights:
            return []
        base = [int(total * w) for w in weights]
        r = total - sum(base)
        for i in range(r):
            base[i % len(base)] += 1
        return base


# Backward compatibility wrappers

def get_n_augs_flexible(task: Dict, n: int, use_case: str = "inference", task_pool: Optional[List[Dict]] = None) -> Tuple[List[Dict], List[Dict], Dict]:
    mgr = AugmentationManager()
    return mgr.generate_augmentations(task, n, use_case, task_pool)


def apply_decoder_description_flexible(grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:
    mgr = AugmentationManager()
    return mgr.apply_decoder(grid, decoder_desc)
