"""Metropolis-Hastings power sampling utilities for ARC task selection."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import random
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from .grid_utils import is_grid


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return value != 0
    text = str(value).strip().lower()
    if not text:
        return False
    return text not in {"0", "false", "no", "off", "none", "null"}


def _load_weights_file(path: str | None) -> dict[str, float]:
    if not path:
        return {}
    candidate = Path(path).expanduser()
    if not candidate.exists():
        return {}
    suffix = candidate.suffix.lower()
    try:
        if suffix in {".json", ".jsonl"}:
            with candidate.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            if isinstance(data, Mapping):
                return {str(k): float(v) for k, v in data.items() if _is_finite_number(v)}
            return {}
        if suffix in {".csv", ".tsv"}:
            import csv

            delimiter = "," if suffix == ".csv" else "\t"
            weights: dict[str, float] = {}
            with candidate.open("r", encoding="utf-8") as handle:
                reader = csv.DictReader(handle, delimiter=delimiter)
                for row in reader:
                    key = row.get("task") or row.get("task_id") or row.get("key")
                    value = row.get("weight") or row.get("score") or row.get("value")
                    if key is None or value is None:
                        continue
                    try:
                        weights[str(key).strip()] = float(value)
                    except Exception:
                        continue
            return weights
    except Exception:
        return {}
    return {}


def _is_finite_number(value: Any) -> bool:
    try:
        number = float(value)
    except Exception:
        return False
    return math.isfinite(number)


@dataclass
class PowerSamplingSettings:
    """Configuration container for the power sampler."""

    enabled: bool = False
    targets: set[str] = field(default_factory=lambda: {"ttt", "inference"})
    power: float = 1.0
    burn_in: int = 32
    min_weight: float = 1e-3
    jitter: float = 1e-6
    seed: int | None = None
    weights: dict[str, float] = field(default_factory=dict)
    boost_ids: set[str] = field(default_factory=set)
    boost_multiplier: float = 1.0
    weight_strategy: str = "auto"

    @classmethod
    def from_config(cls, config: Any) -> PowerSamplingSettings:
        if isinstance(config, cls):
            return config
        if not isinstance(config, Mapping):
            enabled = _truthy(config)
            return cls(enabled=enabled)

        cfg = dict(config)
        enabled = _truthy(cfg.get("enabled", True))
        targets_cfg = cfg.get("targets") or cfg.get("target")
        targets = {"ttt", "inference"}
        if isinstance(targets_cfg, str):
            targets = {targets_cfg.strip().lower()}
        elif isinstance(targets_cfg, Iterable):
            normalized: set[str] = set()
            for item in targets_cfg:
                text = str(item).strip().lower()
                if text:
                    normalized.add(text)
            if normalized:
                targets = normalized

        power = cfg.get("power", cfg.get("exponent", 1.0))
        try:
            power_value = float(power)
        except Exception:
            power_value = 1.0

        burn_in = cfg.get("burn_in", cfg.get("warmup", 32))
        try:
            burn_in_value = max(0, int(burn_in))
        except Exception:
            burn_in_value = 32

        min_weight = cfg.get("min_weight", cfg.get("floor", 1e-3))
        try:
            min_weight_value = float(min_weight)
        except Exception:
            min_weight_value = 1e-3

        jitter = cfg.get("jitter", 1e-6)
        try:
            jitter_value = float(jitter)
        except Exception:
            jitter_value = 1e-6

        seed_value = cfg.get("seed")
        try:
            seed_parsed = None if seed_value in {None, ""} else int(seed_value)
        except Exception:
            seed_parsed = None

        weights_map: dict[str, float] = {}
        weights_cfg = cfg.get("weights") or cfg.get("task_weights")
        if isinstance(weights_cfg, Mapping):
            for key, value in weights_cfg.items():
                if _is_finite_number(value):
                    weights_map[str(key)] = float(value)

        weights_path = cfg.get("weights_file") or cfg.get("weights_path")
        if weights_path:
            for key, value in _load_weights_file(weights_path).items():
                if key not in weights_map:
                    weights_map[key] = value

        boost_ids_cfg = cfg.get("boost_ids") or cfg.get("prioritize_tasks")
        boost_ids: set[str] = set()
        if isinstance(boost_ids_cfg, str):
            boost_ids.add(boost_ids_cfg.strip())
        elif isinstance(boost_ids_cfg, Iterable):
            for item in boost_ids_cfg:
                text = str(item).strip()
                if text:
                    boost_ids.add(text)

        boost_multiplier = cfg.get("boost_multiplier", cfg.get("boost_factor", 1.0))
        try:
            boost_multiplier_value = float(boost_multiplier)
        except Exception:
            boost_multiplier_value = 1.0

        weight_strategy = str(cfg.get("weight_strategy", "auto")).strip().lower() or "auto"

        return cls(
            enabled=enabled,
            targets={t for t in targets if t in {"ttt", "inference"}},
            power=max(power_value, 0.0),
            burn_in=burn_in_value,
            min_weight=max(min_weight_value, 0.0),
            jitter=jitter_value,
            seed=seed_parsed,
            weights=weights_map,
            boost_ids=boost_ids,
            boost_multiplier=boost_multiplier_value if boost_multiplier_value > 0 else 1.0,
            weight_strategy=weight_strategy,
        )

    def for_target(self, name: str, seed_offset: int = 0) -> PowerSamplingSettings:
        target_name = name.strip().lower()
        enabled = self.enabled and (target_name in self.targets)
        derived_seed = None
        if self.seed is not None:
            derived_seed = self.seed + int(seed_offset)
        return PowerSamplingSettings(
            enabled=enabled,
            targets={target_name} if enabled else set(),
            power=self.power,
            burn_in=self.burn_in,
            min_weight=self.min_weight,
            jitter=self.jitter,
            seed=derived_seed,
            weights=dict(self.weights),
            boost_ids=set(self.boost_ids),
            boost_multiplier=self.boost_multiplier,
            weight_strategy=self.weight_strategy,
        )

    def weight_for(self, key: str, task: Mapping[str, Any]) -> float:
        base_key = key.split("_")[0] if "_" in key else key
        if key in self.weights:
            weight = self.weights[key]
        elif base_key in self.weights:
            weight = self.weights[base_key]
        else:
            weight = estimate_task_weight(task, strategy=self.weight_strategy)
        if key in self.boost_ids or base_key in self.boost_ids:
            weight *= self.boost_multiplier
        if weight is None or not _is_finite_number(weight):
            weight = 1.0
        return max(float(weight), self.min_weight)


class PowerSampler:
    """Metropolis-Hastings sampler with power-law weighting."""

    def __init__(
        self,
        items: Sequence[Any],
        weights: Mapping[Any, float],
        *,
        power: float = 1.0,
        burn_in: int = 32,
        seed: int | None = None,
        min_weight: float = 1e-3,
        jitter: float = 1e-6,
    ):
        if not items:
            raise ValueError("PowerSampler requires at least one item.")
        self._items = list(items)
        self._weights = [max(float(weights.get(item, 0.0)), min_weight) for item in self._items]
        self._power = max(power, 0.0)
        self._min_weight = max(min_weight, 0.0)
        self._jitter = max(jitter, 0.0)
        self._target_weights = [
            max(w, self._min_weight) ** self._power if self._power not in {0.0, 1.0} else max(w, self._min_weight)
            for w in self._weights
        ]
        self._rng = random.Random(seed)
        self._burn_in = max(0, burn_in)
        self._current_index: int | None = None
        self._burned_in = False

    def _initialise_state(self) -> None:
        if self._current_index is not None:
            return
        if len(self._items) == 1:
            self._current_index = 0
            self._burned_in = True
            return
        # Draw initial index proportional to base weights for faster convergence.
        cumulative = sum(self._weights)
        if cumulative <= 0:
            self._current_index = self._rng.randrange(len(self._items))
        else:
            choice = self._rng.random() * cumulative
            running = 0.0
            for idx, weight in enumerate(self._weights):
                running += weight
                if choice <= running:
                    self._current_index = idx
                    break
            else:
                self._current_index = len(self._items) - 1
        if not self._burned_in and self._burn_in > 0:
            for _ in range(self._burn_in):
                self._step()
            self._burned_in = True

    def _step(self) -> None:
        assert self._current_index is not None
        if len(self._items) == 1:
            return
        candidate = self._rng.randrange(len(self._items))
        if candidate == self._current_index:
            return
        current_weight = self._target_weights[self._current_index]
        proposal_weight = self._target_weights[candidate]
        if proposal_weight <= 0:
            return
        if current_weight <= 0:
            accept = 1.0
        else:
            ratio = proposal_weight / current_weight
            accept = 1.0 if ratio >= 1.0 else ratio
        if self._rng.random() < accept:
            self._current_index = candidate

    def next(self) -> Any:
        self._initialise_state()
        assert self._current_index is not None
        if len(self._items) > 1:
            self._step()
            # Add a small jitter-based random walk to avoid degeneracy when weights are equal.
            if self._jitter > 0 and self._rng.random() < self._jitter:
                self._current_index = self._rng.randrange(len(self._items))
        return self._items[self._current_index]

    def sample(self, count: int) -> list[Any]:
        return [self.next() for _ in range(max(0, count))]

    def next_unique(self, count: int, *, max_attempts: int | None = None) -> list[Any]:
        if count <= 0:
            return []
        if count >= len(self._items):
            return self._ordered_unique(max(0, count))
        attempts = 0
        limit = max_attempts or (count * 10 if count > 0 else 10)
        selected: list[Any] = []
        seen: set[Any] = set()
        while len(selected) < count and attempts < limit:
            candidate = self.next()
            attempts += 1
            if candidate in seen:
                continue
            seen.add(candidate)
            selected.append(candidate)
        if len(selected) < count:
            remaining = [item for item in self._items if item not in seen]
            self._rng.shuffle(remaining)
            selected.extend(remaining[: count - len(selected)])
        return selected

    def _ordered_unique(self, minimum: int) -> list[Any]:
        seen: set[Any] = set()
        ordered: list[Any] = []
        while len(seen) < len(self._items):
            candidate = self.next()
            if candidate in seen:
                continue
            seen.add(candidate)
            ordered.append(candidate)
        if minimum > len(ordered):
            ordered.extend(self.sample(minimum - len(ordered)))
        return ordered

    def stream(self) -> Iterator[Any]:
        while True:
            yield self.next()


def estimate_task_weight(task: Mapping[str, Any], *, strategy: str = "auto") -> float:
    """Derive a positive weight for a task based on simple structural heuristics."""
    if not isinstance(task, Mapping):
        return 1.0
    train_examples = task.get("train") or []
    test_examples = task.get("test") or []

    def _iter_grids():
        for example in train_examples:
            if isinstance(example, Mapping):
                if "input" in example and is_grid(example["input"]):
                    yield example["input"]
                if "output" in example and is_grid(example["output"]):
                    yield example["output"]
        for example in test_examples:
            if isinstance(example, Mapping):
                grid = example.get("input")
                if is_grid(grid):
                    yield grid

    total_cells = 0
    palette: set[int] = set()
    max_dim = 0
    for grid in _iter_grids():
        rows = len(grid)
        cols = len(grid[0]) if grid else 0
        total_cells += rows * cols
        max_dim = max(max_dim, rows, cols)
        for row in grid:
            for value in row:
                palette.add(int(value))

    num_train = len(train_examples)
    num_test = len(test_examples)
    num_palette = max(len(palette), 1)

    # Base heuristic emphasises larger grids, richer palettes, and more examples.
    base_weight = 1.0
    base_weight += 0.02 * total_cells
    base_weight += 0.15 * num_palette
    base_weight += 0.1 * num_train
    base_weight += 0.05 * num_test
    base_weight += 0.05 * max_dim

    if strategy == "balanced":
        # Rescale to dampen the impact of very large grids.
        return math.log1p(base_weight)
    if strategy == "aggressive":
        return base_weight ** 1.25
    return base_weight


__all__ = ["PowerSampler", "PowerSamplingSettings", "estimate_task_weight"]
