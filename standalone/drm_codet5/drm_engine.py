"""Portable DRM test-time adaptation and AIRV engine.

This module is the small orchestration layer used by the single-file Kaggle
ensemble notebook.  It deliberately owns the ARC representation, augmentation
semantics, logical-batch construction, EMA, deadline handling, and candidate
aggregation.  The neural network itself is supplied by ``settings`` through a
``model_factory``/``model_builder`` callback (the notebook embeds the exact
checkpoint-compatible DRM model source and passes that callback here).

The separation is intentional: the notebook can keep the model definition
close to the checkpoint manifest while this file stays readable and auditable.
No challenge labels are accepted by this module.  A model adapter may expose
one of the following small interfaces:

* ``train_batch(batch)`` -> scalar loss, or a normal ``nn.Module`` returning a
  scalar loss / ``{"loss": tensor}``;
* ``predict(batch)``/``infer(batch)`` -> grids, token logits, or a mapping with
  ``grids``/``logits`` and optional ``scores``;
 * ``prepare_task(support_batch)`` and ``predict(batch, task=...)`` are
   accepted for adapters that expose them, but the default path constructs
   support rows for every transformed view.  That is the source evaluator's
   semantics and avoids accidentally reusing a canonical-frame support state.

The public entry point is ``run_drm``.  It returns the normal ARC submission
shape: one or two candidate grids per query, with a numeric confidence score
and vote count.  It also atomically updates ``output_dir/candidates.json``
after every completed query so a deadline or worker interruption leaves a
useful prefix.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import gc
import hashlib
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Callable, Iterable, Mapping, MutableMapping, Sequence

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - Kaggle and the test image have numpy
    raise RuntimeError("drm_engine requires numpy") from exc

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover - imported only on a GPU runtime
    raise RuntimeError("drm_engine requires PyTorch") from exc


GRID_SIZE = 30
PAD_TOKEN = 0
EOS_TOKEN = 1
COLOR_OFFSET = 2
DEFAULT_SETTINGS: dict[str, Any] = {
    "width": 2048,
    "group_size": 30,
    "steps": 3500,
    "microbatch": 8,
    "grad_accum": 4,
    "warmup": 500,
    "lr": 6e-5,
    "min_ratio": 0.1,
    "ema": 0.999,
    "airv_views": 32,
    "seed": 20260817,
    "eval_batch": 32,
    # The historical winning W2048 recipe materialized a 300-view reservoir
    # per parent before TTT.  Keep that contract explicit instead of silently
    # switching to one fresh view per update.
    "augmentation_pool": 300,
    # ``augment_train=true`` in the source dataset builder draws a fresh
    # family-consistent D4/color/translation view for every packed batch.  It
    # is independent of the optional materialized reservoir above.
    "online_augmentation": True,
    # Source ARC test serialization is top-left aligned.  Translation belongs
    # to TTT; enabling it for AIRV is an explicit recipe change.
    "airv_translate": False,
    "ttt_sampling_mode": "materialized_epochs",
    "weight_decay": 0.1,
}


class DeadlineReached(RuntimeError):
    """Raised internally when the absolute monotonic deadline is reached."""


def _now() -> float:
    return time.monotonic()


def _check_deadline(deadline: float, *, reserve: float = 0.0) -> None:
    if _now() + reserve >= float(deadline):
        raise DeadlineReached("DRM deadline reached")


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _grid(value: Any, *, name: str = "grid") -> list[list[int]]:
    """Validate and copy one ARC grid without changing its shape."""
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
        raise ValueError(f"{name} must be a non-empty rectangular grid")
    rows = [list(row) for row in value]
    width = len(rows[0])
    if width <= 0 or any(len(row) != width for row in rows):
        raise ValueError(f"{name} must be rectangular")
    output: list[list[int]] = []
    for row in rows:
        converted: list[int] = []
        for cell in row:
            if isinstance(cell, bool) or not isinstance(cell, (int, np.integer)):
                raise ValueError(f"{name} contains a non-integer cell")
            cell = int(cell)
            if not 0 <= cell <= 9:
                raise ValueError(f"{name} contains color {cell}, expected 0..9")
            converted.append(cell)
        output.append(converted)
    return output


def _validate_challenges(challenges: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(challenges, Mapping) or not challenges:
        raise ValueError("challenges must be a non-empty mapping")
    normalized: dict[str, Any] = {}
    for task_id, task in challenges.items():
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("task identifiers must be non-empty strings")
        if not isinstance(task, Mapping):
            raise ValueError(f"task {task_id!r} must be an object")
        for forbidden_key in ("solutions", "labels", "targets", "outputs"):
            if forbidden_key in task:
                raise ValueError(
                    f"challenge-only input contains forbidden task field {forbidden_key!r}"
                )
        train = task.get("train")
        test = task.get("test")
        if not isinstance(train, Sequence) or not train:
            raise ValueError(f"task {task_id!r} has no support pairs")
        if not isinstance(test, Sequence) or not test:
            raise ValueError(f"task {task_id!r} has no query rows")
        train_out: list[dict[str, list[list[int]]]] = []
        for index, pair in enumerate(train):
            if not isinstance(pair, Mapping):
                raise ValueError(f"task {task_id!r} train[{index}] is not an object")
            train_out.append(
                {
                    "input": _grid(pair.get("input"), name=f"{task_id}.train[{index}].input"),
                    "output": _grid(pair.get("output"), name=f"{task_id}.train[{index}].output"),
                }
            )
        test_out: list[dict[str, list[list[int]]]] = []
        for index, query in enumerate(test):
            if not isinstance(query, Mapping):
                raise ValueError(f"task {task_id!r} test[{index}] is not an object")
            # Deliberately discard any accidental label key.  A production
            # competition challenge must not provide one to this function.
            if "output" in query or "label" in query or "target" in query:
                raise ValueError(
                    f"challenge-only input contains a query label at {task_id}.test[{index}]"
                )
            test_out.append({"input": _grid(query.get("input"), name=f"{task_id}.test[{index}].input")})
        normalized[task_id] = {"train": train_out, "test": test_out}
    return normalized


def _dihedral(array: np.ndarray, transform_id: int) -> np.ndarray:
    """The eight D4 transforms used by the DRM data builder."""
    if transform_id == 0:
        return array.copy()
    if transform_id == 1:
        return np.rot90(array, 1).copy()
    if transform_id == 2:
        return np.rot90(array, 2).copy()
    if transform_id == 3:
        return np.rot90(array, 3).copy()
    if transform_id == 4:
        return np.fliplr(array).copy()
    if transform_id == 5:
        return np.flipud(array).copy()
    if transform_id == 6:
        return np.transpose(array).copy()
    if transform_id == 7:
        return np.fliplr(np.rot90(array, 1)).copy()
    raise ValueError(f"invalid D4 transform {transform_id}")


@dataclass(frozen=True)
class View:
    transform_id: int
    permutation: tuple[int, ...]
    row: int
    column: int
    height: int
    width: int

    def apply(self, grid: Sequence[Sequence[int]]) -> list[list[int]]:
        array = _dihedral(np.asarray(grid, dtype=np.int64), self.transform_id)
        array = np.asarray(self.permutation, dtype=np.int64)[array]
        canvas = np.full((GRID_SIZE, GRID_SIZE), -1, dtype=np.int64)
        canvas[self.row : self.row + array.shape[0], self.column : self.column + array.shape[1]] = array
        return canvas.tolist()

    def inverse(self, grid: Sequence[Sequence[int]]) -> list[list[int]]:
        raw = np.asarray(grid, dtype=np.int64)
        # AIRV predictions may be returned as a full translated canvas.  The
        # canvas uses -1 outside the transformed puzzle so that true ARC black
        # (color 0) remains distinguishable from padding.
        if raw.shape == (GRID_SIZE, GRID_SIZE) and np.any(raw == -1):
            if np.any(raw < -1) or np.any(raw > 9):
                raise ValueError("translated prediction contains an invalid raw color")
            valid = raw >= 0
            if not valid.any():
                raise ValueError("translated prediction contains no color cells")
            rows, columns = np.where(valid)
            array = raw[
                int(rows.min()) : int(rows.max()) + 1,
                int(columns.min()) : int(columns.max()) + 1,
            ]
        else:
            array = np.asarray(_grid(grid), dtype=np.int64)
        # A decoded output can have a different shape from the query input.
        # The source ARC evaluator crops the translated output first, then
        # applies the inverse color/D4 transform; using the query shape here
        # would silently truncate valid output cells.
        cropped = array
        if cropped.size == 0 or np.any(cropped < 0) or np.any(cropped > 9):
            raise ValueError("translated prediction has no valid raw color cells")
        inverse_perm = np.empty(10, dtype=np.int64)
        for source, destination in enumerate(self.permutation):
            inverse_perm[destination] = source
        cropped = inverse_perm[cropped]
        return _dihedral(cropped, _inverse_dihedral(self.transform_id)).tolist()


def _inverse_dihedral(transform_id: int) -> int:
    probes = np.arange(9, dtype=np.int64).reshape(3, 3)
    for candidate in range(8):
        if np.array_equal(_dihedral(_dihedral(probes, transform_id), candidate), probes):
            return candidate
    raise ValueError(transform_id)


def _make_view(
    rng: np.random.Generator,
    grid: Sequence[Sequence[int]],
    *,
    transform_id: int | None = None,
    translate: bool = True,
) -> View:
    array = np.asarray(_grid(grid), dtype=np.int64)
    transform_id = int(rng.integers(0, 8)) if transform_id is None else int(transform_id)
    transformed = _dihedral(array, transform_id)
    # ARC's historical color augmentation preserves black as background and
    # permutes only colors 1..9.  Permuting black would alter canvas geometry.
    colors = np.arange(1, 10, dtype=np.int64)
    permutation = tuple([0] + [int(x) for x in rng.permutation(colors)])
    if translate:
        row = int(rng.integers(0, GRID_SIZE - transformed.shape[0] + 1))
        column = int(rng.integers(0, GRID_SIZE - transformed.shape[1] + 1))
    else:
        # The serialized ARC test split is top-left aligned.  AIRV changes the
        # D4/color frame, while translation remains a TTT-only augmentation.
        row = column = 0
    return View(transform_id, permutation, row, column, int(transformed.shape[0]), int(transformed.shape[1]))


def _view_for_pair(
    frame: View,
    pair: Mapping[str, Any],
    rng: np.random.Generator | None = None,
) -> View:
    """Reuse a query view's D4/color frame with a pair-specific translation."""
    input_shape = _dihedral(
        np.asarray(pair["input"], dtype=np.int64), frame.transform_id
    ).shape
    output_shape = _dihedral(
        np.asarray(pair["output"], dtype=np.int64), frame.transform_id
    ).shape
    max_height = max(int(input_shape[0]), int(output_shape[0]))
    max_width = max(int(input_shape[1]), int(output_shape[1]))
    if rng is None:
        row = column = 0
    else:
        row = int(rng.integers(0, GRID_SIZE - max_height + 1))
        column = int(rng.integers(0, GRID_SIZE - max_width + 1))
    return View(
        frame.transform_id,
        frame.permutation,
        row,
        column,
        int(input_shape[0]),
        int(input_shape[1]),
    )


def _encode_grid(grid: Sequence[Sequence[int]], *, include_eos: bool = True) -> np.ndarray:
    array = np.asarray(_grid(grid), dtype=np.int64)
    if array.shape[0] > GRID_SIZE or array.shape[1] > GRID_SIZE:
        raise ValueError("ARC grid exceeds the 30x30 DRM canvas")
    encoded = np.full((GRID_SIZE, GRID_SIZE), PAD_TOKEN, dtype=np.int64)
    encoded[: array.shape[0], : array.shape[1]] = array + COLOR_OFFSET
    if include_eos:
        if array.shape[0] < GRID_SIZE:
            encoded[array.shape[0], : array.shape[1]] = EOS_TOKEN
        if array.shape[1] < GRID_SIZE:
            encoded[: array.shape[0], array.shape[1]] = EOS_TOKEN
    return encoded.reshape(-1)


def _encode_view_grid(grid: Sequence[Sequence[int]], view: View) -> np.ndarray:
    """Encode a translated raw canvas while preserving real color zero."""
    canvas = np.asarray(grid, dtype=np.int64)
    if canvas.shape != (GRID_SIZE, GRID_SIZE) or np.any(canvas < -1) or np.any(canvas > 9):
        raise ValueError("view canvas must be a 30x30 raw ARC canvas with -1 padding")
    encoded = np.zeros_like(canvas, dtype=np.int64)
    valid = canvas >= 0
    encoded[valid] = canvas[valid] + COLOR_OFFSET
    if not valid.any():
        raise ValueError("view canvas contains no grid cells")
    rows, columns = np.where(valid)
    row0, row1 = int(rows.min()), int(rows.max()) + 1
    column0, column1 = int(columns.min()), int(columns.max()) + 1
    if row1 < GRID_SIZE:
        encoded[row1, column0:column1] = EOS_TOKEN
    if column1 < GRID_SIZE:
        encoded[row0:row1, column1] = EOS_TOKEN
    return encoded.reshape(-1)


def _decode_tokens(tokens: Any) -> list[list[int]]:
    """Native AIRV crop: largest valid rectangle anchored at the top left."""
    array = np.asarray(tokens, dtype=np.int64).reshape(GRID_SIZE, GRID_SIZE)
    best_area, best_rows, best_columns = 0, 0, 0
    columns = GRID_SIZE
    for rows in range(1, GRID_SIZE + 1):
        for column in range(columns):
            if not COLOR_OFFSET <= array[rows - 1, column] < COLOR_OFFSET + 10:
                columns = column
                break
        if rows * columns > best_area:
            best_area, best_rows, best_columns = rows * columns, rows, columns
    return (array[:best_rows, :best_columns] - COLOR_OFFSET).tolist()


def _decode_tokens_canvas(tokens: Any) -> list[list[int]]:
    """Decode a 30x30 token canvas while retaining translation padding.

    The exact DRM decoder emits PAD=0, EOS=1, and colors 0..9 as tokens
    2..11.  Keeping the padding as -1 is necessary because AIRV must crop the
    prediction in the transformed view before applying the inverse D4/color
    transform.  A model adapter that already returns raw grids should return a
    nested grid, which bypasses this token-canvas path in ``_candidate_grids``.
    """
    array = np.asarray(tokens, dtype=np.int64).reshape(GRID_SIZE, GRID_SIZE)
    valid = (array >= COLOR_OFFSET) & (array < COLOR_OFFSET + 10)
    canvas = np.full(array.shape, -1, dtype=np.int64)
    canvas[valid] = array[valid] - COLOR_OFFSET
    return canvas.tolist()


def _tensor_batch(batch: Mapping[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    for key, value in batch.items():
        tensor = torch.as_tensor(value, device=device)
        if key in {
            "inputs",
            "labels",
            "support_inputs",
            "support_labels",
            "puzzle_identifiers",
            "base_task_identifiers",
            "elastic_recurrence_depth",
            "elastic_recurrence_train_step",
        }:
            tensor = tensor.to(torch.long)
        tensors[key] = tensor
    return tensors


def _extract_loss(value: Any) -> torch.Tensor:
    if isinstance(value, Mapping):
        for key in ("loss", "total_loss", "objective"):
            if key in value:
                value = value[key]
                break
    if not isinstance(value, torch.Tensor) or value.ndim != 0:
        raise TypeError("DRM train call must return a scalar loss tensor or a mapping containing one")
    return value


def _candidate_grids(value: Any, batch_size: int, *, translated: bool = False) -> tuple[list[list[list[int]]], list[float]]:
    scores: list[float] = [0.0] * batch_size
    logits_output = False
    if isinstance(value, Mapping):
        raw_scores = value.get("scores")
        if raw_scores is not None:
            if isinstance(raw_scores, torch.Tensor):
                raw_scores = raw_scores.detach().to(torch.float64).cpu().numpy()
            parsed_scores = [float(x) for x in np.asarray(raw_scores).reshape(-1).tolist()]
            scores = (parsed_scores + [0.0] * batch_size)[:batch_size]
        elif value.get("q_halt_logits") is not None:
            q_values = value["q_halt_logits"]
            if isinstance(q_values, torch.Tensor):
                q_values = q_values.detach().to(torch.float64).cpu().numpy()
            q_values = np.asarray(q_values, dtype=np.float64).reshape(-1)
            scores = (1.0 / (1.0 + np.exp(-q_values))).tolist()
            scores = (scores + [0.0] * batch_size)[:batch_size]
        elif value.get("q_halt_probs") is not None:
            q_values = value["q_halt_probs"]
            if isinstance(q_values, torch.Tensor):
                q_values = q_values.detach().to(torch.float64).cpu().numpy()
            scores = np.asarray(q_values, dtype=np.float64).reshape(-1).tolist()
            scores = (scores + [0.0] * batch_size)[:batch_size]
        elif value.get("q_continue_logits") is not None:
            q_values = value["q_continue_logits"]
            if isinstance(q_values, torch.Tensor):
                q_values = q_values.detach().to(torch.float64).cpu().numpy()
            q_values = np.asarray(q_values, dtype=np.float64).reshape(-1)
            scores = (1.0 - 1.0 / (1.0 + np.exp(-q_values))).tolist()
            scores = (scores + [0.0] * batch_size)[:batch_size]
        if "grids" in value:
            value = value["grids"]
        elif "predictions" in value:
            value = value["predictions"]
        elif "logits" in value:
            value = value["logits"]
            logits_output = True
    if isinstance(value, torch.Tensor):
        is_raw_canvas = value.ndim == 3 and tuple(value.shape[1:]) == (GRID_SIZE, GRID_SIZE)
        if logits_output or (value.ndim >= 3 and not is_raw_canvas):
            # Token logits: [batch, sequence, vocabulary].
            value = value.argmax(dim=-1).detach().cpu().numpy()
        else:
            value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        is_raw_canvas = value.ndim == 3 and tuple(value.shape[1:]) == (GRID_SIZE, GRID_SIZE)
        if logits_output or (value.ndim >= 3 and not is_raw_canvas):
            value = value.argmax(axis=-1)
        if value.ndim == 3 and value.shape[-1] == 1:
            value = value[..., 0]
        value = value.tolist()
    if not isinstance(value, Sequence) or len(value) != batch_size:
        raise TypeError("DRM prediction must contain one grid or token sequence per input")
    grids: list[list[list[int]]] = []
    for item in value:
        if isinstance(item, Sequence) and item and isinstance(item[0], (int, np.integer)):
            array = np.asarray(item, dtype=np.int64).reshape(-1)
            if array.size == GRID_SIZE * GRID_SIZE:
                grids.append(_decode_tokens_canvas(array) if translated else _decode_tokens(array))
            else:
                grids.append(_decode_tokens(item))
        else:
            nested = np.asarray(item, dtype=np.int64)
            if nested.shape == (GRID_SIZE, GRID_SIZE) and np.any(nested > 9):
                grids.append(_decode_tokens_canvas(nested) if translated else _decode_tokens(nested))
            else:
                grids.append(_grid(item))
    return grids, scores


class EMA:
    def __init__(self, model: nn.Module, decay: float) -> None:
        if not 0.0 <= decay < 1.0:
            raise ValueError("ema must be in [0, 1)")
        self.decay = float(decay)
        self.shadow = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for name, value in self.shadow.items():
            parameter = dict(model.named_parameters())[name]
            value.mul_(self.decay).add_(parameter.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        """Install the EMA parameters permanently before inference."""
        parameters = dict(model.named_parameters())
        for name, value in self.shadow.items():
            parameters[name].copy_(value)

    @contextmanager
    def swapped(self, model: nn.Module):
        current = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if name in self.shadow
        }
        try:
            with torch.no_grad():
                for name, value in self.shadow.items():
                    dict(model.named_parameters())[name].copy_(value)
            yield
        finally:
            with torch.no_grad():
                for name, value in current.items():
                    dict(model.named_parameters())[name].copy_(value)


def _load_model(settings: Mapping[str, Any], device: torch.device) -> nn.Module:
    """Load a checkpoint through an explicit notebook-supplied factory."""
    checkpoint = settings.get("checkpoint_path")
    if not checkpoint:
        raise ValueError("settings.checkpoint_path is required")
    checkpoint_path = Path(str(checkpoint)).expanduser()
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    factory = settings.get("model_factory") or settings.get("model_builder")
    model: Any
    if callable(factory):
        model = factory(settings, checkpoint_path, device)
    else:
        # The distributable notebook writes ``drm_model.py`` beside this
        # module.  Use that exact builder for a plain JSON config; callers may
        # still name a different explicit module.
        module_name = settings.get("model_module", "drm_model")
        try:
            module = importlib.import_module(str(module_name))
        except ModuleNotFoundError:
            if "model_module" in settings:
                raise
            module = None
        if module is not None:
            builder = getattr(module, "build_model", None) or getattr(module, "model_factory", None)
            if not callable(builder):
                raise TypeError(f"{module_name} has no build_model/model_factory")
            model = builder(settings, checkpoint_path, device)
        else:
            loaded = torch.load(checkpoint_path, map_location=device, weights_only=False)
            if isinstance(loaded, nn.Module):
                model = loaded
            else:
                raise TypeError(
                    "a state-dict checkpoint needs drm_model.build_model or "
                    "an explicit settings.model_factory"
                )
    if not isinstance(model, nn.Module):
        raise TypeError("model_factory must return torch.nn.Module")
    model.to(device)
    return model


def _call_train(model: nn.Module, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
    method = getattr(model, "train_batch", None)
    if callable(method):
        return _extract_loss(method(batch))
    value = model(batch)
    return _extract_loss(value)


def _call_predict(model: nn.Module, batch: Mapping[str, torch.Tensor], task: Any = None) -> Any:
    for method_name in ("predict_batch", "infer_batch", "predict", "infer", "generate"):
        method = getattr(model, method_name, None)
        if not callable(method):
            continue
        if task is not None:
            try:
                return method(batch, task=task)
            except TypeError:
                pass
        return method(batch)
    return model(batch)


class _PortableAdamATan2(torch.optim.Optimizer):
    """Pure-PyTorch Adam-atan2 fallback matching the fused package equation."""

    backend = "portable_torch"

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        *,
        lr: float,
        betas: tuple[float, float],
        weight_decay: float,
    ) -> None:
        if lr < 0 or weight_decay < 0 or not all(0 <= beta < 1 for beta in betas):
            raise ValueError("invalid Adam-atan2 hyperparameters")
        super().__init__(params, dict(lr=float(lr), betas=betas, weight_decay=float(weight_decay)))

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            weight_decay = float(group["weight_decay"])
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.is_sparse:
                    raise RuntimeError("Adam-atan2 does not support sparse gradients")
                state = self.state[parameter]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(parameter, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(parameter, memory_format=torch.preserve_format)
                step = int(state["step"]) + 1
                state["step"] = step
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                exp_avg.lerp_(gradient, 1.0 - beta1)
                exp_avg_sq.lerp_(gradient.square(), 1.0 - beta2)
                bias1 = 1.0 - beta1**step
                bias2_sqrt = math.sqrt(1.0 - beta2**step)
                denominator = exp_avg_sq.sqrt().div_(bias2_sqrt)
                update = torch.atan2(exp_avg, denominator)
                parameter.mul_(1.0 - lr * weight_decay)
                parameter.add_(update, alpha=-(lr / bias1))
        return loss


def _make_optimizer(model: nn.Module, settings: Mapping[str, Any], parameters: Sequence[nn.Parameter]):
    """Build Adam-atan2, using the optional fused package or exact fallback."""
    factory = settings.get("optimizer_factory")
    if callable(factory):
        return factory(parameters, settings)
    try:
        from adam_atan2 import AdamATan2  # type: ignore
        optimizer_class = AdamATan2
    except (ImportError, OSError):
        optimizer_class = _PortableAdamATan2
    return optimizer_class(
        parameters,
        lr=float(settings["lr"]),
        betas=(float(settings.get("beta1", 0.9)), float(settings.get("beta2", 0.95))),
        weight_decay=float(settings.get("weight_decay", 0.0)),
    )


def _support_records(
    challenges: Mapping[str, Any],
    tasks: Sequence[str],
    rng: np.random.Generator,
    *,
    augmentation_pool: int,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for task_id in tasks:
        task = challenges[task_id]
        identity_only = int(augmentation_pool) <= 0
        target_views = 1 if identity_only else int(augmentation_pool)
        seen_frames: set[str] = set()
        accepted_views = 0
        trials = 0
        while accepted_views < target_views and trials < 5 * target_views:
            trials += 1
            # ``augment_arc_batch`` samples one D4/color frame for a task and
            # one translation for each input/output pair.  Materialized ARC
            # pools use the same family-level frame; retaining an augmentation
            # group lets leave-one-out support rows recover that exact frame.
            transform_id = 0 if identity_only else int(rng.integers(0, 8))
            permutation = (
                tuple(range(10))
                if identity_only
                else tuple(
                    [0]
                    + [
                        int(value)
                        for value in rng.permutation(np.arange(1, 10, dtype=np.int64))
                    ]
                )
            )
            frame_key = json.dumps(
                {
                    "transform": transform_id,
                    "permutation": permutation,
                    "pairs": [
                        [pair["input"], pair["output"]]
                        for pair in task["train"]
                    ],
                },
                separators=(",", ":"),
            )
            if frame_key in seen_frames:
                continue
            seen_frames.add(frame_key)
            augmentation_id = (task_id, accepted_views)
            # ``build_arc_dataset.convert_dataset`` keeps one support pair
            # top-left aligned in every serialized family and translates the
            # remaining pairs.  AIRV's support context follows the same rule.
            no_translation_pair = (
                int(rng.integers(0, len(task["train"])))
                if task["train"]
                else 0
            )
            for pair_index, pair in enumerate(task["train"]):
                input_shape = _dihedral(np.asarray(pair["input"], dtype=np.int64), transform_id).shape
                output_shape = _dihedral(np.asarray(pair["output"], dtype=np.int64), transform_id).shape
                max_height = max(int(input_shape[0]), int(output_shape[0]))
                max_width = max(int(input_shape[1]), int(output_shape[1]))
                if pair_index == no_translation_pair:
                    row = column = 0
                else:
                    row = int(rng.integers(0, GRID_SIZE - max_height + 1))
                    column = int(rng.integers(0, GRID_SIZE - max_width + 1))
                input_view = View(
                    transform_id,
                    permutation,
                    row,
                    column,
                    int(input_shape[0]),
                    int(input_shape[1]),
                )
                records.append(
                    {
                        "task_id": task_id,
                        "pair_index": pair_index,
                        "augmentation_id": augmentation_id,
                        "view": input_view,
                        # Keep the materialized pool compact: the notebook
                        # does not need raw grids after the token canvas is
                        # built, and uint8 matches the serialized dataset.
                        "input_tokens": _encode_view_grid(
                            input_view.apply(pair["input"]), input_view
                        ).astype(np.uint8, copy=False),
                        "output_tokens": _encode_view_grid(
                            input_view.apply(pair["output"]), input_view
                        ).astype(np.uint8, copy=False),
                    }
                )
            accepted_views += 1
    return records


def _make_train_batch(
    records: Sequence[dict[str, Any]],
    indices: Sequence[int],
    challenges: Mapping[str, Any],
    task_identifiers: Mapping[str, int],
    *,
    support_max_examples: int = 8,
    records_by_augmentation: Mapping[Any, Sequence[dict[str, Any]]] | None = None,
) -> dict[str, np.ndarray]:
    for record_index, record in enumerate(records):
        record.setdefault("record_index", record_index)
    inputs = np.stack(
        [records[index]["input_tokens"] for index in indices],
        axis=0,
    )
    labels = np.stack(
        [records[index]["output_tokens"] for index in indices],
        axis=0,
    ).astype(np.int64, copy=False)
    max_support = max(1, int(support_max_examples))
    support_inputs = np.zeros((len(indices), max_support, GRID_SIZE * GRID_SIZE), dtype=np.int64)
    support_labels = np.zeros_like(support_inputs)
    support_mask = np.zeros((len(indices), max_support), dtype=bool)
    puzzle_identifiers = np.zeros(len(indices), dtype=np.int64)
    if records_by_augmentation is None:
        indexed_records: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            indexed_records[record["augmentation_id"]].append(record)
        records_by_augmentation = indexed_records
    selected_record_indices = {int(index) for index in indices}
    for row, index in enumerate(indices):
        record = records[index]
        task_id = str(record["task_id"])
        view = record["view"]
        puzzle_identifiers[row] = int(task_identifiers[task_id])
        peers = [
            peer
            for peer in records_by_augmentation[record["augmentation_id"]]
            if (
                int(peer["pair_index"]) != int(record["pair_index"])
                and int(peer.get("record_index", -1)) in selected_record_indices
            )
        ][:max_support]
        for support_index, peer in enumerate(peers):
            support_inputs[row, support_index] = peer["input_tokens"]
            support_labels[row, support_index] = peer["output_tokens"]
            support_mask[row, support_index] = True
    # ARC's loss ignores canvas padding. Keep that semantic rather than
    # training the network to emit PAD everywhere.
    label_padding_mask = labels == PAD_TOKEN
    labels = labels.copy()
    labels[label_padding_mask] = -100
    return {
        "inputs": inputs.astype(np.int64, copy=False),
        "labels": labels.astype(np.int64, copy=False),
        "label_padding_mask": label_padding_mask,
        "puzzle_identifiers": puzzle_identifiers,
        "base_task_identifiers": puzzle_identifiers.copy(),
        "support_inputs": support_inputs,
        "support_labels": support_labels,
        "support_mask": support_mask,
    }


def _fresh_online_train_batch(
    records: Sequence[dict[str, Any]],
    indices: Sequence[int],
    challenges: Mapping[str, Any],
    task_identifiers: Mapping[str, int],
    rng: np.random.Generator,
    *,
    support_max_examples: int = 8,
    optimizer_step: int | None = None,
    elastic_recurrence_depths: Sequence[int] = (),
    elastic_recurrence_schedule: Sequence[int] = (),
) -> dict[str, np.ndarray]:
    """Apply one fresh source-style augmentation to a packed logical batch.

    ``records`` supplies only the task/pair sampler.  The actual D4/color and
    pair-specific translation are redrawn for this optimizer update, matching
    ``PuzzleDataset(augment_train=True)``.  Support rows use the same task
    frame and remain leave-one-pair-out within the selected batch.
    """
    # A materialized reservoir may contain several independently serialized
    # views of one parent task.  Keep those source augmentation groups
    # separate so leave-one-out support never crosses view families.
    task_frames: dict[Any, tuple[int, tuple[int, ...], int]] = {}
    dynamic: list[dict[str, Any]] = []
    for record in (records[index] for index in indices):
        task_id = str(record["task_id"])
        source_group = record["augmentation_id"]
        frame = task_frames.get(source_group)
        if frame is None:
            transform_id = int(rng.integers(0, 8))
            permutation = tuple([0] + [int(x) for x in rng.permutation(np.arange(1, 10, dtype=np.int64))])
            frame = (transform_id, permutation, len(task_frames))
            task_frames[source_group] = frame
        transform_id, permutation, frame_index = frame
        pair_index = int(record["pair_index"])
        pair = challenges[task_id]["train"][pair_index]
        input_shape = _dihedral(np.asarray(pair["input"], dtype=np.int64), transform_id).shape
        output_shape = _dihedral(np.asarray(pair["output"], dtype=np.int64), transform_id).shape
        max_height = max(int(input_shape[0]), int(output_shape[0]))
        max_width = max(int(input_shape[1]), int(output_shape[1]))
        row = int(rng.integers(0, GRID_SIZE - max_height + 1))
        column = int(rng.integers(0, GRID_SIZE - max_width + 1))
        view = View(
            transform_id,
            permutation,
            row,
            column,
            int(input_shape[0]),
            int(input_shape[1]),
        )
        dynamic.append(
            {
                "task_id": task_id,
                "pair_index": pair_index,
                "augmentation_id": ("online", source_group),
                "view": view,
                "input_tokens": _encode_view_grid(view.apply(pair["input"]), view),
                "output_tokens": _encode_view_grid(view.apply(pair["output"]), view),
            }
        )
    dynamic_by_augmentation: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for index, record in enumerate(dynamic):
        record["record_index"] = index
        dynamic_by_augmentation[record["augmentation_id"]].append(record)
    batch = _make_train_batch(
        dynamic,
        range(len(dynamic)),
        challenges,
        task_identifiers,
        support_max_examples=support_max_examples,
        records_by_augmentation=dynamic_by_augmentation,
    )
    if optimizer_step is not None:
        if elastic_recurrence_schedule:
            schedule = tuple(int(x) for x in elastic_recurrence_schedule)
        elif elastic_recurrence_depths:
            schedule = tuple(int(x) for x in elastic_recurrence_depths)
        else:
            schedule = ()
        if schedule:
            if optimizer_step <= 0:
                raise ValueError("optimizer_step must be positive")
            depth = int(schedule[(int(optimizer_step) - 1) % len(schedule)])
            batch["elastic_recurrence_depth"] = np.full(
                len(dynamic), depth, dtype=np.int64
            )
            batch["elastic_recurrence_train_step"] = np.full(
                len(dynamic), int(optimizer_step), dtype=np.int64
            )
    return batch


def _attach_elastic_controls(
    batch: MutableMapping[str, np.ndarray],
    *,
    optimizer_step: int,
    batch_size: int,
    depths: Sequence[int] = (),
    schedule: Sequence[int] = (),
) -> None:
    """Attach the batch-coherent controls required by elastic DRM cores."""
    configured = tuple(int(x) for x in (schedule or depths))
    if not configured:
        return
    if optimizer_step <= 0:
        raise ValueError("optimizer_step must be positive")
    depth = configured[(optimizer_step - 1) % len(configured)]
    batch["elastic_recurrence_depth"] = np.full(batch_size, depth, dtype=np.int64)
    batch["elastic_recurrence_train_step"] = np.full(
        batch_size, optimizer_step, dtype=np.int64
    )


def _make_query_batch(
    views: Sequence[View],
    query: Sequence[Sequence[int]],
    task: Mapping[str, Any],
    *,
    task_identifier: int,
    mask_token_id: int,
    support_rng: np.random.Generator | None = None,
    support_max_examples: int | None = None,
) -> dict[str, np.ndarray]:
    encoded = np.stack([_encode_view_grid(view.apply(query), view) for view in views], axis=0)
    max_support = len(task["train"])
    if support_max_examples is not None:
        max_support = min(max_support, max(1, int(support_max_examples)))
    support_inputs = np.zeros((len(views), max_support, GRID_SIZE * GRID_SIZE), dtype=np.int64)
    support_labels = np.zeros_like(support_inputs)
    support_mask = np.ones((len(views), max_support), dtype=bool)
    for row, view in enumerate(views):
        no_translation_pair = (
            int(support_rng.integers(0, max_support))
            if support_rng is not None and max_support
            else 0
        )
        for pair_index, pair in enumerate(task["train"][:max_support]):
            pair_rng = (
                support_rng
                if support_rng is not None and pair_index != no_translation_pair
                else None
            )
            support_view = _view_for_pair(view, pair, pair_rng)
            support_inputs[row, pair_index] = _encode_view_grid(
                support_view.apply(pair["input"]), support_view
            )
            support_labels[row, pair_index] = _encode_view_grid(
                support_view.apply(pair["output"]), support_view
            )
    return {
        "inputs": encoded.astype(np.int64, copy=False),
        # inference_state creates an all-MASK target from this shape.  It is a
        # shape carrier only; it contains no official query output.
        "labels": np.full_like(encoded, int(mask_token_id)),
        "puzzle_identifiers": np.full(len(views), int(task_identifier), dtype=np.int64),
        "base_task_identifiers": np.full(len(views), int(task_identifier), dtype=np.int64),
        "support_inputs": support_inputs,
        "support_labels": support_labels,
        "support_mask": support_mask,
    }


def _learning_rate(step: int, steps: int, warmup: int, peak: float, minimum: float) -> float:
    if warmup > 0 and step <= warmup:
        return peak * step / warmup
    denominator = max(1, steps - warmup)
    fraction = min(1.0, max(0.0, (step - warmup) / denominator))
    return minimum + 0.5 * (peak - minimum) * (1.0 + math.cos(math.pi * fraction))


def _save_candidates(output_dir: Path, candidates: Mapping[str, Any], *, metadata: Mapping[str, Any]) -> None:
    _atomic_json(output_dir / "candidates.json", candidates)
    _atomic_json(output_dir / "run_metadata.json", metadata)


def _candidate_key(grid: Sequence[Sequence[int]]) -> str:
    return json.dumps(_grid(grid), separators=(",", ":"), sort_keys=False)


def _airv_query(
    model: nn.Module,
    task: Mapping[str, Any],
    query: Sequence[Sequence[int]],
    *,
    views: Sequence[View],
    device: torch.device,
    eval_batch: int,
    deadline: float,
    task_identifier: int,
    mask_token_id: int,
    airv_translate: bool = False,
    support_max_examples: int = 8,
) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    task_context: Any = None
    support_rng = np.random.default_rng(
        (int(task_identifier) * 1_000_003 + len(views) * 97 + len(query) * 17)
        % (2**32 - 1)
    )
    # The source evaluator encodes support pairs in every transformed AIRV
    # view.  Reusing one canonical support embedding is therefore opt-in for
    # an adapter that has explicitly proved view invariance.
    prepare = getattr(model, "prepare_task", None)
    if callable(prepare) and bool(getattr(model, "prepare_task_view_invariant", False)):
        support_inputs = np.stack([_encode_grid(pair["input"]) for pair in task["train"]], axis=0)
        support_labels = np.stack([_encode_grid(pair["output"]) for pair in task["train"]], axis=0)
        task_context = prepare(_tensor_batch({"inputs": support_inputs, "labels": support_labels}, device))
    for start in range(0, len(views), max(1, eval_batch)):
        _check_deadline(deadline)
        chunk = list(views[start : start + max(1, eval_batch)])
        with torch.inference_mode():
            raw = _call_predict(
                model,
                _tensor_batch(
                    _make_query_batch(
                        chunk,
                        query,
                        task,
                        task_identifier=task_identifier,
                        mask_token_id=mask_token_id,
                        support_rng=support_rng,
                        support_max_examples=support_max_examples,
                    ),
                    device,
                ),
                task_context,
            )
        grids, scores = _candidate_grids(raw, len(chunk), translated=airv_translate)
        for view, predicted, score in zip(chunk, grids, scores, strict=True):
            try:
                canonical = view.inverse(predicted)
            except ValueError:
                # Invalid translated token canvases are not canonical ARC
                # predictions.  Drop the view; never reinterpret it in the
                # transformed frame or inject an input-grid fallback.
                continue
            key = _candidate_key(canonical)
            item = grouped.setdefault(key, {"grid": canonical, "votes": 0, "score_sum": 0.0})
            item["votes"] += 1
            item["score_sum"] += float(score)
    ranked = sorted(
        grouped.values(),
        key=lambda item: (-int(item["votes"]), -float(item["score_sum"]), _candidate_key(item["grid"])),
    )
    if not ranked:
        raise RuntimeError("DRM prediction produced no valid candidate grids")
    while len(ranked) < 2:
        ranked.append({"grid": ranked[0]["grid"], "votes": 0, "score_sum": ranked[0]["score_sum"]})
    return [
        {
            "grid": item["grid"],
            "score": (
                float(item["score_sum"]) / max(1, int(item["votes"]))
                if math.isfinite(float(item["score_sum"]))
                else 0.0
            ),
            "votes": int(item["votes"]),
        }
        for item in ranked[:2]
    ]


def _require_setting(settings: Mapping[str, Any], name: str, default: Any = None) -> Any:
    value = settings.get(name, default)
    if value is None:
        raise ValueError(f"settings.{name} is required")
    return value


def run_drm(
    challenges: dict,
    settings: dict,
    output_dir: str,
    deadline: float,
    device: str = "cuda:0",
) -> dict[str, list[list[dict]]]:
    """Adapt a DRM checkpoint on challenge supports and return AIRV candidates.

    ``deadline`` is an absolute ``time.monotonic()`` value.  The function may
    return a partial task prefix when the deadline is reached; the persisted
    ``candidates.json`` records exactly which queries completed.  It never reads
    or accepts official query labels.
    """
    cfg = dict(DEFAULT_SETTINGS)
    cfg.update(settings or {})
    _check_deadline(deadline)
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("DRM requires a CUDA device; refusing a silent CPU fallback")
    torch_device = torch.device(device)
    challenges = _validate_challenges(challenges)
    checkpoint_path = _require_setting(cfg, "checkpoint_path")
    width = int(_require_setting(cfg, "width"))
    group_size = int(_require_setting(cfg, "group_size"))
    steps = int(_require_setting(cfg, "steps"))
    microbatch = int(_require_setting(cfg, "microbatch"))
    grad_accum = int(_require_setting(cfg, "grad_accum"))
    warmup = int(_require_setting(cfg, "warmup"))
    airv_views = int(_require_setting(cfg, "airv_views"))
    if width not in {1280, 2048}:
        raise ValueError("DRM width must be 1280 or 2048")
    if group_size <= 0 or steps <= 0 or microbatch <= 0 or grad_accum <= 0 or airv_views <= 0:
        raise ValueError("group_size, steps, microbatch, grad_accum, and airv_views must be positive")
    if warmup < 0 or warmup > steps:
        raise ValueError("warmup must be in [0, steps]")
    logical_batch = microbatch * grad_accum
    if int(cfg.get("logical_batch", logical_batch)) != logical_batch:
        raise ValueError("logical_batch must equal microbatch * grad_accum")

    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    output_root = Path(output_dir).expanduser()
    output_root.mkdir(parents=True, exist_ok=True)
    task_ids = list(challenges)
    if len(task_ids) > group_size:
        # The caller normally supplies one complete cohort.  Keeping this
        # explicit avoids silently changing the trained task group.
        raise ValueError(f"cohort has {len(task_ids)} tasks but group_size={group_size}")

    model = _load_model(cfg, torch_device)
    model.train()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("DRM model has no trainable parameters for TTT")
    optimizer = _make_optimizer(model, cfg, trainable)
    ema = EMA(model, float(cfg["ema"]))
    rng = np.random.default_rng(seed)
    augmentation_pool = int(cfg.get("augmentation_pool", 300))
    if augmentation_pool < 0:
        raise ValueError("augmentation_pool must be non-negative")
    ttt_sampling_mode = str(cfg.get("ttt_sampling_mode", "materialized_epochs"))
    if ttt_sampling_mode not in {"materialized_epochs", "online_complete_puzzles"}:
        raise ValueError("ttt_sampling_mode must be materialized_epochs or online_complete_puzzles")
    online_augmentation = bool(cfg.get("online_augmentation", True))
    if ttt_sampling_mode == "online_complete_puzzles":
        # The source online stream has one identity record per support puzzle;
        # every optimizer update then receives a fresh augmentation.
        augmentation_pool = 0
        online_augmentation = True
    records = _support_records(
        challenges,
        task_ids,
        rng,
        augmentation_pool=augmentation_pool,
    )
    records_by_augmentation: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for record_index, record in enumerate(records):
        record["record_index"] = record_index
        records_by_augmentation[record["augmentation_id"]].append(record)
    record_groups = list(records_by_augmentation.values())
    group_order = np.empty(0, dtype=np.int64)
    group_position = 0

    def sample_logical_indices(count: int) -> list[int]:
        nonlocal group_order, group_position
        selected: list[int] = []
        while len(selected) < count:
            if group_position >= group_order.size:
                group_order = rng.permutation(len(record_groups)).astype(np.int64, copy=False)
                group_position = 0
            group = record_groups[int(group_order[group_position])]
            group_position += 1
            order = rng.permutation(len(group)).tolist()
            take = min(len(group), count - len(selected))
            selected.extend(int(group[index]["record_index"]) for index in order[:take])
        return selected
    task_identifiers = {task_id: index + 1 for index, task_id in enumerate(task_ids)}
    model_config = getattr(model, "config", None)
    if model_config is None:
        core = getattr(model, "core", None)
        model_config = getattr(core, "config", None)
    mask_token_id = int(getattr(model_config, "mask_token_id", cfg.get("mask_token_id", 12)))
    if not records:
        raise ValueError("cohort has no trainable support records")

    metadata = {
        "width": width,
        "group_size": group_size,
        "task_ids": task_ids,
        "steps_requested": steps,
        "microbatch": microbatch,
        "grad_accum": grad_accum,
        "logical_batch": logical_batch,
        "warmup": warmup,
        "lr": float(cfg["lr"]),
        "min_ratio": float(cfg["min_ratio"]),
        "ema": float(cfg["ema"]),
        "airv_views": airv_views,
        "augmentation_pool": augmentation_pool,
        "ttt_sampling_mode": ttt_sampling_mode,
        "online_augmentation": online_augmentation,
        "airv_translate": bool(cfg.get("airv_translate", False)),
        "elastic_recurrence_depths": [int(x) for x in cfg.get("elastic_recurrence_depths", ())],
        "elastic_recurrence_schedule": [int(x) for x in cfg.get("elastic_recurrence_schedule", ())],
        "seed": seed,
        "checkpoint_path": str(checkpoint_path),
        "query_labels_available": False,
    }
    candidates: dict[str, list[list[dict]]] = {}
    _save_candidates(output_root, candidates, metadata=metadata)
    deadline_exc: DeadlineReached | None = None
    completed_steps = 0
    ttt_started = _now()
    ttt_last_persist = ttt_started
    if torch_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(torch_device)
    model.zero_grad(set_to_none=True)
    try:
        for step in range(1, steps + 1):
            _check_deadline(deadline, reserve=0.05)
            lr = _learning_rate(step, steps, warmup, float(cfg["lr"]), float(cfg["lr"]) * float(cfg["min_ratio"]))
            for group in optimizer.param_groups:
                group["lr"] = lr
            # Build the full logical batch first. The slices below are only a
            # memory mechanism; task sampling and augmentation see 32 rows.
            indices = sample_logical_indices(logical_batch)
            if online_augmentation:
                logical = _fresh_online_train_batch(
                    records,
                    indices,
                    challenges,
                    task_identifiers,
                    rng,
                    support_max_examples=int(cfg.get("support_max_examples", 8)),
                )
            else:
                logical = _make_train_batch(
                    records,
                    indices,
                    challenges,
                    task_identifiers,
                    support_max_examples=int(cfg.get("support_max_examples", 8)),
                    records_by_augmentation=records_by_augmentation,
                )
            _attach_elastic_controls(
                logical,
                optimizer_step=step,
                batch_size=logical_batch,
                depths=cfg.get("elastic_recurrence_depths", ()),
                schedule=cfg.get("elastic_recurrence_schedule", ()),
            )
            for accumulation_index in range(grad_accum):
                _check_deadline(deadline, reserve=0.02)
                begin = accumulation_index * microbatch
                end = begin + microbatch
                micro = {key: value[begin:end] for key, value in logical.items()}
                loss = _call_train(model, _tensor_batch(micro, torch_device)) / grad_accum
                if not bool(torch.isfinite(loss.detach()).item()):
                    raise FloatingPointError(f"non-finite DRM loss at optimizer step {step}")
                loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            ema.update(model)
            completed_steps = step
            now = _now()
            if step == 1 or step % 50 == 0 or step == steps or now - ttt_last_persist >= 30.0:
                metadata.update(
                    {
                        "completed_steps": completed_steps,
                        "ttt_complete": False,
                        "ttt_elapsed_seconds": now - ttt_started,
                        "peak_gpu_memory_bytes": (
                            int(torch.cuda.max_memory_allocated(torch_device))
                            if torch_device.type == "cuda" else 0
                        ),
                    }
                )
                _save_candidates(output_root, candidates, metadata=metadata)
                print(
                    f"[drm][ttt] step={step}/{steps} elapsed={now - ttt_started:.1f}s "
                    f"deadline_left={max(0.0, float(deadline) - now):.1f}s",
                    flush=True,
                )
                ttt_last_persist = now
    except DeadlineReached as exc:
        deadline_exc = exc

    metadata["completed_steps"] = completed_steps
    metadata["ttt_complete"] = completed_steps == steps
    metadata["ttt_elapsed_seconds"] = _now() - ttt_started
    metadata["peak_gpu_memory_bytes"] = (
        int(torch.cuda.max_memory_allocated(torch_device))
        if torch_device.type == "cuda" else 0
    )
    if completed_steps < steps:
        # A partial adaptation has no valid AIRV semantics, so return the
        # persisted empty/prefix structure with an explicit incomplete marker.
        _save_candidates(output_root, candidates, metadata=metadata)
        del optimizer, ema, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return candidates

    # Inference needs the EMA weights, but not the optimizer moments or a
    # second copy of the pre-EMA parameters.  Install EMA permanently in this
    # cohort process and release those training-only allocations before AIRV.
    ema.copy_to(model)
    ema.shadow.clear()
    del optimizer
    gc.collect()
    if torch_device.type == "cuda":
        torch.cuda.empty_cache()
    model.eval()
    airv_started = _now()
    completed_queries = 0
    total_queries = sum(len(challenges[task_id]["test"]) for task_id in task_ids)
    metadata["airv_total_queries"] = total_queries
    try:
        with ema.swapped(model):
            views_rng = np.random.default_rng(seed ^ 0xA17F)
            for task_id in task_ids:
                task = challenges[task_id]
                candidates.setdefault(task_id, [])
                for query in task["test"]:
                    _check_deadline(deadline)
                    query_grid = query["input"]
                    views: list[View] = []
                    for view_index in range(airv_views):
                        # Identity is always the first vote; the remaining views
                        # cover independent D4/color/translation draws.
                        if view_index == 0:
                            base = np.asarray(query_grid, dtype=np.int64)
                            views.append(
                                View(0, tuple(range(10)), 0, 0, int(base.shape[0]), int(base.shape[1]))
                            )
                        else:
                            views.append(
                                _make_view(
                                    views_rng,
                                    query_grid,
                                    translate=bool(cfg.get("airv_translate", False)),
                                )
                            )
                    row = _airv_query(
                        model,
                        task,
                        query_grid,
                        views=views,
                        device=torch_device,
                        eval_batch=int(cfg.get("eval_batch", logical_batch)),
                        deadline=deadline,
                        task_identifier=task_identifiers[task_id],
                        mask_token_id=mask_token_id,
                        airv_translate=bool(cfg.get("airv_translate", False)),
                        support_max_examples=int(cfg.get("support_max_examples", 8)),
                    )
                    candidates[task_id].append(row)
                    completed_queries += 1
                    metadata.update(
                        {
                            "airv_completed_queries": completed_queries,
                            "airv_elapsed_seconds": _now() - airv_started,
                            "peak_gpu_memory_bytes": (
                                int(torch.cuda.max_memory_allocated(torch_device))
                                if torch_device.type == "cuda" else 0
                            ),
                        }
                    )
                    _save_candidates(output_root, candidates, metadata=metadata)
                    print(
                        f"[drm][airv] query={completed_queries}/{total_queries} "
                        f"task={task_id} views={airv_views} "
                        f"elapsed={_now() - airv_started:.1f}s",
                        flush=True,
                    )
    except DeadlineReached:
        deadline_exc = deadline_exc or DeadlineReached("deadline reached during AIRV")
    metadata["airv_complete"] = all(len(candidates.get(task_id, [])) == len(challenges[task_id]["test"]) for task_id in task_ids)
    metadata["airv_completed_queries"] = completed_queries
    metadata["airv_elapsed_seconds"] = _now() - airv_started
    metadata["peak_gpu_memory_bytes"] = (
        int(torch.cuda.max_memory_allocated(torch_device))
        if torch_device.type == "cuda" else 0
    )
    _save_candidates(output_root, candidates, metadata=metadata)
    del ema, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return candidates


__all__ = ["DeadlineReached", "run_drm"]
