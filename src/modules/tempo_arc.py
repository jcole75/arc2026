"""Lightweight TEMPO-style test-time RL for ARC tasks.

This keeps TEMPO's ARC-relevant lesson: use verifiable leave-one-out labels to
recalibrate a critic, then use that critic to weight small test-time LoRA/SFT
updates. Reference: ``external/TEMPO/examples/ppo_trainer/tempo/run_em_qwen3_14b_aime.sh``.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
from typing import Any


try:
    from .grid_utils import grid_to_nvarc_string, is_grid
    from .tempo_arc_lora import weighted_sft_lora_update
    from .tempo_arc_math import weighted_ridge
    from .tempo_arc_parse import parse_grid_from_text
    from .transformations import GEOM_FUNCTIONS
except ImportError:  # pragma: no cover - script-style fallback
    from src.modules.grid_utils import grid_to_nvarc_string, is_grid
    from src.modules.tempo_arc_lora import weighted_sft_lora_update
    from src.modules.tempo_arc_math import weighted_ridge
    from src.modules.tempo_arc_parse import parse_grid_from_text
    from src.modules.transformations import GEOM_FUNCTIONS


Grid = list[list[int]]
ArcExample = dict[str, Any]
ArcTask = dict[str, Any]

DEFAULT_QWEN35_SMALL_MODEL = "Qwen/Qwen3.5-0.8B"
TEMPO_ARC_SCHEMA_VERSION = 1


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


@dataclass
class TempoArcConfig:
    """Runtime knobs for the lightweight ARC loop."""

    checkpoint_dir: Path = field(
        default_factory=lambda: Path(os.getenv("TEMPO_ARC_CHECKPOINT_DIR", "tempo_arc_checkpoints"))
    )
    candidate_batch_size: int = field(default_factory=lambda: _env_int("TEMPO_ARC_CANDIDATE_BATCH_SIZE", 2))
    loo_rollouts: int = field(default_factory=lambda: _env_int("TEMPO_ARC_LOO_ROLLOUTS", 4))
    test_rollouts: int = field(default_factory=lambda: _env_int("TEMPO_ARC_TEST_ROLLOUTS", 8))
    iterations: int = field(default_factory=lambda: _env_int("TEMPO_ARC_ITERATIONS", 1))
    min_seconds_for_update: float = field(default_factory=lambda: _env_float("TEMPO_ARC_MIN_SECONDS_FOR_UPDATE", 20))
    pseudo_label_threshold: float = field(default_factory=lambda: _env_float("TEMPO_ARC_PSEUDO_LABEL_THRESHOLD", 0.55))
    random_seed: int = field(default_factory=lambda: _env_int("TEMPO_ARC_SEED", 2026))
    small_model_name: str = field(
        default_factory=lambda: os.getenv("TEMPO_ARC_SMALL_MODEL", DEFAULT_QWEN35_SMALL_MODEL)
    )


@dataclass
class TempoCandidate:
    """Normalized rollout object used by the critic/ranker/checkpointer."""

    prompt_idx: int
    prompt: str
    text: str
    mode: str
    sample_idx: int
    grid: Grid | None = None
    score: float | None = None
    reward: float | None = None
    target_grid: Grid | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


class _Deadline:
    def __init__(self, seconds: float | int | None):
        self.started = time.monotonic()
        self.end = None if seconds is None else self.started + max(0.0, float(seconds))

    def expired(self) -> bool:
        return self.end is not None and time.monotonic() >= self.end

    def remaining(self) -> float:
        if self.end is None:
            return float("inf")
        return max(0.0, self.end - time.monotonic())


def _copy_grid(grid: Any) -> Grid:
    return [[int(cell) for cell in row] for row in grid]


def _grid_text(grid: Grid | None) -> str:
    return grid_to_nvarc_string(grid) if is_grid(grid) else ""


def _response_text(grid: Grid | None) -> str:
    text = _grid_text(grid)
    return f"{text}<|im_end|>" if text else "<|im_end|>"


def _task_id(task: ArcTask) -> str:
    for key in ("id", "task_id", "key", "name"):
        value = task.get(key)
        if value:
            return str(value)
    digest = hashlib.sha1(json.dumps(task, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    return digest[:12]


def _valid_train_examples(task: ArcTask) -> list[ArcExample]:
    examples = []
    for ex in task.get("train", []) or []:
        if isinstance(ex, dict) and is_grid(ex.get("input")) and is_grid(ex.get("output")):
            examples.append({"input": _copy_grid(ex["input"]), "output": _copy_grid(ex["output"])})
    return examples


def _test_inputs(task: ArcTask) -> list[Grid]:
    inputs = []
    for ex in task.get("test", []) or []:
        if isinstance(ex, dict) and is_grid(ex.get("input")):
            inputs.append(_copy_grid(ex["input"]))
    return inputs


def _fallback_grid(task: ArcTask, test_input: Grid | None = None) -> Grid:
    """Return a valid grid immediately, before any risky work starts."""

    if is_grid(test_input):
        return _copy_grid(test_input)
    tests = _test_inputs(task)
    if tests:
        return _copy_grid(tests[0])
    train = _valid_train_examples(task)
    if train:
        return _copy_grid(train[0]["output"])
    return [[0]]


def build_arc_prompt(task: ArcTask, heldout_idx: int | None = None, test_input: Grid | None = None) -> str:
    """Build a compact ARC prompt, optionally leaving out one labeled train pair."""

    train = _valid_train_examples(task)
    support = []
    for idx, ex in enumerate(train):
        if heldout_idx is not None and idx == heldout_idx:
            continue
        support.append(ex)

    if test_input is None:
        if heldout_idx is not None and 0 <= heldout_idx < len(train):
            test_input = train[heldout_idx]["input"]
        else:
            tests = _test_inputs(task)
            test_input = tests[0] if tests else None

    lines = [
        "You are solving an ARC grid transformation.",
        "Return only the missing output grid as rows of digits 0-9.",
        "Do not include prose, markdown, coordinates, or JSON unless the grid itself is JSON.",
        "",
        "# Train",
    ]
    for idx, ex in enumerate(support, start=1):
        lines.extend(
            [
                f"## Pair {idx}",
                "Input:",
                _grid_text(ex["input"]),
                "Output:",
                _grid_text(ex["output"]),
                "",
            ]
        )
    lines.extend(["# Test", "Input:", _grid_text(test_input), "Output:"])
    return "\n".join(lines).strip() + "\n"


def build_leave_one_out_dataset(task: ArcTask) -> list[dict[str, Any]]:
    """Create labeled held-out prompts from the current task's train pairs."""

    train = _valid_train_examples(task)
    rows = []
    for idx, heldout in enumerate(train):
        prompt = build_arc_prompt(task, heldout_idx=idx, test_input=heldout["input"])
        rows.append(
            {
                "prompt": prompt,
                "target_grid": _copy_grid(heldout["output"]),
                "heldout_idx": idx,
                "test_input": _copy_grid(heldout["input"]),
                "support_train": [ex for j, ex in enumerate(train) if j != idx],
                "task_id": _task_id(task),
            }
        )
    return rows


def _normalize_aug(aug: Any) -> dict[str, Any]:
    if aug is None:
        return {"geom": "identity", "color_map": None}
    if isinstance(aug, str):
        if aug.startswith("permute"):
            digits = [int(ch) for ch in aug if ch.isdigit()]
            if sorted(digits) == list(range(10)):
                return {"geom": "identity", "color_map": {i: digits[i] for i in range(10)}}
        return {"geom": aug, "color_map": None}
    if isinstance(aug, dict):
        geom = aug.get("geom") or aug.get("geom_name") or aug.get("transform") or "identity"
        cmap = aug.get("color_map") or aug.get("colmap") or aug.get("forward_colmap")
        if cmap is None and aug.get("type") == "color" and isinstance(aug.get("colmap_inv"), dict):
            cmap = {int(v): int(k) for k, v in aug["colmap_inv"].items()}
        return {"geom": str(geom), "color_map": cmap}
    return {"geom": "identity", "color_map": None}


def _map_colors(grid: Grid, color_map: Any) -> Grid:
    if not color_map:
        return _copy_grid(grid)
    cmap = {int(k): int(v) for k, v in dict(color_map).items()}
    return [[cmap.get(int(cell), int(cell)) for cell in row] for row in grid]


def augment_arc_example(example: ArcExample, aug: Any) -> ArcExample:
    """Apply a reversible geometry/color ARC augmentation to one example."""

    spec = _normalize_aug(aug)
    geom_name = spec["geom"]
    geom_fn = GEOM_FUNCTIONS.get(geom_name)
    if geom_fn is None and geom_name == "transpose":
        geom_fn = GEOM_FUNCTIONS.get("dmirror")
    if geom_fn is None:
        raise ValueError(f"Unsupported ARC augmentation geometry: {geom_name}")

    out = dict(example)
    for key in ("input", "output"):
        if is_grid(example.get(key)):
            grid = _map_colors(_copy_grid(example[key]), spec["color_map"])
            out[key] = geom_fn(grid)
            if not is_grid(out[key]):
                raise ValueError(f"Augmentation {aug!r} produced an invalid {key} grid")
    return out


def arc_reward(pred_grid: Any, target_grid: Any) -> float:
    """Return exact-match reward with a shaped partial-credit fallback."""

    if not is_grid(pred_grid) or not is_grid(target_grid):
        return 0.0
    pred = _copy_grid(pred_grid)
    target = _copy_grid(target_grid)
    if pred == target:
        return 1.0

    ph, pw = len(pred), len(pred[0])
    th, tw = len(target), len(target[0])
    common_h = min(ph, th)
    common_w = min(pw, tw)
    common = common_h * common_w
    if common <= 0:
        return 0.0

    matches = sum(1 for r in range(common_h) for c in range(common_w) if pred[r][c] == target[r][c])
    max_area = max(ph * pw, th * tw)
    overlap_acc = matches / max_area
    shape_score = 1.0 if (ph, pw) == (th, tw) else 0.5 * ((common_h / max(ph, th)) + (common_w / max(pw, tw)))
    return float(max(0.0, min(0.99, 0.15 * shape_score + 0.75 * overlap_acc)))


def _mode_name(mode: Any) -> str:
    if isinstance(mode, dict):
        return str(mode.get("name") or mode.get("mode") or "sample")
    return str(mode or "sample")


def _mode_kwargs(mode: Any) -> dict[str, Any]:
    if not isinstance(mode, dict):
        name = _mode_name(mode).lower()
        if name == "greedy":
            return {"do_sample": False, "temperature": None, "top_p": None}
        if name in {"creative", "hot"}:
            return {"do_sample": True, "temperature": 1.0, "top_p": 0.95}
        return {"do_sample": True, "temperature": 0.7, "top_p": 0.9}
    kwargs = dict(mode)
    kwargs.pop("name", None)
    kwargs.pop("mode", None)
    return kwargs


def _as_text_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        out = []
        for item in value:
            if isinstance(item, dict):
                out.append(str(item.get("text") or item.get("generated_text") or item.get("output") or ""))
            else:
                out.append(str(item))
        return out
    return [str(value)]


def _hf_generate(actor: dict[str, Any], prompt: str, samples: int, mode: Any) -> list[str]:
    import torch

    model = actor["model"]
    tokenizer = actor["tokenizer"]
    device = actor.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    max_new_tokens = int(actor.get("max_new_tokens", os.getenv("TEMPO_ARC_MAX_NEW_TOKENS", "256")))
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    encoded = {key: value.to(device) for key, value in encoded.items()}
    input_len = int(encoded["input_ids"].shape[-1])
    kwargs = _mode_kwargs(mode)
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "num_return_sequences": samples,
        "pad_token_id": getattr(tokenizer, "pad_token_id", None) or getattr(tokenizer, "eos_token_id", None),
        "eos_token_id": getattr(tokenizer, "eos_token_id", None),
        **{k: v for k, v in kwargs.items() if v is not None},
    }
    if gen_kwargs.get("num_return_sequences", 1) > 1 and not gen_kwargs.get("do_sample"):
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = gen_kwargs.get("temperature") or 0.4
    with torch.inference_mode():
        outputs = model.generate(**encoded, **gen_kwargs)
    return [tokenizer.decode(row[input_len:], skip_special_tokens=False) for row in outputs]


def _actor_generate_texts(actor: Any, prompt: str, samples: int, mode: Any) -> list[str]:
    if actor is None:
        return []
    if isinstance(actor, dict) and "model" in actor and "tokenizer" in actor:
        return _hf_generate(actor, prompt, samples, mode)

    for method_name in ("generate_texts", "complete", "predict"):
        method = getattr(actor, method_name, None)
        if method is not None:
            with suppress(TypeError):
                return _as_text_list(method(prompt, n=samples, mode=mode))
            return _as_text_list(method(prompt))

    if callable(actor):
        with suppress(TypeError):
            return _as_text_list(actor(prompt, n=samples, mode=mode))
        return _as_text_list(actor(prompt))

    generate = getattr(actor, "generate", None)
    if generate is not None:
        with suppress(TypeError):
            return _as_text_list(generate([prompt], n=samples, mode=mode))
        with suppress(TypeError):
            return _as_text_list(generate(prompt, n=samples, mode=mode))
        return _as_text_list(generate(prompt))
    return []


def _normalize_external_candidates(raw: Any, prompts: Sequence[str]) -> list[TempoCandidate]:
    rows = raw if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)) else [raw]
    out = []
    for idx, item in enumerate(rows):
        if isinstance(item, TempoCandidate):
            out.append(item)
            continue
        if isinstance(item, dict):
            prompt_idx = int(item.get("prompt_idx", item.get("prompt_index", 0)))
            text = str(item.get("text") or item.get("raw_text") or item.get("candidate") or item.get("output") or "")
            grid = item.get("grid") if is_grid(item.get("grid")) else parse_grid_from_text(text)
            out.append(
                TempoCandidate(
                    prompt_idx=prompt_idx,
                    prompt=str(item.get("prompt") or prompts[prompt_idx] if prompts else ""),
                    text=text,
                    mode=str(item.get("mode") or "external"),
                    sample_idx=int(item.get("sample_idx", idx)),
                    grid=grid,
                    score=item.get("score"),
                    reward=item.get("reward"),
                    metadata={k: v for k, v in item.items() if k not in {"prompt", "text", "grid"}},
                )
            )
        else:
            prompt_idx = min(idx, max(0, len(prompts) - 1))
            text = str(item)
            out.append(
                TempoCandidate(
                    prompt_idx=prompt_idx,
                    prompt=prompts[prompt_idx] if prompts else "",
                    text=text,
                    mode="external",
                    sample_idx=idx,
                    grid=parse_grid_from_text(text),
                )
            )
    return out


def generate_candidates(actor: Any, prompts: Sequence[str], n: int, modes: Sequence[Any]) -> list[dict[str, Any]]:
    """Generate and parse candidate completions for each prompt/mode."""

    custom = getattr(actor, "generate_candidates", None)
    if custom is not None:
        raw = custom(prompts=prompts, n=n, modes=modes)
        return [candidate.to_json() for candidate in _normalize_external_candidates(raw, prompts)]

    candidates: list[TempoCandidate] = []
    for prompt_idx, prompt in enumerate(prompts):
        for mode in modes:
            texts = _actor_generate_texts(actor, prompt, max(1, int(n)), mode)
            for sample_idx, text in enumerate(texts[: max(1, int(n))]):
                candidates.append(
                    TempoCandidate(
                        prompt_idx=prompt_idx,
                        prompt=prompt,
                        text=text,
                        mode=_mode_name(mode),
                        sample_idx=sample_idx,
                        grid=parse_grid_from_text(text),
                    )
                )
    return [candidate.to_json() for candidate in candidates]


def _feature_vector(prompt: str, candidate: Any, task_context: dict[str, Any] | None) -> list[float]:
    context = task_context or {}
    text = candidate.get("text", candidate.get("candidate", "")) if isinstance(candidate, dict) else str(candidate)
    if isinstance(candidate, dict) and is_grid(candidate.get("grid")):
        grid = candidate.get("grid")
    else:
        grid = parse_grid_from_text(text)
    train_pairs = context.get("train_pairs") or context.get("support_train") or []
    train_outputs = [ex.get("output") for ex in train_pairs if isinstance(ex, dict) and is_grid(ex.get("output"))]
    train_inputs = [ex.get("input") for ex in train_pairs if isinstance(ex, dict) and is_grid(ex.get("input"))]

    parse_ok = 1.0 if is_grid(grid) else 0.0
    if not is_grid(grid):
        return [parse_ok, 0.0, 0.0, 0.0, 0.0, min(len(text) / 500.0, 1.0), 0.0, 0.0]

    h, w = len(grid), len(grid[0])
    area = h * w
    colors = {cell for row in grid for cell in row}
    train_colors = {cell for g in [*train_inputs, *train_outputs] for row in g for cell in row}
    output_shapes = {(len(g), len(g[0])) for g in train_outputs}
    input_shapes = {(len(g), len(g[0])) for g in train_inputs}
    shape_seen = 1.0 if (h, w) in output_shapes else 0.5 if (h, w) in input_shapes else 0.0
    color_subset = len(colors & train_colors) / max(1, len(colors))
    output_area = [len(g) * len(g[0]) for g in train_outputs] or [area]
    mean_area = sum(output_area) / len(output_area)
    area_ratio = min(area, mean_area) / max(area, mean_area, 1)
    distinct_ratio = len(colors) / 10.0
    candidate_score = float(candidate.get("score") or 0.0) if isinstance(candidate, dict) else 0.0
    return [
        parse_ok,
        shape_seen,
        color_subset,
        area_ratio,
        distinct_ratio,
        min(len(text) / 500.0, 1.0),
        candidate_score,
        1.0 if "```" not in text else 0.0,
    ]


class HybridCritic:
    """Small critic-ranker calibrated on task-local verifiable rollouts."""

    def __init__(self, global_critic: Any | None = None, ridge: float = 1e-3):
        self.global_critic = global_critic
        self.ridge = float(ridge)
        self.coef_: list[float] | None = None
        self.mean_reward_: float = 0.0
        self.fit_count_: int = 0

    def fit(self, labeled_rollouts: Sequence[dict[str, Any]]) -> HybridCritic:
        rows = []
        targets = []
        weights = []
        for item in labeled_rollouts:
            target_grid = item.get("target_grid")
            pred_grid = item.get("grid") or item.get("pred_grid") or parse_grid_from_text(item.get("text", ""))
            reward = item.get("reward")
            if reward is None:
                reward = arc_reward(pred_grid, target_grid)
            rows.append(_feature_vector(str(item.get("prompt") or ""), item, item.get("task_context")))
            targets.append(float(reward))
            weights.append(float(item.get("weight", 1.0)))

        if not rows:
            return self
        self.mean_reward_ = sum(targets) / len(targets)
        self.fit_count_ += len(rows)
        self.coef_ = weighted_ridge(rows, targets, weights, self.ridge)

        fit = getattr(self.global_critic, "fit", None)
        if fit is not None:
            with suppress(Exception):
                fit(labeled_rollouts)
        return self

    def score(self, prompt: str, candidate: Any, task_context: dict[str, Any] | None) -> float:
        target_grid = (task_context or {}).get("target_grid")
        grid = candidate.get("grid") if isinstance(candidate, dict) else None
        if is_grid(target_grid):
            return arc_reward(grid if is_grid(grid) else parse_grid_from_text(candidate), target_grid)

        features = _feature_vector(prompt, candidate, task_context)
        heuristic = 0.35 * features[0] + 0.2 * features[1] + 0.2 * features[2] + 0.15 * features[3] + 0.1 * features[7]
        local = self.mean_reward_
        if self.coef_ is not None:
            local = self.coef_[0] + sum(coef * value for coef, value in zip(self.coef_[1:], features, strict=False))
        scores = [heuristic, local]

        external_score = getattr(self.global_critic, "score", None)
        if external_score is not None:
            with suppress(Exception):
                scores.append(float(external_score(prompt, candidate, task_context)))
        return float(max(0.0, min(1.0, sum(scores) / len(scores))))


def rank_final_candidates(
    candidates: Sequence[Any],
    critic: HybridCritic,
    train_pairs: Sequence[ArcExample],
) -> list[dict[str, Any]]:
    """Deduplicate, score, and rank final ARC candidates."""

    by_grid: dict[str, dict[str, Any]] = {}
    context = {"train_pairs": list(train_pairs)}
    for item in candidates:
        data = item if isinstance(item, dict) else {"text": str(item)}
        grid = data.get("grid") if is_grid(data.get("grid")) else parse_grid_from_text(data.get("text", ""))
        if not is_grid(grid):
            continue
        key = json.dumps(grid, separators=(",", ":"))
        entry = by_grid.setdefault(
            key,
            {
                "grid": _copy_grid(grid),
                "texts": [],
                "count": 0,
                "critic_score": 0.0,
                "score": 0.0,
                "metadata": [],
            },
        )
        entry["count"] += 1
        entry["texts"].append(data.get("text", ""))
        entry["metadata"].append(data.get("metadata", {}))
        entry["critic_score"] = max(entry["critic_score"], critic.score(str(data.get("prompt", "")), data, context))

    ranked = []
    total = max(1, sum(entry["count"] for entry in by_grid.values()))
    for entry in by_grid.values():
        vote_bonus = math.log1p(entry["count"]) / math.log1p(total)
        entry["score"] = float(max(0.0, min(1.0, 0.85 * entry["critic_score"] + 0.15 * vote_bonus)))
        ranked.append(entry)
    return sorted(ranked, key=lambda row: (row["score"], row["count"]), reverse=True)


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        os.replace(tmp_name, path)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(tmp_name)


def _checkpoint_payload(task: ArcTask, candidates: Sequence[dict[str, Any]], label: str) -> dict[str, Any]:
    return {
        "schema_version": TEMPO_ARC_SCHEMA_VERSION,
        "label": label,
        "task_id": _task_id(task),
        "written_at": time.time(),
        "candidates": list(candidates),
    }


def _save_best(
    task_dir: Path,
    task: ArcTask,
    attempts: Sequence[Grid],
    ranked: Sequence[dict[str, Any]] | None = None,
) -> None:
    valid_attempts = [grid for grid in attempts if is_grid(grid)]
    while len(valid_attempts) < 2:
        valid_attempts.append(valid_attempts[0] if valid_attempts else _fallback_grid(task))
    payload = {
        "schema_version": TEMPO_ARC_SCHEMA_VERSION,
        "task_id": _task_id(task),
        "attempt_1": valid_attempts[0],
        "attempt_2": valid_attempts[1],
        "ranked": list(ranked or [])[:10],
    }
    _atomic_json(task_dir / "best_prediction.json", payload)
    _atomic_json(
        task_dir / "submission.json",
        {_task_id(task): [{"attempt_1": valid_attempts[0], "attempt_2": valid_attempts[1]}]},
    )


def _generate_batches(
    actor: Any,
    prompts: Sequence[str],
    n: int,
    modes: Sequence[Any],
    *,
    task: ArcTask,
    task_dir: Path,
    label: str,
    deadline: _Deadline,
    batch_size: int,
) -> list[dict[str, Any]]:
    all_candidates: list[dict[str, Any]] = []
    batch_size = max(1, int(batch_size))
    for start in range(0, len(prompts), batch_size):
        if deadline.expired():
            break
        prompt_batch = prompts[start : start + batch_size]
        batch = generate_candidates(actor, prompt_batch, n=n, modes=modes)
        for item in batch:
            item["prompt_idx"] = int(item.get("prompt_idx", 0)) + start
        all_candidates.extend(batch)
        _atomic_json(task_dir / f"{label}_candidates.json", _checkpoint_payload(task, all_candidates, label))
    return all_candidates


def _labeled_from_loo(
    candidates: Sequence[dict[str, Any]],
    loo_rows: Sequence[dict[str, Any]],
    task: ArcTask,
) -> list[dict[str, Any]]:
    labeled = []
    train_pairs = _valid_train_examples(task)
    for item in candidates:
        idx = int(item.get("prompt_idx", 0))
        if not (0 <= idx < len(loo_rows)):
            continue
        row = loo_rows[idx]
        grid = item.get("grid") if is_grid(item.get("grid")) else parse_grid_from_text(item.get("text", ""))
        reward = arc_reward(grid, row["target_grid"])
        labeled.append(
            {
                **item,
                "grid": grid,
                "target_grid": row["target_grid"],
                "reward": reward,
                "task_context": {"train_pairs": train_pairs, "target_grid": row["target_grid"]},
            }
        )
    for row in loo_rows:
        labeled.append(
            {
                "prompt": row["prompt"],
                "text": _response_text(row["target_grid"]),
                "grid": row["target_grid"],
                "target_grid": row["target_grid"],
                "reward": 1.0,
                "weight": 1.0,
                "task_context": {"train_pairs": train_pairs, "target_grid": row["target_grid"]},
            }
        )
    return labeled


def _weighted_examples_from_ranked(
    ranked: Sequence[dict[str, Any]],
    test_prompt: str,
    loo_rows: Sequence[dict[str, Any]],
    threshold: float,
) -> list[dict[str, Any]]:
    examples = [
        {"prompt": row["prompt"], "target_grid": row["target_grid"], "weight": 1.0, "source": "loo_gold"}
        for row in loo_rows
    ]
    for row in ranked:
        score = float(row.get("score", 0.0))
        if score >= threshold and is_grid(row.get("grid")):
            examples.append(
                {"prompt": test_prompt, "target_grid": row["grid"], "weight": score, "source": "critic_test"}
            )
    return examples


def tempo_arc_solve_task(
    task: ArcTask,
    global_actor: Any,
    global_critic: Any | None,
    time_budget: float | int | None,
) -> dict[str, Any]:
    """Solve one ARC task with a lightweight TEMPO loop and robust checkpoints."""

    cfg = TempoArcConfig()
    random.seed(cfg.random_seed)
    deadline = _Deadline(time_budget)
    task_dir = cfg.checkpoint_dir / _task_id(task)
    train_pairs = _valid_train_examples(task)
    first_test = _test_inputs(task)[0] if _test_inputs(task) else None
    fallback = _fallback_grid(task, first_test)
    _save_best(task_dir, task, [fallback, fallback], ranked=[])

    critic = HybridCritic(global_critic)
    all_test_candidates: list[dict[str, Any]] = []
    ranked: list[dict[str, Any]] = []
    error: str | None = None

    try:
        loo_rows = build_leave_one_out_dataset(task)
        test_prompt = build_arc_prompt(task, test_input=first_test)
        modes: list[Any] = [
            {"name": "greedy", "do_sample": False},
            {"name": "sample", "do_sample": True, "temperature": 0.7, "top_p": 0.9},
        ]

        for iteration in range(max(1, cfg.iterations)):
            if deadline.expired():
                break
            loo_candidates = _generate_batches(
                global_actor,
                [row["prompt"] for row in loo_rows],
                cfg.loo_rollouts,
                modes,
                task=task,
                task_dir=task_dir,
                label=f"iter_{iteration}_loo",
                deadline=deadline,
                batch_size=cfg.candidate_batch_size,
            )
            labeled = _labeled_from_loo(loo_candidates, loo_rows, task)
            critic.fit(labeled)

            if deadline.expired():
                break
            batch_candidates = _generate_batches(
                global_actor,
                [test_prompt],
                cfg.test_rollouts,
                modes,
                task=task,
                task_dir=task_dir,
                label=f"iter_{iteration}_test",
                deadline=deadline,
                batch_size=1,
            )
            all_test_candidates.extend(batch_candidates)
            ranked = rank_final_candidates(all_test_candidates, critic, train_pairs)
            attempts = [row["grid"] for row in ranked[:2]] or [fallback, fallback]
            _save_best(task_dir, task, attempts, ranked=ranked)

            if deadline.remaining() < cfg.min_seconds_for_update:
                continue
            weighted_examples = _weighted_examples_from_ranked(
                ranked,
                test_prompt,
                loo_rows,
                cfg.pseudo_label_threshold,
            )
            weighted_sft_lora_update(global_actor, weighted_examples)
    except Exception as exc:  # pragma: no cover - defensive checkpoint path
        error = f"{type(exc).__name__}: {exc}"
        _atomic_json(task_dir / "error.json", {"task_id": _task_id(task), "error": error, "written_at": time.time()})

    attempts = [row["grid"] for row in ranked[:2] if is_grid(row.get("grid"))] if ranked else [fallback, fallback]
    while len(attempts) < 2:
        attempts.append(attempts[0] if attempts else fallback)
    _save_best(task_dir, task, attempts, ranked=ranked)
    return {
        "task_id": _task_id(task),
        "attempts": attempts[:2],
        "best_grid": attempts[0],
        "ranked": ranked,
        "checkpoint_dir": str(task_dir),
        "timed_out": deadline.expired(),
        "error": error,
        "small_model_name": cfg.small_model_name,
        "submission_entry": {"attempt_1": attempts[0], "attempt_2": attempts[1]},
    }
