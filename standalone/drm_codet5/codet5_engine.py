"""Small, self-contained CodeT5-large test-time-training engine.

This file is intentionally independent of the research repository.  It contains
the ARC prompt/augmentation code needed by the Kaggle ensemble and the minimum
Hugging Face training/inference loop.  The public entry point is
``run_codet5``.  It keeps model weights in memory and only writes resumable
candidate JSON under ``output_dir``.

The implementation follows the selected path of the frozen CodeT5 run used for
the competition experiments: legacy ARC prompts, leave-one-out TTT, the
reversible geometric-color views selected by its one-slot weighted allocator,
AdamW, focal token loss, BF16 CUDA training, and two beam outputs per AIRV
view.  Other augmentation modes are declared by the native configuration but
are not selected by this frozen workload; the evidence and rationale are
recorded in the notebook provenance.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


Grid = list[list[int]]
Task = dict[str, Any]


# ---------------------------------------------------------------------------
# Label-safe ARC utilities (no test output is ever read by these functions).
# ---------------------------------------------------------------------------


def _valid_grid(grid: Any) -> bool:
    if not isinstance(grid, list) or not grid or not all(isinstance(row, list) for row in grid):
        return False
    width = len(grid[0])
    if width <= 0 or width > 30 or len(grid) > 30:
        return False
    return all(len(row) == width and all(type(x) is int and 0 <= x < 10 for x in row) for row in grid)


def _copy_grid(grid: Grid) -> Grid:
    return [list(row) for row in grid]


def _grid_string(grid: Grid) -> str:
    return " ".join("".join(str(int(v)) for v in row) for row in grid)


def _output_prefix(grid: Grid) -> str:
    colors: list[int] = []
    for row in grid:
        for value in row:
            if value not in colors:
                colors.append(value)
    h, w = len(grid), len(grid[0])
    return f"{h * w + h - 1} {h} {w} {''.join(str(v) for v in colors)} "


def _legacy_prompt(task: Task) -> str:
    """Match ``src.modules.grid_utils.makeprompt(..., 'legacy')``."""
    prompt = "solve: train"
    train = task.get("train", [])
    if not isinstance(train, list):
        train = []
    count = 0
    for idx, example in enumerate(train):
        if not isinstance(example, dict):
            continue
        inp, out = example.get("input"), example.get("output")
        if not (_valid_grid(inp) and _valid_grid(out)):
            continue
        count += 1
        prompt += f" input{idx + 1} {_grid_string(inp)}"
        prompt += f" output{idx + 1} {_output_prefix(out)}{_grid_string(out)}."
    if count == 0:
        prompt += " [no_valid_train_examples]"
    prompt += " test"
    tests = task.get("test", [])
    if isinstance(tests, list) and tests and isinstance(tests[0], dict):
        inp = tests[0].get("input")
        if _valid_grid(inp):
            prompt += f" tinput1 {_grid_string(inp)} toutput1 "
        else:
            prompt += " tinput1 [invalid_grid] toutput1 "
    else:
        prompt += " tinput1 [no_test_data] toutput1 "
    return prompt


def _target_text(grid: Grid) -> str:
    return f" {_output_prefix(grid)}{_grid_string(grid)}."


def _rotate90(grid: Grid) -> Grid:
    return [list(row) for row in zip(*grid[::-1])]


def _transform(grid: Grid, op: int, color_map: list[int]) -> Grid:
    """Apply one of the eight D4 views followed by a color permutation."""
    g = _copy_grid(grid)
    # Native _GEOM_ENCODERS order: identity, rot90, rot180, rot270,
    # hmirror (top/bottom), vmirror (left/right), dmirror, cmirror.
    if op == 1:
        g = _rotate90(g)
    elif op == 2:
        g = _rotate90(_rotate90(g))
    elif op == 3:
        g = _rotate90(_rotate90(_rotate90(g)))
    elif op == 4:
        g = g[::-1]
    elif op == 5:
        g = [row[::-1] for row in g]
    elif op == 6:
        g = [list(row) for row in zip(*g)]
    elif op == 7:
        # Counter-diagonal mirror (the eighth distinct D4 element).
        g = [list(row) for row in zip(*(row[::-1] for row in g[::-1]))]
    return [[int(color_map[v]) for v in row] for row in g]


def _inverse_transform(grid: Grid, op: int, color_map: list[int]) -> Grid:
    inv = [0] * 10
    for source, target in enumerate(color_map):
        inv[target] = source
    g = [[int(inv[v]) for v in row] for row in grid]
    # Inverses of the operations above.
    if op == 1:
        g = _rotate90(_rotate90(_rotate90(g)))
    elif op == 2:
        g = _rotate90(_rotate90(g))
    elif op == 3:
        g = _rotate90(g)
    elif op == 4:
        g = g[::-1]
    elif op == 5:
        g = [row[::-1] for row in g]
    elif op == 6:
        g = [list(row) for row in zip(*g)]
    elif op == 7:
        # Counter-diagonal reflection is self-inverse.
        g = [list(row) for row in zip(*(row[::-1] for row in g[::-1]))]
    return g


def _view_seed(task_key: str, index: int, seed: int) -> int:
    raw = f"{seed}:{task_key}:{index}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


def _view(task: Task, task_key: str, index: int, seed: int, *, loo: int | None = None) -> tuple[Task, dict[str, Any]]:
    rng = random.Random(_view_seed(task_key, index, seed))
    op = index % 8
    # A full permutation preserves the zero/background convention used by the
    # original geometric_color augmenter.  It also avoids learning a fixed
    # identity for colors while keeping the decoder exact.
    color_map = list(range(10))
    rng.shuffle(color_map)
    train = []
    source_train = list(task.get("train", []) or [])
    for ex_idx, ex in enumerate(source_train):
        if loo is not None and ex_idx == loo:
            continue
        if not isinstance(ex, dict) or not (_valid_grid(ex.get("input")) and _valid_grid(ex.get("output"))):
            continue
        train.append({"input": _transform(ex["input"], op, color_map), "output": _transform(ex["output"], op, color_map)})
    rng.shuffle(train)
    tests = []
    for ex in list(task.get("test", []) or []):
        if isinstance(ex, dict) and _valid_grid(ex.get("input")):
            tests.append({"input": _transform(ex["input"], op, color_map)})
    transformed = {"train": train, "test": tests}
    return transformed, {"op": op, "color_map": color_map, "view": index}


def _task_keys(challenges: dict[str, Task]) -> list[str]:
    return [str(k) for k, task in challenges.items() if isinstance(task, dict) and isinstance(task.get("train"), list)]


def _make_ttt_items(
    challenges: dict[str, Task],
    keys: list[str],
    count: int,
    seed: int,
    deadline: float,
) -> list[dict[str, Any]]:
    """Build leave-one-out items without touching test labels."""
    if count <= 0 or not keys:
        return []
    items: list[dict[str, Any]] = []
    cursor = 0
    # Round-robin task and support-example selection gives every challenge
    # coverage while retaining the exact requested global count when possible.
    while len(items) < count and time.monotonic() < deadline:
        key = keys[cursor % len(keys)]
        task = challenges[key]
        valid = [
            (source_idx, ex)
            for source_idx, ex in enumerate(task.get("train", []) or [])
            if isinstance(ex, dict) and _valid_grid(ex.get("input")) and _valid_grid(ex.get("output"))
        ]
        cursor += 1
        if not valid:
            continue
        held_pos = (cursor // max(1, len(keys))) % len(valid)
        held_idx, held = valid[held_pos]
        view_idx = len(items)
        augmented, desc = _view(task, key, view_idx, seed, loo=held_idx)
        # The held example must receive the same view as the support pairs.
        held_input = _transform(held["input"], desc["op"], desc["color_map"])
        held_output = _transform(held["output"], desc["op"], desc["color_map"])
        augmented["test"] = [{"input": held_input}]
        items.append({
            "prompt": _legacy_prompt(augmented),
            "target": _target_text(held_output),
            "task_key": key,
            "view": desc,
        })
    return items


def _make_inference_views(
    challenges: dict[str, Task],
    keys: list[str],
    count: int,
    seed: int,
    deadline: float,
) -> list[dict[str, Any]]:
    query_refs = [(key, idx, ex) for key in keys for idx, ex in enumerate(challenges[key].get("test", []) or []) if isinstance(ex, dict) and _valid_grid(ex.get("input"))]
    if not query_refs or count <= 0:
        return []
    per, rem = divmod(count, len(query_refs))
    views: list[dict[str, Any]] = []
    for ref_idx, (key, query_idx, query) in enumerate(query_refs):
        n = per + (1 if ref_idx < rem else 0)
        base = challenges[key]
        for local_idx in range(n):
            if time.monotonic() >= deadline:
                return views
            view_idx = ref_idx * max(1, per + 1) + local_idx
            transformed, desc = _view(base, key, view_idx, seed + 7919, loo=None)
            transformed["test"] = [{"input": _transform(query["input"], desc["op"], desc["color_map"])}]
            views.append({"task_key": key, "query_index": query_idx, "prompt": _legacy_prompt(transformed), "view": desc})
    return views


def _filter_items_to_context(
    items: list[dict[str, Any]],
    prompt_tokenizer: Any,
    target_tokenizer: Any | None,
    settings: dict[str, Any],
    *,
    include_target: bool,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Mirror native early token filtering instead of silently truncating rows."""
    max_input = int(settings.get("max_input", 2100))
    max_target = int(settings.get("max_target", 1000))
    kept: list[dict[str, Any]] = []
    stats = {"generated": len(items), "kept": 0, "filtered_prompt": 0, "filtered_target": 0}
    for item in items:
        try:
            prompt_count = len(prompt_tokenizer.encode(str(item.get("prompt", "")), add_special_tokens=True))
        except Exception:
            prompt_count = max_input
        if prompt_count > max_input:
            stats["filtered_prompt"] += 1
            continue
        if include_target:
            try:
                target_count = len(target_tokenizer.encode(str(item.get("target", "")), add_special_tokens=True))
            except Exception:
                target_count = max_target
            if target_count > max_target:
                stats["filtered_target"] += 1
                continue
        kept.append(item)
    stats["kept"] = len(kept)
    return kept, stats


def parse_grid(text: str) -> Grid | None:
    """Parse CodeT5 legacy output while rejecting malformed/non-ARC grids."""
    if text is None:
        return None
    raw = str(text)
    for sentinel in ("<pad>", "<|im_end|>", "<|endoftext|>", "</s>"):
        raw = raw.replace(sentinel, " ")
    raw = raw.replace("\\n", "\n")
    cleaned = re.sub(r"[^0-9 .\n]", "", raw).replace("\n", " ")
    parts = [part for part in cleaned.split(".", 1)[0].split() if part]
    if len(parts) > 4:
        try:
            header_size, header_h, header_w = (int(parts[0]), int(parts[1]), int(parts[2]))
        except ValueError:
            header_size = header_h = header_w = -1
        rows = [[int(ch) for ch in row] for row in parts[4:] if row.isdigit()]
        if header_h > 0 and header_w > 0 and header_h <= 30 and header_w <= 30:
            expected_size = header_h * header_w + header_h - 1
            if header_size != expected_size or len(rows) != header_h or any(len(row) != header_w for row in rows):
                return None
        if _valid_grid(rows):
            return rows
    # Some checkpoints emit only compact rows without the four legacy header
    # fields.  Parsing tokens instead of treating every line as a row avoids
    # mistaking a ``height width`` preamble for an extra grid row.
    compact = [p for p in parts if p.isdigit()]
    if len(compact) >= 2:
        rows = [[int(ch) for ch in row] for row in compact]
        if _valid_grid(rows):
            return rows
    return None


def _atomic_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def _cuda_memory(device: str) -> dict[str, int]:
    """Return cheap allocator counters, or an empty mapping off CUDA."""
    try:
        import torch  # type: ignore

        if not str(device).startswith("cuda") or not torch.cuda.is_available():
            return {}
        index = torch.device(device).index
        if index is None:
            index = torch.cuda.current_device()
        return {
            "allocated_bytes": int(torch.cuda.memory_allocated(index)),
            "reserved_bytes": int(torch.cuda.memory_reserved(index)),
            "max_allocated_bytes": int(torch.cuda.max_memory_allocated(index)),
            "max_reserved_bytes": int(torch.cuda.max_memory_reserved(index)),
        }
    except Exception:
        return {}


def _planned_optimizer_steps(item_count: int, settings: dict[str, Any]) -> int:
    if item_count <= 0:
        return 0
    grad_accum = max(1, int(settings.get("grad_accum", 16)))
    epochs = max(1, int(settings.get("epochs", 1)))
    return math.ceil(item_count / grad_accum) * epochs


def _load_tokenizer(model_path: str, kwargs: dict[str, Any]):
    """Load the bundled tokenizer across Transformers 4.x/5.x variants."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast  # type: ignore

    try:
        return AutoTokenizer.from_pretrained(model_path, **kwargs)
    except Exception as auto_error:
        tokenizer_file = Path(model_path) / "tokenizer.json"
        if not tokenizer_file.is_file():
            raise RuntimeError(f"Could not load CodeT5 tokenizer: {auto_error}") from auto_error
        # The competition bundle contains a fast BPE tokenizer.json but no
        # sentencepiece model.  AutoTokenizer may still select the T5 slow
        # class from tokenizer_config.json; instantiate the serialized fast
        # backend explicitly in that case.
        fallback = {k: v for k, v in kwargs.items() if k != "sp_model_kwargs"}
        fallback["tokenizer_file"] = str(tokenizer_file)
        try:
            return PreTrainedTokenizerFast.from_pretrained(model_path, **fallback)
        except Exception as fast_error:
            raise RuntimeError(f"Could not load CodeT5 fast tokenizer: {fast_error}") from auto_error


def _load_untied_config(model_path: str):
    """Preserve the serialized head contract across T5 config migrations."""
    from transformers import AutoConfig

    raw = json.loads((Path(model_path) / "config.json").read_text())
    if raw.get("tie_word_embeddings") is not False:
        raise RuntimeError("CodeT5 checkpoint must explicitly declare tie_word_embeddings=false")
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    # Transformers 5 T5Config consumes the old setting for output scaling and
    # then resets tie_word_embeddings=True. Restore the checkpoint's explicit
    # setting before model construction, retaining its distinct trained head.
    config.tie_word_embeddings = False
    if hasattr(config, "scale_decoder_outputs"):
        config.scale_decoder_outputs = False
    return config


def _load_model(model_path: str, device: str, settings: dict[str, Any]):
    import torch  # type: ignore
    from transformers import AutoModelForSeq2SeqLM  # type: ignore

    if not torch.cuda.is_available():
        raise RuntimeError("CodeT5 engine requires CUDA; refusing silent CPU fallback")
    if not str(device).startswith("cuda"):
        raise ValueError(f"CodeT5 engine requires a CUDA device, got {device!r}")
    # Load the tokenizer with sampling when the tokenizer implementation
    # supports SentencePiece/BPE dropout.  A deterministic label tokenizer is
    # always loaded separately.
    tok_kwargs = {"local_files_only": True, "trust_remote_code": False}
    train_kwargs = dict(tok_kwargs)
    train_kwargs["sp_model_kwargs"] = {"enable_sampling": True, "alpha": float(settings.get("train_tokenizer_dropout", 0.2))}
    tokenizer = _load_tokenizer(model_path, train_kwargs)
    label_tokenizer = _load_tokenizer(model_path, tok_kwargs)
    infer_kwargs = dict(tok_kwargs)
    infer_kwargs["sp_model_kwargs"] = {
        "enable_sampling": True,
        "alpha": float(settings.get("inference_tokenizer_dropout", 0.1)),
    }
    inference_tokenizer = _load_tokenizer(model_path, infer_kwargs)
    for tok, rate in (
        (tokenizer, float(settings.get("train_tokenizer_dropout", 0.2))),
        (inference_tokenizer, float(settings.get("inference_tokenizer_dropout", 0.1))),
    ):
        # CodeT5 uses a Hugging Face BPE tokenizer.  Recent fast tokenizers
        # expose the dropout knob through the backend model; older versions
        # accept sp_model_kwargs above but have no mutable backend attribute.
        backend = getattr(tok, "backend_tokenizer", None)
        bpe_model = getattr(backend, "model", None)
        if bpe_model is not None and hasattr(bpe_model, "dropout"):
            bpe_model.dropout = max(0.0, rate)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    if label_tokenizer.pad_token_id is None:
        label_tokenizer.pad_token = label_tokenizer.eos_token or label_tokenizer.unk_token

    # Keep FP32 master parameters and use BF16 autocast, matching the native
    # Trainer path.  Loading the weights directly as BF16 would change AdamW's
    # optimizer state and can silently alter the run.
    # The custom competition checkpoint has an untied config and separate
    # ``shared.weight`` and ``lm_head.weight`` tensors.  Check the config before
    # construction so a different or stale checkpoint cannot silently retie
    # the head just because a Transformers version changed its defaults.
    config = _load_untied_config(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_path,
        config=config,
        local_files_only=True,
    )
    lm_head = getattr(model, "lm_head", None)
    shared = getattr(model, "shared", None)
    if lm_head is None or shared is None or not hasattr(lm_head, "weight") or not hasattr(shared, "weight"):
        raise RuntimeError("CodeT5 checkpoint lacks the required shared embedding or lm_head")
    if lm_head.weight.data_ptr() == shared.weight.data_ptr():
        raise RuntimeError("CodeT5 lm_head aliases shared embedding despite untied requirement")
    if torch.equal(lm_head.weight.detach(), shared.weight.detach()):
        raise RuntimeError("CodeT5 lm_head and shared embedding are equal despite untied requirement")
    # Match the native loader's embedding repair while preserving the distinct
    # lm_head: both T5 encoder/decoder input tables must point at shared.
    for embedding in (
        getattr(getattr(model, "encoder", None), "embed_tokens", None),
        getattr(getattr(model, "decoder", None), "embed_tokens", None),
    ):
        if embedding is not None and hasattr(embedding, "weight") and embedding.weight.data_ptr() != shared.weight.data_ptr():
            embedding.weight = shared.weight
    model.config.tie_word_embeddings = False
    model.config.use_cache = False
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except Exception:
        try:
            model.gradient_checkpointing_enable()
        except Exception:
            pass
    model.to(device)
    model.train()
    return model, tokenizer, label_tokenizer, inference_tokenizer


def _encode_training(tokenizer: Any, label_tokenizer: Any, item: dict[str, Any], settings: dict[str, Any], device: str):
    import torch  # type: ignore
    max_in = int(settings.get("max_input", 2100))
    max_target = int(settings.get("max_target", 1000))
    source = tokenizer(item["prompt"], max_length=max_in, truncation=True, padding=False, return_tensors="pt")
    target = label_tokenizer(item["target"], max_length=max_target, truncation=True, padding=False, return_tensors="pt")
    labels = target["input_ids"]
    labels[labels == int(label_tokenizer.pad_token_id)] = -100
    return {"input_ids": source["input_ids"].to(device), "attention_mask": source["attention_mask"].to(device), "labels": labels.to(device)}


def _adamw_groups(model: Any, weight_decay: float) -> list[dict[str, Any]]:
    """Match Trainer's decay split without importing the repository."""
    decay: list[Any] = []
    no_decay: list[Any] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        lower = str(name).lower()
        is_norm = any(token in lower for token in ("layernorm", "layer_norm", ".norm", "norm."))
        if parameter.ndim < 2 or lower.endswith(".bias") or is_norm:
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    groups: list[dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay)})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def _focal_loss(
    logits: Any,
    labels: Any,
    label_tokenizer: Any,
    settings: dict[str, Any],
) -> Any:
    """Standalone equivalent of native ``compute_seq2seq_loss`` focal path."""
    import torch  # type: ignore

    valid = labels.ne(-100)
    log_probs = torch.log_softmax(logits, dim=-1)
    labels_clamped = labels.clamp(min=0)
    log_pt = log_probs.gather(-1, labels_clamped.unsqueeze(-1)).squeeze(-1)
    pt = log_pt.exp().clamp(min=1e-8, max=1.0)
    gamma = float(settings.get("focal_gamma", 2.0))
    weighted = -(1.0 - pt).pow(gamma) * log_pt * float(settings.get("focal_alpha", 0.2))
    eos_id = getattr(label_tokenizer, "eos_token_id", None)
    token_weights = valid.to(weighted.dtype)
    if eos_id is not None:
        token_weights = torch.where(
            labels.eq(int(eos_id)),
            token_weights * float(settings.get("eos_weight", 1.2)),
            token_weights,
        )
    weighted = weighted * token_weights
    if bool(valid.any()):
        return weighted.sum() / token_weights.sum().clamp(min=1.0)
    return logits.sum() * 0.0


def _train_model(model: Any, tokenizer: Any, label_tokenizer: Any, items: list[dict[str, Any]], settings: dict[str, Any], deadline: float, device: str) -> dict[str, Any]:
    import torch  # type: ignore
    if not items:
        raise RuntimeError("CodeT5 retained zero prompt-only TTT items; refusing untrained inference")
    model.train()
    lr = float(settings.get("lr", 2e-5))
    weight_decay = float(settings.get("weight_decay", 0.03))
    grad_accum = max(1, int(settings.get("grad_accum", 16)))
    epochs = max(1, int(settings.get("epochs", 1)))
    optimizer = torch.optim.AdamW(_adamw_groups(model, weight_decay), lr=lr)
    steps_per_epoch = math.ceil(len(items) / grad_accum)
    total_steps = max(1, steps_per_epoch * epochs)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: max(0.0, 1.0 - float(step) / float(max(1, total_steps))),
    )
    optimizer.zero_grad(set_to_none=True)
    updates = 0
    seen = 0
    interrupted = False
    use_amp = bool(settings.get("bf16", True))
    log_every = max(0, int(settings.get("logging_steps", 10) or 0))
    for epoch in range(epochs):
        order = list(range(len(items)))
        random.Random(int(settings.get("seed", 0)) + epoch).shuffle(order)
        pos = 0
        while pos < len(order):
            window = order[pos : pos + grad_accum]
            window_size = len(window)
            for idx in window:
                if time.monotonic() >= deadline:
                    interrupted = True
                    break
                batch = _encode_training(tokenizer, label_tokenizer, items[idx], settings, device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out = model(**batch)
                    logits = out.logits.float()
                    labels = batch["labels"]
                    loss = _focal_loss(logits, labels, label_tokenizer, settings)
                    loss = loss / window_size
                    if not torch.isfinite(loss).all():
                        raise FloatingPointError("Non-finite CodeT5 loss before backward")
                loss.backward()
                seen += 1
            if interrupted:
                break
            try:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    float(settings.get("max_grad_norm", 1.0)),
                    error_if_nonfinite=True,
                )
            except TypeError:  # Older supported torch versions lack the kwarg.
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(settings.get("max_grad_norm", 1.0)))
            if not torch.isfinite(torch.as_tensor(grad_norm)).all():
                raise FloatingPointError("Non-finite CodeT5 gradient norm before optimizer step")
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1
            if log_every and (updates % log_every == 0 or updates == total_steps):
                current_lr = float(optimizer.param_groups[0]["lr"])
                print(
                    f"[CodeT5] optimizer_step={updates}/{total_steps} "
                    f"items={seen}/{len(items)} lr={current_lr:.6g}",
                    flush=True,
                )
            pos += window_size
        if interrupted:
            break
    return {"items": seen, "optimizer_steps": updates, "planned_optimizer_steps": total_steps, "interrupted": interrupted}


def _generate_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    settings: dict[str, Any],
    device: str,
) -> list[list[tuple[str, float]]]:
    """Generate grouped beam results for a prompt batch in one model call."""
    import torch  # type: ignore

    if not prompts:
        return []
    max_in = int(settings.get("max_input", 2100))
    max_gen = int(settings.get("max_generation", settings.get("gen", 1000)))
    beams = max(1, int(settings.get("beams", 2)))
    model.eval()
    # Training disables KV caching for checkpointing.  Re-enable it for the
    # autoregressive AIRV pass, where it is both correct and materially faster.
    if hasattr(model, "config"):
        model.config.use_cache = True
    encoded = tokenizer(prompts, max_length=max_in, truncation=True, padding=True, return_tensors="pt")
    encoded = {k: v.to(device) for k, v in encoded.items()}
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bool(settings.get("bf16", True))):
        generated = model.generate(
            **encoded,
            max_new_tokens=max_gen,
            num_beams=beams,
            num_return_sequences=beams,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )
    seqs = generated.sequences
    scores = getattr(generated, "sequences_scores", None)
    result: list[list[tuple[str, float]]] = [[] for _ in prompts]
    for prompt_index in range(len(prompts)):
        for rank in range(beams):
            flat_index = prompt_index * beams + rank
            if flat_index >= len(seqs):
                continue
            seq = seqs[flat_index]
            text = tokenizer.decode(seq, skip_special_tokens=False)
            score = (
                float(scores[flat_index].detach().cpu())
                if scores is not None and flat_index < len(scores)
                else float(-rank)
            )
            if math.isfinite(score):
                result[prompt_index].append((text, score))
    return result


def _generate(model: Any, tokenizer: Any, prompt: str, settings: dict[str, Any], device: str) -> list[tuple[str, float]]:
    """Single-prompt compatibility wrapper around the batched generator."""
    batches = _generate_batch(model, tokenizer, [prompt], settings, device)
    return batches[0] if batches else []


def run_codet5(
    challenges: dict[str, Task],
    settings: dict[str, Any],
    output_dir: str,
    deadline: float,
    device: str = "cuda:0",
) -> dict[str, list[list[dict[str, Any]]]]:
    """Train CodeT5 on prompt-only support pairs and return per-query candidates.

    ``deadline`` is an absolute ``time.monotonic()`` value.  Every expensive
    phase checks it, and partial candidate state is atomically persisted after
    each query so the parent notebook can use a clean partial result at the
    Kaggle deadline.
    """
    if deadline <= time.monotonic():
        return {str(k): [[] for _ in list(v.get("test", []) or [])] for k, v in challenges.items() if isinstance(v, dict)}
    if not isinstance(challenges, dict):
        raise TypeError("challenges must be a task-keyed mapping")
    model_path = str(settings.get("model_path") or "")
    if not model_path:
        raise ValueError("settings.model_path is required")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    candidate_path = out_dir / "candidates.json"
    metadata_path = out_dir / "run_metadata.json"
    started = time.monotonic()
    seed = int(settings.get("seed", 0))
    if int(settings.get("microbatch", 1)) != 1:
        raise ValueError("standalone CodeT5 engine supports the frozen microbatch=1 contract only")
    random.seed(seed)
    try:
        import torch  # type: ignore

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
    try:
        import numpy as np  # type: ignore

        np.random.seed(seed)
    except Exception:
        pass
    keys = _task_keys(challenges)
    result: dict[str, list[list[dict[str, Any]]]] = {
        key: [[] for _ in list(challenges[key].get("test", []) or [])] for key in keys
    }
    # Make an empty durable result before model loading so a loader failure is
    # distinguishable from a worker that never started.
    _atomic_json(candidate_path, result)
    model, tokenizer, label_tokenizer, inference_tokenizer = _load_model(model_path, device, settings)
    model_memory = _cuda_memory(device)
    try:
        import torch  # type: ignore

        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(torch.device(device))
    except Exception:
        pass
    ttt_raw = _make_ttt_items(challenges, keys, int(settings.get("ttt_items", 11250)), seed, deadline)
    ttt_items, ttt_filter = _filter_items_to_context(
        ttt_raw, tokenizer, label_tokenizer, settings, include_target=True
    )
    planned_steps = _planned_optimizer_steps(len(ttt_items), settings)
    _atomic_json(metadata_path, {
        "phase": "pre_ttt_training",
        "model_path": model_path,
        "keys": keys,
        "ttt_items_generated": len(ttt_raw),
        "ttt_items_retained": len(ttt_items),
        "ttt_filter": ttt_filter,
        "planned_optimizer_steps": planned_steps,
        "started_monotonic": float(started),
        "elapsed_seconds": float(time.monotonic() - started),
        "model_loaded_memory": model_memory,
        "gpu_memory": _cuda_memory(device),
        "deadline_monotonic": float(deadline),
    })
    if not ttt_items:
        _atomic_json(metadata_path, {
            "phase": "failed_no_ttt_items",
            "model_path": model_path,
            "keys": keys,
            "ttt_items_generated": len(ttt_raw),
            "ttt_items_retained": 0,
            "ttt_filter": ttt_filter,
            "planned_optimizer_steps": 0,
            "started_monotonic": float(started),
            "elapsed_seconds": float(time.monotonic() - started),
            "model_loaded_memory": model_memory,
            "gpu_memory": _cuda_memory(device),
            "deadline_monotonic": float(deadline),
            "error": "CodeT5 retained zero prompt-only TTT items; refusing untrained inference",
        })
        raise RuntimeError("CodeT5 retained zero prompt-only TTT items; refusing untrained inference")
    train_report = _train_model(model, tokenizer, label_tokenizer, ttt_items, settings, deadline, device)
    _atomic_json(metadata_path, {
        "phase": "post_ttt_training",
        "model_path": model_path,
        "keys": keys,
        "ttt_items_generated": len(ttt_raw),
        "ttt_items_retained": len(ttt_items),
        "ttt_filter": ttt_filter,
        "planned_optimizer_steps": planned_steps,
        "train": train_report,
        "started_monotonic": float(started),
        "elapsed_seconds": float(time.monotonic() - started),
        "model_loaded_memory": model_memory,
        "gpu_memory": _cuda_memory(device),
        "deadline_monotonic": float(deadline),
    })
    if train_report.get("interrupted"):
        _atomic_json(candidate_path, result)
        return result
    views_raw = _make_inference_views(challenges, keys, int(settings.get("inference_items", 3000)), seed, deadline)
    views, inference_filter = _filter_items_to_context(
        views_raw, inference_tokenizer, None, settings, include_target=False
    )
    buckets: dict[tuple[str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    inference_batch = max(1, int(settings.get("inference_batch", 8)))
    log_every = max(1, int(settings.get("logging_steps", 10) or 10))
    views_processed = 0
    for chunk_start in range(0, len(views), inference_batch):
        if time.monotonic() >= deadline:
            break
        chunk = views[chunk_start : chunk_start + inference_batch]
        output_batches = _generate_batch(
            model,
            inference_tokenizer,
            [view["prompt"] for view in chunk],
            settings,
            device,
        )
        for view, outputs in zip(chunk, output_batches, strict=False):
            for text, score in outputs:
                grid = parse_grid(text)
                if grid is None:
                    continue
                try:
                    decoded = _inverse_transform(grid, int(view["view"]["op"]), list(view["view"]["color_map"]))
                except Exception:
                    continue
                if not _valid_grid(decoded):
                    continue
                signature = json.dumps(decoded, separators=(",", ":"))
                entry = buckets[(view["task_key"], int(view["query_index"]))].get(signature)
                if entry is None:
                    buckets[(view["task_key"], int(view["query_index"]))][signature] = {"grid": decoded, "score": float(score), "votes": 1}
                else:
                    entry["score"] = max(float(entry["score"]), float(score))
                    entry["votes"] = int(entry["votes"]) + 1
        for (key, qidx), bucket in buckets.items():
            ordered = sorted(bucket.values(), key=lambda row: (-int(row["votes"]), -float(row["score"])))[: max(2, int(settings.get("top_k", 16)))]
            if key in result and qidx < len(result[key]):
                result[key][qidx] = ordered
        _atomic_json(candidate_path, result)
        views_done = min(len(views), chunk_start + len(chunk))
        views_processed = views_done
        if views_done == len(views) or views_done == len(chunk) or views_done % log_every == 0:
            predicted = sum(bool(rows) for task_rows in result.values() for rows in task_rows)
            print(
                f"[CodeT5] AIRV views={views_done}/{len(views)} batch={len(chunk)} "
                f"predicted_queries={predicted} elapsed={time.monotonic() - started:.1f}s",
                flush=True,
            )
    # Save only small provenance and candidates; the trained model is released
    # by the worker process and no intermediate model checkpoint is written.
    _atomic_json(out_dir / "run_metadata.json", {
        "phase": "complete" if views_processed == len(views) else "deadline_partial",
        "model_path": model_path,
        "keys": keys,
        "ttt_items_generated": len(ttt_raw),
        "ttt_items_retained": len(ttt_items),
        "ttt_filter": ttt_filter,
        "planned_optimizer_steps": planned_steps,
        "train": train_report,
        "inference_views_generated": len(views_raw),
        "inference_views_retained": len(views),
        "inference_views_processed": views_processed,
        "inference_batch": inference_batch,
        "inference_filter": inference_filter,
        "started_monotonic": float(started),
        "elapsed_seconds": float(time.monotonic() - started),
        "model_loaded_memory": model_memory,
        "gpu_memory": _cuda_memory(device),
        "deadline_monotonic": float(deadline),
    })
    return result


__all__ = ["run_codet5", "parse_grid"]
