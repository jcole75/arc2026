"""Label-free ARC candidate ranking. Standard library only; safe to inline in Kaggle.

Candidates are {grid, source: direct|followup|nvarc, record?, trace?,
trace_summary?, kgmon?}. Only documented fields are consumed. No task IDs,
test outputs, gold, or correctness fields enter the features.
"""
from __future__ import annotations

import json
import math
import re


SCHEMA = "arc-slot-selector-v1"
MARKERS = {
    "check": r"\b(?:check|verify|consistent|matches|training examples?)\b",
    "revision": r"\b(?:wait|however|instead|reconsider|wrong|mistake)\b",
    "alternative": r"\b(?:alternative|hypothesis|hypotheses|interpretation|perhaps)\b",
    "uncertainty": r"\b(?:maybe|uncertain|not sure|unsure|guess)\b",
    "conclusion": r"\b(?:therefore|thus|final answer|conclusion)\b",
}


def valid_grid(grid):
    return (isinstance(grid, list) and bool(grid) and isinstance(grid[0], list)
            and bool(grid[0]) and len(grid) <= 30 and len(grid[0]) <= 30
            and all(isinstance(row, list) and len(row) == len(grid[0])
                    and all(type(x) is int and 0 <= x <= 9 for x in row) for row in grid))


def grid_key(grid):
    return tuple(tuple(row) for row in grid)


def number(value, default=0.0):
    try:
        x = float(value)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def trace_summary(trace):
    """Use this completion's reasoning only, never earlier chat turns/messages."""
    reasoning = trace.get("reasoning") or trace.get("reasoning_content") or ""
    content = trace.get("content") or ""
    return {"trace_present": 1, "reasoning_chars": len(reasoning), "content_chars": len(content),
            **{f"marker_{name}": len(re.findall(pattern, reasoning, re.I))
               for name, pattern in MARKERS.items()}}


def direct_first(candidates):
    """Deduplicate in direct, follow-up, NVARC priority; stable within sources."""
    order = {"direct": 0, "followup": 1, "nvarc": 2}
    rows = sorted(enumerate(candidates), key=lambda x: (order.get(x[1].get("source"), 3), x[0]))
    merged, seen = [], {}
    for _, cand in rows:
        if not valid_grid(cand.get("grid")):
            continue
        key = grid_key(cand["grid"])
        if key in seen:
            seen[key]["members"].append(cand)
        else:
            row = {"grid": cand["grid"], "members": [cand]}
            seen[key] = row
            merged.append(row)
    return merged


def feature_rows(candidates, train_pairs, test_input):
    """Return deduplicated grids and fixed-name numeric feature dictionaries."""
    pool = direct_first(candidates)
    shapes = [(len(p["output"]), len(p["output"][0])) for p in train_pairs if valid_grid(p.get("output"))]
    ins = [(len(p["input"]), len(p["input"][0])) for p in train_pairs if valid_grid(p.get("input"))]
    tshape = (len(test_input), len(test_input[0])) if valid_grid(test_input) else (0, 0)
    same_io = bool(shapes and len(shapes) == len(ins) and all(a == b for a, b in zip(shapes, ins)))
    scale_h = {a[0] / b[0] for a, b in zip(shapes, ins)}
    scale_w = {a[1] / b[1] for a, b in zip(shapes, ins)}
    expected = (tshape[0] * next(iter(scale_h)), tshape[1] * next(iter(scale_w))) if len(scale_h) == len(scale_w) == 1 else None
    rows = []
    for rank, cand in enumerate(pool):
        members = cand["members"]
        sources = {m.get("source") for m in members}
        m = members[0]
        rec = m.get("record") or {}
        usage = rec.get("usage") or {}
        tokens = number(usage.get("completion_tokens"))
        cap = number(rec.get("max_tokens"))
        summary = m.get("trace_summary") or (trace_summary(m["trace"]) if m.get("trace") is not None else {})
        chars = number(rec.get("reasoning_chars", summary.get("reasoning_chars")))
        h, w = len(cand["grid"]), len(cand["grid"][0])
        conf = next((x.get("record", {}).get("conf") for x in members if (x.get("record") or {}).get("conf", {}).get("tokens")), {})
        scores = [number(x.get("kgmon")) for x in members if x.get("kgmon") is not None and math.isfinite(number(x.get("kgmon"), float("nan")))]
        f = {
            "source_direct": float("direct" in sources), "source_followup": float("followup" in sources),
            "source_nvarc": float("nvarc" in sources), "source_nvarc_rank1": float(any(x.get("source") == "nvarc" and x.get("rank", 1) == 1 for x in members)),
            "log_tokens": math.log1p(tokens), "tokens_present": float("completion_tokens" in usage),
            "cap_hit": float(rec.get("finish") == "length" or (cap > 0 and tokens >= cap)),
            "cap_present": float(cap > 0), "cap_fraction": min(tokens / cap, 1.0) if cap > 0 else 0.0,
            "finish_stop": float(rec.get("finish") == "stop"),
            "log_reasoning_chars": math.log1p(chars), "reasoning_present": float("reasoning_chars" in rec or bool(summary)),
            "trace_present": number(summary.get("trace_present")),
            "log_content_chars": math.log1p(number(summary.get("content_chars"))),
            "log_votes": math.log1p(len(members)), "cross_source_agreement": float(len(sources) > 1),
            "first_followup_agreement": float("direct" in sources and "followup" in sources),
            "nvarc_direct_agreement": float("nvarc" in sources and "direct" in sources),
            "log_height": math.log1p(h), "log_width": math.log1p(w), "log_cells": math.log1p(h * w),
            "train_shape_match": sum((h, w) == s for s in shapes) / max(1, len(shapes)),
            "train_constant_shape_match": float(bool(shapes) and len(set(shapes)) == 1 and (h, w) == shapes[0]),
            "input_shape_match_if_preserved": float(same_io and (h, w) == tshape),
            "scale_shape_match": float(expected is not None and (h, w) == expected),
            "log_train_cells": math.log1p(sum(a * b for a, b in shapes) / max(len(shapes), 1)),
            "log_test_cells": math.log1p(tshape[0] * tshape[1]),
            "log_pool_size": math.log1p(len(pool)), "baseline_rank1": float(rank == 0),
            "conf_present": float(bool(conf)), "kgmon_present": float(bool(scores)),
            # Signed compression preserves KGMon's direction without allowing outliers to dominate.
            "kgmon_signed_log": math.copysign(math.log1p(abs(max(scores))), max(scores)) if scores else 0.0,
        }
        for name in MARKERS:
            f[f"marker_{name}_rate"] = 10000 * number(summary.get(f"marker_{name}")) / max(chars, 1000)
        for name in ("mean", "tail", "bottom10", "lowest_group"):
            f[f"conf_{name}"] = number(conf.get(name))
        for source in ("direct", "followup"):
            f[f"{source}_log_tokens"] = f[f"source_{source}"] * f["log_tokens"]
        rows.append(f)
    return pool, rows


def validate_model(model):
    if not isinstance(model, dict):
        raise ValueError("selector model missing")
    if model.get("schema") != SCHEMA:
        raise ValueError("unsupported selector schema")
    names = model["features"]
    if not names or len(set(names)) != len(names) or any(len(model[k]) != len(names) for k in ("mean", "scale", "weights")):
        raise ValueError("invalid selector dimensions")
    if any(not math.isfinite(float(x)) for k in ("mean", "scale", "weights") for x in model[k]) or any(x <= 0 for x in model["scale"]):
        raise ValueError("invalid selector values")
    if not math.isfinite(float(model["intercept"])):
        raise ValueError("invalid selector intercept")
    return model


def load_model(path):
    with open(path) as f:
        return validate_model(json.load(f))


def predict_features(model, rows):
    """Identical clipped standardization to the numpy trainer; no sklearn/pickle."""
    validate_model(model)
    out = []
    for row in rows:
        if any(name not in row for name in model["features"]):
            raise ValueError("model feature unavailable")
        z = model["intercept"] + sum(weight * max(-8.0, min(8.0, (number(row[name]) - mean) / scale))
                                     for name, mean, scale, weight in zip(model["features"], model["mean"], model["scale"], model["weights"]))
        out.append(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z)))))
    return out


def select(model, candidates, train_pairs, test_input, policy="rank"):
    """Return submission slots, scores and baseline ranks. Always retain two distinct grids.

    policy=order only swaps the existing direct-first top two, keeping pass@2.
    policy=rank may replace a direct-first slot with another candidate.
    Missing/invalid model falls back to direct-first with a reason in the receipt.
    """
    if policy not in ("rank", "order"):
        raise ValueError("policy must be rank or order")
    pool, rows = feature_rows(candidates, train_pairs, test_input)
    fallback = None
    try:
        scores = predict_features(model, rows)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        scores, fallback = [0.0] * len(pool), str(exc)
    allowed = range(min(2, len(pool))) if policy == "order" else range(len(pool))
    indices = sorted(allowed, key=lambda i: (-scores[i], i))[:2]
    grids = [pool[i]["grid"] for i in indices]
    grids += [[[0]]] * (2 - len(grids))
    return {"attempt_1": grids[0], "attempt_2": grids[1]}, {"scores": scores, "selected_baseline_ranks": [i + 1 for i in indices], "fallback": fallback}
