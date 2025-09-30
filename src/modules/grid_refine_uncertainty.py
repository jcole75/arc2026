# grid_refine_uncertainty.py
"""
Uncertainty-guided (percentile) span-corruption refinement for ARC-style grid answers.

Key updates (char-safe + strict merge):
- Token-level windows for scoring, but convert each window to exact CHAR spans via fast-tokenizer offsets.
- Never cross spaces: candidate spans that include ' ' are skipped.
- Offsets stay on CPU; only model tensors move to device.
- Strict per-span merge: take digits-only from model output for each <extra_id_i>, then trim/pad to exactly the
  original [s:e] char length using original substring characters; if missing/empty, keep original slice.
- With the strict merge, reshaping/coercion is rarely needed. If needed, only reflow digits to the previous (H,W)
  when it exactly matches H*W; otherwise fall back to the previous grid.

Interface:
    refine_grid_uncertainty_guided(model, tokenizer, base_prompt, prev_grid_str, ...)

Works with:
- PyTorch: pass (model, tokenizer, params=None)
- Flax:    pass (model, tokenizer, params=model.params)

Return:
- (final_grid_str, debug_info)
"""

from __future__ import annotations

import re

import numpy as np


# ---- Markers must match your training setup ----
SEP = " ||| "
REFINE_ANSWER_PREFIX = "refine_answer:"
FINAL_PREFIX = "final:"
SENT_RE = re.compile(r"<extra_id_(\d+)>")

# ---- Grid utilities ----
MAX_GRID_SIZE = 100
MAX_SYMBOLS = 10  # digits 0..9


def shape(grid: list[list[int]]) -> tuple[int, int]:
    return (len(grid), len(grid[0]) if grid else 0)


def is_grid(grid: list[list[int]]) -> bool:
    try:
        if not isinstance(grid, list) or not grid:
            return False
        height = len(grid)
        width = len(grid[0])
        if not (1 <= height <= MAX_GRID_SIZE and 1 <= width <= MAX_GRID_SIZE):
            return False
        for row in grid:
            if not isinstance(row, list) or len(row) != width:
                return False
            for value in row:
                if not isinstance(value, int) or not (0 <= value < MAX_SYMBOLS):
                    return False
        return True
    except Exception:
        return False


def grid_to_string(grid: list[list[int]]) -> str:
    return " ".join("".join(str(v) for v in row) for row in grid)


def _plain_grid_to_grid(s: str) -> list[list[int]] | None:
    if not isinstance(s, str):
        return None
    try:
        rows = [list(map(int, row)) for row in s.strip().split(" ") if row.strip() != ""]
        return rows if is_grid(rows) else None
    except Exception:
        return None


def _sanitize_grid_string(s: str) -> str:
    s = re.sub(r"[^0-9 ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _reshape_digits_exact(digits: list[int], H: int, W: int) -> list[list[int]] | None:
    need = H * W
    if len(digits) != need:
        return None
    g = [digits[r * W : (r + 1) * W] for r in range(H)]
    return g if is_grid(g) else None


# ---- Tokenizer sanity ----
def _assert_sentinels_present(tokenizer):
    tid = tokenizer.convert_tokens_to_ids("<extra_id_0>")
    if tid is None or (hasattr(tokenizer, "unk_token_id") and tid == tokenizer.unk_token_id):
        raise ValueError("Tokenizer lacks <extra_id_*> special tokens (use a T5/CodeT5-family tokenizer).")
    if not getattr(tokenizer, "is_fast", False):
        raise AssertionError("Fast tokenizer required (use_fast=True) to obtain offset_mapping for char spans.")


# ---- Generation shim (PyTorch or Flax) ----
def _hf_generate_single(model, tokenizer, prompt: str, *, params=None, max_new_tokens=256, **gen_kwargs) -> str:
    gen_kwargs = dict(gen_kwargs)
    gen_kwargs.setdefault("return_dict_in_generate", True)
    gen_kwargs.setdefault("max_new_tokens", max_new_tokens)
    if params is not None:
        # Flax
        enc = tokenizer(prompt, max_length=4096, truncation=True, return_tensors="np")
        out = model.generate(**enc, params=params, **gen_kwargs)
        seq = getattr(out, "sequences", out)[0]
        return tokenizer.decode(seq, skip_special_tokens=True).strip()
    else:
        # PyTorch
        import torch

        with torch.no_grad():
            enc = tokenizer(prompt, max_length=4096, truncation=True, return_tensors="pt")
            if hasattr(model, "device"):
                enc = {k: v.to(model.device) for k, v in enc.items()}
            elif hasattr(model, "parameters"):
                enc = {k: v.to(next(model.parameters()).device) for k, v in enc.items()}
            out = model.generate(**enc, **gen_kwargs)
            seq = getattr(out, "sequences", out)[0]
            return tokenizer.decode(seq, skip_special_tokens=True).strip()


# ---- Teacher-forced token log-probs + CHAR offsets ----
def _shift_right(ids, start_id: int, pad_id: int, framework: str):
    if framework == "torch":
        import torch

        x = ids.clone()
        x[x == -100] = pad_id
        shifted = torch.full_like(x, pad_id)
        shifted[:, 0] = start_id
        shifted[:, 1:] = x[:, :-1]
        return shifted
    else:
        x = ids.copy()
        x[x == -100] = pad_id
        shifted = np.full_like(x, pad_id)
        shifted[:, 0] = start_id
        shifted[:, 1:] = x[:, :-1]
        return shifted


def _logsoftmax_np(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(logits, axis=axis, keepdims=True)
    y = logits - m
    return y - np.log(np.sum(np.exp(y), axis=axis, keepdims=True))


def _compute_token_logprobs_and_offsets(
    model, tokenizer, base_prompt: str, answer_rows: str, *, params=None
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
        tok_lp:     (N,) float32 array of log-probs for scoreable tokens (non-empty offsets)
        tok_offsets:(N,2) int32 array of char start/end (in answer_rows) for the same tokens
    Notes:
        - Offsets remain on CPU.
        - We discard tokens with empty offsets (specials). We also do not score padding.
    """
    _assert_sentinels_present(tokenizer)
    dec_start = getattr(model.config, "decoder_start_token_id", 0)
    pad_id = tokenizer.pad_token_id or 0

    if params is not None:
        # Flax path
        # Get offsets separately to keep them as CPU-native lists
        lab_off = tokenizer(
            answer_rows, max_length=2048, truncation=True, add_special_tokens=True, return_offsets_mapping=True
        )
        offsets_list = lab_off["offset_mapping"]
        # Now label ids as numpy
        lab = tokenizer(answer_rows, max_length=2048, truncation=True, add_special_tokens=True, return_tensors="np")
        enc = tokenizer(base_prompt, max_length=4096, truncation=True, return_tensors="np")
        de_in = _shift_right(lab["input_ids"], dec_start, pad_id, framework="np")  # (1,T)
        out = model(**enc, decoder_input_ids=de_in, params=params, train=False)
        logits = np.asarray(out.logits[0])  # (T,V)
        ids = np.asarray(lab["input_ids"][0])  # (T,)
        ls = _logsoftmax_np(logits, axis=-1)
        rows = np.arange(ids.shape[0])
        tok_lp_full = ls[rows, ids]  # (T,)

        # Scoreable mask: tokens with non-empty char spans
        offsets = np.asarray(offsets_list, dtype=int)
        scoreable = offsets[:, 1] > offsets[:, 0]
        tok_lp = tok_lp_full[scoreable]
        off_arr = offsets[scoreable]
        return tok_lp.astype(np.float32), off_arr.astype(np.int32)

    else:
        # PyTorch path
        import torch

        # Keep offsets on CPU via .tolist()
        lab = tokenizer(
            answer_rows,
            max_length=2048,
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt",
            return_offsets_mapping=True,
        )
        offsets_list = lab.pop("offset_mapping")[0].tolist()  # CPU-native
        enc = tokenizer(base_prompt, max_length=4096, truncation=True, return_tensors="pt")

        with torch.no_grad():
            if hasattr(model, "device"):
                enc = {k: v.to(model.device) for k, v in enc.items()}
                lab_ids = lab["input_ids"].to(model.device)
            else:
                lab_ids = lab["input_ids"]
            de_in = _shift_right(lab_ids, dec_start, pad_id, framework="torch")
            out = model(**enc, decoder_input_ids=de_in)
            logits = out.logits[0]  # (T,V)
            logp = torch.log_softmax(logits, dim=-1)  # (T,V)
            rows = torch.arange(lab_ids.shape[1], device=logp.device)
            tok_lp_full = logp[rows, lab_ids[0]]  # (T,)

        offsets = np.asarray(offsets_list, dtype=int)
        scoreable = offsets[:, 1] > offsets[:, 0]
        tok_lp = tok_lp_full.detach().cpu().numpy()[scoreable]
        off_arr = offsets[scoreable]
        return tok_lp.astype(np.float32), off_arr.astype(np.int32)


# ---- Uncertainty windowing on tokens -> exact CHAR spans (never cross spaces) ----
def _select_uncertain_char_spans(
    answer_rows: str,
    tok_lp: np.ndarray,
    tok_offsets: np.ndarray,
    *,
    percentile: float = 10.0,
    windows: tuple[int, ...] = (5, 4, 3, 2, 1),
    max_mask_frac: float = 0.18,
    max_segments: int | None = None,
    agg: str = "mean",
    trimmed: int = 1,
) -> list[tuple[int, int]]:
    """
    Select low-confidence CHAR spans based on token-window scores.
    - Convert each token window [a:b) to char span [c0:c1) via offsets.
    - Discard windows whose char slice includes a space.
    - Budget by digit characters (len(answer_rows.replace(" ", "")) * max_mask_frac).
    """
    N = tok_offsets.shape[0]
    if N == 0:
        return []

    digit_count = len(answer_rows.replace(" ", ""))
    budget = max(1, int(np.floor(max_mask_frac * digit_count)))

    def seg_score(a: int, b: int) -> float:
        seg = tok_lp[a:b]
        if seg.size == 0:
            return +1e9
        if trimmed > 0 and seg.size > trimmed:
            return np.sort(seg)[trimmed:].mean()
        return seg.mean() if agg == "mean" else seg.min()

    taken = np.zeros(len(answer_rows), dtype=bool)
    chosen: list[tuple[int, int]] = []
    total = 0

    for W in windows:
        if W <= 0 or N < W:
            continue
        cands: list[tuple[float, int, int]] = []
        for a in range(0, N - W + 1):
            b = a + W
            c0 = int(tok_offsets[a, 0])
            c1 = int(tok_offsets[b - 1, 1])
            if c0 >= c1:
                continue
            if " " in answer_rows[c0:c1]:
                continue
            cands.append((seg_score(a, b), c0, c1))
        if not cands:
            continue
        cands.sort(key=lambda x: x[0])
        tau = np.percentile([s for s, _, _ in cands], percentile)

        for s, c0, c1 in cands:
            if s > tau:
                break
            if taken[c0:c1].any():
                continue
            need = c1 - c0
            if total + need > budget:
                continue
            taken[c0:c1] = True
            chosen.append((c0, c1))
            total += need
            if max_segments and len(chosen) >= max_segments:
                break
        if total >= budget or (max_segments and len(chosen) >= max_segments):
            break

    if not chosen:
        # fallback: single lowest-prob non-space token
        best = None
        best_lp = +1e9
        for i, (c0, c1) in enumerate(tok_offsets):
            if c0 >= c1:
                continue
            if " " in answer_rows[c0:c1]:
                continue
            if tok_lp[i] < best_lp:
                best_lp = tok_lp[i]
                best = (int(c0), int(c1))
        if best:
            chosen = [best]

    # merge overlaps in CHAR space
    chosen.sort()
    merged: list[tuple[int, int]] = []
    for s, e in chosen:
        if not merged or s > merged[-1][1]:
            merged.append([s, e])  # type: ignore[list-item]
        else:
            merged[-1][1] = max(merged[-1][1], e)  # type: ignore[index]
    return [(int(s), int(e)) for s, e in merged]  # type: ignore[return-value]


# ---- Build corrupted string with sentinels at EXACT char positions ----
def _build_corrupted_and_spans(prev_rows: str, spans: list[tuple[int, int]]) -> tuple[str, list[tuple[int, int]]]:
    cur = 0
    out: list[str] = []
    for sid, (s, e) in enumerate(spans):
        out.append(prev_rows[cur:s])
        out.append(f"<extra_id_{sid}>")
        cur = e
    out.append(prev_rows[cur:])
    return "".join(out), spans


# ---- Strict merge back into PREVIOUS rows (length-preserving per span) ----
def _merge_into_previous(prev_rows: str, spans: list[tuple[int, int]], pred_spans_text: str) -> str:
    """
    - Extract digits-only for each <extra_id_i> from pred_spans_text.
    - For span i with original length L = e - s:
        * if len(rep) >= L: take rep[:L]
        * elif 0 < len(rep) < L: rep + original[s+len(rep):e]
        * elif len(rep) == 0 or missing: keep original[s:e]
    Result length equals len(prev_rows) exactly; spaces remain intact.
    """
    parts = re.split(r"(<extra_id_\d+>)", pred_spans_text)
    cur_id = None
    buf: list[str] = []
    segs: dict[int, str] = {}
    for p in parts:
        m = SENT_RE.fullmatch(p or "")
        if m:
            if cur_id is not None:
                segs[cur_id] = "".join(re.findall(r"[0-9]", " ".join(buf)))
            cur_id = int(m.group(1))
            buf = []
        else:
            if p:
                buf.append(p)
    if cur_id is not None:
        segs[cur_id] = "".join(re.findall(r"[0-9]", " ".join(buf)))

    out: list[str] = []
    cur = 0
    for i, (s, e) in enumerate(spans):
        out.append(prev_rows[cur:s])
        rep = segs.get(i, "")
        need = e - s
        if len(rep) >= need:
            out.append(rep[:need])
        elif len(rep) > 0:
            out.append(rep + prev_rows[s + len(rep) : e])
        else:
            out.append(prev_rows[s:e])  # keep original
        cur = e
    out.append(prev_rows[cur:])
    merged = "".join(out)
    # Length conservation & row breaks intact
    assert len(merged) == len(prev_rows), f"Length changed after merge: {len(merged)} != {len(prev_rows)}"
    return merged


# ---- Prompt builder ----
def _build_refine_prompt(base_prompt: str, corrupted_answer: str) -> str:
    return f"{base_prompt} {SEP} {REFINE_ANSWER_PREFIX} {corrupted_answer} {FINAL_PREFIX}"


# ---- Public API ----
def refine_grid_uncertainty_guided(
    model,
    tokenizer,
    base_prompt: str,
    prev_grid_str: str,
    *,
    params=None,
    percentile: float = 10.0,
    windows: tuple[int, ...] = (5, 4, 3, 2, 1),
    max_mask_frac: float = 0.18,
    max_segments: int | None = None,
    agg: str = "mean",
    trimmed: int = 1,
    # decoding
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float | None = None,
    top_k: int | None = None,
) -> tuple[str, dict[str, object]]:
    """
    Uncertainty-guided refinement that returns a FULL grid string (spaces separate rows).

    Args:
        model, tokenizer: HF model + tokenizer (fast tokenizer required for offsets)
        base_prompt: original ARC-style prompt text (unchanged across steps)
        prev_grid_str: previous predicted grid (e.g., "123 456")
        params: Flax params (None for PyTorch)
        percentile/windows/max_mask_frac/max_segments/agg/trimmed: uncertainty selection knobs
        decoding knobs: temperature, top_p, top_k
    """
    _assert_sentinels_present(tokenizer)

    # 1) Score uncertainty on CURRENT prediction string via teacher forcing
    tok_lp, tok_off = _compute_token_logprobs_and_offsets(model, tokenizer, base_prompt, prev_grid_str, params=params)

    # 2) Select char-safe spans (never cross spaces)
    spans = _select_uncertain_char_spans(
        prev_grid_str,
        tok_lp,
        tok_off,
        percentile=percentile,
        windows=windows,
        max_mask_frac=max_mask_frac,
        max_segments=max_segments,
        agg=agg,
        trimmed=trimmed,
    )

    # 3) Build char-exact corruption
    corrupted, keep_spans = _build_corrupted_and_spans(prev_grid_str, spans)

    # 4) Ask model to fill missing spans
    gen_kwargs = {}
    if temperature is not None:
        gen_kwargs["temperature"] = float(temperature)  # temperature=0.0 + do_sample=False OK
    if top_p is not None:
        gen_kwargs["top_p"] = float(top_p)
    if top_k is not None:
        gen_kwargs["top_k"] = int(top_k)

    prompt = _build_refine_prompt(base_prompt, corrupted)
    pred_spans_text = _hf_generate_single(
        model, tokenizer, prompt, params=params, max_new_tokens=max_new_tokens, **gen_kwargs
    )

    # 5) Strict, length-preserving merge back into PREVIOUS rows
    merged_rows = _merge_into_previous(prev_grid_str, keep_spans, pred_spans_text)

    # 6) Parse to FULL GRID; if mismatch, attempt minimal digit-preserving reshape; else fallback
    exp_grid = _plain_grid_to_grid(prev_grid_str)
    expected_shape = shape(exp_grid) if exp_grid else None

    final_grid_str: str
    final_grid: list[list[int]] | None

    parsed = _plain_grid_to_grid(merged_rows)
    if parsed and (expected_shape is None or shape(parsed) == expected_shape):
        final_grid = parsed
        final_grid_str = grid_to_string(parsed)
    else:
        # Last-resort: try exact-length digit reflow to expected shape only
        if expected_shape is not None:
            H, W = expected_shape
            digits = [int(ch) for ch in re.findall(r"[0-9]", _sanitize_grid_string(merged_rows))]
            g2 = _reshape_digits_exact(digits, H, W)
            if g2 is not None:
                final_grid = g2
                final_grid_str = grid_to_string(g2)
            else:
                final_grid = exp_grid
                final_grid_str = grid_to_string(exp_grid) if exp_grid else prev_grid_str
        else:
            # No expected shape; keep previous known-good
            final_grid = exp_grid
            final_grid_str = grid_to_string(exp_grid) if exp_grid else prev_grid_str

    debug = {
        "percentile": percentile,
        "windows": windows,
        "max_mask_frac": max_mask_frac,
        "agg": agg,
        "trimmed": trimmed,
        "char_spans": keep_spans,
        "corrupted": corrupted,
        "predicted_spans_text": pred_spans_text,
        "merged_rows": merged_rows,
        "expected_shape": expected_shape,
        "used_fallback": (final_grid is None) or (grid_to_string(final_grid) != merged_rows if final_grid else True),
    }
    return final_grid_str, {"grid": final_grid, **debug}
