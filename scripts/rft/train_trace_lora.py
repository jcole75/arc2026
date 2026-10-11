#!/usr/bin/env python3
"""LoRA SFT of a Qwen3.5/3.8 hybrid model on its own reasoning traces (rejection-sampling fine-tuning).

Rows come from scripts/fastmtp/traces_to_jsonl.py: {"input_ids": [...], "loss_mask": [...]} with loss on generated
tokens only. Memory: gradient checkpointing on the decoder, and the LM-head cross-entropy computed in chunks over
the masked positions only, so full-vocabulary logits for a 32k-token row are never materialized at once.

usage: train_trace_lora.py --model DIR --rows rows.jsonl --out DIR [--lr 1e-5] [--epochs 2] [--r 32] [--alpha 64]
       [--grad-accum 8] [--max-len 32768] [--eval-rows N] [--save-every STEPS]
"""
import argparse, hashlib, json, math, os, random, time
from pathlib import Path
from trace_rows import check_disjoint, no_eval_gain, read_rows

import torch
import torch.utils.checkpoint
import torch.nn.functional as F
KERNEL_INFO = {}


def setup_kernels(profile):
    """'native' = whatever transformers dispatches to (fla 0.5.2 if installed: failed gradient parity, cosine 0.72–0.97).
    'torch_segmented' = block fla/causal-conv1d so transformers' hub wrapper falls back to its PyTorch gated-delta rule,
    then replace the module-level function with one that checkpoints the recurrence in 2,048-token segments (bounded
    backward memory, state carried across segments, nothing detached). Must run before transformers is imported."""
    global KERNEL_INFO
    if profile == "native":
        KERNEL_INFO = {"profile": "native"}; return
    import builtins, sys
    real = builtins.__import__

    def guarded(name, *args, **kw):
        if name == "fla" or name.startswith("fla.") or name.startswith("causal_conv1d"):
            raise ImportError("blocked for exact PyTorch training kernels")
        return real(name, *args, **kw)
    builtins.__import__ = guarded
    import transformers.models.qwen3_5.modeling_qwen3_5 as q
    from torch.utils.checkpoint import checkpoint
    orig = q.torch_chunk_gated_delta_rule

    def segmented(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False,
                  use_qk_l2norm_in_kernel=False, **kw):
        seg = (int(os.environ.get("ARC_GDN_SEGMENT_TOKENS", "2048")) // chunk_size) * chunk_size

        def block(qq, kk, vv, gg, bb, st):
            return orig(qq, kk, vv, gg, bb, chunk_size=chunk_size, initial_state=st, output_final_state=True,
                        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)
        outs, st = [], initial_state
        for s0 in range(0, query.shape[1], seg):
            sl = slice(s0, s0 + seg)
            args = (query[:, sl], key[:, sl], value[:, sl], g[:, sl], beta[:, sl], st)
            o, st = (checkpoint(block, *args, use_reentrant=False, preserve_rng_state=False)
                     if torch.is_grad_enabled() else block(*args))
            outs.append(o)
        return torch.cat(outs, dim=1), (st if output_final_state else None)
    if profile == "torch_segmented":
        q.torch_chunk_gated_delta_rule = segmented
    KERNEL_INFO = {"profile": profile, "fla_blocked": True, "segment_tokens": 2048 if profile == "torch_segmented" else None}


def chunked_ce(hidden, lm_head, labels, chunk=2048, logprobs=None):
    """Mean CE over positions with label != -100. Each chunk's LM head + CE runs under activation checkpointing, so
    only the hidden slice is kept for backward and the full-vocabulary logits are recomputed chunk by chunk (without
    this, autograd keeps every chunk's logits alive until backward: ~3 GB per 2k positions at a 248k vocabulary)."""
    idx = (labels != -100).nonzero(as_tuple=True)[0]
    total = hidden.new_zeros((), dtype=torch.float32); n = idx.numel()

    def ce(h, y):
        return F.cross_entropy(lm_head(h).float(), y, reduction="sum")

    for s in range(0, n, chunk):
        sel = idx[s:s + chunk]
        if torch.is_grad_enabled():
            if logprobs is not None:
                raise ValueError("Logprob export is evaluation-only")
            total = total + torch.utils.checkpoint.checkpoint(ce, hidden[sel], labels[sel], use_reentrant=False)
        else:
            if logprobs is None:
                total = total + ce(hidden[sel], labels[sel])
            else:
                values = F.cross_entropy(lm_head(hidden[sel]).float(), labels[sel], reduction="none")
                total = total + values.sum()
                logprobs.extend((-values).cpu().tolist())
    return total / max(n, 1), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--rows", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--r", type=int, default=32); ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=8); ap.add_argument("--max-len", type=int, default=32768)
    ap.add_argument("--eval-rows", type=int, default=24); ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--kernel-profile", default="native", choices=["native", "torch_full", "torch_segmented"],
                    help="gated-delta kernels for training (fla 0.5.2 failed gradient parity on GH200: cosine 0.72)")
    ap.add_argument("--offload-activations", action="store_true", help="keep saved activations in host RAM")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--ce-chunk", type=int, default=2048)
    ap.add_argument("--max-steps", type=int, default=0); ap.add_argument("--seed", type=int, default=20261007)
    ap.add_argument("--eval-data", help="Explicit held-out JSONL, instead of randomly withholding rows")
    ap.add_argument("--task-disjoint", action="store_true", help="Require disjoint task/parent_task metadata")
    ap.add_argument("--reject-truncation", action="store_true", help="Reject, rather than shorten, oversized rows")
    ap.add_argument("--overfit-two", action="store_true", help="Diagnostic only: train/evaluate exactly two rows for ten steps")
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--stop-if-no-eval-gain-by", type=int, default=0)
    ap.add_argument("--stop-on-eval-gain", action="store_true",
                    help="Finish after the held-out loss gate passes and every training row has been used")
    ap.add_argument("--min-eval-improvement", type=float, default=1e-4)
    ap.add_argument("--export-eval-logprobs", action="store_true", help="Save raw target logprobs from existing eval forwards for serving parity")
    ap.add_argument("--profile-rows", action="store_true", help="Record synchronized forward/backward row timing for a bounded cost estimate")
    a = ap.parse_args()
    if a.grad_accum < 1 or a.max_len < 2 or a.max_steps < 0 or a.epochs <= 0:
        ap.error("Invalid training size/step arguments")
    if a.task_disjoint and not a.eval_data:
        ap.error("--task-disjoint requires --eval-data (freeze the task split before training)")
    if a.stop_if_no_eval_gain_by and (not a.eval_data or not a.task_disjoint or not a.eval_every):
        ap.error("Loss stop requires explicit task-disjoint --eval-data and --eval-every")
    if a.stop_on_eval_gain and (not a.eval_data or not a.task_disjoint or not a.eval_every or a.overfit_two):
        ap.error("Early success requires explicit task-disjoint --eval-data and --eval-every")
    if a.overfit_two and (a.eval_data or a.task_disjoint or a.max_steps != 10):
        ap.error("--overfit-two requires --max-steps 10 and uses those two training rows for evaluation")
    rows = read_rows(a.rows, a.max_len, a.reject_truncation)
    random.seed(a.seed); random.shuffle(rows)
    if a.overfit_two:
        if len(rows) != 2:
            ap.error("--overfit-two requires exactly two rows")
        tr, ev = rows, rows
    elif a.eval_data:
        tr, ev = rows, read_rows(a.eval_data, a.max_len, a.reject_truncation)
        if a.task_disjoint:
            check_disjoint(tr, ev)
    else:
        ev, tr = rows[:a.eval_rows], rows[a.eval_rows:]
    if not tr or not ev:
        ap.error("Training and validation must both contain supervised rows")
    setup_kernels(a.kernel_profile)
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    torch.manual_seed(a.seed); random.seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if (out / "train_log.jsonl").exists():
        raise ValueError("Refusing to mix a new loss curve with an existing run")
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0} if a.device == "cuda" else {"": "cpu"},
                                                 attn_implementation="sdpa")
    model.config.use_cache = False
    print(json.dumps({"kernels": KERNEL_INFO}), flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
               "in_proj_qkvz", "in_proj_ba", "in_proj_qkv", "in_proj_z", "out_proj"]
    present = {n.split(".")[-1] for n, _ in model.named_modules()}
    cfg = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.0, target_modules=[t for t in targets if t in present],
                     exclude_modules=r".*mtp.*|.*visual.*", task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg); model.print_trainable_parameters()
    base = model.get_base_model()
    lm_head = base.get_output_embeddings()
    decoder = base.model if hasattr(base, "model") else base
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    total_steps = a.max_steps or math.ceil(len(tr) * a.epochs / a.grad_accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.05 * total_steps))) *
                                              max(0.0, 1 - s / max(1, total_steps)))
    log = open(out / "train_log.jsonl", "a")

    def row_loss(r, train=True, logprobs=None):
        ids = torch.tensor([r["input_ids"]], device=a.device)
        labels = torch.tensor(r["input_ids"][1:] + [-100], device=a.device)
        mask = torch.tensor(r["loss_mask"][1:] + [0], device=a.device).bool()
        labels = labels.masked_fill(~mask, -100)
        with torch.set_grad_enabled(train):
            if train and a.offload_activations:  # checkpointed layer inputs go to host RAM (GH200: fast C2C link)
                with torch.autograd.graph.save_on_cpu(pin_memory=True):
                    h = decoder(input_ids=ids).last_hidden_state[0]
            else:
                h = decoder(input_ids=ids).last_hidden_state[0]
            return chunked_ce(h, lm_head, labels, a.ce_chunk, logprobs=logprobs)

    def evaluate():
        model.eval(); tot = n = 0; per_row = []
        vectors = []
        for r in ev:
            if a.profile_rows and a.device == "cuda":
                torch.cuda.synchronize()
            began = time.monotonic()
            values = [] if a.export_eval_logprobs else None
            l, k = row_loss(r, train=False, logprobs=values); value = l.item()
            if a.profile_rows:
                if a.device == "cuda":
                    torch.cuda.synchronize()
                with open(out / "row_timing.jsonl", "a") as timing:
                    timing.write(json.dumps({"phase": "eval", "task": r["task"], "input_tokens": len(r["input_ids"]),
                        "target_tokens": k, "seconds": time.monotonic() - began}) + "\n")
            if not math.isfinite(value):
                raise FloatingPointError("Non-finite validation loss")
            tot += value * k; n += k
            per_row.append({"task": r.get("task"), "test_index": r.get("test_index"), "loss": value, "tokens": k})
            if values is not None:
                vectors.append({"candidate_sha256": r["candidate_sha256"], "task": r["task"],
                                "test_index": r["test_index"], "positions": [i for i, m in enumerate(r["loss_mask"]) if m and i > 0],
                                "logprobs": values})
        if a.export_eval_logprobs:
            (out / f"raw_eval_logprobs_{eval_index[0]}.json").write_text(json.dumps(vectors) + "\n")
            eval_index[0] += 1
        model.train(); return tot / max(n, 1), per_row

    print(json.dumps({"train_rows": len(tr), "eval_rows": len(ev), "steps": total_steps}), flush=True)
    eval_index = [0]
    baseline, per_row = evaluate(); best = baseline
    log.write(json.dumps({"step": 0, "eval_loss": baseline, "eval_per_row": per_row,
                          "overfit_two": a.overfit_two, "task_disjoint": a.task_disjoint}) + "\n"); log.flush()
    step = micro = 0; t0 = time.time(); order = []
    accumulated_loss = 0.0; stopped = False
    seen_train_rows = set(); stopped_on_gain = False
    last_eval_step, last_eval_result = 0, (baseline, per_row)
    while step < total_steps:
        if not order:
            order = list(range(len(tr))); random.shuffle(order)
        row_index = order.pop(); r = tr[row_index]
        if a.profile_rows and a.device == "cuda":
            torch.cuda.synchronize()
        began = time.monotonic()
        loss, k = row_loss(r)
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Non-finite training loss")
        if k == 0:
            continue
        (loss / a.grad_accum).backward(); micro += 1; accumulated_loss += loss.item()
        if a.profile_rows:
            if a.device == "cuda":
                torch.cuda.synchronize()
            with open(out / "row_timing.jsonl", "a") as timing:
                timing.write(json.dumps({"phase": "train", "task": r["task"], "input_tokens": len(r["input_ids"]),
                    "target_tokens": k, "seconds": time.monotonic() - began}) + "\n")
        seen_train_rows.add(row_index)
        if micro % a.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            rec = {"step": step, "loss": accumulated_loss / a.grad_accum, "lr": sched.get_last_lr()[0], "s": round(time.time() - t0),
                   "mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if a.device == "cuda" else None,
                   "seen_train_rows": len(seen_train_rows)}
            accumulated_loss = 0.0
            at_gate = bool(a.stop_if_no_eval_gain_by and step == a.stop_if_no_eval_gain_by)
            if at_gate or (a.eval_every and step % a.eval_every == 0) or (a.save_every and step % a.save_every == 0):
                rec["eval_loss"], rec["eval_per_row"] = evaluate()
                last_eval_step, last_eval_result = step, (rec["eval_loss"], rec["eval_per_row"])
                if rec["eval_loss"] < best:
                    best = rec["eval_loss"]; model.save_pretrained(out / "best")
            if a.save_every and step % a.save_every == 0:
                model.save_pretrained(out / f"step_{step}")
            if at_gate and no_eval_gain(baseline, best, a.min_eval_improvement):
                stopped = True; rec["stop_reason"] = "no task-disjoint eval loss improvement by gate"
            if (a.stop_on_eval_gain and "eval_loss" in rec and len(seen_train_rows) == len(tr)
                    and not no_eval_gain(baseline, best, a.min_eval_improvement)):
                stopped_on_gain = True
                rec["stop_reason"] = "task-disjoint loss gate passed after complete training-row coverage"
            log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
            if stopped or stopped_on_gain:
                break
    # No optimizer update follows a terminal evaluation. Reuse that exact measurement
    # rather than repeating a costly full held-out forward pass on unchanged weights.
    final_loss, per_row = last_eval_result if last_eval_step == step else evaluate()
    if final_loss < best:
        best = final_loss; model.save_pretrained(out / "best")
    passed = not stopped and not no_eval_gain(baseline, best, a.min_eval_improvement)
    rec = {"step": step, "eval_loss": final_loss, "eval_per_row": per_row, "final": True,
           "baseline_eval_loss": baseline, "best_eval_loss": best, "passed_loss_gate": passed,
           "overfit_two": a.overfit_two, "task_disjoint": a.task_disjoint, "kernel_profile": a.kernel_profile,
           "rows_file_sha256": hashlib.sha256(Path(a.rows).read_bytes()).hexdigest(),
           "rows_file": str(Path(a.rows).resolve()),
           "eval_data_file_sha256": hashlib.sha256(Path(a.eval_data).read_bytes()).hexdigest() if a.eval_data else None,
           "rank": a.r, "alpha": a.alpha, "model": a.model}
    rec.update({"planned_steps": total_steps, "seen_train_rows": len(seen_train_rows), "train_rows": len(tr),
                "stopped_on_eval_gain": stopped_on_gain, "min_eval_improvement": a.min_eval_improvement})
    log.write(json.dumps(rec) + "\n"); log.flush(); log.close()
    (out / "training_receipt.json").write_text(json.dumps(rec, indent=2) + "\n")
    model.save_pretrained(out / "final")
    if stopped or (a.stop_if_no_eval_gain_by and not passed):
        raise SystemExit(2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
