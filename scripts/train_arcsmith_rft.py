#!/usr/bin/env python3
"""Rejection-sampling fine-tuning (SFT) of Qwen3.8-27B on successful ARCsmith model calls.

Input: JSONL from extract_arcsmith_rft_examples.py (messages + tools context, reassembled target).
Each example is rendered with the model's own chat template:
    prompt = template(messages, tools, add_generation_prompt=True)
    full   = template(messages + [assistant(reasoning_content, content, tool_calls)], tools)
and trained only on full[len(prompt):] (examples whose prompt is not an exact token prefix of
full are skipped and counted). Tool outputs and harness text are therefore never trained on.

Batches many tasks per optimizer step (normal SFT LR), caps examples per task, and saves a
text-namespace adapter plus a vLLM serving copy via rlvr_serving.prepare_serving_adapter.
Run with the RLVR venv python (venv-lego) on the GH200.
"""
import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

MODEL = "/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829"
TARGETS = ["down_proj", "q_proj", "in_proj_z", "k_proj", "out_proj", "in_proj_b", "in_proj_qkv",
           "o_proj", "gate_proj", "up_proj", "v_proj", "in_proj_a"]


def _args_dict(a):
    if isinstance(a, dict):
        return a
    try:
        v = json.loads(a or "{}")
        return v if isinstance(v, dict) else {"value": v}
    except ValueError:
        return {"raw": a}


def _normalize(msgs):
    out = []
    for m in msgs:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [{**c, "function": {**c["function"], "arguments": _args_dict(c["function"].get("arguments"))}}
                               for c in m["tool_calls"]]
        out.append(m)
    return out


def render(tok, ex):
    msgs, tools, t = _normalize(ex["messages"]), ex["tools"], ex["target"]
    reply = {"role": "assistant", "content": t["content"] or ""}
    if t["reasoning"]:
        reply["reasoning_content"] = t["reasoning"]
    if t["tool_calls"]:
        reply["tool_calls"] = [{"id": c.get("id"), "type": "function",
                                "function": {"name": c["function"]["name"],
                                             "arguments": _args_dict(c["function"]["arguments"])}}
                               for c in t["tool_calls"]]
    p_text = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False)
    f_text = tok.apply_chat_template(msgs + [reply], tools=tools, tokenize=False)
    if not f_text.startswith(p_text) or len(f_text) <= len(p_text):
        return None
    # Tokenize once and split at the prompt's character boundary (joint tokenization can merge
    # the "<think>\n" tail with the first reply token, so separate tokenizations do not align).
    enc = tok(f_text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    cut = next((i for i, (a, _) in enumerate(offs) if a >= len(p_text)), None)
    if not cut or cut >= len(ids):
        return None
    return ids[:cut], ids[cut:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="one or more RFT JSONL files")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--init-adapter", type=Path, help="continue from an existing text-namespace adapter")
    ap.add_argument("--max-per-task", type=int, default=24, help="cap examples per task")
    ap.add_argument("--max-tokens", type=int, default=65536)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--accum", type=int, default=16, help="examples per optimizer step")
    ap.add_argument("--seed", type=int, default=20260930)
    ap.add_argument("--dry-run", action="store_true", help="render/filter only, no GPU")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    by_task = defaultdict(list)
    for path in args.data:
        for line in open(path):
            ex = json.loads(line)
            by_task[ex["task_id"]].append(ex)
    samples, stats = [], defaultdict(int)
    for task, exs in by_task.items():
        rng.shuffle(exs)
        for ex in exs[: args.max_per_task]:
            r = render(tok, ex)
            if r is None:
                stats["prefix_mismatch"] += 1
                continue
            if len(r[0]) + len(r[1]) > args.max_tokens:
                stats["too_long"] += 1
                continue
            samples.append((task, r[0], r[1]))
    stats.update(tasks=len(by_task), samples=len(samples),
                 target_tokens=sum(len(s[2]) for s in samples))
    print(json.dumps(stats), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "DATA_STATS.json").write_text(json.dumps(stats, indent=1))
    if args.dry_run or not samples:
        return 0

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM
    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda:0",
                                                 local_files_only=True)
    if args.init_adapter:
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                                                 target_modules=TARGETS, task_type="CAUSAL_LM"))
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = [p for n, p in model.named_parameters() if p.requires_grad]
    assert params and all("lora_" in n for n, p in model.named_parameters() if p.requires_grad)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total = math.ceil(len(samples) * args.epochs)
    steps = max(1, total // args.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, steps // 10)) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    order = [samples[i % len(samples)] for i in rng.sample(range(total), total)] if args.epochs <= 1 else \
        [s for _ in range(math.ceil(args.epochs)) for s in rng.sample(samples, len(samples))][:total]
    core = model.get_base_model()
    model.train()
    started, log = time.time(), []
    for step in range(steps):
        batch = order[step * args.accum:(step + 1) * args.accum]
        ntok = sum(len(b[2]) for b in batch)
        loss_sum = 0.0
        for _, prompt, target in batch:
            ids = torch.tensor([prompt + target], device="cuda")
            hidden = core.model(input_ids=ids, use_cache=False).last_hidden_state[0]
            h = hidden[len(prompt) - 1: len(prompt) + len(target) - 1]
            tgt = ids[0, len(prompt):]
            loss = 0.0
            for s0 in range(0, len(target), 256):  # chunked head to bound memory
                logits = core.lm_head(h[s0:s0 + 256]).float()
                loss = loss + torch.nn.functional.cross_entropy(logits, tgt[s0:s0 + 256], reduction="sum")
            (loss / ntok).backward()
            loss_sum += float(loss)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        rec = {"step": step + 1, "steps": steps, "loss_per_token": loss_sum / max(1, ntok),
               "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - started)}
        log.append(rec)
        print(json.dumps(rec), flush=True)
    adapter = args.output / "adapter"
    model.save_pretrained(adapter)
    (args.output / "TRAIN_LOG.json").write_text(json.dumps(log))
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from rlvr_serving import prepare_serving_adapter
    serving, identity = prepare_serving_adapter(args.output, "serving", MODEL, adapter)
    (args.output / "SERVING.json").write_text(json.dumps(identity, indent=1, default=str))
    print("serving adapter:", serving, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
