#!/usr/bin/env python3
"""RL for the memory hole: teach the (pruned, router-recovered) model to reason under a rolling attention window
(2026-10-20). Goal: keep accuracy when the full-attention layers see only the prompt + the last W generated tokens, so
far more attempts fit in the KV pool at once (R-SWA; docs/experiments/lab_memory_hole_20261007.md).

Loop (one GPU, two processes): a vLLM 0.30 server (R-SWA variant config with rswa_window = W, expert mask + routers
via the ARC_MOE_* patch, sleep mode, VLLM_SERVER_DEV_MODE=1, worker extension moeprune.vllm_ext.ArcWeightSync) does
the rollouts; this process trains.
  per step: wake server -> push merged LoRA weights (collective_rpc arc_load) -> sample --n attempts for each of
  --tasks-per-step calib tasks (token ids returned) -> sleep server (frees its GPU memory) -> move this model's frozen
  weights onto the GPU -> reward 1 if the last JSON grid equals the solution, else 0 (cap hits score 0) -> advantage =
  reward - group mean (no std scaling; groups with no variance are skipped) -> policy gradient on the sampled tokens
  with the SAME window mask (rswa_attn), loss normalised by the batch's completion tokens -> AdamW step on LoRA ->
  move frozen weights back to host.
  The sampling is exactly on-policy (one update per batch), so no ratio/clipping is needed.
Trainable: LoRA (r, alpha) on full-attention q/k/v/o and Gated-DeltaNet in_proj_qkv / in_proj_z / out_proj of every
layer. Experts, routers, norms, embeddings frozen.
Step 0 also checks HF-vs-vLLM log-probs of sampled tokens under the window (and under full attention for contrast).
Outputs in --out: rl_log.jsonl, adapter_step*/ (peft), merged_step*.safetensors (HF-named full tensors for arc_load).
"""
import argparse, json, math, os, random, sys, time, urllib.error, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moe_lib as ml
import rswa_attn as ra
from gen_client import build_prompt, last_grid

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--mask", default=None); ap.add_argument("--routers", default=None)
ap.add_argument("--server", default="http://127.0.0.1:18100"); ap.add_argument("--served-name", default="q36")
ap.add_argument("--challenges", required=True); ap.add_argument("--solutions", required=True)
ap.add_argument("--tasks", required=True, help="JSON list of RL task ids")
ap.add_argument("--out", required=True); ap.add_argument("--W", type=int, required=True)
ap.add_argument("--steps", type=int, default=20); ap.add_argument("--tasks-per-step", type=int, default=32)
ap.add_argument("--n", type=int, default=8); ap.add_argument("--max-tokens", type=int, default=16384)
ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--lora-r", type=int, default=32)
ap.add_argument("--lora-alpha", type=int, default=64); ap.add_argument("--save-every", type=int, default=5)
ap.add_argument("--seed", type=int, default=20261020)
ap.add_argument("--sync-path", default="/src/sync/arc_rl_sync.safetensors", help="file both containers can read (local disk)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
dev = "cuda"
CH, SOL = json.load(open(a.challenges)), json.load(open(a.solutions))
TASKS = json.load(open(a.tasks))


def post(path, body=None, timeout=3600):
    req = urllib.request.Request(a.server + path, data=json.dumps(body or {}).encode(), headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            txt = r.read().decode()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode()[:500]}") from None
    return json.loads(txt) if txt.strip().startswith(("{", "[")) else txt


# ---------------------------------------------------------------- model
ra.register()
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model)
model = ml.load_text_model(a.model, attn_impl="arc_rswa")
blocks = ml.install(model); E = blocks[0][1].gate.weight.shape[0]
if a.routers:
    from safetensors.torch import load_file
    rt = load_file(a.routers)
    for li, b in blocks:
        if str(li) in rt:
            b.gate.weight.data.copy_(rt[str(li)].to(b.gate.weight.dtype))
if a.mask:
    ml.set_mask(blocks, json.load(open(a.mask)), E)
for p in model.parameters():
    p.requires_grad_(False)
from peft import LoraConfig, get_peft_model
TARGET = r".*layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|in_proj_z|out_proj))"
model = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.0, target_modules=TARGET, bias="none"))
lora_params = [p for n, p in model.named_parameters() if p.requires_grad]
for p in lora_params:
    p.data = p.data.float()
log(f"LoRA params {sum(p.numel() for p in lora_params)/1e6:.1f}M on {sum(1 for n,_ in model.named_parameters() if 'lora_A' in n)} modules")
inner = model.base_model.model
inner.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
inner.config.use_cache = False
model.train()
opt = torch.optim.AdamW(lora_params, lr=a.lr, betas=(0.9, 0.99), weight_decay=0.0)

# host offload of frozen weights (pinned buffers, allocated once)
FROZEN = [p for p in model.parameters() if not p.requires_grad]
HOST = [torch.empty(p.shape, dtype=p.dtype, device="cpu", pin_memory=True) for p in FROZEN]
BUFS = [b for _, blk in blocks for b in ([blk.arc_keep] if blk.arc_keep is not None else [])]


def offload():
    for p, h in zip(FROZEN, HOST):
        h.copy_(p.data, non_blocking=True)
    torch.cuda.synchronize()
    for p, h in zip(FROZEN, HOST):
        p.data = h
    torch.cuda.empty_cache()


def onload():
    for p, h in zip(FROZEN, HOST):
        p.data = h.to(dev, non_blocking=True)
    torch.cuda.synchronize()


# ---------------------------------------------------------------- weight sync (merged LoRA, HF checkpoint names)
def export_merged(path):
    out = {}
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}):
            base = mod.base_layer.weight
            A = mod.lora_A["default"].weight.float(); Bm = mod.lora_B["default"].weight.float()
            w = (base.float().to(dev) + (Bm.to(dev) @ A.to(dev)) * mod.scaling["default"]).to(torch.bfloat16).cpu()
            hf = name.replace("base_model.model.model.", "model.language_model.") + ".weight"
            out[hf] = w.contiguous()
    from safetensors.torch import save_file
    save_file(out, path)
    return len(out)


# ---------------------------------------------------------------- rollouts
def rollout(tasks, step, want_logprobs=False, n=None, max_tokens=None):
    def one(t):
        body = {"model": a.served_name, "messages": [{"role": "user", "content": build_prompt(CH[t])}],
                "max_tokens": max_tokens or a.max_tokens, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "n": n or a.n,
                "return_token_ids": True}  # no per-request seed: with n > 1 it could repeat one sample
        if want_logprobs:
            body["logprobs"] = True
        for i in range(4):
            try:
                return t, post("/v1/chat/completions", body, timeout=7200)
            except Exception as e:  # noqa: BLE001
                log("rollout retry", t, e); time.sleep(15)
                if "HTTP 4" in str(e):   # a client error will not go away by retrying a 16k generation
                    break
        return t, None
    with ThreadPoolExecutor(len(tasks)) as ex:
        res = list(ex.map(one, tasks))
    groups = []
    for t, r in res:
        if r is None:
            continue
        g = []
        for ch in r["choices"]:
            msg = ch["message"]; content = msg.get("content") or ""; reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            pred = last_grid(content) or last_grid(reasoning[-4000:])
            ok = ch.get("finish_reason") == "stop" and pred == SOL[t][0]
            lp = [c["logprob"] for c in (ch.get("logprobs") or {}).get("content") or []] if want_logprobs else None
            g.append({"task": t, "prompt_ids": r["prompt_token_ids"], "ids": ch["token_ids"], "reward": float(ok),
                      "finish": ch.get("finish_reason"), "vllm_lp": lp})
        groups.append(g)
    return groups


def seq_logprobs(prompt_ids, ids, window=True):
    """Final hidden states predicting ids given prompt_ids, under the window. The window stays set on return: gradient
    checkpointing recomputes the forward during backward and must see the same mask."""
    P = len(prompt_ids); x = torch.tensor([prompt_ids + ids], device=dev)
    ra.set_window(P, a.W if window else None)
    return model.base_model.model.model(input_ids=x).last_hidden_state[0][P - 1:-1]


def lp_from_hidden(h, ids, chunk=2048):
    tgt = torch.tensor(ids, device=dev); out = []
    for c in range(0, h.shape[0], chunk):
        lg = model.base_model.model.lm_head(h[c:c + chunk]).float()
        out.append(torch.log_softmax(lg, -1).gather(-1, tgt[c:c + chunk, None])[:, 0])
    return torch.cat(out)


# ---------------------------------------------------------------- loop
flog = open(f"{a.out}/rl_log.jsonl", "a")
rng = random.Random(a.seed); order = []
offload()
start = 0
for f in sorted(os.listdir(a.out)):
    if f.startswith("adapter_step"):
        start = max(start, int(f[len("adapter_step"):]))
if start:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    set_peft_model_state_dict(model, load_file(f"{a.out}/adapter_step{start}/adapter_model.safetensors"))
    for p in lora_params:
        p.data = p.data.float()
    op = f"{a.out}/adapter_step{start}/optimizer.pt"
    if os.path.exists(op):
        opt.load_state_dict(torch.load(op))
    log("resumed from step", start, "(optimizer state restored)" if os.path.exists(op) else "(fresh optimizer)")
    # fast-forward the task sampler so a resume continues the task sequence instead of replaying it from the start
    # (before 10-22 every resume re-seeded the RNG and repeated the first task sets)
    for _ in range(start):
        if not order:
            order = TASKS[:]; rng.shuffle(order)
        del order[-min(a.tasks_per_step, len(order)):]
for step in range(start, a.steps):
    t0 = time.time()
    if not order:
        order = TASKS[:]; rng.shuffle(order)
    tasks = [order.pop() for _ in range(min(a.tasks_per_step, len(order)))]
    post("/wake_up")
    if step > 0:
        os.makedirs(os.path.dirname(a.sync_path), exist_ok=True)
        n = export_merged(a.sync_path)
        r = post("/collective_rpc", {"method": "arc_load", "args": [a.sync_path]})
        log("synced", n, "tensors", r)
    if step == start:   # exactness probe: 2 separate short requests with sampled-token log-probs (not in the batch)
        try:
            probe = [x for g in rollout(tasks[:2], step, want_logprobs=True, n=1, max_tokens=6144) for x in g]
        except Exception as e:  # noqa: BLE001
            log("exactness probe failed:", e); probe = []
    groups = rollout(tasks, step)
    t_roll = time.time() - t0
    post("/sleep?level=1")
    onload()
    rec = {"step": step + 1, "tasks": len(groups), "samples": sum(len(g) for g in groups)}
    rewards = [s["reward"] for g in groups for s in g]
    rec["reward"] = sum(rewards) / max(1, len(rewards))
    rec["cap_rate"] = sum(s["finish"] == "length" for g in groups for s in g) / max(1, len(rewards))
    rec["mean_len"] = sum(len(s["ids"]) for g in groups for s in g) / max(1, len(rewards))
    rec["solved_any"] = sum(any(s["reward"] for s in g) for g in groups)
    if step == start:  # exactness check: HF window log-probs vs vLLM sampled-token log-probs
        chk = []
        with torch.no_grad():
            for s in probe:
                if not s["vllm_lp"]:
                    continue
                v = torch.tensor(s["vllm_lp"], device=dev)
                hw = lp_from_hidden(seq_logprobs(s["prompt_ids"], s["ids"], True), s["ids"])
                hf = lp_from_hidden(seq_logprobs(s["prompt_ids"], s["ids"], False), s["ids"])
                n = min(len(v), len(hw))
                far = slice(min(n, a.W + 512), n)
                chk.append({"len": n, "mad_window": (hw[:n] - v[:n]).abs().mean().item(),
                            "mad_full": (hf[:n] - v[:n]).abs().mean().item(),
                            "mad_window_past_W": (hw[far] - v[far]).abs().mean().item() if far.start < n else None,
                            "mad_full_past_W": (hf[far] - v[far]).abs().mean().item() if far.start < n else None})
        rec["exactness"] = chk; log("exactness", json.dumps(chk))
    batch = []
    for g in groups:
        m = sum(s["reward"] for s in g) / len(g)
        for s in g:
            if abs(s["reward"] - m) > 1e-9:
                batch.append((s, s["reward"] - m))
    rec["trained_samples"] = len(batch)
    norm = max(1, sum(len(s["ids"]) for s, _ in batch))
    opt.zero_grad(set_to_none=True); loss_sum = 0.0; ntok = 0
    for s, adv in batch:
        h = seq_logprobs(s["prompt_ids"], s["ids"], True)
        hd = h.detach().requires_grad_(True)
        tgt = torch.tensor(s["ids"], device=dev)
        for c in range(0, hd.shape[0], 2048):
            lg = model.base_model.model.lm_head(hd[c:c + 2048]).float()
            lp = torch.log_softmax(lg, -1).gather(-1, tgt[c:c + 2048, None])[:, 0]
            l = -(adv * lp).sum() / norm
            l.backward(); loss_sum += l.item()
        h.backward(hd.grad); ntok += len(s["ids"])
    if batch:
        rec["grad_norm"] = torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item()
        opt.step()
    rec["loss"] = loss_sum; rec["t_rollout"] = round(t_roll); rec["t_step"] = round(time.time() - t0)
    offload()
    # adapter + optimizer every step (cheap; resume after an ARC-3 claim loses at most one step); merged weights for
    # the eval jobs every --save-every steps
    model.save_pretrained(f"{a.out}/adapter_step{step+1}")
    torch.save(opt.state_dict(), f"{a.out}/adapter_step{step+1}/optimizer.pt")
    if (step + 1) % a.save_every == 0 or step + 1 == a.steps:
        export_merged(f"{a.out}/merged_step{step+1}.safetensors")
    flog.write(json.dumps(rec) + "\n"); flog.flush()
    log(json.dumps({k: v for k, v in rec.items() if k != "exactness"}))
post("/wake_up")
log("DONE")
