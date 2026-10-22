#!/usr/bin/env python3
"""Gradient parity of the Gated-DeltaNet backward: fla kernel vs the fp32 torch reference (2026-10-22).

ARC-3 found fla 0.5.2's chunk_gated_delta_rule backward giving router gradients far from an exact torch reference on
Flash-Next (worst per-layer cosine 0.31). In transformers 5.17 the HF Qwen3.5-MoE DeltaNet calls the module global
`torch_chunk_gated_delta_rule`, which the hub-kernel decorator binds to fla's kernel whenever `fla` is importable (our
training image), so router KD and the RL trainer used fla's backward. This compares, on real calib traces with the same
masked model and KD loss as train_router.py, the router-weight gradients of
  fla     the kernel as used in training (optionally FLA_FLASH_QLA=0 via the environment)
  torch   transformers' torch reference (inspect.unwrap of the decorated function; computes in float32)
and reports per-layer cosine / norm ratio, the global cosine and the two forward losses.
Writes --out JSON. usage: fla_parity.py --model DIR --capture DIR --mask M [--routers R] --traces T --challenges C
"""
import argparse, inspect, json, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moe_lib as ml
from gen_client import build_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--capture", required=True); ap.add_argument("--mask", required=True)
ap.add_argument("--routers", default=None); ap.add_argument("--traces", required=True); ap.add_argument("--challenges", required=True)
ap.add_argument("--n", type=int, default=3); ap.add_argument("--max-len", type=int, default=8192)
ap.add_argument("--out", required=True)
a = ap.parse_args()
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
dev = os.environ.get("ARC_DEVICE", "cuda")

from transformers import AutoTokenizer
import transformers.models.qwen3_5_moe.modeling_qwen3_5_moe as qm
tok = AutoTokenizer.from_pretrained(a.model)
CH = json.load(open(a.challenges)); split = json.load(open(f"{a.capture}/split.json"))
seqs = [s for s in ml.load_traces(a.traces, tok, build_prompt, CH, max_len=10 ** 9) if s["task"] in set(split["rest"])
        and os.path.exists(f"{a.capture}/teacher/{s['task']}__{s['sample']}.pt") and s["resp_start"] + 512 < a.max_len]
seqs = seqs[:a.n]
log(f"{len(seqs)} traces, truncated to {a.max_len} tokens")

model = ml.load_text_model(a.model)
blocks = ml.install(model); E = blocks[0][1].gate.weight.shape[0]
for p in model.parameters():
    p.requires_grad_(False)
if a.routers:
    from safetensors.torch import load_file
    rt = load_file(a.routers)
    for li, b in blocks:
        if str(li) in rt:
            b.gate.weight.data.copy_(rt[str(li)].to(b.gate.weight.dtype))
ml.set_mask(blocks, json.load(open(a.mask)), E)
for li, b in blocks:
    b.gate.weight.data = b.gate.weight.data.float(); b.gate.weight.requires_grad_(True)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.train()

kernel_fn = qm.torch_chunk_gated_delta_rule
_raw = inspect.unwrap(kernel_fn)
_params = tuple(inspect.signature(_raw).parameters)


def torch_ref(*args, **kw):   # same kwarg filtering as the hub-kernel wrapper
    return _raw(*args, **{k: v for k, v in kw.items() if k in _params})
torch_ref.__module__ = _raw.__module__
import importlib.util
_fla = importlib.util.find_spec("fla") is not None
_flav = __import__("fla").__version__ if _fla else None
log("fla importable:", _fla, _flav, "(if True, the training path is fla's kernel) | FLA_FLASH_QLA =", os.environ.get("FLA_FLASH_QLA"))


def kd_loss_chunk(hc, tid, tlp):
    lq = torch.log_softmax(model.lm_head(hc).float(), -1)
    pt = tlp.float().exp(); qk = lq.gather(-1, tid.long())
    return -(pt * qk).sum(-1) - (1 - pt.sum(-1)).clamp_min(0) * torch.log1p(-qk.exp().sum(-1).clamp_max(1 - 1e-6))


def run(fn):
    qm.torch_chunk_gated_delta_rule = fn
    for _, b in blocks:
        b.gate.weight.grad = None
    tot = 0.0
    for s in seqs:
        ids = s["ids"][:a.max_len]; r0 = s["resp_start"]
        T = torch.load(f"{a.capture}/teacher/{s['task']}__{s['sample']}.pt")
        h = model.model(input_ids=torch.tensor([ids], device=dev)).last_hidden_state[0]
        hr = h[r0 - 1:len(ids) - 1]; n = hr.shape[0]
        hd = hr.detach().requires_grad_(True)
        for c in range(0, n, 2048):
            e = min(c + 2048, n)   # teacher arrays cover the untruncated response; slice to the truncated length
            l = kd_loss_chunk(hd[c:e], T["ids"][c:e].to(dev), T["lp"][c:e].to(dev)).sum() / n
            l.backward(); tot += l.item()
        hr.backward(hd.grad)
    qm.torch_chunk_gated_delta_rule = kernel_fn
    return tot / len(seqs), {li: b.gate.weight.grad.detach().float().cpu().clone() for li, b in blocks}


t0 = time.time(); loss_k, g_k = run(kernel_fn); log(f"kernel path: loss {loss_k:.6f} ({time.time()-t0:.0f}s)")
t0 = time.time(); loss_t, g_t = run(torch_ref); log(f"torch reference: loss {loss_t:.6f} ({time.time()-t0:.0f}s)")
per = {}
for li, _ in blocks:
    a_, b_ = g_k[li].flatten(), g_t[li].flatten()
    per[li] = {"cos": torch.nn.functional.cosine_similarity(a_, b_, dim=0).item(),
               "norm_ratio": (a_.norm() / b_.norm().clamp_min(1e-30)).item(), "ref_norm": b_.norm().item()}
ga = torch.cat([g_k[li].flatten() for li, _ in blocks]); gb = torch.cat([g_t[li].flatten() for li, _ in blocks])
res = {"fla": _flav, "FLA_FLASH_QLA": os.environ.get("FLA_FLASH_QLA"),
       "n_traces": len(seqs), "max_len": a.max_len, "loss_kernel": loss_k, "loss_torch": loss_t,
       "global_cos": torch.nn.functional.cosine_similarity(ga, gb, dim=0).item(),
       "worst_layer_cos": min(v["cos"] for v in per.values()), "per_layer": per}
json.dump(res, open(a.out, "w"), indent=1)
log(f"global cos {res['global_cos']:.4f}, worst layer cos {res['worst_layer_cos']:.4f}")
log("per layer cos: " + " ".join(f"{li}:{per[li]['cos']:.3f}" for li, _ in blocks))
log("DONE")
