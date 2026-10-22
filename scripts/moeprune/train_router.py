#!/usr/bin/env python3
"""Router recovery after expert pruning: train only the MoE router weights of the pruned model (2026-10-20).

The pruned model runs in masked mode (all experts resident, dropped ones unroutable; same function as physical
removal), so each layer can also compute the original model's MoE output on the student's own input as a free local
target. Loss per step, on the response tokens of the base model's own traces (capture.py "rest" split):
  KD     cross-entropy of the student against the recorded teacher top-K distribution + a tail bucket
         (= KL(teacher || student) up to a constant, restricted to the teacher's top K plus "everything else")
  local  mean over layers of ||y_student - y_teacher||^2 / ||y_teacher||^2 (MoE block outputs incl. shared expert;
         teacher = original router + all experts on the student's own input; the input is not detached, so the term
         also reaches earlier routers)
  --local-mode teacher_inputs (with --kd-weight 0): purely layer-local fitting. The main path is the original model,
         each layer's pruned router is fitted on the detached teacher-trajectory input against the unpruned layer
         output; no gradient through the stack (the ARC-3 Flash-Next design, for a head-to-head)
  --local-mode student_inputs (with --kd-weight 0): the same layer-local fit, but the main path is the PRUNED model, so
         each router is fitted on the input the pruned stack actually produces (sequential calibration, still no
         gradient through the stack; feasible on Flash-Next from captures of the pruned model)
  total = KD + --local-weight * local
Held-out KL(base || pruned) on capture.py's "held" traces is measured before training and every --eval-every steps.
Output: --out/routers.safetensors (tensor "<layer>" = full [E, hidden] router, trained rows on kept experts) for the
vLLM ARC_MOE_ROUTER patch, mask.json copy, train_log.jsonl.
usage: train_router.py --model DIR --capture DIR --mask masks/X.json --traces calib.jsonl --challenges C --out DIR
"""
import argparse, json, math, os, random, shutil, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moe_lib as ml
from gen_client import build_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--capture", required=True); ap.add_argument("--mask", required=True)
ap.add_argument("--traces", required=True); ap.add_argument("--challenges", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=300); ap.add_argument("--tokens-per-step", type=int, default=32768)
ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--warmup", type=int, default=20)
ap.add_argument("--local-weight", type=float, default=1.0); ap.add_argument("--kd-weight", type=float, default=1.0)
ap.add_argument("--eval-every", type=int, default=100); ap.add_argument("--max-len", type=int, default=20000)
ap.add_argument("--max-held", type=int, default=24)
ap.add_argument("--local-mode", default="student", choices=["student", "teacher_inputs", "student_inputs"])
ap.add_argument("--bf16-routers", action="store_true", help="step the router weights in bf16 (the pre-10-21 behaviour; "
                "updates below half an ulp are lost)")
ap.add_argument("--window", type=int, default=0, help="if > 0 and a trace is longer: run all but its last WINDOW tokens "
                "with no grad (frozen cache) and train on the window only; activation memory then scales with WINDOW")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
dev = os.environ.get("ARC_DEVICE", "cuda")

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model)
CH = json.load(open(a.challenges)); split = json.load(open(f"{a.capture}/split.json"))
seqs = ml.load_traces(a.traces, tok, build_prompt, CH, max_len=a.max_len)
train = [s for s in seqs if s["task"] in set(split["rest"]) and os.path.exists(f"{a.capture}/teacher/{s['task']}__{s['sample']}.pt")]
held = [s for s in seqs if s["task"] in set(split["held"])][:a.max_held]
log(f"train seqs {len(train)} ({sum(len(s['ids']) for s in train)} tok), held {len(held)}")

mask = json.load(open(a.mask)); shutil.copy(a.mask, f"{a.out}/mask.json")
model = ml.load_text_model(a.model)
blocks = ml.install(model); E = blocks[0][1].gate.weight.shape[0]
for p in model.parameters():
    p.requires_grad_(False)
orig = {li: b.gate.weight.detach().clone() for li, b in blocks}
params = []
for li, b in blocks:
    if str(li) in mask["keep"]:
        # fp32 master copy (cast to bf16 in the forward): router weights are ~0.01, so an lr 2e-5 AdamW step is below half
        # a bf16 ulp and rounds away. Stepped in bf16, only entries with |w| < 0.004 ever changed (10-21 check: 33 % of
        # kept-row entries changed, 0.0 % of those with |w| >= 0.008). Rounded to bf16 only when saved for vLLM.
        if not a.bf16_routers:
            b.gate.weight.data = b.gate.weight.data.float()
        b.gate.weight.requires_grad_(True); params.append(b.gate.weight)
if a.kd_weight > 0:   # layer-local mode backprops inside each layer; nothing to checkpoint
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.config.use_cache = False


@torch.no_grad()
def held_kl():
    model.eval()
    cur = {li: b.gate.weight.data.clone() for li, b in blocks}
    base = []
    ml.set_mask(blocks, None, E)
    for li, b in blocks:
        b.gate.weight.data.copy_(orig[li])
    for s in held:
        base.append(model.model(input_ids=torch.tensor([s["ids"]], device=dev)).last_hidden_state[0][s["resp_start"] - 1:-1].clone())
    for li, b in blocks:
        b.gate.weight.data.copy_(cur[li])
    ml.set_mask(blocks, mask, E)
    tot = n = 0
    for s, hb in zip(held, base):
        hp = model.model(input_ids=torch.tensor([s["ids"]], device=dev)).last_hidden_state[0][s["resp_start"] - 1:-1]
        t, m = ml.kl_from_hidden(model, hb, hp); tot += t; n += m
    model.train()
    return tot / n


def kd_loss_chunk(hc, tid, tlp):
    """hc [c, H] student hidden; tid/tlp [c, K] teacher top-K ids / log-probs."""
    lq = torch.log_softmax(model.lm_head(hc).float(), -1)
    pt = tlp.float().exp()
    qk = lq.gather(-1, tid.long())
    tail_p = (1 - pt.sum(-1)).clamp_min(0)
    tail_q = torch.log1p(-qk.exp().sum(-1).clamp_max(1 - 1e-6))
    return -(pt * qk).sum(-1) - tail_p * tail_q


opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
flog = open(f"{a.out}/train_log.jsonl", "a")
from safetensors.torch import save_file


def save_routers(path):
    save_file({str(li): b.gate.weight.detach().to(torch.bfloat16).cpu().contiguous() for li, b in blocks}, path)
    if not a.bf16_routers:   # the fp32 masters too (for continued training / inspection)
        save_file({str(li): b.gate.weight.detach().float().cpu().contiguous() for li, b in blocks},
                  path.replace(".safetensors", "_fp32.safetensors"))


k0 = held_kl(); log(f"held KL before training {k0:.4f}"); flog.write(json.dumps({"step": 0, "held_kl": k0}) + "\n"); flog.flush()
best_kl, best_step = k0, 0
save_routers(f"{a.out}/routers_best.safetensors")   # step 0 = original routers (masked only)
ml.set_mask(blocks, mask, E)
for li, b in blocks:
    b.arc_teacher_w = orig[li]; b.arc_local_mode = a.local_mode
model.train()
rng = random.Random(1); order = []
t0 = time.time()
for step in range(1, a.steps + 1):
    opt.zero_grad(set_to_none=True); ntok = 0; kd_sum = loc_sum = 0.0; npos = 0
    while ntok < a.tokens_per_step:
        if not order:
            order = list(range(len(train))); rng.shuffle(order)
        s = train[order.pop()]
        T = torch.load(f"{a.capture}/teacher/{s['task']}__{s['sample']}.pt")
        ml.LOCAL_LOSSES.clear()
        if a.kd_weight == 0:   # layer-local: each layer backprops loss * scale itself (mean over layers, token-weighted)
            ml.LOCAL_IMMEDIATE_SCALE = a.local_weight * min(len(s["ids"]), a.window or len(s["ids"])) / a.tokens_per_step / len(params)
        ids = s["ids"]; r0 = s["resp_start"]; Tn = len(ids)
        split = Tn - a.window if a.window and Tn - a.window > 1 else 0
        if split:   # no-grad prefix, grad window; KD on window positions that predict response tokens
            cache = ml.prefix_cache(model, torch.tensor([ids[:split]], device=dev))
            hw = model.model(input_ids=torch.tensor([ids[split:]], device=dev), past_key_values=cache,
                             use_cache=True).last_hidden_state[0]
            a0 = max(split, r0 - 1)
            h = None; hr = hw[a0 - split:Tn - 1 - split]
            toff = a0 - (r0 - 1)   # offset into the teacher arrays (indexed from position r0 - 1)
        else:
            h = model.model(input_ids=torch.tensor([ids], device=dev)).last_hidden_state[0]
            hr = h[r0 - 1:-1]; toff = 0
        ml.LOCAL_IMMEDIATE_SCALE = None
        ntrain = Tn - split
        local = torch.stack(ml.LOCAL_LOSSES).mean(); ml.LOCAL_LOSSES.clear()
        hd = hr.detach().requires_grad_(True); n = hd.shape[0]
        if a.kd_weight == 0:   # layer-local only: gradients already accumulated inside the layers
            loc_sum += local.item() * ntrain; ntok += ntrain; npos += n
            continue
        for c in range(0, n, 2048):
            l = kd_loss_chunk(hd[c:c + 2048], T["ids"][toff + c:toff + c + 2048].to(dev),
                              T["lp"][toff + c:toff + c + 2048].to(dev)).sum() / a.tokens_per_step * a.kd_weight
            l.backward(); kd_sum += l.item() * a.tokens_per_step / a.kd_weight
        w = ntrain / a.tokens_per_step
        torch.autograd.backward([hr, local * a.local_weight * w], [hd.grad, None])
        loc_sum += local.item() * ntrain; ntok += ntrain; npos += n
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step(); sched.step()
    rec = {"step": step, "kd": kd_sum / npos, "local": loc_sum / ntok, "tokens": ntok, "lr": sched.get_last_lr()[0],
           "s_per_step": round((time.time() - t0) / step, 1)}
    if step % a.eval_every == 0 or step == a.steps:
        for li, b in blocks:
            b.arc_teacher_w = None
        rec["held_kl"] = held_kl()
        if rec["held_kl"] < best_kl:
            best_kl, best_step = rec["held_kl"], step; save_routers(f"{a.out}/routers_best.safetensors")
        for li, b in blocks:
            b.arc_teacher_w = orig[li]
    flog.write(json.dumps(rec) + "\n"); flog.flush()
    if step % 10 == 0 or "held_kl" in rec:
        log(json.dumps(rec))

save_routers(f"{a.out}/routers_last.safetensors")
os.replace(f"{a.out}/routers_best.safetensors", f"{a.out}/routers.safetensors")   # routers.safetensors = best held-out KL
if os.path.exists(f"{a.out}/routers_best_fp32.safetensors"):
    os.replace(f"{a.out}/routers_best_fp32.safetensors", f"{a.out}/routers_fp32.safetensors")
json.dump({"held_kl_before": k0, "best_held_kl": best_kl, "best_step": best_step}, open(f"{a.out}/best.json", "w"))
log("DONE", f"best held KL {best_kl:.5f} at step {best_step} (before {k0:.5f})")
