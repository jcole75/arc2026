"""Shared HF-side machinery for MoE expert pruning + router recovery on Qwen3.5/3.6 MoE (2026-10-20).

One replacement forward for Qwen3_5MoeSparseMoeBlock, controlled by attributes set on each block:
  blk.arc_keep        bool [E] or None : masked mode; dropped experts get logit -inf (identical to physical removal:
                                         softmax + top-k + renormalisation over the kept experts only)
  blk.arc_stats       dict or None     : accumulate routing statistics under the block's *current* routing
  blk.arc_probe       list[bool [E]]   : also run each candidate keep-mask and accumulate the local output error
  blk.arc_teacher_w   tensor or None   : frozen original router weight; when set (router training), the block also
                                         computes the unpruned MoE output as a no-grad local target and appends
                                         ||y_student - y_teacher||^2 / ||y_teacher||^2 to LOCAL_LOSSES. The student input is
                                         NOT detached, so this term also sends gradient to earlier layers' routers.
  blk.arc_local_mode  "student" (default), "teacher_inputs" or "student_inputs": with arc_teacher_w set,
                                         "student_inputs" runs the PRUNED model on the main path and fits each router on
                                         its own detached (student-trajectory) input against the unpruned layer output on
                                         that same input: layer-local, no gradient through the stack, but it sees the
                                         error accumulated by the pruned layers below (GPTQ-style sequential calibration).
                                         "teacher_inputs" runs the ORIGINAL
                                         model on the main path (every layer sees teacher-trajectory inputs) and fits the
                                         pruned router on the detached input: purely layer-local fitting, no gradient
                                         through the stack (the ARC-3 Flash-Next router-recovery design)
Statistics per expert (E = num_experts):
  count   tokens that selected the expert (top-k)
  mass    sum of its renormalised top-k weights
  soft    sum of its full-softmax probability over all tokens
  reap    sum over routed tokens of weight * ||expert output||  (REAP saliency numerator; divide by count)
  ean     sum over routed tokens of ||expert output||
Physical pruning (slice expert tensors + router rows, per-layer counts) is in physical_prune().
"""
import json, math, re
import torch
import torch.nn.functional as F

LOCAL_LOSSES = []
# teacher_inputs mode: if set, each layer back-propagates its (purely local) loss x this scale immediately and keeps
# only the value, so no layer graph outlives its own forward (40 layers of expert activations would not fit)
LOCAL_IMMEDIATE_SCALE = None


def _pair_outputs(experts, x, idx):
    """Unweighted expert outputs for every (token, k) pair: [T, K, H] (grouped_mm, same math as transformers)."""
    from transformers.integrations.moe import _grouped_linear
    T, K = idx.shape
    if not x.is_cuda or torch.cuda.get_device_capability(x.device)[0] < 9:   # no torch._grouped_mm before sm90: loop
        out = torch.zeros(T, K, x.shape[-1], dtype=x.dtype, device=x.device)
        for e in idx.unique().tolist():
            t, k = torch.where(idx == e)
            g, u = F.linear(x[t], experts.gate_up_proj[e]).chunk(2, dim=-1)
            out[t, k] = F.linear(experts.act_fn(g) * u, experts.down_proj[e])
        return out
    flat = idx.reshape(-1)
    tok = torch.arange(T, device=x.device).unsqueeze(1).expand(-1, K).reshape(-1)
    perm = torch.argsort(flat)
    inv = torch.empty_like(perm); inv[perm] = torch.arange(perm.numel(), device=x.device)
    eg = flat[perm]
    counts = torch.bincount(eg, minlength=experts.gate_up_proj.shape[0])
    offs = torch.cumsum(counts, 0, dtype=torch.int32)
    h = _grouped_linear(x[tok[perm]], experts.gate_up_proj, offs, bias=None, is_transposed=False)
    g, u = h.chunk(2, dim=-1)
    h = experts.act_fn(g) * u
    h = _grouped_linear(h, experts.down_proj, offs, bias=None, is_transposed=False)
    return h[inv].view(T, K, -1)


def _route(blk, x, weight, keep):
    logits = F.linear(x, weight.to(x.dtype))   # router may hold an fp32 master copy during training
    if keep is not None:
        logits = logits.masked_fill(~keep, float("-inf"))
    probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
    topv, topi = torch.topk(probs, blk.gate.top_k, dim=-1)
    topv = topv / topv.sum(-1, keepdim=True)
    return probs, topv.to(x.dtype), topi


def arc_moe_forward(self, hidden_states):
    B, S, H = hidden_states.shape
    x = hidden_states.reshape(-1, H)
    shared = torch.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
    keep = getattr(self, "arc_keep", None)
    tw = getattr(self, "arc_teacher_w", None)
    lmode = getattr(self, "arc_local_mode", "student")
    if tw is not None and lmode in ("teacher_inputs", "student_inputs") and torch.is_grad_enabled():
        with torch.no_grad():
            _, wt, it = _route(self, x, tw, None)
            yt = self.experts(x, it, wt)
        xs = x.detach()
        _, w2, i2 = _route(self, xs, self.gate.weight, keep)
        ys = self.experts(xs, i2, w2); sh = shared.detach()
        loss = (((ys + sh).float() - (yt + sh).float()).pow(2).sum(-1).mean()
                / (yt + sh).float().pow(2).sum(-1).mean().clamp_min(1e-6))
        if LOCAL_IMMEDIATE_SCALE is not None:
            (loss * LOCAL_IMMEDIATE_SCALE).backward(); loss = loss.detach()
        LOCAL_LOSSES.append(loss)
        main = yt if lmode == "teacher_inputs" else ys.detach()   # which trajectory feeds the next layer
        return (main + shared.detach()).reshape(B, S, H)
    probs, w, idx = _route(self, x, self.gate.weight, keep)
    st = getattr(self, "arc_stats", None)
    probe = getattr(self, "arc_probe", None)
    if st is not None:
        with torch.no_grad():
            pairs = _pair_outputs(self.experts, x, idx)                       # [T, K, H]
            y = (pairs * w.unsqueeze(-1)).sum(1)
            nrm = pairs.float().norm(dim=-1)                                  # [T, K]
            E = probs.shape[-1]; fi = idx.reshape(-1)
            st["count"] += torch.bincount(fi, minlength=E).double()
            st["mass"].index_add_(0, fi, w.reshape(-1).double())
            st["soft"] += probs.sum(0).double()
            st["reap"].index_add_(0, fi, (w.float() * nrm).reshape(-1).double())
            st["ean"].index_add_(0, fi, nrm.reshape(-1).double())
            if "maxabs" in st:   # largest |output coordinate| per expert (super-expert detection, arXiv "Super Experts")
                st["maxabs"].index_reduce_(0, fi, pairs.float().abs().amax(-1).reshape(-1).double(), "amax")
            st["tokens"] += x.shape[0]
            st["ynorm2"] += y.float().pow(2).sum().item()
            st["xnorm2"] += x.float().pow(2).sum().item()
            if probe:
                for j, km in enumerate(probe):
                    _, w2, i2 = _route(self, x, self.gate.weight, km)
                    y2 = self.experts(x, i2, w2)
                    st["probe_err"][j] += (y2.float() - y.float()).pow(2).sum().item()
    else:
        y = self.experts(x, idx, w)
    if tw is not None and torch.is_grad_enabled():
        with torch.no_grad():
            _, wt, it = _route(self, x, tw, None)
            yt = self.experts(x, it, wt) + shared
        ys = y + shared
        LOCAL_LOSSES.append((ys.float() - yt.float()).pow(2).sum(-1).mean() / yt.float().pow(2).sum(-1).mean().clamp_min(1e-6))
    return (y + shared).reshape(B, S, H)


def moe_blocks(model):
    """[(layer_idx, block)] for every sparse MoE block of the text model."""
    out = []
    for name, mod in model.named_modules():
        if type(mod).__name__.endswith("SparseMoeBlock"):
            m = re.search(r"layers\.(\d+)\.mlp$", name)
            if m and "mtp" not in name:
                out.append((int(m.group(1)), mod))
    out.sort(key=lambda t: t[0])
    return out


def install(model):
    blocks = moe_blocks(model)
    assert blocks, "no MoE blocks found"
    cls = type(blocks[0][1])
    if getattr(cls, "_arc_installed", False) is False:
        cls.forward = arc_moe_forward
        cls._arc_installed = True
    for _, b in blocks:
        b.arc_keep = None; b.arc_stats = None; b.arc_probe = None; b.arc_teacher_w = None
    return blocks


def new_stats(E, nprobe=0, device=None):
    import os
    device = device or os.environ.get("ARC_DEVICE", "cuda")
    z = lambda: torch.zeros(E, dtype=torch.float64, device=device)
    return {"count": z(), "mass": z(), "soft": z(), "reap": z(), "ean": z(), "tokens": 0,
            "ynorm2": 0.0, "xnorm2": 0.0, "probe_err": [0.0] * nprobe}


def stats_to_json(st):
    return {k: (v.tolist() if torch.is_tensor(v) else v) for k, v in st.items()}


def set_mask(blocks, keep_spec, E):
    """keep_spec: {"keep": {"<layer>": [ids]}} (as written by allocate.py) or None to clear."""
    for li, b in blocks:
        ids = None if keep_spec is None else keep_spec["keep"].get(str(li))
        if ids is None:
            b.arc_keep = None
        else:
            m = torch.zeros(E, dtype=torch.bool, device=b.gate.weight.device); m[torch.tensor(ids, device=m.device)] = True
            b.arc_keep = m


def use_torch_gdn():
    """Route the HF Qwen3.5/3.6 Gated-DeltaNet through transformers' fp32 torch reference instead of the fla kernel it binds
    when fla is installed (ARC-3 measured fla 0.5.2 router-gradient cosines down to 0.31 per layer on Flash-Next; see
    fla_parity.py). Slower, exact. Enabled by ARC_DEVICE-independent env ARC_GDN_TORCH=1 in load_text_model."""
    import inspect
    import transformers.models.qwen3_5_moe.modeling_qwen3_5_moe as qm
    for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):
        raw = inspect.unwrap(getattr(qm, name)); params = tuple(inspect.signature(raw).parameters)

        def ref(*args, _raw=raw, _params=params, **kw):
            return _raw(*args, **{k: v for k, v in kw.items() if k in _params})
        setattr(qm, name, ref)


def load_text_model(path, device=None, dtype=torch.bfloat16, experts_impl=None, attn_impl="sdpa"):
    """Text-only Qwen3.5/3.6 MoE causal LM from a (VLM) checkpoint: model.language_model.* -> model.*; vision + MTP dropped."""
    from transformers import AutoConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM
    import os
    experts_impl = experts_impl or os.environ.get("ARC_EXPERTS_IMPL") or (
        "grouped_mm" if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9 else "eager")
    device = device or os.environ.get("ARC_DEVICE", "cuda")
    if os.environ.get("ARC_GDN_TORCH") == "1":
        use_torch_gdn(); print("ARC_GDN_TORCH=1: Gated-DeltaNet on the fp32 torch reference (not fla)", flush=True)
    cfg = AutoConfig.from_pretrained(path)
    tcfg = getattr(cfg, "text_config", cfg)
    tcfg._experts_implementation = experts_impl
    model = Qwen3_5MoeForCausalLM.from_pretrained(
        path, config=tcfg, dtype=dtype, device_map=device, attn_implementation=attn_impl,
        experts_implementation=experts_impl,
        key_mapping={r"^model\.language_model\.": "model.", r"^lm_head\.": "lm_head."})
    model.eval()
    return model


def physical_prune(model, keep_spec):
    """Slice experts + router rows per layer in place (per-layer expert counts). keep ids are kept in sorted order."""
    for li, b in moe_blocks(model):
        ids = keep_spec["keep"].get(str(li))
        if ids is None:
            continue
        ix = torch.tensor(sorted(ids), device=b.gate.weight.device)
        b.gate.weight = torch.nn.Parameter(b.gate.weight.data.index_select(0, ix).contiguous(), requires_grad=False)
        b.gate.num_experts = len(ix)
        b.experts.gate_up_proj = torch.nn.Parameter(b.experts.gate_up_proj.data.index_select(0, ix).contiguous(), requires_grad=False)
        b.experts.down_proj = torch.nn.Parameter(b.experts.down_proj.data.index_select(0, ix).contiguous(), requires_grad=False)
        b.experts.num_experts = len(ix)
        b.arc_keep = None
    torch.cuda.empty_cache()


# ---------------------------------------------------------------- long sequences: no-grad prefix + grad window
def prefix_cache(model, prefix_ids):
    """Run the prefix with no grad (eval mode) and return its hybrid cache (attention KV + DeltaNet conv/recurrent state),
    frozen: later forwards read it but never write to it, so a gradient-checkpoint recompute of the window sees the same
    cache as the first pass (transformers 5.17 cache API)."""
    from transformers import DynamicCache
    was_training = model.training
    model.eval()
    cache = DynamicCache(config=model.config)
    with torch.no_grad():
        model.model(input_ids=prefix_ids, past_key_values=cache, use_cache=True)
    model.train(was_training)
    for L in cache.layers:
        if getattr(L, "is_initialized", False) and getattr(L, "keys", None) is not None and L.keys.numel():
            k0, v0 = L.keys, L.values
            L.update = (lambda key_states, value_states, *a, _k=k0, _v=v0, **kw:
                        (torch.cat([_k, key_states], dim=-2), torch.cat([_v, value_states], dim=-2)))
        if hasattr(L, "conv_states"):
            cs = {i: (L.conv_states[i].clone() if L.conv_states[i] is not None else None) for i in range(len(L.conv_states))}
            L.update_conv_state = (lambda conv_states, state_idx=0, conv_kernel_size=None, _cs=cs, **kw:
                                   torch.cat([_cs[state_idx], conv_states], dim=-1))
            L.update_recurrent_state = lambda recurrent_states, state_idx=0, **kw: recurrent_states
    # let HF gradient checkpointing keep the (read-only) cache
    for lay in model.model.layers:
        type(lay)._can_checkpoint_with_cache = True
    return cache


# ---------------------------------------------------------------- data
def chat_prefix(tok, prompt):
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)


def trace_ids(tok, prompt, reasoning, content):
    """Token ids of prompt + the model's own thinking trace + answer, and the response start index."""
    pre = chat_prefix(tok, prompt)
    if pre.rstrip().endswith("<think>"):
        resp = reasoning.strip("\n") + "\n</think>\n\n" + content.strip() + "<|im_end|>"
    else:
        resp = "<think>\n" + reasoning.strip("\n") + "\n</think>\n\n" + content.strip() + "<|im_end|>"
    a = tok(pre, add_special_tokens=False)["input_ids"]
    b = tok(resp, add_special_tokens=False)["input_ids"]
    return a + b, len(a)


def load_traces(jsonl, tok, build_prompt, challenges, max_len=20000, only_correct=False, finished_only=True):
    seqs = []
    for line in open(jsonl):
        r = json.loads(line)
        if finished_only and r.get("finish") != "stop":
            continue
        if only_correct and not r["correct"]:
            continue
        ids, p = trace_ids(tok, build_prompt(challenges[r["task"]]), r["reasoning"], r["content"])
        if len(ids) <= max_len:
            seqs.append({"task": r["task"], "sample": r["sample"], "ids": ids, "resp_start": p, "correct": r["correct"]})
    return seqs


def chunked_logprobs(model, hidden, chunk=1024):
    """log-softmax of lm_head over hidden [T, H] in chunks (float32), yields (start, logp[c, V])."""
    for s in range(0, hidden.shape[0], chunk):
        yield s, torch.log_softmax(model.lm_head(hidden[s:s + chunk]).float(), dim=-1)


def kl_from_hidden(model, h_ref, h_new, chunk=1024):
    """Sum over positions of KL(p_ref || p_new) and the number of positions."""
    tot = 0.0
    for s in range(0, h_ref.shape[0], chunk):
        lp = torch.log_softmax(model.lm_head(h_ref[s:s + chunk]).float(), -1)
        lq = torch.log_softmax(model.lm_head(h_new[s:s + chunk]).float(), -1)
        tot += (lp.exp() * (lp - lq)).sum().item()
    return tot, h_ref.shape[0]
