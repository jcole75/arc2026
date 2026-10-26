#!/usr/bin/env python3
"""FN RL serving checks (2026-10-25, before porting rl_memhole to Flash-Next).  Runs against fnx_acc's ``rlcheck`` arm: the pruned
model with BF16 dense, ``--enable-sleep-mode``, VLLM_SERVER_DEV_MODE=1, ``--worker-extension-cls arc2_fnx_plugins.weight_sync.ArcWeightSync``.

a. sleep(level 1) / wake_up restores the model: greedy token ids and logprobs identical before and after.
b. weight sync through the model's own load_weights (``arc_load``): an identity sync (the checkpoint's own BF16 target tensors) leaves
   greedy outputs identical; a perturbed sync of two projections changes exactly the fused parameters that hold them (fingerprints) and
   changes the outputs; syncing the identity back restores them exactly.
c. HF vs vLLM log-probs of temperature-1 samples (the on-policy gap PG would see): vLLM's raw prompt_logprobs of prompt + sample vs
   router_kd's loader (Albucino W4 + FP8 PLE, the same mask, torch_segmented GDN), run while the server sleeps.
Writes <out>/rl_check.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

TARGETS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
           "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj")


def pick(entry, token_id):
    """The actual token's logprob from one prompt_logprobs entry (None for the first position)."""
    if not entry:
        return None
    e = entry.get(str(token_id)) or entry.get(token_id)
    if e is None:
        raise KeyError(f"token {token_id} not in prompt_logprobs entry {list(entry)[:3]}")
    return e["logprob"]


def tolerant(a, post, tasks, msgs, res, save, log) -> int:
    """Raw prompt log-probs of fixed token sequences (prompt + a greedy completion fixed once), batch size 1, compared by |delta|
    against the server's own run-to-run noise (three null repeats).  Positive controls: one layer's q_proj x 1.5 (small) and every
    attention layer's o_proj x 0.5 (large, must move the log-probs far beyond the noise); then the identity restores."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    seqs = []
    for t in tasks:
        r = post("/v1/chat/completions", {"model": a.model, "messages": msgs[t], "max_tokens": 1024, "temperature": 0.0,
                                          "return_token_ids": True, "chat_template_kwargs": {"reasoning_effort": "xhigh"}})
        seqs.append(r["prompt_token_ids"] + r["choices"][0]["token_ids"])

    def lps():
        out = []
        for ids in seqs:   # one request at a time (batch size 1)
            r = post("/v1/completions", {"model": a.model, "prompt": ids, "max_tokens": 1, "prompt_logprobs": 0, "temperature": 0.0})
            # prompt_logprobs entries are {token_id: {...}} and also hold the top-1 token when it differs: key by the actual id
            out.append([pick(d, tid) for d, tid in zip(r["choices"][0]["prompt_logprobs"], ids)])
        return out

    def cmp(x, y):
        d = sorted(abs(p - q) for u, v in zip(x, y) for p, q in zip(u, v) if p is not None and q is not None)
        n = len(d)
        return {"tokens": n, "mean_abs": sum(d) / n, "median_abs": d[n // 2], "p90_abs": d[int(n * 0.9)], "p99_abs": d[int(n * 0.99)],
                "max_abs": d[-1], "frac_gt_0.5": sum(x > 0.5 for x in d) / n,
                "nll": -sum(p for u in y for p in u if p is not None) / max(1, sum(p is not None for u in y for p in u))}

    base = lps()
    res["t_null"] = [cmp(base, lps()) for _ in range(3)]
    post("/sleep?level=1")
    post("/wake_up")
    res["t_sleep_wake"] = cmp(base, lps())
    wm = json.loads((a.hybrid / "model.safetensors.index.json").read_text())["weight_map"]
    names = sorted(n for n in wm if any(n.endswith(t + ".weight") for t in TARGETS) and not n.startswith("mtp."))
    ident = {}
    for n in names:
        with safe_open(str(a.hybrid / wm[n]), framework="pt") as fh:
            ident[n] = fh.get_tensor(n).contiguous()
    sync = a.sync_dir  # must be visible to the server process (a shared mount when the server runs in another container)
    sync.mkdir(parents=True, exist_ok=True)
    save_file(ident, str(sync / "identity.safetensors"))
    post("/collective_rpc", {"method": "arc_load", "args": [str(sync / "identity.safetensors")]})
    res["t_identity_sync"] = cmp(base, lps())
    q = next(n for n in names if n.endswith("self_attn.q_proj.weight"))
    save_file({q: (ident[q].float() * 1.5).to(ident[q].dtype)}, str(sync / "q15.safetensors"))
    post("/collective_rpc", {"method": "arc_load", "args": [str(sync / "q15.safetensors")]})
    res["t_q_proj_x1.5_one_layer"] = dict(cmp(base, lps()), tensor=q)
    post("/collective_rpc", {"method": "arc_load", "args": [str(sync / "identity.safetensors")]})
    os_ = [n for n in names if n.endswith("self_attn.o_proj.weight")]
    save_file({n: (ident[n].float() * 0.5).to(ident[n].dtype) for n in os_}, str(sync / "o05.safetensors"))
    post("/collective_rpc", {"method": "arc_load", "args": [str(sync / "o05.safetensors")]})
    res["t_o_proj_x0.5_all_attn"] = dict(cmp(base, lps()), tensors=len(os_))
    post("/collective_rpc", {"method": "arc_load", "args": [str(sync / "identity.safetensors")]})
    res["t_restored"] = cmp(base, lps())
    nm = max(x["mean_abs"] for x in res["t_null"])
    nmed = max(x["median_abs"] for x in res["t_null"])
    nlls = [x["nll"] for x in res["t_null"]]
    nll0, spread = sum(nlls) / len(nlls), max(nlls) - min(nlls)
    tol = max(1e-3, 1.5 * nm)
    res["noise"] = {"null_mean_abs_max": nm, "null_median_abs_max": nmed, "null_nll_mean": nll0, "null_nll_spread": spread,
                    "tolerance_mean_abs": tol}
    big = res["t_o_proj_x0.5_all_attn"]
    # the server's run-to-run noise is heavy-tailed (fnxrlcheck-004: median |d| 6e-4 but 6 % of tokens > 0.5 between identical batch-1
    # requests), so the large control is judged on the sequence NLL, which the noise barely moves (spread 0.005), and the mean |d|;
    # sleep/wake, identity and restore must also keep the NLL within 3 x the null spread
    near = lambda x: abs(x["nll"] - nll0) <= max(3 * spread, 0.01)  # noqa: E731
    res["pass"] = {"sleep_wake": res["t_sleep_wake"]["mean_abs"] <= tol and near(res["t_sleep_wake"]),
                   "identity_sync": res["t_identity_sync"]["mean_abs"] <= tol and near(res["t_identity_sync"]),
                   "large_control_moves": abs(big["nll"] - nll0) > 10 * max(spread, 0.005) and big["mean_abs"] > 2 * nm,
                   "restored": res["t_restored"]["mean_abs"] <= tol and near(res["t_restored"])}
    res["seconds"] = round(time.time() - res.pop("t0"))
    save()
    log("PASS" if all(res["pass"].values()) else "FAIL", json.dumps(res["pass"]), json.dumps(res["noise"]),
        json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items() if isinstance(vv, float)} for k, v in res.items()
                    if k.startswith("t_") and isinstance(v, dict)}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", default="fnx")
    ap.add_argument("--hybrid", type=Path, required=True)
    ap.add_argument("--mask", type=Path, required=True)
    ap.add_argument("--src", type=Path, required=True, help="dir holding scripts/router_kd")
    ap.add_argument("--challenges", type=Path, required=True)
    ap.add_argument("--template", type=Path, required=True)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sample-tokens", type=int, default=6144)
    ap.add_argument("--sync-dir", type=Path, default=Path("/tmp/arc2_rlcheck"),
                    help="where weight-sync files are written; the GH200 runs server and checker in separate containers: use a shared dir")
    ap.add_argument("--tolerant", action="store_true",
                    help="10-26 re-check: prompt log-probs of a fixed prompt + completion (one request at a time), tolerance not identity: "
                         "null repeat, after sleep/wake, identity sync, perturbed sync (must differ), restore; then exit")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    res: dict = {"t0": time.time()}
    log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)  # noqa: E731

    def post(path, body=None, timeout=3600):
        req = urllib.request.Request(a.base + path, data=json.dumps(body or {}).encode(), headers={"Content-Type": "application/json"},
                                     method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                txt = r.read().decode()
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"HTTP {e.code} {path}: {e.read().decode()[:600]}") from None
        return json.loads(txt) if txt.strip().startswith(("{", "[")) else txt

    def save():
        (a.out / "rl_check.json").write_text(json.dumps(res, indent=1) + "\n")

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import direct_arm as da  # noqa: E402  (the client's own prompt builder)

    ch = json.loads(a.challenges.read_text())
    tasks = [t for t in a.tasks.split(",") if t] or sorted(ch)[:2]
    template = a.template.read_text()
    msgs = {t: [{"role": "user", "content": da.build_prompt(template, ch[t], 0)}] for t in tasks}

    def greedy():
        out = {}
        for t in tasks:
            r = post("/v1/chat/completions", {"model": a.model, "messages": msgs[t], "max_tokens": 384, "temperature": 0.0,
                                              "logprobs": True, "return_token_ids": True,
                                              "chat_template_kwargs": {"reasoning_effort": "xhigh"}})
            c = r["choices"][0]
            out[t] = {"ids": c["token_ids"], "lp": [x["logprob"] for x in (c.get("logprobs") or {}).get("content") or []],
                      "prompt_ids": r.get("prompt_token_ids")}
        return out

    def same(x, y):
        ids_eq = all(x[t]["ids"] == y[t]["ids"] for t in tasks)
        n = [min(len(x[t]["lp"]), len(y[t]["lp"])) for t in tasks]
        dl = max((abs(p - q) for t, k in zip(tasks, n) for p, q in zip(x[t]["lp"][:k], y[t]["lp"][:k])), default=0.0)
        return {"ids_equal": ids_eq, "max_abs_lp_diff": dl}

    def fp():
        r = post("/collective_rpc", {"method": "arc_fingerprint", "args": [["proj"]]})
        if isinstance(r, dict) and "results" in r:
            r = r["results"]
        return r[0] if isinstance(r, list) else r   # one worker at TP1

    if a.tolerant:
        return tolerant(a, post, tasks, msgs, res, save, log)
    # ---- a. sleep / wake
    A = greedy()
    fp0 = fp()
    res["fingerprint_params"] = len(fp0)
    post("/sleep?level=1")
    post("/wake_up")
    B = greedy()
    res["a_sleep_wake"] = same(A, B)
    log("a", res["a_sleep_wake"])
    save()
    # ---- b. weight sync
    import torch  # noqa: E402
    from safetensors import safe_open  # noqa: E402
    from safetensors.torch import save_file  # noqa: E402

    wm = json.loads((a.hybrid / "model.safetensors.index.json").read_text())["weight_map"]
    names = sorted(n for n in wm if n.endswith(".weight") and any(n.endswith(t + ".weight") for t in TARGETS) and ".mtp" not in n
                   and not n.startswith("mtp."))
    ident = {}
    by_file: dict = {}
    for n in names:
        by_file.setdefault(wm[n], []).append(n)
    for f, ns in by_file.items():
        with safe_open(str(a.hybrid / f), framework="pt") as fh:
            for n in ns:
                ident[n] = fh.get_tensor(n).contiguous()
    sync = a.sync_dir  # must be visible to the server process (a shared mount when the server runs in another container)
    sync.mkdir(parents=True, exist_ok=True)
    save_file(ident, str(sync / "identity.safetensors"))
    res["sync_tensors"] = len(ident)
    t = time.time()
    r = post("/collective_rpc", {"method": "arc_load", "args": [str(sync / "identity.safetensors")]})
    res["b_identity_load"] = {"reply": r, "seconds": round(time.time() - t, 1)}
    fp1 = fp()
    C = greedy()
    res["b_identity"] = dict(same(A, C), fingerprint_changed=[k for k in fp0 if fp0[k] != fp1.get(k)][:20])
    log("b identity", res["b_identity"])
    q = next(n for n in names if n.endswith("self_attn.q_proj.weight"))
    g = next(n for n in names if n.endswith("linear_attn.in_proj_qkv.weight"))
    gen = torch.Generator().manual_seed(0)
    pert = {}
    for n in (q, g):
        w = ident[n].float()
        pert[n] = (w + 0.05 * w.std() * torch.randn(w.shape, generator=gen)).to(ident[n].dtype)
    save_file(pert, str(sync / "perturbed.safetensors"))
    post("/collective_rpc", {"method": "arc_load", "args": [str(sync / "perturbed.safetensors")]})
    fp2 = fp()
    D = greedy()
    res["b_perturbed"] = dict(same(A, D), perturbed=[q, g], fingerprint_changed=[k for k in fp0 if fp1.get(k) != fp2.get(k)])
    log("b perturbed", res["b_perturbed"])
    post("/collective_rpc", {"method": "arc_load", "args": [str(sync / "identity.safetensors")]})
    fp3 = fp()
    E = greedy()
    res["b_restored"] = dict(same(A, E), fingerprint_equal_to_start=all(fp0[k] == fp3.get(k) for k in fp0))
    log("b restored", res["b_restored"])
    save()
    # ---- c. HF vs vLLM log-probs of temperature-1 samples
    samples = []
    for t in tasks:
        r = post("/v1/chat/completions", {"model": a.model, "messages": msgs[t], "max_tokens": a.sample_tokens, "temperature": 1.0,
                                          "top_p": 0.95, "top_k": 20, "n": 1, "return_token_ids": True,
                                          "chat_template_kwargs": {"reasoning_effort": "xhigh"}}, timeout=7200)
        c = r["choices"][0]
        samples.append({"task": t, "prompt_ids": r["prompt_token_ids"], "ids": c["token_ids"], "finish": c.get("finish_reason")})
    for s in samples:   # raw model log-probs (no sampling transforms) of the sampled tokens
        r = post("/v1/completions", {"model": a.model, "prompt": s["prompt_ids"] + s["ids"], "max_tokens": 1, "prompt_logprobs": 0,
                                     "temperature": 0.0})
        pl = r["choices"][0]["prompt_logprobs"]
        P = len(s["prompt_ids"])
        # prompt_logprobs entries are {token_id: {...}} and also hold the top-1 token when it differs: key by the actual id
        s["vllm_lp"] = [pick(d, tid) for d, tid in zip(pl[P:P + len(s["ids"])], s["ids"])]
    post("/sleep?level=1")
    sys.path.insert(0, str(a.src))
    from scripts.router_kd import checkpoint as ck  # noqa: E402
    from scripts.router_kd import kernels  # noqa: E402
    from scripts.router_kd import long_context as lc  # noqa: E402
    from scripts.router_kd import model as rm  # noqa: E402
    from scripts.router_kd import runner  # noqa: E402

    kernels.set_profile("torch_segmented")
    kept = rm.kept_from_mask(a.mask)[0]
    t = time.time()
    model = rm.load(a.hybrid, ck.DenseSource(a.hybrid), ck.ExpertCache(source=ck.DenseSource(a.hybrid)), kept=kept, device="cuda",
                    vision=False, gradient_checkpointing=False, log=lambda *_: None)
    res["c_hf_load_s"] = round(time.time() - t)
    head = lc.lm_head(model)

    def hf_logprobs(model, head, s):
        ids = torch.tensor(s["prompt_ids"] + s["ids"]).long()
        P = len(s["prompt_ids"])
        pos = torch.arange(P - 1, P - 1 + len(s["ids"]))
        h = runner.hidden_at(model, runner.model_inputs(model, {"input_ids": ids}), pos)
        tgt = ids[P:].to(h.device)
        lp = []
        with torch.no_grad():
            for i in range(0, len(pos), 2048):
                lg = head(h[i:i + 2048]).float()
                lp += torch.log_softmax(lg, -1).gather(-1, tgt[i:i + 2048, None])[:, 0].tolist()
        return lp

    out = []
    for s in samples:
        lp = hf_logprobs(model, head, s)
        s["hf_lp"] = lp
        v = s["vllm_lp"]
        pairs = [(x, y) for x, y in zip(lp, v) if y is not None and math.isfinite(y)]
        d = [x - y for x, y in pairs]
        n = len(d)
        mx, my = sum(x for x, _ in pairs) / n, sum(y for _, y in pairs) / n
        cov = sum((x - mx) * (y - my) for x, y in pairs)
        sx = math.sqrt(sum((x - mx) ** 2 for x, _ in pairs))
        sy = math.sqrt(sum((y - my) ** 2 for _, y in pairs))
        ad = sorted(abs(z) for z in d)
        out.append({"task": s["task"], "tokens": len(s["ids"]), "prompt": P, "finish": s["finish"], "mean_diff": sum(d) / n,
                    "mean_abs_diff": sum(ad) / n, "p50_abs": ad[n // 2], "p99_abs": ad[int(n * 0.99)], "max_abs": ad[-1],
                    "pearson": cov / (sx * sy) if sx and sy else None, "hf_nll": -mx, "vllm_nll": -my})
        log("c", out[-1])
    res["c_hf_vs_vllm"] = out
    save()
    try:
        # c2. INT8 policy vs BF16 learner: the screen's rollouts came from the INT8-dense server; reusing them as step-1 groups needs the
        # per-token gap between the BF16 model (what fn_rl trains) and the INT8 one (requant_dense's sym int8 g128 on the QSA + GDN
        # projections, emulated in place; hc_up is not emulated) on the same sampled tokens to be small
        from scripts.router_kd import lora  # noqa: E402

        with torch.no_grad():
            swapped = 0
            for name, mod in model.named_modules():
                if isinstance(mod, torch.nn.Linear) and any(name.endswith(t) for t in TARGETS):
                    mod.weight = torch.nn.Parameter(lora.int8_roundtrip(mod.weight.detach()), requires_grad=False)
                    swapped += 1
        gap = []
        for s, o in zip(samples, out):
            lp8 = hf_logprobs(model, head, s)
            d = [x - y for x, y in zip(lp8, s["hf_lp"])]
            ad = sorted(abs(z) for z in d)
            n = len(ad)
            gap.append({"task": s["task"], "tokens": n, "mean_diff_int8_minus_bf16": sum(d) / n, "mean_abs": sum(ad) / n,
                        "p99_abs": ad[int(n * 0.99)], "max_abs": ad[-1], "int8_nll": -sum(lp8) / n, "bf16_nll": o["hf_nll"]})
            log("c2", gap[-1])
        res["c2_int8_vs_bf16"] = {"modules_emulated": swapped, "per_sample": gap}
    except Exception as e:  # noqa: BLE001 - informational; never costs the a-c results
        res["c2_int8_vs_bf16"] = {"error": f"{type(e).__name__}: {e}"[:400]}
        gap = []
    res["pass"] = {"a": res["a_sleep_wake"]["ids_equal"], "b_identity": res["b_identity"]["ids_equal"],
                   "b_perturbed_changes": not res["b_perturbed"]["ids_equal"] or res["b_perturbed"]["max_abs_lp_diff"] > 1e-3,
                   "b_restored": res["b_restored"]["ids_equal"] and res["b_restored"]["fingerprint_equal_to_start"],
                   "c_mean_abs_lt_0.05": all(o["mean_abs_diff"] < 0.05 for o in out)}
    res["info_int8_gap_mean_abs"] = [g["mean_abs"] for g in gap] or None   # informational: decides whether screen rollouts can seed step 1
    res["seconds"] = round(time.time() - res.pop("t0"))
    save()
    log("PASS" if all(res["pass"].values()) else "FAIL", json.dumps(res["pass"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
