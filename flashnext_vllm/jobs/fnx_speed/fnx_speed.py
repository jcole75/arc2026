#!/usr/bin/env python3
"""Speed lab: Flash-Next decode tok/s per inference knob, one prune level per 4x L4 box.

The best lane config that boots (fnx_lanes CHAIN order: full -> no_hc -> kv4 -> kv8 -> base, or FNX_SPEED_CONFIG)
is served once per knob variant and measured at a fixed lane count with 16k-depth prompts: a 16k first wave
takes ~4 min where 59k takes ~25, and the knobs act on the per-step fixed cost (all-reduces over host PCIe, graph
padding, MoE, sampling), so their relative gains carry to 59k. The baseline also records a torch profile (where a
decode step's time goes). Variants run in priority order until the budget ends.
  v0          baseline (+ torch profile)
  nccl_ll     NCCL_PROTO=LL (decode all-reduces are small and latency-bound; no P2P, no custom all-reduce)
  topk8       routed experts per token 10 -> 8 (lossy: speed only, accuracy unmeasured)
  exact       CUDA graph capture at exactly the lane count (no padding to the next captured size)
  nccl_tree   NCCL_ALGO=allreduce:tree (Tree only implements all-reduce; a bare Tree kills all-gather at boot)
  topk6       routed experts per token 10 -> 6 (lossy)
  topk4       routed experts per token 10 -> 4 (lossy)
  nccl_ll_2ch NCCL_PROTO=LL with at most 2 channels
  fi_off      VLLM_USE_FLASHINFER_SAMPLER=0
  car         vLLM custom all-reduce forced on for 4 PCIe GPUs (ARC2_FNX_FORCE_CAR; needs P2P)
  moe_bm16    Marlin MoE row blocks of at least 16 rows (ARC2_FNX_MOE_BM_MIN=16; vLLM picks 8 at decode)
  lm8         INT8 (W8A16) lm_head (requant --module-bits lm_head=8 + ARC2_FNX_QUANT_LM_HEAD)
  dense8      INT8 (W8A16) dense GDN / QSA / HC-up instead of INT4 (ARC-3: INT8 dense at the KL floor, INT4 RTN not)
  mtp1/2/3    MTP speculative decoding, 1-3 draft tokens (the checkpoint's own MTP layer, BF16 experts on Triton
              via ARC2_FNX_UNQUANT_MOE; lossless)
  v0u94, mtpd1_94..mtpd4_94  MTP sweep with the repo drafter on one footing (util 0.94, 4096-token chunks)
  d_*         MTP diagnosis (fnx-06 plan, S1): MTP-3, util 0.94, 4096-token chunks, a fixed lane count, per-position
              acceptance per level. d_base runs the harness prompts, the chat workload at DEPTH and the chat workload
              with no history on one server; d_clean = BF16 dense + BF16 KV + BF16 indexer; d_prob = probabilistic
              drafts; d_int8 = INT8 dense + K4V4 + BF16 indexer; d_bf16draft = Intel's BF16 drafter experts;
              d_ishare = index_share_for_mtp_iteration
  hostembed   input embedding in pinned host memory (ARC2_FNX_EMBED_HOST; +~7% KV pool)
  util97      --gpu-memory-utilization 0.97
  expseg      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
Arms that change the KV pool (lm8, mtp*, hostembed, util97, expseg) re-fit their own lanes in fit mode; the
others run at v0's fit.
At the 64k cap (FNX_SPEED_DEPTH=59000, FNX_SPEED_LANES=fit): v0 runs as many lanes as the KV pool holds at
59k-token prompts + 8k generation (phase_fnx auto_fit), and every later variant reuses that lane count and the
same server shape (max_num_seqs FNX_SPEED_MAX, its graph sizes), so only the knob differs.
Variant keys besides the knobs: levels [(workload, depth), ...] (workload "harness" | "chat", see depth_load), lanes
(this arm's lane count), indexer "bf16" (no FP8 indexer cache), spec_extra (merged into --speculative-config),
draft_dir (a drafter built on the box: "intel_bf16").
Env: FNX_SPEED_KEEP (100 | 104 | 256 | 340 | 384), FNX_SPEED_CONFIG (auto | full | no_hc | kv4 | kv8 | base),
FNX_SPEED_LANES (a number, or fit; default 48 for keep <= 128, else 32), FNX_SPEED_MAX (64, fit mode),
FNX_SPEED_DEPTH (16000), FNX_SPEED_VARIANTS (comma list), FNX_SPEED_MASK (a mask file in the bundle instead of the
keep level's default), FNX_MTP_DRAFT (drafter dir for the draft arms: a path, or relative to the hybrid's dir;
default runtime/mtp-int4-g32).
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import fnx_boot as fb
import fnx_lanes as fl

DEPTH = int(os.environ.get("FNX_SPEED_DEPTH", "16000"))
fb.DEPTH = DEPTH  # phase_fnx builds its prompts at this depth
# Intel's original drafter tensors, all BF16 (albucino's drafter experts are INT4 g32 from RadixArk's NVFP4)
INTEL_REPO, INTEL_REV = "Intel/Qwen3.8-Flash-Next-W4A16-AutoRound", "861536dda5bcb208376fc4cd879b2bf76bece9fe"
INTEL_FILE, INTEL_SHA = ("model_extra_tensors.safetensors",
                         "e9e4786a8ef584c9cb112b0a2ce7063cb72db8e002694888d2a36d440edad83d")
# MTP with the INT4 drafter OOMed on the first 8192-token prefill chunk (INT4 HC-up Marlin GEMM, 320 MiB, 189 free:
# the startup profile under-reserves with the drafter loaded); 4096-token chunks halve that buffer, and the indexer
# logits cap that fixed DP2 x TP2's re-prefill OOM bounds the QSA indexer's
MTP_ENV = {"ARC2_FNX_UNQUANT_MOE": "triton", "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": "128"}
# DP2 x TP2 + EP4 (dp_tp_moe plugin, `dp` mode) with the re-prefill OOM fix and 4096-token chunks per engine
DP2_ENV = {"ARC2_FNX_DPTP_MOE": "dp", "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": "128"}
# the S1 diagnosis footing: MTP-3 with the repo drafter, as mtpd3_94 (levels with depth None run at DEPTH)
DIAG = {"spec": 3, "draft": True, "batched": 4096, "util": 0.94, "env": MTP_ENV}
VARIANTS = {
    "v0": {"profile": True},
    "nccl_ll": {"env": {"NCCL_PROTO": "LL"}},
    "topk8": {"topk": 8},
    "exact": {"exact": True},
    "nccl_tree": {"env": {"NCCL_ALGO": "allreduce:tree"}},
    "topk6": {"topk": 6},
    "topk4": {"topk": 4},
    "nccl_ll_2ch": {"env": {"NCCL_PROTO": "LL", "NCCL_MAX_NCHANNELS": "2"}},
    "fi_off": {"env": {"VLLM_USE_FLASHINFER_SAMPLER": "0"}},
    "car": {"env": {"ARC2_FNX_FORCE_CAR": "1"}},
    "moe_bm16": {"env": {"ARC2_FNX_MOE_BM_MIN": "16"}},
    "lm8": {"lm8": True, "env": {"ARC2_FNX_QUANT_LM_HEAD": "1"}, "refit": True},
    "dense8": {"dense_bits": 8, "refit": True},
    "mtp1": {"spec": 1, "refit": True, "env": {"ARC2_FNX_UNQUANT_MOE": "triton"}},
    "mtp2": {"spec": 2, "refit": True, "env": {"ARC2_FNX_UNQUANT_MOE": "triton"}},
    "mtp3": {"spec": 3, "refit": True, "env": {"ARC2_FNX_UNQUANT_MOE": "triton"}},
    # MTP with the repo's drafter (runtime/mtp-int4-g32, needs FNX_DL_MTP=1): the hybrid itself has no mtp.* tensors,
    # so mtp1/2/3 ran an uninitialized drafter (0 of ~1,700 drafted tokens accepted)
    "mtpd1": {"spec": 1, "draft": True, "refit": True, "batched": 4096, "env": MTP_ENV},
    "mtpd2": {"spec": 2, "draft": True, "refit": True, "batched": 4096, "env": MTP_ENV},
    "mtpd3": {"spec": 3, "draft": True, "refit": True, "batched": 4096, "env": MTP_ENV},
    # MTP sweep on one footing (util 0.94: MTP-2/3 OOMed at 0.96; 4096-token chunks + indexer cap for every arm):
    # no MTP first (sets the fit), then 1-4 draft tokens, each at its own fit
    "v0u94": {"batched": 4096, "util": 0.94, "env": {"VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": "128"}},
    "mtpd1_94": {"spec": 1, "draft": True, "refit": True, "batched": 4096, "util": 0.94, "env": MTP_ENV},
    "mtpd2_94": {"spec": 2, "draft": True, "refit": True, "batched": 4096, "util": 0.94, "env": MTP_ENV},
    "mtpd3_94": {"spec": 3, "draft": True, "refit": True, "batched": 4096, "util": 0.94, "env": MTP_ENV},
    "mtpd4_94": {"spec": 4, "draft": True, "refit": True, "batched": 4096, "util": 0.94, "env": MTP_ENV},
    # DP2 x TP2 at its own 64k fit, then with MTP (util 0.94: MTP-2/3 OOMed at 0.96 on TP4)
    "dp2": {"dp": 2, "refit": True, "batched": 4096, "env": DP2_ENV},
    "dp2_mtpd1": {"dp": 2, "spec": 1, "draft": True, "refit": True, "batched": 4096, "util": 0.94,
                  "env": {**DP2_ENV, **MTP_ENV}},
    "dp2_mtpd2": {"dp": 2, "spec": 2, "draft": True, "refit": True, "batched": 4096, "util": 0.94, "profile": True,
                  "env": {**DP2_ENV, **MTP_ENV}},
    "dp2_mtpd3": {"dp": 2, "spec": 3, "draft": True, "refit": True, "batched": 4096, "util": 0.94,
                  "env": {**DP2_ENV, **MTP_ENV}},
    # MTP debug (acceptance 0 on the full INT4 stack): the drafter on BF16 dense, with BF16 or K4V4 KV
    "mtp1_bf16": {"spec": 1, "dense": "bf16", "kv": "bfloat16", "env": {"ARC2_FNX_UNQUANT_MOE": "triton"}},
    "mtp1_kv4": {"spec": 1, "dense": "bf16", "env": {"ARC2_FNX_UNQUANT_MOE": "triton"}},
    "v0_bf16": {"dense": "bf16", "kv": "bfloat16"},
    # S1 MTP diagnosis (fnx-06): why draft position 2 accepts 0.536 at 64k. All MTP-3 with the repo drafter on one
    # footing; each separates one cause (workload, target numerics, drafter quantization, sparse-index reuse)
    "d_base": {**DIAG, "levels": [("harness", None), ("chat", None), ("chat", 0)]},
    "d_clean": {**DIAG, "dense": "bf16", "kv": "bfloat16", "indexer": "bf16", "lanes": 3, "levels": [("chat", None)]},
    "d_prob": {**DIAG, "spec_extra": {"draft_sample_method": "probabilistic"}, "levels": [("chat", None)]},
    "d_int8": {**DIAG, "dense_bits": 8, "indexer": "bf16", "levels": [("chat", None)]},
    "d_bf16draft": {**DIAG, "draft_dir": "intel_bf16", "levels": [("chat", None)]},
    "d_ishare": {**DIAG, "spec_extra": {"index_share_for_mtp_iteration": True}, "levels": [("chat", None)]},
    "hostembed": {"env": {"ARC2_FNX_EMBED_HOST": "1"}, "refit": True},
    "util97": {"util": 0.97, "refit": True},
    "expseg": {"env": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}, "refit": True},
}


def level_seconds(n: int, depth: int) -> int:
    """One level: the first prefill wave (~1.8k tok/s at 4096-token chunks) plus 6 minutes of decode."""
    return int(os.environ.get("FNX_SPEED_SECONDS") or n * max(depth, 2000) / 1800 + 360)


def level_brief(x: dict) -> dict:
    w, sw = x.get("window") or {}, x.get("spec_window") or x.get("window") or {}
    return {"workload": x.get("workload"), "depth": x.get("depth"), "prompt_tokens_mean": x.get("prompt_tokens_mean"),
            "gen_tok_s": w.get("gen_tok_s"), "window_s": w.get("seconds"), "accept_len": sw.get("spec_accept_len"),
            "accept_per_pos": sw.get("spec_accept_per_pos"), "drafts": sw.get("spec_drafts"),
            "preemptions": w.get("preemptions"), "finish": x.get("finish"), "errors": x.get("errors")}


def draft_dir(which: str | None) -> Path | None:
    """The drafter for a draft arm: one built on the box (which="intel_bf16"), else FNX_MTP_DRAFT (a path, or relative
    to the hybrid's dir), else the repo's runtime/mtp-int4-g32."""
    if which == "intel_bf16":
        return intel_bf16_drafter()
    if which:
        raise ValueError(f"unknown draft_dir {which}")
    p = Path(os.environ.get("FNX_MTP_DRAFT") or fb.MTP_DRAFT)
    return p if p.is_absolute() else fb.MODELS / "hybrid" / p


def intel_bf16_drafter() -> Path | None:
    """Intel's BF16 drafter tensors (5.2 GB, sha256-checked) with albucino's drafter config and embedding/lm_head:
    MODELS/mtp_intel_bf16 (make_bf16_drafter.py). None if the download or the conversion failed."""
    dest = fb.MODELS / "mtp_intel_bf16"
    if (dest / "DRAFT_RECEIPT.json").exists():
        return dest
    d = fb.OUT / "intel_bf16"
    d.mkdir(parents=True, exist_ok=True)
    dl = fb.TMP / "intel_mtp"
    t = time.time()
    code = ("from huggingface_hub import hf_hub_download\n"
            f"print(hf_hub_download({INTEL_REPO!r}, {INTEL_FILE!r}, revision={INTEL_REV!r}, local_dir={str(dl)!r}))\n")
    rc = 0 if (dl / INTEL_FILE).exists() else fb.run(  # the converter checks its sha256 either way
        [fb.PY, "-c", code], log=d / "download.log", check=False, timeout=1800,
        env=dict(fb.ENV_BASE, HF_HUB_ENABLE_HF_TRANSFER="1"))
    rc2 = fb.run([fb.PY, fb.JOB / "make_bf16_drafter.py", fb.MODELS / "hybrid" / fb.MTP_DRAFT, dl / INTEL_FILE, dest,
                  "--expect-sha256", INTEL_SHA], log=d / "convert.log", check=False, timeout=1800) if rc == 0 else None
    ok = (dest / "DRAFT_RECEIPT.json").exists()
    fb.event("intel_bf16_drafter", ok=ok, rc=[rc, rc2], seconds=round(time.time() - t), tail=fb.tail(d / "convert.log", 3))
    if not ok:
        return None
    for f in ("DRAFT_RECEIPT.json", "config.json"):
        shutil.copy2(dest / f, d / f)
    return dest


def pick_config(keep: int, pruned: str, int4_ok: bool, lanes: int):
    want = os.environ.get("FNX_SPEED_CONFIG", "auto")
    attn = ["--attention-config", json.dumps({"indexer_kv_dtype": "fp8"})]
    for label, q4, hc, kv in fl.CHAIN:
        if want != "auto" and label != want:
            continue
        if kv == "int4_per_token_head" and not int4_ok:
            continue
        model, env = fl.config_args(keep, pruned, label, q4, hc, kv)
        if model is None:
            continue
        if want != "auto" or label in fl.PROVEN:
            return label, model, env, kv
        name = f"speed{keep}_{label}_probe"
        fb.phase_fnx(name, fl.MASKS[keep], [], lanes, 8192, 0.96, fl.graphs(lanes), model=model, kv=kv,
                     env_extra=env, extra_args=attn, dp=fl.DP.get(label, 1))
        smoke = fb.OUT / name / "smoke.json"
        ok = smoke.exists() and bool(json.loads(smoke.read_text()).get("completion"))
        fb.event("speed_probe", keep=keep, config=label, ok=ok)
        if ok:
            return label, model, env, kv
    return None


def main():
    fb.event("start", budget=fb.BUDGET, job="fnx_speed", depth=DEPTH)
    keep = int(os.environ.get("FNX_SPEED_KEEP", "100"))
    if os.environ.get("FNX_SPEED_MASK"):  # e.g. keep384_jack.json (Jack's prune25 ARC-2 mask) for shipping-like text
        fl.MASKS[keep] = os.environ["FNX_SPEED_MASK"]
    lanes_env = os.environ.get("FNX_SPEED_LANES", "48" if keep <= 128 else "32")
    fit_mode = lanes_env == "fit"
    lanes = int(os.environ.get("FNX_SPEED_MAX", "64")) if fit_mode else int(lanes_env)  # server max_num_seqs
    fit = None  # fit mode: the resident lane count v0 measured, used by every later variant
    wanted = [v for v in os.environ.get("FNX_SPEED_VARIANTS", ",".join(VARIANTS)).split(",") if v]
    results = {}
    try:
        for name, fn in (("env", fb.phase_env), ("dl", fb.phase_dl)):
            if not fb.done(name):
                fb.event("phase_start", phase=name)
                fn()
                fb.event("phase_end", phase=name)
        int4_ok = fl.kernel_check()
        fb.event("int4_kernel_ok", ok=int4_ok)
        pruned = fl.prepare(keep)
        picked = pick_config(keep, pruned, int4_ok, lanes)
        if picked is None:
            fb.event("speed_error", error="no config came up")
            return
        label, model, env, kv = picked
        fb.event("speed_config", keep=keep, config=label, lanes=lanes_env, max_seqs=lanes, depth=DEPTH,
                 mask=fl.MASKS[keep])
        profile = os.environ.get("FNX_SPEED_PROFILE", "1") == "1"
        for v in wanted:
            spec = VARIANTS[v]
            n = spec.get("lanes") or fit or lanes  # lanes measured in this variant
            # first wave at ~2k tok/s, then ~5 min of all-resident decode (FNX_SPEED_SECONDS: smoke runs)
            seconds = int(os.environ.get("FNX_SPEED_SECONDS") or n * DEPTH / 2000 + 300)
            vlevels = None
            if spec.get("levels"):  # (workload, depth) levels on one server; depth None = DEPTH
                vlevels = [(n, level_seconds(n, DEPTH if dep is None else dep), w, DEPTH if dep is None else dep)
                           for w, dep in spec["levels"]]
                seconds = sum(lv[1] for lv in vlevels)
            if fb.left() < seconds + 900:
                fb.event("skip_budget", variant=v, left=round(fb.left()))
                break
            if spec.get("exact") and fit_mode and fit is None:
                fb.event("skip_level", variant=v, reason="no fit measured yet")
                continue
            refit = bool(spec.get("refit")) and fit_mode
            sizes = sorted(set(fl.graphs(lanes) + ([n] if spec.get("exact") else [])))
            k_spec = spec.get("spec")
            if k_spec:  # a uniform decode step carries 1 + k tokens per lane
                sizes = sorted({g * (k_spec + 1) for g in sizes})
            levels = vlevels or ("auto_fit" if fit_mode and (fit is None or refit) else [(n, seconds)])
            fb.SPEC_MULT = (k_spec + 1) if k_spec else 1
            vmodel = model
            if spec.get("lm8") or spec.get("dense_bits"):
                vmodel = fl.requant(keep, pruned, hc=True, lm8=bool(spec.get("lm8")), bits=spec.get("dense_bits", 4))
                if vmodel is None:
                    fb.event("speed_error", variant=v, error="requant failed")
                    continue
            if spec.get("topk"):
                vmodel = fl.topk_view(vmodel, spec["topk"])
            vkv, venv = spec.get("kv", kv), {**env, **spec.get("env", {})}
            if spec.get("dense") == "bf16":  # the pruned checkpoint as is: BF16 dense, stock HC
                vmodel = pruned
                venv.pop("ARC2_FNX_QUANT_HC", None)
            if vkv == "bfloat16":
                venv.pop("ARC2_FNX_QSA_FP8KV", None)
            extra = [] if spec.get("indexer") == "bf16" else ["--attention-config", json.dumps({"indexer_kv_dtype": "fp8"})]
            if k_spec:
                sc = {"method": "mtp", "num_speculative_tokens": k_spec, **spec.get("spec_extra", {})}
                if spec.get("draft"):
                    draft = draft_dir(spec.get("draft_dir"))
                    if draft is None:
                        fb.event("speed_error", variant=v, error=f"drafter {spec.get('draft_dir')} not built")
                        continue
                    sc["model"] = str(draft)
                extra += ["--speculative-config", json.dumps(sc)]
            name = f"speed{keep}_{label}_{v}"
            t = time.time()
            try:
                if fb.done(name) and (fb.OUT / name / "summary.json").exists():
                    raise StopIteration  # measured before a preemption
                fb.phase_fnx(name, fl.MASKS[keep], levels, lanes, spec.get("batched", 8192), spec.get("util", 0.96), sizes,
                             model=vmodel, kv=vkv,
                             env_extra=venv, profile_iters=40 if spec.get("profile") and profile else 0,
                             extra_args=extra,
                             dp=spec.get("dp", fl.DP.get(label, 1)))
            except StopIteration:
                fb.event("skip_done", phase=name)
            except Exception as exc:  # noqa: BLE001 - one broken knob must not stop the sweep
                fb.event("phase_error", phase=name, error=repr(exc)[:500])
                fb.stop_server()
            summ = fb.OUT / name / "summary.json"
            sj = json.loads(summ.read_text()) if summ.exists() else {}
            if fit_mode and fit is None and sj.get("resident_fit"):
                fit = n = int(sj["resident_fit"])
                fb.event("speed_fit", lanes=fit, kv_tokens=(sj.get("kv_tokens") or [None])[:1])
            elif refit and sj.get("resident_fit"):  # this arm's own fit
                n = int(sj["resident_fit"])
                fb.event("speed_fit", variant=v, lanes=n, kv_tokens=(sj.get("kv_tokens") or [None])[:1])
            first = fb.level_key(n, *vlevels[0][2:]) if vlevels else f"s{n}"
            lv = (sj.get("levels") or {}).get(first, {})
            tok_s = (lv.get("window") or {}).get("gen_tok_s")
            results[v] = {"lanes": n, "gen_tok_s": tok_s, "step_ms": round(1000 * n / tok_s, 1) if tok_s else None,
                          "seconds": round(time.time() - t)}
            if vlevels:  # per level: throughput and speculative acceptance (cumulative per draft position)
                results[v]["levels"] = {k: level_brief(x) for k, x in (sj.get("levels") or {}).items()}
            base = (results.get("v0") or {}).get("gen_tok_s")
            fb.event("speed_variant", variant=v, gen_tok_s=tok_s, step_ms=results[v]["step_ms"],
                     vs_v0=round(tok_s / base - 1, 4) if tok_s and base else None,
                     levels=results[v].get("levels"))
            (fb.OUT / "speed_summary.json").write_text(json.dumps(
                {"keep": keep, "config": label, "lanes": fit or lanes, "depth": DEPTH, "variants": results}, indent=1) + "\n")
    finally:
        fb.stop_server()
        fb.event("end", seconds=round(time.time() - fb.T_START))


if __name__ == "__main__":
    main()
