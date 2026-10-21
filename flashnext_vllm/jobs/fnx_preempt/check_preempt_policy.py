#!/usr/bin/env python3
"""Real vLLM 0.30 scheduler check of arc2_fnx_plugins.preempt_policy (CPU only, no model, ~1 min).

vLLM's own Scheduler / AsyncScheduler and KVCacheManager run on a small full-attention pool (block 16) with a
deterministic fake model (one token per step per decoding request). All lanes start together and are over-admitted
about 2x, as under Jack's admission, so they preempt each other as they grow. Each mode runs in its own process
(the patches are process-wide): stock, fewest, headroom and fewest,headroom, sync and async scheduling.

Checked per run:
  - every request finishes with exactly max_tokens outputs, and all KV blocks are back in the pool at the end;
  - sync token accounting: tokens scheduled == sum(prompt + max_tokens - 1) + tokens thrown away by preemptions
    (nothing computed twice except recompute, nothing skipped);
  - stock: each victim is running[-1] (the policy the plugin replaces);
  - fewest: each victim has the fewest computed tokens in running (ties allowed);
  - headroom: each resume while others run had free blocks >= its whole sequence + the margin;
  - preempt_log (ARC2_FNX_PREEMPT_LOG) still logs every preemption under the patched scheduler.
Prints a table (preemptions, repeats, recompute tokens, steps) and "PREEMPT POLICY CHECK OK", or exits 1.

Usage: check_preempt_policy.py [OUT.json]            (driver: every mode in a subprocess)
       check_preempt_policy.py --one MODE SYNC|ASYNC OUT.json
On the box vLLM is installed; locally put the vLLM sdist and its pure-Python deps on PYTHONPATH.
"""
from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import tempfile
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
BLOCK = 16
NUM_BLOCKS = 161  # block 0 is the null block: 160 usable = 2,560 tokens
LANES = 14
MAX_MODEL_LEN = 1024
BATCH_TOKENS = 256
MARGIN_TOKENS = 320
MODES = ["stock", "fewest", "headroom", "fewest,headroom"]


def plugins_path():
    for p in (HERE, HERE.parents[1] / "fnx" / "plugins"):
        if (p / "arc2_fnx_plugins" / "preempt_policy.py").exists():
            return str(p)
    return None


def tiny_model_dir() -> str:
    d = Path(tempfile.mkdtemp(prefix="fnx_pp_model_"))
    (d / "config.json").write_text(json.dumps({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 64, "intermediate_size": 128,
        "num_attention_heads": 1, "num_key_value_heads": 1, "num_hidden_layers": 1, "vocab_size": 50304,
        "max_position_embeddings": 4096, "rms_norm_eps": 1e-5, "torch_dtype": "float16", "eos_token_id": 2,
        "bos_token_id": 1}))
    return str(d)


def build(async_sched: bool):
    import torch
    from vllm.config import CacheConfig, ModelConfig, ParallelConfig, SchedulerConfig, VllmConfig
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
    from vllm.v1.structured_output import StructuredOutputManager

    model_config = ModelConfig(model=tiny_model_dir(), dtype="float16", seed=0, skip_tokenizer_init=True,
                               max_model_len=MAX_MODEL_LEN)
    scheduler_config = SchedulerConfig(max_num_seqs=32, max_num_batched_tokens=BATCH_TOKENS,
                                       max_model_len=MAX_MODEL_LEN, enable_chunked_prefill=True,
                                       async_scheduling=async_sched, is_encoder_decoder=False, watermark=0.0,
                                       policy="fcfs")
    cache_config = CacheConfig(block_size=BLOCK, gpu_memory_utilization=0.9, cache_dtype="auto",
                               enable_prefix_caching=False)
    extra = {}
    from vllm.platforms import current_platform

    if not current_platform.device_type:  # a machine without vLLM's platforms (the local Windows check)
        from vllm.config import DeviceConfig

        extra["device_config"] = DeviceConfig(device="cpu")
    vllm_config = VllmConfig(scheduler_config=scheduler_config, model_config=model_config, cache_config=cache_config,
                             parallel_config=ParallelConfig(), **extra)
    spec = FullAttentionSpec(block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32)
    kv_cache_config = KVCacheConfig(num_blocks=NUM_BLOCKS, kv_cache_tensors=[],
                                    kv_cache_groups=[KVCacheGroupSpec(["layer"], spec)])
    cache_config.num_gpu_blocks = NUM_BLOCKS
    register_all_kvcache_specs(vllm_config)
    cls = AsyncScheduler if async_sched else Scheduler
    sched = cls(vllm_config=vllm_config, kv_cache_config=kv_cache_config, block_size=BLOCK, log_stats=True,
                structured_output_manager=StructuredOutputManager(vllm_config))
    sched.use_v2_model_runner = True
    return sched


def make_requests():
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request

    init_none_hash(sha256)
    hasher = get_request_block_hasher(BLOCK, sha256)
    rng = random.Random(20261020)
    reqs = []
    for i in range(LANES):
        sp = SamplingParams(max_tokens=rng.choice([180, 300, 420, 420]), ignore_eos=True)
        sp.update_from_generation_config({}, 2)
        prompt = [1000 + i] * rng.randint(24, 96)
        reqs.append(Request(request_id=f"r{i:02d}", prompt_token_ids=prompt, sampling_params=sp,
                            pooling_params=None, block_hasher=hasher))
    return reqs


def token_for(req_id: str, k: int) -> int:
    return 3 + (sum(map(ord, req_id)) * 7919 + k * 104729) % 50000


def run_one(mode: str, async_sched: bool, out_path: Path) -> dict:
    if plugins_path():  # the repo checkout; on the box the plugin wheel is installed
        sys.path.insert(0, plugins_path())
    tmp = Path(tempfile.mkdtemp(prefix="fnx_pp_"))
    policy_log, preempt_log = tmp / "policy.jsonl", tmp / "preempt.jsonl"
    os.environ["ARC2_FNX_PREEMPT_POLICY_LOG"] = str(policy_log)
    os.environ["ARC2_FNX_PREEMPT_MARGIN"] = str(MARGIN_TOKENS)
    from arc2_fnx_plugins import preempt_log as plog

    plog.install(str(preempt_log))
    if mode != "stock":
        from arc2_fnx_plugins import preempt_policy

        preempt_policy.install(mode)
    from vllm.v1.core.sched import scheduler as sched_mod
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import RequestStatus

    S = sched_mod.Scheduler
    orig = getattr(S.schedule, "__wrapped_original__", None)
    lineno_ok = orig is None or S.schedule.__code__.co_firstlineno == orig.__code__.co_firstlineno
    seen = {"victims": [], "violations": [], "snapshot": []}
    inner_schedule, inner_preempt = S.schedule, S._preempt_request

    def schedule(self, *a, **k):
        seen["snapshot"] = list(self.running)
        return inner_schedule(self, *a, **k)

    def _preempt_request(self, request, timestamp, drop_stale_output=False):
        if request.status == RequestStatus.RUNNING:
            cands = [r for r in seen["snapshot"] if r is request or r in self.running]
            computed = int(request.num_computed_tokens)
            v = {"req": request.request_id, "computed": computed, "n": int(request.num_preemptions) + 1,
                 "was_last": bool(cands) and cands[-1] is request,
                 "min_computed": min(int(r.num_computed_tokens) for r in cands) if cands else computed}
            seen["victims"].append(v)
            seen["snapshot"] = [r for r in seen["snapshot"] if r is not request]
        return inner_preempt(self, request, timestamp, drop_stale_output)

    S.schedule, S._preempt_request = schedule, _preempt_request
    sched = build(async_sched)
    reqs = make_requests()
    for r in reqs:
        sched.add_request(r)

    scheduled_tokens, steps = 0, 0

    def step():
        nonlocal scheduled_tokens, steps
        so = sched.schedule()
        steps += 1
        scheduled_tokens += so.total_num_scheduled_tokens
        samples = [rid for rid in so.num_scheduled_tokens if not sched.requests[rid].is_prefill_chunk]
        return so, samples

    def deliver(so, samples):
        toks = [[token_for(rid, len(sched.requests[rid].output_token_ids))] if rid in samples and rid in sched.requests
                else [] for rid in so.num_scheduled_tokens]
        ids = list(so.num_scheduled_tokens)
        mro = ModelRunnerOutput(req_ids=ids, req_id_to_index={x: i for i, x in enumerate(ids)}, sampled_token_ids=toks,
                                logprobs=None, prompt_logprobs_dict={}, pooler_output=[])
        sched.update_from_output(so, mro)

    inflight: deque = deque()
    while sched.has_requests() and steps < 50000:
        inflight.append(step())
        if not async_sched or len(inflight) > 1:
            deliver(*inflight.popleft())
    while inflight:
        deliver(*inflight.popleft())

    free = sched.kv_cache_manager.block_pool.get_num_free_blocks()
    res = {"mode": mode, "async": async_sched, "steps": steps, "scheduled_tokens": scheduled_tokens, "lineno_ok": lineno_ok,
           "unfinished": sched.get_num_unfinished_requests(), "free_blocks_end": free, "usable_blocks": NUM_BLOCKS - 1}
    finished = [r for r in reqs if r.is_finished()]
    res["finished"] = len(finished)
    res["outputs_exact"] = all(r.num_output_tokens == r.max_tokens and list(r.output_token_ids)
                               == [token_for(r.request_id, k) for k in range(r.max_tokens)] for r in reqs)
    vic = seen["victims"]
    res["preemptions"] = len(vic)
    res["requests_preempted"] = len({v["req"] for v in vic})
    res["repeats"] = len(vic) - res["requests_preempted"]
    res["recompute_tokens"] = sum(v["computed"] for v in vic)
    res["ideal_tokens"] = sum(r.num_prompt_tokens + r.max_tokens - 1 for r in reqs)
    res["victim_was_last"] = sum(v["was_last"] for v in vic)
    res["victim_is_fewest"] = sum(v["computed"] <= v["min_computed"] for v in vic)
    logged = [json.loads(x) for x in preempt_log.read_text().splitlines()] if preempt_log.exists() else []
    res["preempt_log_lines"] = len(logged)
    res["preempt_log_computed"] = sum(r.get("computed", 0) for r in logged)
    pol = [json.loads(x) for x in policy_log.read_text().splitlines()] if policy_log.exists() else []
    inst = next((p for p in pol if p.get("event") == "install"), {})
    res["install"] = inst
    resumes = [p for p in pol if p.get("event") == "resume"]
    res["resumes"] = len(resumes)
    res["holds"] = sum(p.get("event") == "hold" for p in pol)
    res["held_steps_max"] = max([p["held_steps"] for p in resumes] or [0])
    mb = inst.get("margin_blocks", 0)
    res["resume_violations"] = [p for p in resumes if not p["nothing_running"]
                                and p["free_blocks"] < math.ceil(p["tokens"] / BLOCK) + mb]
    out_path.write_text(json.dumps(res, indent=1) + "\n")
    return res


def verify(r: dict) -> list[str]:
    bad = []
    tag = f"{r['mode']}/{'async' if r['async'] else 'sync'}"
    if r["unfinished"] or r["finished"] != LANES or not r["outputs_exact"]:
        bad.append(f"{tag}: unfinished {r['unfinished']}, finished {r['finished']}, exact {r['outputs_exact']}")
    if r["free_blocks_end"] != r["usable_blocks"]:
        bad.append(f"{tag}: {r['usable_blocks'] - r['free_blocks_end']} KV blocks not returned")
    if not r["async"] and r["scheduled_tokens"] != r["ideal_tokens"] + r["recompute_tokens"]:
        bad.append(f"{tag}: scheduled {r['scheduled_tokens']} != ideal {r['ideal_tokens']} + recompute "
                   f"{r['recompute_tokens']}")
    if r["preempt_log_lines"] != r["preemptions"] or r["preempt_log_computed"] != r["recompute_tokens"]:
        bad.append(f"{tag}: preempt_log {r['preempt_log_lines']} lines / {r['preempt_log_computed']} tokens vs "
                   f"{r['preemptions']} / {r['recompute_tokens']}")
    if r["preemptions"] == 0:
        bad.append(f"{tag}: no preemption, the scenario does not exercise the policy")
    modes = set(r["mode"].split(","))
    if r["mode"] == "stock" and r["victim_was_last"] != r["preemptions"]:
        bad.append(f"{tag}: stock victims not running[-1]: {r['victim_was_last']}/{r['preemptions']}")
    if "fewest" in modes:
        if r["install"].get("fewest") != "on":
            bad.append(f"{tag}: fewest not installed: {r['install'].get('fewest')}")
        if not r["lineno_ok"]:
            bad.append(f"{tag}: patched schedule() line numbers do not match scheduler.py")
        if r["victim_is_fewest"] != r["preemptions"]:
            bad.append(f"{tag}: victims with fewest computed {r['victim_is_fewest']}/{r['preemptions']}")
    if "headroom" in modes:
        if not r["install"].get("margin_blocks"):
            bad.append(f"{tag}: headroom margin not set: {r['install']}")
        if r["resume_violations"]:
            bad.append(f"{tag}: resumes below headroom: {r['resume_violations'][:3]}")
    return bad


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        run_one(sys.argv[2], sys.argv[3] == "ASYNC", Path(sys.argv[4]))
        return
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    tmp = Path(tempfile.mkdtemp(prefix="fnx_pp_drv_"))
    results, bad = [], []
    for sync in ("SYNC", "ASYNC"):
        for mode in MODES:
            f = tmp / f"{mode.replace(',', '+')}_{sync}.json"
            p = subprocess.run([sys.executable, __file__, "--one", mode, sync, str(f)], capture_output=True, text=True,
                               timeout=900)
            if p.returncode or not f.exists():
                bad.append(f"{mode}/{sync}: rc {p.returncode}\n{p.stderr[-3000:]}")
                continue
            r = json.loads(f.read_text())
            results.append(r)
            bad += verify(r)
    hdr = f"{'mode':<16} {'sched':<5} {'preempt':>7} {'reqs':>4} {'repeat':>6} {'recompute':>9} {'steps':>6} " \
          f"{'sched_tok':>9} {'holds':>5} {'held_max':>8}"
    print(hdr)
    for r in results:
        print(f"{r['mode']:<16} {'async' if r['async'] else 'sync':<5} {r['preemptions']:>7} {r['requests_preempted']:>4} "
              f"{r['repeats']:>6} {r['recompute_tokens']:>9} {r['steps']:>6} {r['scheduled_tokens']:>9} "
              f"{r['holds']:>5} {r['held_steps_max']:>8}")
    if out:
        out.write_text(json.dumps({"results": results, "failures": bad}, indent=1) + "\n")
    if bad:
        print("PREEMPT POLICY CHECK FAILED")
        for b in bad:
            print(" -", b)
        sys.exit(1)
    print("PREEMPT POLICY CHECK OK")


if __name__ == "__main__":
    main()
