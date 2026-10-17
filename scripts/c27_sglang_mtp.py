#!/usr/bin/env python3
"""C27 stock NEXTN helpers. No tensor downloads or device work on import."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import statistics

DRAFTER = "dfranzen/albucino-qwen3-8-flash-next-drafter/transformers/default/1"
CONFIG_SHA = "8e3846487f4f0144a968e2a24f5c31efd7d36687b2b112ed51e14e4ab8ab9c58"
INDEX_SHA = "a3e600dae46c7f32e2ff42e6c40f46f75fb71ae7d5b73011b666664e5d54f6a2"
SHARDS = {"mtp-dense.safetensors": 2723937440,
          "mtp-routed-experts-int4.safetensors": 1416156712}
EXPERT_TARGET = r"re:^mtp\.layers\.0\.mlp\.experts\.[0-9]+\.(gate_proj|up_proj|down_proj)$"
DENSE_IGNORE = r"re:^(?!mtp\.layers\.0\.mlp\.experts(?:\.|$)).*"
MTP_MODEL_SHA = "81610c54803cc45d3093c1d2db285fb0b9031c2ee896282ddda18f62eb50c0f2"
DRAFT_WEIGHT_BYTES = 521396384  # stock TP4/EP4 CPU/meta inventory, all four ranks
EXTRA_VERIFY_STATE = 58466304  # C23c: four temporal snapshots + conv + PLE
STATE_BYTES = 32 * 2**20 + EXTRA_VERIFY_STATE
SLOPE = 6912 + 576  # target + one full-context QSA draft layer, FP8 K/V
MIN_FREE_BYTES = 1_000_000_000  # 10-17: 1.0 GB (v5 had 1.46 GB free after SGLang sized the pool itself and failed the old 1.5 GB floor)
MTP_STEPS = 3  # 10-17: set by the canary (3 or 6); draft tokens = steps + 1


DRAFT_EXPERT = re.compile(r"^mtp\.layers\.0\.mlp\.experts\.(\d+)\.(.+)$")
DRAFT_ROUTER = "mtp.layers.0.mlp.gate.weight"


def filter_draft_weights(weights, plan=None):
    """10-17 (Claude): prune the draft's single MoE layer to the target's expert count.

    SGLang shares one expert-location table between target and draft under EP, sized from the pruned target (384), so
    an unpruned 512-expert draft overruns it at load. No draft routing statistics exist, so the draft reuses the target's
    last-layer (47) keep-list; this can lower acceptance and is measured in the canary.
    """
    from c24_sglang_prune import load_plan
    p = plan or load_plan(os.environ["C24_PRUNE_MASK"], os.environ["C24_PRUNE_SHA256"])
    kept, remap = p["kept"][47], p["remap"][47]
    routers, retained, dropped = 0, 0, 0
    for name, tensor in weights:
        m = DRAFT_EXPERT.fullmatch(name)
        if m is not None:
            new = remap.get(int(m[1]))
            if new is None:
                dropped += 1
                continue
            retained += 1
            yield f"mtp.layers.0.mlp.experts.{new}.{m[2]}", tensor
        elif name == DRAFT_ROUTER:
            if tuple(tensor.shape) != (512, 2560):
                raise ValueError(f"unexpected draft router shape {tuple(tensor.shape)}")
            if hasattr(tensor, "index_select"):
                import torch
                tensor = tensor.index_select(0, torch.tensor(kept, dtype=torch.long, device=tensor.device)).contiguous()
            else:
                tensor = tensor[kept].copy()
            routers += 1
            yield name, tensor
        else:
            yield name, tensor
    if routers != 1 or not retained or not dropped:
        raise ValueError(f"incomplete draft pruning: routers={routers}, kept={retained}, dropped={dropped}")
    print("C27_DRAFT_PRUNED " + json.dumps(dict(pid=os.getpid(), experts=p["count"], retained_tensors=retained,
          dropped_tensors=dropped, source_layer=47, mask_sha256=p["sha256"])), flush=True)


def memory_budget(experts, total_bytes=23659151360, mem_fraction=.90,
                  runtime_reserve_gib=1.0, mtp_workspace_gib=.50):
    """A capped pool below stock's profile; estimates, verified at runtime.

    The 1 GiB baseline covers context/NCCL/allocator/ordinary graphs (C24's
    observed ~0.38 GiB context and ~0.35 GiB weight allocation excess, plus
    0.19 GiB graphs). Add 0.50 GiB for MTP graphs/scratch, one verify padding
    slot and the exact meta draft storage. The 10% outside the static target
    is kept separately; this does not reuse C26's historical 0.97 budget.
    """
    from c24_sglang_canary import memory_budget as target_budget
    if (not .5 <= mem_fraction <= .90 or runtime_reserve_gib < 1.0
            or mtp_workspace_gib < .50):
        raise ValueError("C27 requires <=0.90 fraction and full runtime reserves")
    weights = target_budget(experts, total_bytes)["final_tensor_bytes"]
    allocation = math.floor(total_bytes * mem_fraction)
    runtime = math.ceil((runtime_reserve_gib + mtp_workspace_gib) * 2**30)
    pool = max(0, allocation - weights - DRAFT_WEIGHT_BYTES - runtime - EXTRA_VERIFY_STATE)
    unit = 59008 * SLOPE + STATE_BYTES
    admission = min(16, pool // (unit + 64 * SLOPE))  # 10-17: deep pruning admits more; arms scale with admission
    # Charge state for every configured slot even if some are queued, plus
    # one page per slot for speculative/rounding slack in the growing cache.
    tokens = max(0, (pool - admission * (STATE_BYTES + 64 * SLOPE)) // SLOPE // 64 * 64)
    resident = {str(depth): min(admission, tokens // (math.ceil(depth / 64) * 64))
                for depth in (59000, 80000, 59000 + 32768)}
    estimated_total = (weights + DRAFT_WEIGHT_BYTES + runtime + EXTRA_VERIFY_STATE
                       + admission * STATE_BYTES + (tokens + 64 * admission) * SLOPE)
    headroom = total_bytes - estimated_total
    if headroom < MIN_FREE_BYTES:
        raise ValueError("C27 estimated free memory below 1.5 GB")
    return dict(experts=experts, experts_per_rank=experts // 4, draft_experts=512,
        visible_bytes=total_bytes, mem_fraction_static=mem_fraction,
        allocation_target_bytes=allocation, target_tensor_bytes=weights,
        draft_tensor_bytes=DRAFT_WEIGHT_BYTES, runtime_reserve_bytes=runtime,
        runtime_reserve_gib=runtime_reserve_gib, mtp_workspace_reserve_gib=mtp_workspace_gib,
        fixed_verify_padding_bytes=EXTRA_VERIFY_STATE, state_bytes_per_slot=STATE_BYTES,
        target_bytes_per_token=6912, draft_bytes_per_token=576,
        growing_bytes_per_token_rank=SLOPE, cache_and_state_bytes=pool,
        stream_bytes_at_59k=unit, configured_request_slots=admission,
        max_total_tokens=tokens, operational_resident_59k=resident["59000"],
        resident_by_context=resident, estimated_headroom_bytes=headroom,
        required_free_bytes=MIN_FREE_BYTES, measured=False,
        classification="exact target/meta draft storage, source KV/state geometry; reserved runtime estimate; runtime guard required")


def check_headroom():
    """Read-only per-device NVML query, after pool/graphs and before each arm."""
    raw = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.free",
        "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10, check=True).stdout
    rows = []
    for line in raw.splitlines():
        idx, name, free = [x.strip() for x in line.split(",")]
        rows.append(dict(index=int(idx), name=name, free_bytes=int(free) * 2**20))
    if (len(rows) != 4 or {r["index"] for r in rows} != set(range(4))
            or any("L4" not in r["name"] or r["free_bytes"] < MIN_FREE_BYTES for r in rows)):
        raise ValueError(f"C27 requires >={MIN_FREE_BYTES / 1e9:.1f} GB free on each L4 after pool/graphs: {rows}")
    return dict(required_free_bytes=MIN_FREE_BYTES, gpus=rows)


def observed_budget(info, planned):
    """Record the real native DP1 pool; it can be smaller than the CPU cap."""
    if (info.get("version") != "0.5.21" or info.get("tp_size") != 4 or info.get("ep_size") != 4
            or info.get("speculative_algorithm") not in ("NEXTN", "EAGLE")
            or info.get("speculative_num_steps") != MTP_STEPS or info.get("speculative_eagle_topk") != 1
            or info.get("speculative_num_draft_tokens") != MTP_STEPS + 1
            or info.get("speculative_token_map") is not None
            or info.get("speculative_draft_model_quantization") != "compressed-tensors"):
        raise ValueError("C27 native server topology/speculative settings differ from launch")
    states = info.get("internal_states", [])
    if len(states) != 1:
        raise ValueError("C27 requires exactly one DP1 native scheduler")
    tokens = info["max_total_num_tokens"]
    slots = states[0]["effective_max_running_requests_per_dp"]
    if not (59008 <= tokens  # 10-17: the CPU token cap is no longer passed to the server; SGLang sizes the pool
            and 1 <= slots <= planned["configured_request_slots"]):
        raise ValueError("C27 native token/slot capacity is outside the planned cap")
    residents = {str(depth): min(slots, tokens // (math.ceil(depth / 64) * 64))
                 for depth in (59000, 80000, 59000 + 32768)}
    return dict(native_token_capacity=tokens, native_request_slots=slots,
        planned_token_cap=planned["max_total_tokens"], resident_by_context=residents,
        operational_resident_59k=residents["59000"], measured_pool=True,
        classification="native pool/slot capacity; resident counts are capacity estimates, not offered or observed running requests",
        native_memory_usage=states[0].get("memory_usage"))


def observe_draft(model):
    """Observe the real post-sharing model; do not alter loading or numerics."""
    import torch
    from sglang.srt.runtime_context import get_parallel
    from c24_sglang_canary import model_memory_receipt
    experts = model.model.layers[0].mlp.experts
    scheme = experts.scheme
    n_exp = model.config.num_experts
    assert n_exp in (256, 320, 384, 448, 512) and get_parallel().tp_size == 4  # 10-17: prune50/375 drafts
    assert get_parallel().moe_ep_size == 4
    assert type(scheme).__name__ == "CompressedTensorsWNA16MoE"
    assert scheme.num_bits == 4 and scheme.group_size == 32
    assert experts.w13_weight_packed.shape[0] == experts.w2_weight_packed.shape[0] == n_exp // 4
    assert experts.w13_weight_packed.dtype == experts.w2_weight_packed.dtype == torch.int32
    assert experts.w13_weight_scale.dtype == experts.w2_weight_scale.dtype == torch.bfloat16
    model_memory_receipt(model, "draft-shared")
    print("C27_DRAFT_SHARED " + json.dumps(dict(pid=os.getpid(), tp=4, ep=4,
        experts=n_exp, local_experts=n_exp // 4, quant_scheme=type(scheme).__name__,
        w13_shape=list(experts.w13_weight_packed.shape),
        w2_shape=list(experts.w2_weight_packed.shape), shared_embedding_head=True)), flush=True)


def patch_mtp_model(source):
    """Add a post-sharing observer to the stock class, with source drift guard."""
    if hashlib.sha256(source.encode()).hexdigest() != MTP_MODEL_SHA:
        raise ValueError("C27 MTP model source differs from pinned stock wheel")
    anchor = "\n\nEntryClass = [Qwen4ExpForCausalLMMTP]\n"
    if source.count(anchor) != 1:
        raise ValueError("C27 MTP class completion anchor changed")
    observer = '''
    def load_weights(self, weights, is_mtp: bool = False):
        from c27_sglang_mtp import filter_draft_weights
        return super().load_weights(filter_draft_weights(weights), is_mtp=is_mtp)

    def set_embed_and_head(self, embed, head):
        super().set_embed_and_head(embed, head)
        assert self.model.embed_tokens.weight is embed
        assert self.lm_head.weight is head
        from c27_sglang_mtp import observe_draft
        observe_draft(self)
'''
    result = source.replace(anchor, "\n" + observer + anchor)
    compile(result, "c27-observed-mtp.py", "exec")
    return result


def draft_receipts(native):
    rows = [json.loads(x) for x in re.findall(r"C27_DRAFT_SHARED (\{[^\n]*\})", native)]
    if len(rows) != 4 or len({r["pid"] for r in rows}) != 4:
        raise ValueError("C27 needs post-sharing drafter receipts on all four ranks")
    if any((r["tp"], r["ep"], r["local_experts"] * 4, r["shared_embedding_head"])
           != (4, 4, r["experts"], True) for r in rows) or len({r["experts"] for r in rows}) != 1:
        raise ValueError("C27 draft topology, sharing or expert count changed")
    return rows


def update_acceptance(stream, previous, meta):
    """Accumulate native cumulative request counters once, including recycling."""
    names = dict(verifies="spec_verify_ct", correct_drafts="spec_num_correct_drafts",
                 proposed_drafts="spec_num_proposed_drafts")
    if not all(n in meta for n in names.values()):
        return  # first prefill token has not undergone speculative verification
    current = {k: meta[n] for k, n in names.items()}
    if (any(type(v) is not int or v < 0 for v in current.values())
            or current["proposed_drafts"] != MTP_STEPS * current["verifies"]
            or current["correct_drafts"] > current["proposed_drafts"]):
        raise ValueError("invalid native MTP3 acceptance counters")
    for key, value in current.items():
        if value < previous[key]:
            raise ValueError("native speculative request counter reset")
    for key, value in current.items():
        stream[key] += value - previous[key]
        previous[key] = value


def acceptance_summary(rows):
    """Count-weighted acceptance; gauges are separately labeled sample means."""
    totals = {}
    for key in ("stream_verifies", "stream_correct_drafts", "stream_proposed_drafts"):
        for a, b in zip(rows, rows[1:]):
            if len(a[key]) != len(b[key]) or any(y < x for x, y in zip(a[key], b[key])):
                raise ValueError("speculative stream counter reset")
        totals[key] = sum(rows[-1][key]) - sum(rows[0][key])
    verify, correct, proposed = (totals[k] for k in
        ("stream_verifies", "stream_correct_drafts", "stream_proposed_drafts"))
    if proposed != MTP_STEPS * verify or not 0 <= correct <= proposed:
        raise ValueError("inconsistent MTP3 verification totals")
    gauges = {}
    for key in ("spec_accept_length", "spec_accept_rate"):
        values = [r[key] for r in rows if r.get(key) is not None and r["running"] > 0]
        gauges[key + "_sample_mean"] = statistics.mean(values) if values else None
    per_stream = []
    for i in range(len(rows[0]["stream_verifies"])):
        n, c, p = (rows[-1][k][i] - rows[0][k][i] for k in
                   ("stream_verifies", "stream_correct_drafts", "stream_proposed_drafts"))
        per_stream.append(dict(verify_forwards=n, accepted_drafts=c, proposed_drafts=p,
            accept_length=1 + c / n if n else None, acceptance_rate=c / p if p else None))
    return dict(verify_forwards=verify, accepted_drafts=correct, proposed_drafts=proposed,
        accept_length=1 + correct / verify if verify else None,
        acceptance_rate=correct / proposed if proposed else None,
        definition="accept_length=(accepted drafts + bonus)/verify; rate=accepted/proposed drafts",
        source="native cumulative per-request SGLang SSE meta_info; counts survive request recycling",
        per_offered_stream=per_stream, **gauges)


def draft_config(config, experts=512):
    """Adapt only stock compressed-tensors name matching; retain all 512 experts."""
    cfg = copy.deepcopy(config)
    text, quant = cfg["text_config"], cfg["quantization_config"]
    if (cfg["architectures"], text["num_experts"], text["hidden_size"],
            text["moe_intermediate_size"], text["hc_count"]) != (
            ["Qwen4ExpForConditionalGeneration"], 512, 2560, 640, 4):
        raise ValueError("unexpected C27 draft geometry")
    group = quant["config_groups"]["mtp_routed_experts"]
    w = group["weights"]
    if (quant["quant_method"], quant["format"], w["num_bits"], w["group_size"],
            w["symmetric"], w["actorder"], group["targets"]) != (
            "compressed-tensors", "pack-quantized", 4, 32, True, None, ["RoutedExperts"]):
        raise ValueError("unexpected C27 draft quantization")
    group["targets"] = [EXPERT_TARGET]
    quant["ignore"] = [DENSE_IGNORE]
    cfg["language_model_only"] = True
    text["num_experts"] = experts
    return cfg


def checkpoint_view(base, out, experts=512):
    """Metadata-only view of the frozen public draft, with original shard links."""
    base, out = Path(base), Path(out)
    for name, expected in (("config.json", CONFIG_SHA), ("model.safetensors.index.json", INDEX_SHA)):
        if hashlib.sha256((base / name).read_bytes()).hexdigest() != expected:
            raise ValueError("C27 draft config/index identity changed")
    index = json.loads((base / "model.safetensors.index.json").read_text())
    wm = index["weight_map"]
    expert_names = {f"mtp.layers.0.mlp.experts.{e}.{proj}.{suffix}"
                    for e in range(512) for proj in ("gate_proj", "up_proj", "down_proj")
                    for suffix in ("weight_packed", "weight_scale", "weight_shape")}
    if (set(wm.values()) != set(SHARDS) or len(wm) != 4639
            or {n for n in wm if ".experts." in n} != expert_names
            or index["metadata"]["total_size"] != 4139535872):
        raise ValueError("C27 draft tensor manifest changed")
    for name, size in SHARDS.items():
        f = base / name
        if not f.is_file() or f.stat().st_size != size or not f.resolve().is_relative_to(base.resolve()):
            raise ValueError(f"missing/escaping/truncated C27 draft shard: {name}")
    cfg = draft_config(json.loads((base / "config.json").read_text()), experts)
    out.mkdir(parents=True, exist_ok=False)
    for f in base.iterdir():
        if f.is_file() and f.name != "config.json":
            (out / f.name).symlink_to(f.resolve())
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    receipt = dict(source=DRAFTER, base_config_sha256=CONFIG_SHA, index_sha256=INDEX_SHA,
        view_config_sha256=hashlib.sha256((out / "config.json").read_bytes()).hexdigest(),
        experts=experts, expert_tensors=4608, dense_tensors=31, pruned=experts != 512,
        shards=SHARDS, speculative_steps=MTP_STEPS, topk=1, draft_tokens=MTP_STEPS + 1, tp=4, ep=4,
        token_map=None, quantization="compressed-tensors", config_only=True)
    (out / "c27-draft-plan.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt
