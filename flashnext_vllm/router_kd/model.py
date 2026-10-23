#!/usr/bin/env python3
"""Router-KD model loader (D1 of research/router_kd_pilot_runbook.md): the unpruned W4A16 teacher and the pruned W4 student of Flash-Next.

``Qwen4ExpForConditionalGeneration`` is built on the meta device; then

1. every dense tensor (attention, GatedDeltaNet, hyper-connections, shared experts, routers, embeddings, lm_head, PLE projections, vision) is
   assigned from a :class:`~scripts.router_kd.checkpoint.DenseSource` (the GH200 NVFP4 checkpoint's BF16 tensors or Intel's shards; names are
   identical), cast to ``dtype`` on ``device``; ``mtp.*`` is never read (MTP ignored);
2. the PLE n-gram table (128 shards, 102 GB BF16) becomes a :class:`ShardedEmbedding` over memory-mapped shards on the CPU (transformers runs
   the lookup where the weight lives and moves the result to the GPU);
3. each layer's ``mlp`` becomes :class:`~scripts.router_kd.w4_experts.PrunedW4SparseMoeBlock`: W4 experts from the expert cache (kept ids only),
   router rows sliced to the same ids, the shared expert and its gate from step 1.  ``kept=None`` keeps all 512 (the teacher);
4. the rotary inverse frequencies (non-persistent buffers) are recomputed; nothing may stay on the meta device;
5. everything is frozen (``requires_grad`` False); :func:`scripts.router_kd.w4_experts.trainable_parameters` unfreezes the routers.

Masked mode (:func:`set_keep_masks`) gives a teacher-sized model a keep mask per layer (dropped experts' router logits -inf), which is the same
function as the physical prune (tests/test_router_kd_w4.py) and lets one load score several masks (the mask KL ladder), or train with the
per-layer MSE target of the unpruned blocks (:func:`enable_layer_mse`, ``train.py --mse-weight``).

    python -m scripts.router_kd.model --config META --dense DIR --experts CACHE [--mask M.json] --device cuda   (load + memory census)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
from torch import nn

from scripts.router_kd import checkpoint as ck
from scripts.router_kd import long_context as lc
from scripts.router_kd import w4_experts as w4

TEXT_PREFIX = "model.language_model."


class ShardedEmbedding(nn.Module):
    """``nn.Embedding`` over row shards concatenated in order (transformers' qwen4_exp conversion: ``Concatenate(dim=0)`` of
    ``ngram_embedding.shard_{i}.weight``), without materialising the concatenation.  ``weight`` is a 0-element marker carrying the device."""

    def __init__(self, shards: Sequence[torch.Tensor], *, out_dtype: torch.dtype | None = None, scale: float | None = None):
        super().__init__()
        if not shards:
            raise ValueError("no shards")
        dims = {s.shape[1] for s in shards}
        if len(dims) != 1:
            raise ValueError(f"shards disagree on the embedding dim: {dims}")
        self.shards = list(shards)
        self.embedding_dim = dims.pop()
        sizes = torch.tensor([s.shape[0] for s in shards], dtype=torch.long)
        self.offsets = torch.cat([torch.zeros(1, dtype=torch.long), sizes.cumsum(0)])
        self.num_embeddings = int(self.offsets[-1])
        self.out_dtype = out_dtype or shards[0].dtype
        self.scale = scale  # per-tensor dequant scale of FP8 shards (Albucino W4A16-FP8PLE: weight = fp8 * weight_scale)
        self.register_buffer("weight", torch.empty(0, dtype=self.out_dtype, device=shards[0].device), persistent=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1).to(self.offsets.device)
        if flat.numel() and (int(flat.min()) < 0 or int(flat.max()) >= self.num_embeddings):
            raise IndexError("n-gram id outside the table")
        shard = torch.bucketize(flat, self.offsets[1:], right=True)
        out = torch.empty((flat.numel(), self.embedding_dim), dtype=self.out_dtype, device=self.shards[0].device)
        for s in torch.unique(shard).tolist():
            sel = shard == s
            tab = self.shards[s]
            fp8 = tab.dtype == torch.float8_e4m3fn  # CPU has no fp8 gather: gather the bytes, then reinterpret
            rows = (tab.view(torch.uint8) if fp8 else tab)[flat[sel] - self.offsets[s]]
            rows = rows.view(torch.float8_e4m3fn) if fp8 else rows
            out[sel] = (rows.float() * self.scale).to(self.out_dtype) if self.scale is not None else rows.to(self.out_dtype)
        return out.view(*ids.shape, self.embedding_dim)


def _assign(model: nn.Module, name: str, tensor: torch.Tensor) -> None:
    mod_name, _, attr = name.rpartition(".")
    mod = model.get_submodule(mod_name)
    if attr in mod._parameters:
        old = mod._parameters[attr]
        if tuple(old.shape) != tuple(tensor.shape):
            raise ck.CheckpointError(f"{name}: checkpoint {tuple(tensor.shape)} vs model {tuple(old.shape)}")
        mod._parameters[attr] = nn.Parameter(tensor, requires_grad=False)
    elif attr in mod._buffers:
        old = mod._buffers[attr]
        if old is not None and tuple(old.shape) != tuple(tensor.shape):
            raise ck.CheckpointError(f"{name}: checkpoint {tuple(tensor.shape)} vs model {tuple(old.shape)}")
        mod._buffers[attr] = tensor
    else:
        raise ck.CheckpointError(f"{name}: no such parameter or buffer")


def _cast(t: torch.Tensor, dtype: torch.dtype, device) -> torch.Tensor:
    return t.to(device=device, dtype=dtype if t.is_floating_point() else t.dtype).contiguous()


def load(config_dir: Path | str, dense: ck.DenseSource, experts: ck.ExpertCache, *, kept: dict[int, Sequence[int]] | None = None,
         device: str | torch.device = "cpu", dtype: torch.dtype = torch.bfloat16, vision: bool = True, ngram_in_ram: bool = False,
         requant_layers: Iterable[int] = (), requant: str | None = None, vectorized_indexer: bool = True,
         gradient_checkpointing: bool = True, log=print) -> nn.Module:
    """The teacher (``kept=None``) or the student (``kept={layer: ids}``).  ``requant_layers``/``requant`` emulate the served int3 layers."""
    from transformers import AutoConfig  # noqa: PLC0415
    from transformers.models.qwen4_exp import modeling_qwen4_exp as M  # noqa: PLC0415

    t0 = time.time()
    cfg = AutoConfig.from_pretrained(str(config_dir))
    cfg.text_config._experts_implementation = "eager"
    tc = cfg.text_config
    with torch.device("meta"):
        model = M.Qwen4ExpForConditionalGeneration(cfg)
    if not vision:
        model.model.visual = None
    want = {n for n, _ in model.named_parameters()} | {n for n, _ in model.named_buffers()}
    loaded, skipped = 0, []
    shard_names: dict[str, list[tuple[int, str]]] = {}
    shard_scales: dict[str, float] = {}
    for name in dense.names():
        if name.startswith("mtp.") or ".mlp.experts." in name:
            continue
        if not vision and name.startswith("model.visual."):
            continue
        if name.endswith(".ngram_embedding.weight_scale"):
            shard_scales[name[: -len(".weight_scale")]] = float(dense.get(name).float().reshape(-1)[0])
            continue
        if ".ngram_embedding.shard_" in name:
            base, _, rest = name.partition(".ngram_embedding.shard_")
            shard_names.setdefault(base + ".ngram_embedding", []).append((int(rest.split(".")[0]), name))
            continue
        if name not in want:
            skipped.append(name)
            continue
        _assign(model, name, _cast(dense.get(name), dtype, device))
        loaded += 1
    if skipped:
        raise ck.CheckpointError(f"{len(skipped)} checkpoint tensors match nothing in the model, e.g. {skipped[:4]}")
    for module_name, parts in shard_names.items():
        parts.sort()
        if [i for i, _ in parts] != list(range(len(parts))):
            raise ck.CheckpointError(f"{module_name}: shard ids are not 0..{len(parts) - 1}")
        shards = [dense.get(n) for _, n in parts]
        if ngram_in_ram:
            shards = [s.clone() for s in shards]
        parent, _, attr = module_name.rpartition(".")
        if shards[0].dtype == torch.float8_e4m3fn and module_name not in shard_scales:
            raise ck.CheckpointError(f"{module_name}: FP8 n-gram shards without a weight_scale")
        emb = ShardedEmbedding(shards, out_dtype=dtype, scale=shard_scales.get(module_name))
        meta_rows = model.get_submodule(module_name).weight.shape[0]
        if emb.num_embeddings != meta_rows:
            raise ck.CheckpointError(f"{module_name}: shards hold {emb.num_embeddings} rows, the model expects {meta_rows}")
        setattr(model.get_submodule(parent), attr, emb)
    # rotary inverse frequencies (non-persistent)
    lm = model.model.language_model
    lm.rotary_emb = M.Qwen4ExpTextRotaryEmbedding(config=tc).to(device)
    if vision and model.model.visual is not None:
        model.model.visual.rotary_pos_emb = M.Qwen4ExpVisionRotaryEmbedding(cfg.vision_config).to(device)
    # MoE blocks; the router comes from the expert cache when it holds one (Intel's own tensor, next to its experts), else from the dense
    # source; both are recorded so a dense source from another checkpoint is checked against Intel's routers
    router_mismatch = []
    for li, layer in enumerate(lm.layers):
        ids = list(range(tc.num_experts)) if kept is None or li not in kept else sorted(int(i) for i in kept[li])
        get = experts.getter(li)
        bank = w4.stack_layer_experts(get, li, ids, device=device, requant=requant if li in set(requant_layers) else None)
        block = layer.mlp
        router = block.gate.weight
        try:
            cached = _cast(get(w4.ROUTER_NAME.format(layer=li)), dtype, device)
        except (KeyError, ck.CheckpointError):
            cached = None
        if cached is not None:
            if not router.is_meta and not torch.equal(cached, router):
                router_mismatch.append(li)
            router = cached
        if router.is_meta:
            raise ck.CheckpointError(f"layer {li}: router not loaded")
        layer.mlp = w4.prune_block(block, bank, full_router_weight=router)
    if router_mismatch:
        log(json.dumps({"warning": "dense-source routers differ from the expert cache's (Intel) routers; using the cache's",
                        "layers": router_mismatch}))
    leftovers = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if leftovers:
        raise ck.CheckpointError(f"{len(leftovers)} tensors still on the meta device, e.g. {leftovers[:5]}")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    if vectorized_indexer:
        lc.install_vectorized_indexer(model)
    if gradient_checkpointing:
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    log(json.dumps({"loaded_dense": loaded, "ngram_shards": sum(len(v) for v in shard_names.values()),
                    "experts_kept": {li: lm.layers[li].mlp.experts.num_experts for li in range(len(lm.layers))} if len(lm.layers) <= 8 else
                    sum(lm.layers[li].mlp.experts.num_experts for li in range(len(lm.layers))), "seconds": round(time.time() - t0, 1)}))
    return model


def moe_blocks(model) -> list[w4.PrunedW4SparseMoeBlock]:
    return [layer.mlp for layer in lc.text_model(model).layers]


def set_keep_masks(model, kept: dict[int, Sequence[int]] | None) -> None:
    """Masked mode on a model whose banks hold every expert: router logits of experts outside ``kept[layer]`` become -inf (None clears)."""
    for li, block in enumerate(moe_blocks(model)):
        gate = block.gate
        if kept is None or li not in kept:
            gate.keep = None
            continue
        ids = set(int(i) for i in kept[li])
        gate.keep = torch.tensor([int(e) in ids for e in gate.kept_ids.tolist()], dtype=torch.bool, device=gate.weight.device)


def set_requant(model, layers: Iterable[int], mode: str | None) -> None:
    sel = set(layers)
    for li, block in enumerate(moe_blocks(model)):
        block.experts.requant = mode if li in sel else None


def set_expert_path(model, path: str | None = None, *, gemm: str | None = None, block: int | None = None) -> dict[str, Any]:
    """Switch every bank's expert path (``w4_experts.EXPERT_PATHS``: bulk | loop), GEMM mode and dequant block; None keeps a setting."""
    for b in moe_blocks(model):
        e = b.experts
        e.path, e.gemm, e.block = path or e.path, gemm or e.gemm, int(block or e.block)
        if e.path not in w4.EXPERT_PATHS or e.gemm not in w4.GEMM_MODES or e.block < 1:
            raise ValueError(f"bad expert path {e.path!r} / gemm {e.gemm!r} / block {e.block}")
    e = moe_blocks(model)[0].experts
    return {"path": e.path, "gemm": e.gemm, "block": e.block}


def enable_layer_mse(model) -> w4.LayerMSE:
    """ARC-2's per-layer MSE target (``w4_experts.LayerMSE``) on every MoE block.  Needs the teacher-sized model (``kept=None``, all experts
    resident) in masked mode (:func:`set_keep_masks`): the target is the block with ALL experts and the original router, whose rows are frozen
    here as a copy of the current router weights, so call it before training.  Returns the collector the trainer reads per window."""
    n = lc.text_model(model).config.num_experts
    sink = w4.LayerMSE()
    for li, block in enumerate(moe_blocks(model)):
        if block.experts.num_experts != n:
            raise ValueError(f"layer {li}: the bank holds {block.experts.num_experts} of {n} experts; the per-layer MSE needs the teacher-sized "
                             "model in masked mode (load kept=None, then set_keep_masks)")
        block.local = (sink, block.gate.weight.detach().clone(), li)
    return sink


def disable_layer_mse(model) -> None:
    for block in moe_blocks(model):
        block.local = None


def kept_from_mask(path: Path | str, expected_sha256: str | None = None) -> tuple[dict[int, list[int]], dict[str, Any]]:
    raw = Path(path).read_bytes()
    head = json.loads(raw)
    if head.get("format") == "arc2-keep-v1":  # ARC-2 masks (flashnext_vllm/masks, make_reap_masks.py): {"keep": {layer: [ids]}}
        import hashlib  # noqa: PLC0415

        sha = hashlib.sha256(raw).hexdigest()
        if expected_sha256 and sha != expected_sha256:
            raise ck.CheckpointError(f"{path}: sha256 {sha} != {expected_sha256}")
        kept = {int(k): sorted(int(e) for e in v) for k, v in head["keep"].items()}
        return kept, dict(head, sha256=sha, kept=kept)
    from scripts import expert_prune as ep  # noqa: PLC0415

    plan = ep.load_mask(path, expected_sha256)
    return {int(k): list(v) for k, v in plan["kept"].items()}, plan


def memory_census(model) -> dict[str, float]:
    out: dict[str, float] = {}
    for t in list(model.parameters()) + list(model.buffers()):
        key = f"{str(t.dtype).replace('torch.', '')}@{t.device}"
        out[key] = out.get(key, 0.0) + t.numel() * t.element_size() / 2**30
    return {k: round(v, 3) for k, v in sorted(out.items())}


def parse_layers(spec: str | None) -> list[int]:
    if not spec:
        return []
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return sorted(set(out))


W3_LAYERS_SERVED = "6-23,40-43"   # the int3 layers of the adopted base (memory arc3-int3-submission-best)


def add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", type=Path, required=True, help="directory with config.json (+ tokenizer/processor for data steps)")
    p.add_argument("--dense", type=Path, required=True, help="checkpoint dir with model.safetensors.index.json and the BF16 dense tensors")
    p.add_argument("--experts", type=Path, required=True, help="arc3-intel-expert-cache-v1 directory (L{NN}.safetensors + L{NN}.json), "
                   "or 'dense' to read the routed experts from --dense (a W4A16 checkpoint such as Albucino's)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-vision", action="store_true")
    p.add_argument("--ngram-in-ram", action="store_true", help="copy the n-gram shards into RAM instead of memory-mapping them")
    p.add_argument("--kernels", default="native", choices=("native", "torch", "torch_segmented"))


def load_from_args(args, *, kept=None, requant_layers=(), requant=None, log=print):
    from scripts.router_kd import kernels  # noqa: PLC0415

    kinfo = kernels.set_profile(args.kernels)
    log(json.dumps({"kernels": kinfo, "expert_path": w4.default_expert_path()}))
    dense = ck.DenseSource(args.dense)
    experts = ck.ExpertCache(source=dense) if str(args.experts) == "dense" else ck.ExpertCache(args.experts)
    return load(args.config, dense, experts, kept=kept, device=args.device,
                vision=not args.no_vision, ngram_in_ram=args.ngram_in_ram, requant_layers=requant_layers, requant=requant, log=log)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(p)
    p.add_argument("--mask", type=Path, default=None)
    a = p.parse_args(argv)
    kept = kept_from_mask(a.mask)[0] if a.mask else None
    model = load_from_args(a, kept=kept)
    print(json.dumps({"census_gib": memory_census(model),
                      "cuda_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
