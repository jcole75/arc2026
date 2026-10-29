"""--load-format fnx_overlay: load a pruned + requantized Flash-Next checkpoint without materializing it.

The model dir holds config.json, the tokenizer files and fnx_overlay.json, a manifest that names, for every tensor
of the pruned + requantized checkpoint, the byte ranges it is made of: ranges of the unchanged public hybrid shards
(renumbered experts, row-selected routers, untouched dense) or of a small overlay file (the INT4-requantized dense
projections). Every range was checked byte-for-byte when the manifest was built (build_overlay.py), so the model
sees exactly the bytes the materialized checkpoint holds. Per rank this loader then
  - reads only the experts this EP rank owns (stock vLLM's EP filter skips only names ending in .weight, so on a
    W4A16 checkpoint every rank reads every expert); on an uneven prune, per layer, from each layer's expert map,
  - reads only the PLE rows this TP rank owns, straight into the pinned host table (no temporary copy),
  - reads with many parallel sequential streams (gcsfuse: ~70 MB/s per stream, ~3 GB/s at 128 streams).
Everything else is stock: the tensors go through the model's own load_weights, then process_weights_after_loading.

Root dirs of the sources: fnx_overlay_roots.json in the model dir ({"hybrid": dir, "overlay": dir}), or env
ARC2_FNX_OVERLAY_ROOTS (same JSON). Env knobs:
  ARC2_FNX_LOAD_THREADS      read streams per rank (default 32)
  ARC2_FNX_LOAD_INFLIGHT_GB  buffered, not yet consumed bytes per rank (default 2)
  ARC2_FNX_PLE_DIRECT        1 (default): PLE rows read into the pinned table; 0: through load_weights
  ARC2_FNX_PLE_DEFER         1: PLE rows keep loading while the engine profiles / compiles / captures graphs; each
                             worker waits for them at the end of compile_or_warm_up_model, so no request can run
                             before the table is complete (default 0)
  ARC2_FNX_OVERLAY_SKIP      regex of tensor names not to read (default: vision tower; --language-model-only)
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from pathlib import Path

from .readplan import Fill, Item, Reader, env_int, plan_fills, stream

log = logging.getLogger("vllm.arc2_fnx_load")  # under vLLM's logger: its handler prints it

MANIFEST, ROOTS = "fnx_overlay.json", "fnx_overlay_roots.json"
EXPERT_RE = re.compile(r"\.mlp\.experts\.(\d+)\.")
PLE_RE = re.compile(r"layers\.(\d+)\..*ngram_embedding\.shard_(\d+)\.weight$")
LAYER_RE = re.compile(r"layers\.(\d+)\.")
DEFAULT_SKIP = r"^model\.visual\."
STATE = {"ple": None, "stats": {}}  # deferred PLE fill of this process


def torch_dtype(name):
    import torch

    return {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64,
            "I8": torch.int8, "U8": torch.uint8, "I16": torch.int16, "I32": torch.int32, "I64": torch.int64,
            "BOOL": torch.bool, "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2}[name]


def marker(kind, **kw):
    """One parseable line per event in the server log (the notebook's phase table reads these)."""
    log.warning("ARC2_FNX_LOAD %s", json.dumps({"kind": kind, "pid": os.getpid(), "t": round(time.time(), 3), **kw}))


def load_manifest(model_dir: Path):
    man = json.loads((model_dir / MANIFEST).read_text())
    roots = os.environ.get("ARC2_FNX_OVERLAY_ROOTS")
    roots = json.loads(roots) if roots else json.loads((model_dir / ROOTS).read_text())
    for src, files in man["sources"].items():
        root = Path(roots[src])
        for fname, size in files.items():
            got = (root / fname).stat().st_size
            if got != size:
                raise ValueError(f"fnx_overlay: {src}/{fname} is {got} bytes, manifest says {size} (wrong version?)")
    items = []
    for t in man["tensors"]:
        items.append(Item(t["name"], t["dtype"], t["shape"],
                          [(str(Path(roots[src]) / fname), off, n) for src, fname, off, n in t["pieces"]]))
    return man, items


def ep_local_experts(model_config, model=None):
    """{layer index: global expert ids this rank owns} (vLLM's linear / round-robin EP placement), or None without
    EP. Layers missing from the dict are read whole.

    Uneven prune (keep340_tau: K differs per layer, text_config.num_experts_per_layer, arc2_fnx_plugins.
    per_layer_experts): each MoE layer places its own K experts over the EP ranks, so the ids come from every layer's
    own expert map as the model built it (RoutedExperts.expert_map_manager.expert_map: global id -> local slot, -1
    if not here). A layer whose map is missing or ambiguous is read whole, as is every layer if no map is found
    (vLLM's FusedMoE weight loader then keeps its own experts, as the stock loader does)."""
    from vllm.config import get_current_vllm_config
    from vllm.distributed import get_dp_group, get_tensor_model_parallel_rank
    from vllm.model_executor.model_loader.ep_weight_filter import compute_local_expert_ids

    pc = get_current_vllm_config().parallel_config
    if not (model_config.is_moe and pc.enable_expert_parallel) or pc.enable_eplb:
        return None
    dp, tp, pcp = pc.data_parallel_size, pc.tensor_parallel_size, pc.prefill_context_parallel_size
    if pcp > 1:
        return None  # not a layout we run; read everything
    if getattr(getattr(model_config, "hf_text_config", None), "num_experts_per_layer", None):
        return model_expert_maps(model) if model is not None else None
    dp_rank = get_dp_group().rank_in_group if dp > 1 else 0
    tp_rank = get_tensor_model_parallel_rank() if tp > 1 else 0
    ids = compute_local_expert_ids(model_config.get_num_experts(), dp * tp, dp_rank * tp + tp_rank,
                                   placement=pc.expert_placement_strategy)
    return None if ids is None else _AllLayers(ids)


class _AllLayers(dict):
    """The same expert ids for every layer (even prune: one K)."""

    def __init__(self, ids):
        super().__init__()
        self.ids = ids

    def get(self, layer, default=None):
        return self.ids


def model_expert_maps(model) -> dict | None:
    """{layer index: global expert ids held here}, read from each MoE layer's expert map."""
    out, bad = {}, set()
    for name, mod in model.named_modules():
        mgr = getattr(mod, "expert_map_manager", None)
        emap = getattr(mgr, "expert_map", None) if mgr is not None else None
        m = LAYER_RE.search(name + ".")
        if emap is None or not m:
            continue
        layer = int(m.group(1))
        ids = set((emap.detach().cpu() >= 0).nonzero().flatten().tolist())
        if layer in out and out[layer] != ids:
            bad.add(layer)  # two MoE maps under one layer index: read that layer whole
        out[layer] = ids
    for layer in bad:
        out.pop(layer)
    return out or None


def not_local_expert(name: str, local) -> bool:
    """True if `name` is a routed-expert tensor of a layer whose local ids are known and its expert is not one."""
    m = EXPERT_RE.search(name)
    if not m or local is None:
        return False
    lm = LAYER_RE.search(name)
    ids = local.get(int(lm.group(1))) if lm else None
    return ids is not None and int(m.group(1)) not in ids


def check_local_coverage(names, local) -> None:
    """Every expert a layer's map holds here must be among the tensors read: a skipped local expert would leave its
    slot uninitialized, so refuse the load instead."""
    if local is None or isinstance(local, _AllLayers):
        return
    have = {}
    for name in names:
        m, lm = EXPERT_RE.search(name), LAYER_RE.search(name)
        if m and lm:
            have.setdefault(int(lm.group(1)), set()).add(int(m.group(1)))
    missing = {layer: sorted(ids - have.get(layer, set()))[:5] for layer, ids in local.items()
               if ids - have.get(layer, set())}
    if missing:
        raise ValueError(f"fnx_overlay: experts this rank holds are not in the read plan (layer: ids): {missing}")


def local_summary(local):
    """What the plan marker says about the EP filter: None (every expert read), or the ids held here."""
    if local is None:
        return None
    if isinstance(local, _AllLayers):
        return {"all_layers": len(local.ids)}
    counts = [len(v) for v in local.values()]
    return {"layers": len(counts), "experts": sum(counts), "min": min(counts), "max": max(counts)}


def ple_targets(model):
    """{layer index: (embedding module, split parts)} for the n-gram (PLE) embeddings of the model."""
    out = {}
    for name, mod in model.named_modules():
        if hasattr(mod, "split_ngram_parts") and hasattr(mod, "ngram_embedding"):
            m = LAYER_RE.search(name + ".")
            if m:
                out[int(m.group(1))] = (mod.ngram_embedding, int(mod.split_ngram_parts))
    return out


def ple_direct_fill(item: Item, emb, split: int, direct: bool = True):
    """A Fill that reads only this rank's rows of one checkpoint PLE shard straight into the pinned table, None if
    the shard has no rows here, True if it has (and direct is off). Same rows, same bytes as vLLM's
    copy_ple_embedding_shard_."""
    from vllm.models.qwen4_exp.common.ple import compute_ple_shard_overlap

    shard = int(PLE_RE.search(item.name).group(2))
    org = emb.org_vocab_size
    shard_size = (org + split - 1) // split
    start = shard * shard_size
    expected = max(0, min(shard_size, org - start))
    rows, dim = item.shape
    if rows != expected or list(emb.weight.shape[1:]) != [dim]:
        raise ValueError(f"PLE shard {item.name}: shape {item.shape}, expected [{expected}, {emb.weight.shape[1]}]")
    ov = compute_ple_shard_overlap(checkpoint_start=start, checkpoint_rows=rows,
                                   tp_start=emb.shard_indices.org_vocab_start_index,
                                   tp_end=emb.shard_indices.org_vocab_end_index)
    if ov is None:
        return None
    if not direct:
        return True
    (path, off, n), = item.pieces
    row_bytes = n // rows
    import torch

    table = emb.weight.data.view(torch.uint8).numpy().reshape(-1)  # the pinned host table itself
    dst = memoryview(table)[ov.destination_start * row_bytes:(ov.destination_start + ov.row_count) * row_bytes]
    f = Fill(len(dst), [(path, off + ov.source_start * row_bytes, len(dst), 0)], [], prio=1)
    f.buf = dst
    f.drop_cache = True  # these rows now live in the pinned table: free the page cache they used
    return f


def make_loader_class():
    import torch
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader

    class FnxOverlayLoader(BaseModelLoader):
        def download_model(self, model_config) -> None:
            pass

        def load_weights(self, model, model_config) -> None:
            t0 = time.time()
            model_dir = Path(model_config.model)
            if not (model_dir / MANIFEST).is_file():
                # no manifest: a plain checkpoint that shares the server's load config, e.g. the MTP drafter of a
                # speculative config (vLLM loads the draft with the target's load format) -> vLLM's own loader
                import copy

                from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

                cfg = copy.copy(self.load_config)
                cfg.load_format = "auto"
                DefaultModelLoader(cfg).load_weights(model, model_config)
                marker("plain_load", model=str(model_dir), seconds=round(time.time() - t0, 1))
                return
            man, items = load_manifest(model_dir)
            skip = re.compile(os.environ.get("ARC2_FNX_OVERLAY_SKIP", DEFAULT_SKIP))
            local = ep_local_experts(model_config, model)
            ples = ple_targets(model)
            direct = os.environ.get("ARC2_FNX_PLE_DIRECT", "1") == "1" and all(
                e.weight.device.type == "cpu" for e, _ in ples.values())
            main, ple_fills, skipped = [], [], {"skip_re": 0, "experts": 0, "ple": 0}
            for it in items:
                if skip.search(it.name):
                    skipped["skip_re"] += it.nbytes
                    continue
                if not_local_expert(it.name, local):
                    skipped["experts"] += it.nbytes
                    continue
                p = PLE_RE.search(it.name)
                if p and int(p.group(1)) in ples:
                    f = ple_direct_fill(it, *ples[int(p.group(1))], direct)  # also checks the shard's shape
                    if f is None:  # no rows of this shard on this rank: vLLM's loader would copy nothing
                        skipped["ple"] += it.nbytes
                        continue
                    if direct:
                        ple_fills.append(f)
                        continue
                main.append(it)
            check_local_coverage((it.name for it in main), local)
            fills = plan_fills(main)
            reader = Reader(env_int("ARC2_FNX_LOAD_THREADS", 32))
            for f in ple_fills:  # behind every main read in the queue (prio 1)
                reader.submit(f)
            ple_bytes = sum(f.size for f in ple_fills)
            main_bytes = sum(f.size for f in fills)
            marker("plan", tensors=len(main), fills=len(fills), main_gb=round(main_bytes / 1e9, 2),
                   ple_gb=round(ple_bytes / 1e9, 2), skipped_gb={k: round(v / 1e9, 2) for k, v in skipped.items()},
                   local_experts=local_summary(local), ple_direct=direct,
                   manifest=man.get("name"))

            def alloc(size):
                return memoryview(torch.empty(size, dtype=torch.uint8).numpy())

            def tensors():
                for f in stream(reader, fills, alloc, env_int("ARC2_FNX_LOAD_INFLIGHT_GB", 2) << 30):
                    raw = torch.frombuffer(f.buf, dtype=torch.uint8) if f.size else torch.empty(0, dtype=torch.uint8)
                    for it, off in f.tensors:
                        dt = torch_dtype(it.dtype)
                        piece = raw[off:off + it.nbytes]
                        if off % dt.itemsize:
                            piece = piece.clone()  # a dtype view needs an itemsize-aligned offset
                        yield it.name, piece.view(dt).reshape(it.shape)

            model.load_weights(tensors())
            t_main = time.time()
            STATE["stats"] = {"t0": t0, "main_done": t_main, "main_gb": round(main_bytes / 1e9, 2),
                              "ple_gb": round(ple_bytes / 1e9, 2)}
            marker("main_done", seconds=round(t_main - t0, 1), main_gb=round(main_bytes / 1e9, 2),
                   gb_per_s=round(main_bytes / 1e9 / max(t_main - t0, 1e-3), 2))
            STATE["ple"] = (reader, ple_fills, t0)
            if os.environ.get("ARC2_FNX_PLE_DEFER") != "1":
                wait_ple("load_weights")

    return FnxOverlayLoader


def wait_ple(where: str) -> None:
    """Block until this process's PLE rows are all in the pinned table (no-op if none are pending)."""
    pending = STATE.get("ple")
    if not pending:
        return
    reader, fills, t0 = pending
    t = time.time()
    for f in fills:
        while not f.done.wait(1.0):
            if reader.errors:
                break
        if reader.errors:
            raise IOError("fnx_overlay PLE read failed: " + "; ".join(reader.errors[:3]))
    reader.close()
    STATE["ple"] = None
    marker("ple_done", where=where, waited_s=round(time.time() - t, 1), since_load_s=round(time.time() - t0, 1),
           ple_gb=round(sum(f.size for f in fills) / 1e9, 2), read_gb=round(reader.bytes / 1e9, 2))


def install() -> None:
    from vllm.model_executor.model_loader import register_model_loader

    register_model_loader("fnx_overlay")(make_loader_class())
    if os.environ.get("ARC2_FNX_PLE_DEFER") == "1":
        try:
            from vllm.v1.worker import gpu_worker
        except Exception as exc:  # noqa: BLE001 - e.g. a process that never runs a GPU worker
            log.warning("arc2_fnx_load: no GPU worker to hook here (%r); PLE is waited for at load", exc)
            os.environ["ARC2_FNX_PLE_DEFER"] = "0"
            return

        orig = gpu_worker.Worker.compile_or_warm_up_model
        if getattr(orig, "_fnx_wrapped", False):
            return

        def compile_or_warm_up_model(self, *a, **kw):
            out = orig(self, *a, **kw)
            wait_ple("compile_or_warm_up_model")  # before this worker reports ready: no request sees a partial table
            return out

        compile_or_warm_up_model._fnx_wrapped = True
        gpu_worker.Worker.compile_or_warm_up_model = compile_or_warm_up_model


__all__ = ["install", "wait_ple", "load_manifest"]
