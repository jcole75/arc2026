"""fnx_overlay loader (jobs/fnx_s48_kaggle/plugin): the per-layer EP read filter, without torch or vLLM.

Each MoE layer's expert map (global id -> local slot, -1 elsewhere) decides which expert tensors a rank reads; a
local expert absent from the read plan must stop the load (its slot would stay uninitialized).
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jobs/fnx_s48_kaggle/plugin"))
from arc2_fnx_load import overlay_loader as ol  # noqa: E402


class FakeT:
    """Just enough of a torch tensor for model_expert_maps: detach / cpu / >= / nonzero / flatten / tolist."""

    def __init__(self, v):
        self.v = list(v)

    def detach(self):
        return self

    def cpu(self):
        return self

    def __ge__(self, x):
        return FakeT([a >= x for a in self.v])

    def nonzero(self):
        return FakeT([i for i, a in enumerate(self.v) if a])

    def flatten(self):
        return self

    def tolist(self):
        return list(self.v)


def linear_map(k, ep, rank):
    base, rem = divmod(k, ep)
    start = rank * base + min(rank, rem)
    n = base + (rank < rem)
    return FakeT([i - start if start <= i < start + n else -1 for i in range(k)])


class Mod:
    def __init__(self, emap):
        self.expert_map_manager = type("M", (), {"expert_map": emap})()


class Model:
    def __init__(self, mods):
        self.mods = mods

    def named_modules(self):
        return list(self.mods)


def name(layer, expert, part="gate_proj.qweight"):
    return f"model.language_model.layers.{layer}.mlp.experts.{expert}.{part}"


def test_per_layer_maps_follow_each_layers_k():
    ks = [404, 236, 280]
    model = Model([(f"language_model.model.layers.{i}.mlp.experts.routed_experts", Mod(linear_map(k, 4, 1)))
                   for i, k in enumerate(ks)] + [("language_model.model.layers.0.self_attn", object())])
    local = ol.model_expert_maps(model)
    assert local == {0: set(range(101, 202)), 1: set(range(59, 118)), 2: set(range(70, 140))}
    assert not ol.not_local_expert(name(1, 59), local) and ol.not_local_expert(name(1, 58), local)
    assert ol.not_local_expert(name(0, 202), local) and not ol.not_local_expert(name(0, 201, "down_proj.scales"), local)
    # dense, shared expert, router and unknown layers are always read
    assert not ol.not_local_expert("model.language_model.layers.1.mlp.shared_expert.down_proj.weight", local)
    assert not ol.not_local_expert("model.language_model.layers.1.mlp.gate.weight", local)
    assert not ol.not_local_expert(name(7, 0), local)
    assert ol.local_summary(local) == {"layers": 3, "experts": 101 + 59 + 70, "min": 59, "max": 101}


def test_no_maps_or_conflicting_maps_read_everything():
    assert ol.model_expert_maps(Model([("x.layers.0.mlp.experts", Mod(None))])) is None
    two = Model([("a.layers.0.mlp.experts", Mod(linear_map(8, 4, 0))), ("mtp.layers.0.mlp.experts", Mod(linear_map(8, 4, 1)))])
    assert ol.model_expert_maps(two) is None  # the only layer was ambiguous: read it whole
    assert not ol.not_local_expert(name(0, 7), None)


def test_even_prune_uses_one_id_set_for_every_layer():
    local = ol._AllLayers({0, 1})
    assert ol.not_local_expert(name(5, 2), local) and not ol.not_local_expert(name(9, 1), local)
    assert ol.local_summary(local) == {"all_layers": 2}
    ol.check_local_coverage([], local)  # not checked: the global count is vLLM's own


def test_missing_local_expert_refuses_the_load():
    local = {0: {2, 3}, 1: {0}}
    ol.check_local_coverage([name(0, 2), name(0, 3, "up_proj.qzeros"), name(1, 0)], local)
    with pytest.raises(ValueError, match="not in the read plan"):
        ol.check_local_coverage([name(0, 2), name(1, 0)], local)


def test_rank_reads_shrink_on_the_real_plan_shape():
    """Four ranks of an uneven 3-layer layout: every expert is read by exactly one rank."""
    ks = [404, 236, 280]
    names = [name(l, e) for l, k in enumerate(ks) for e in range(k)]
    seen = {}
    for r in range(4):
        local = ol.model_expert_maps(Model([(f"m.layers.{i}.mlp.experts", Mod(linear_map(k, 4, r)))
                                            for i, k in enumerate(ks)]))
        kept = [n for n in names if not ol.not_local_expert(n, local)]
        ol.check_local_coverage(kept, local)
        for n in kept:
            seen[n] = seen.get(n, 0) + 1
    assert sorted(seen) == sorted(names) and set(seen.values()) == {1}


def test_stream_drops_each_buffer_once_consumed(tmp_path):
    """22-Oct v3/v4: the caller's fill list kept every read buffer alive until the load ended (23-67 GB per rank)."""
    import gc
    import weakref

    import numpy as np
    from arc2_fnx_load.readplan import Item, Reader, plan_fills, stream

    data = bytes(range(256)) * 4096  # 1 MiB
    path = tmp_path / "shard.bin"
    path.write_bytes(data)
    items = [Item(f"t{i}", "U8", [65536], [(str(path), i * 131072, 65536)]) for i in range(8)]  # 64 KiB holes
    fills = plan_fills(items, run=65536, gap=0)  # one fill per tensor
    assert len(fills) == 8
    refs = []

    def alloc(size):
        arr = np.empty(size, dtype=np.uint8)
        refs.append(weakref.ref(arr))
        return memoryview(arr)

    reader = Reader(4)
    live_max = 0
    for k, f in enumerate(stream(reader, fills, alloc, inflight_bytes=2 * 65536)):
        it, off = f.tensors[0]
        assert bytes(f.buf[off:off + it.nbytes]) == data[it.pieces[0][1]:it.pieces[0][1] + it.nbytes]
        gc.collect()
        live_max = max(live_max, sum(r() is not None for r in refs))
    reader.close()
    gc.collect()
    assert all(f.buf is None for f in fills)
    assert all(r() is None for r in refs)
    assert live_max <= 3  # the fill being consumed + what is in flight, never the whole plan
