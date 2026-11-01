"""Push-based P2P collectives for the 2-GPU groups of DP2 x TP2 + EP4 on PCIe (ARC2_FNX_P2P=ag,rs,ar).

Why: collectives take ~10 ms of FN's ~47 ms decode step at 34 lanes (lev-f stack_ft, rank 0), all latency-bound:
  - MoE dispatch: all-gather of hidden rows + top-k weights + ids over the DP pair. NCCL picks RING_LL for the
    grouped call: 66 us median per layer at 17 rows (Phase A bench, one tensor: LL 68 us, Simple 44 us).
  - MoE combine: reduce-scatter over the DP pair, 47 us median, 61 us mean.
  - Two TP all-reduces per layer, through vLLM's custom all-reduce: 32 us median, 41 us mean. Its 1-stage kernel
    reads the peer's buffer across the PCIe host bridge (non-posted reads).
All four L4s sit behind one host bridge (PHB) with P2P between every pair, and every vLLM worker sees all four GPUs
(DP engine 1 runs on cuda:2 / cuda:3), so the DP pair can map each other's memory like the TP pair does.

Each op is one Triton kernel. Every CTA writes its slice of the payload into the peer's IPC receive buffer (posted
PCIe writes), raises a per-CTA flag in the peer's memory (st.release.sys), spins on its own flag in local memory
(ld.acquire.sys), then finishes its slice locally:
  ag  out[rank rows] = x, out[peer rows] = received; up to 3 tensors in one launch (bit copy)
  rs  out = x[rank rows] + received, where the peer sent its x[rank rows] (bf16: fp32 add, one rounding)
  ar  out = x + received (bf16: fp32 add, one rounding)
a + b is commutative, so both ranks hold the same bits; NCCL's 2-rank ring and the 1-stage custom all-reduce add the
same two values the same way (p2p_bench.py checks it bit for bit).

Synchronization: each CTA keeps a call counter in local memory. Both ranks run the same calls with the same grid,
so the counters agree, and flag >= counter means the peer's slice for this call has landed. The receive buffer
alternates between two slots by call parity: a rank cannot finish call n before the peer has started call n (it
needs the peer's flag), so it can run at most one call ahead and never writes the slot the peer may still be
reading. No host sync and static addresses, so it captures in CUDA graphs. A wait longer than ARC2_FNX_P2P_SPIN
polls counts an error and moves on (logged by the live check) instead of hanging the server.

Used when the payload fits (ARC2_FNX_P2P_MAX_ROWS rows per rank, default 256) and the DP sizes are uniform (decode:
DP padding makes them so). Anything else goes to the stock path (NCCL / custom all-reduce). The choice depends only
on shapes all ranks of the group share, so both ranks always take the same path.
  ARC2_FNX_P2P_CTAS   CTAs per kernel: one number, or per op "ag=16,rs=16,ar=8" (default 16, at most 64)
  ARC2_FNX_P2P_CHECK  the first N eager calls of each op also run the stock op and log whether the bits match
  ARC2_FNX_P2P_GATE   "rs": the TP all-reduce that directly follows a DP reduce-scatter on this rank (the post-MoE
                      one) first trades an arrival flag with its peer and pushes only once both have arrived; "all":
                      every all-reduce; unset: none (1-Nov, from arc2fnx-kprof2-1029's traces: when one DP pair ends
                      its reduce-scatter first, its post-MoE all-reduce pushes into the other pair's GPUs while their
                      reduce-scatter transfer is in flight, and that transfer then stalls 150-650 us in about 26% of
                      calls; 64% stall with such a push within 60 us of it, 0 of 847 without one. ~8 ms of a 92 ms
                      step at 64 lanes, minus ~1.3 ms of lost pre-staging). Same pushes, same sums: bit-identical.
"""
from __future__ import annotations

import logging
import os

import torch
import triton
import triton.language as tl

log = logging.getLogger("vllm.arc2_fnx_plugins")

KINDS = ("ag", "rs", "ar")
GROUP_OF = {"ag": "dp", "rs": "dp", "ar": "tp"}
MAX_CTAS = 64
FLAG_BYTES = 4 * MAX_CTAS
HEADER_BYTES = 2 * FLAG_BYTES  # per op kind: MAX_CTAS data flags, then MAX_CTAS arrival flags (ARC2_FNX_P2P_GATE)
AG_BLOCK = 1024  # int32 words per CTA iteration (4 KB)
SUM_BLOCK = 2048  # bf16 elements per CTA iteration (4 KB)
HIDDEN = 2560
SPIN = int(os.environ.get("ARC2_FNX_P2P_SPIN", str(1 << 26)))
GATE = os.environ.get("ARC2_FNX_P2P_GATE", "").strip().lower()
if GATE not in ("", "0", "rs", "all"):
    raise ValueError(f"ARC2_FNX_P2P_GATE={GATE!r}: expected rs, all or unset")
_LAST = {"op": None}  # this process's last P2P op ("rs" before the post-MoE all-reduce): both TP ranks run the same
# sequence, so a gate decided from it is the same on both (and fixed in a captured graph)


def ctas_for(kind: str, spec: str | None = None) -> int:
    spec = os.environ.get("ARC2_FNX_P2P_CTAS", "16") if spec is None else spec
    per = dict(p.split("=") for p in spec.split(",") if "=" in p)
    n = int(per.get(kind, spec if spec.isdigit() else 16))
    if not 1 <= n <= MAX_CTAS:
        raise ValueError(f"ARC2_FNX_P2P_CTAS: {n} CTAs for {kind}, expected 1..{MAX_CTAS}")
    return n


@triton.jit
def _flag_put(ptr, val):
    tl.inline_asm_elementwise("mov.u32 $0, 0; st.release.sys.global.u32 [$1], $2;", "=r,l,r", [ptr, val],
                              dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _flag_get(ptr):
    return tl.inline_asm_elementwise("ld.acquire.sys.global.u32 $0, [$1];", "=r,l", [ptr], dtype=tl.int32,
                                     is_pure=False, pack=1)


@triton.jit
def _signal_and_wait(peer_flag, my_flag, err, cnt, SPIN: tl.constexpr):
    tl.debug_barrier()  # every thread's pushes are issued before the flag that releases them
    _flag_put(peer_flag, cnt)
    f = _flag_get(my_flag)
    n = cnt * 0
    while (f < cnt) & (n < SPIN):
        f = _flag_get(my_flag)
        n += 1
    if f < cnt:
        tl.atomic_add(err, 1)


@triton.jit
def _ag_kernel(s0, s1, s2, o0, o1, o2, n0, n1, n2, b1, b2, buf, delta, slot, counter, err, rank,
               FLAGS: tl.constexpr, BLOCK: tl.constexpr, SPIN: tl.constexpr):
    """All-gather of up to 3 int32-word tensors: push mine to the peer's slot, copy mine to my rows of out."""
    pid = tl.program_id(0)
    step = tl.num_programs(0) * BLOCK
    cnt = tl.load(counter + pid) + 1
    my_recv = buf + FLAGS + (cnt & 1) * slot
    peer_recv = my_recv + delta
    lane = tl.arange(0, BLOCK)
    for start in range(pid * BLOCK, n0, step):
        offs = start + lane
        m = offs < n0
        v = tl.load(s0 + offs, mask=m)
        tl.store(peer_recv + offs, v, mask=m)
        tl.store(o0 + rank * n0 + offs, v, mask=m)
    for start in range(pid * BLOCK, n1, step):
        offs = start + lane
        m = offs < n1
        v = tl.load(s1 + offs, mask=m)
        tl.store(peer_recv + b1 + offs, v, mask=m)
        tl.store(o1 + rank * n1 + offs, v, mask=m)
    for start in range(pid * BLOCK, n2, step):
        offs = start + lane
        m = offs < n2
        v = tl.load(s2 + offs, mask=m)
        tl.store(peer_recv + b2 + offs, v, mask=m)
        tl.store(o2 + rank * n2 + offs, v, mask=m)
    _signal_and_wait(buf + delta + pid, buf + pid, err, cnt, SPIN)
    other = 1 - rank
    for start in range(pid * BLOCK, n0, step):
        offs = start + lane
        m = offs < n0
        tl.store(o0 + other * n0 + offs, tl.load(my_recv + offs, mask=m, cache_modifier=".cv"), mask=m)
    for start in range(pid * BLOCK, n1, step):
        offs = start + lane
        m = offs < n1
        tl.store(o1 + other * n1 + offs, tl.load(my_recv + b1 + offs, mask=m, cache_modifier=".cv"), mask=m)
    for start in range(pid * BLOCK, n2, step):
        offs = start + lane
        m = offs < n2
        tl.store(o2 + other * n2 + offs, tl.load(my_recv + b2 + offs, mask=m, cache_modifier=".cv"), mask=m)
    tl.store(counter + pid, cnt)


@triton.jit
def _sum_kernel(send, keep, out, n, data, ddelta, slot, flags, fdelta, counter, err,
                BLOCK: tl.constexpr, SPIN: tl.constexpr, GATE: tl.constexpr, NFLAG: tl.constexpr):
    """out = keep + (what the peer sent): push send to the peer's slot, then add the received slice to keep.
    GATE: first raise this CTA's arrival flag on the peer and wait for the peer's, so the push starts only once both
    ranks are here (no push into a GPU that is still in another pair's transfer)."""
    pid = tl.program_id(0)
    step = tl.num_programs(0) * BLOCK
    cnt = tl.load(counter + pid) + 1
    if GATE:
        _signal_and_wait(flags + NFLAG + fdelta + pid, flags + NFLAG + pid, err, cnt, SPIN)
    my_recv = data + (cnt & 1) * slot
    peer_recv = my_recv + ddelta
    lane = tl.arange(0, BLOCK)
    for start in range(pid * BLOCK, n, step):
        offs = start + lane
        m = offs < n
        tl.store(peer_recv + offs, tl.load(send + offs, mask=m), mask=m)
    _signal_and_wait(flags + fdelta + pid, flags + pid, err, cnt, SPIN)
    for start in range(pid * BLOCK, n, step):
        offs = start + lane
        m = offs < n
        a = tl.load(keep + offs, mask=m).to(tl.float32)
        b = tl.load(my_recv + offs, mask=m, cache_modifier=".cv").to(tl.float32)
        tl.store(out + offs, (a + b).to(tl.bfloat16), mask=m)
    tl.store(counter + pid, cnt)


class _CudaArray:
    """__cuda_array_interface__ over a raw device pointer of this process's own GPU."""

    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {"shape": (nbytes,), "typestr": "|u1", "data": (ptr, False), "version": 3}


def _round16(n: int) -> int:
    return -(-n // 16) * 16


class P2PUnavailable(RuntimeError):
    """Both ranks of the pair agreed not to use P2P; the caller keeps the stock path."""


def _agree(cpu_group, ok: bool) -> bool:
    """True only if every rank of the group says ok (a collective: every rank must call it at the same point)."""
    import torch.distributed as dist

    t = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=cpu_group)
    return bool(t.item())


class Pair:
    """IPC buffers and the three ops for one 2-rank group (cpu_group: its gloo group, rank: rank in the group).

    Per op kind one IPC allocation: MAX_CTAS int32 data flags, MAX_CTAS arrival flags, then two receive slots of
    `max_rows` rows each.
    Setup runs the same collectives on both ranks whatever fails locally, and both ranks agree (all-reduce MIN over
    cpu_group) after each stage, so a box without working peer access raises P2PUnavailable on both ranks, never a
    hang: (1) torch.cuda.can_device_access_peer to the peer's GPU, (2) the IPC buffers (allocate, exchange handles,
    open the peer's), (3) a self-test: each op kind run twice (both receive slots) on known values, checked for the
    right values and no wait timeouts. The self-test waits as long as serving does (ARC2_FNX_P2P_SPIN): its first
    launch JIT-compiles the kernels, and on a cold Triton cache one rank can be seconds behind the other (p2pfb-1023:
    a ~1 s limit failed the healthy DP pair). A box whose P2P writes never land costs one long wait per pair at boot."""

    def __init__(self, cpu_group, device: torch.device, rank: int, kinds, max_rows: int | None = None,
                 ctas: dict | None = None):
        import torch.distributed as dist
        from vllm import _custom_ops as ops

        assert rank in (0, 1)
        self.rank, self.device, self.kinds = rank, torch.device(device), tuple(kinds)
        self.spin = SPIN
        max_rows = max_rows or int(os.environ.get("ARC2_FNX_P2P_MAX_ROWS", "256"))
        # ag carries the hidden rows plus top-k weights and ids (k <= 16, 4-8 bytes each): 256 bytes per row spare
        row_bytes = {"ag": 2 * HIDDEN + 256, "rs": 2 * HIDDEN, "ar": 2 * HIDDEN}
        self.slot_bytes = {k: _round16(max_rows * row_bytes[k] // 4) * 4 for k in self.kinds}
        self.ctas = {k: (ctas or {}).get(k) or ctas_for(k) for k in self.kinds}
        self.mine, self.delta, self.counter, self._own = {}, {}, {}, {}
        fail = os.environ.get("ARC2_FNX_P2P_TEST_FAIL", "")  # test hook: "peer" / "ipc" / "selftest" on rank 1
        # (1) peer access to the other GPU of the pair
        devs = [None, None]
        dist.all_gather_object(devs, self.device.index, group=cpu_group)
        try:
            ok = bool(torch.cuda.can_device_access_peer(self.device.index, devs[1 - rank])) and not (
                fail == "peer" and rank == 1)
        except Exception:  # noqa: BLE001 - e.g. the peer's index is not a visible device here
            ok = False
        if not _agree(cpu_group, ok):
            raise P2PUnavailable(f"no peer access between cuda:{devs[0]} and cuda:{devs[1]}")
        # (2) IPC buffers: every rank runs every exchange, sending None for a handle it could not make
        ok = True
        with torch.cuda.device(self.device):
            for k in self.kinds:
                nbytes = HEADER_BYTES + 2 * self.slot_bytes[k]
                ptr = handle = None
                try:
                    ptr, handle = ops.allocate_shared_buffer_and_handle(nbytes)
                    self._own[k] = ptr
                except Exception:  # noqa: BLE001
                    ok = False
                handles = [None, None]
                dist.all_gather_object(handles, handle, group=cpu_group)
                try:
                    if handles[1 - rank] is None or (fail == "ipc" and rank == 1):
                        raise RuntimeError("no peer handle")
                    peer = ops.open_mem_handle(handles[1 - rank])
                    delta = peer - ptr
                    if delta % 16:
                        raise RuntimeError(f"peer buffer offset {delta} is not 16-byte aligned")
                    self.mine[k] = torch.as_tensor(_CudaArray(ptr, nbytes), device=self.device)
                    self.mine[k].zero_()
                    self.delta[k] = delta
                    self.counter[k] = torch.zeros(MAX_CTAS, dtype=torch.int32, device=self.device)
                except Exception:  # noqa: BLE001
                    ok = False
            self.err = torch.zeros(1, dtype=torch.int32, device=self.device)
            torch.cuda.synchronize()
        if not _agree(cpu_group, ok):  # also the barrier: both flag arrays are zero before either rank raises one
            self.close()
            raise P2PUnavailable("IPC buffer setup failed on a rank")
        # (3) self-test on known values: rank r sends r + 1, so a gather holds 1s then 2s and a sum is 3 everywhere
        ok = True
        try:
            for _ in range(2):
                ok &= self._selftest(fail == "selftest" and rank == 1)
            torch.cuda.synchronize()
            ok &= self.errors() == 0
        except Exception:  # noqa: BLE001
            ok = False
        finally:
            torch.cuda.synchronize(self.device)
        if not _agree(cpu_group, ok):
            self.close()
            raise P2PUnavailable("self-test exchange gave wrong values or timed out")
        self.err.zero_()

    def _selftest(self, corrupt: bool) -> bool:
        one = torch.full((2, HIDDEN), float(self.rank + 1), dtype=torch.bfloat16, device=self.device)
        ok = True
        if "ag" in self.kinds:
            out = self.all_gather(one)
            want = torch.cat([torch.full_like(one, 1.0), torch.full_like(one, 2.0)])
            ok &= bool(torch.equal(out, want)) and not corrupt
        if "rs" in self.kinds:
            ok &= bool((self.reduce_scatter(torch.cat([one, one])) == 3).all())
        if "ar" in self.kinds:
            ok &= bool((self.all_reduce(one) == 3).all()) and not corrupt
            ok &= bool((self.all_reduce(one, gate=True) == 3).all())
        return ok

    def close(self) -> None:
        from vllm import _custom_ops as ops

        for ptr in self._own.values():
            try:
                ops.free_shared_buffer(ptr)
            except Exception:  # noqa: BLE001
                pass
        self._own.clear()

    def errors(self) -> int:
        return int(self.err.item())

    def all_gather(self, inputs):
        """All-gather along dim 0 of a tensor or a list of up to 3 tensors with the same row count."""
        single = isinstance(inputs, torch.Tensor)
        ts = [inputs] if single else list(inputs)
        if "ag" not in self.kinds or not 1 <= len(ts) <= 3:
            return None
        rows = ts[0].shape[0]
        if rows == 0 or any(t.dim() == 0 or t.shape[0] != rows or t.device != self.device for t in ts):
            return None
        nbytes = [t.numel() * t.element_size() for t in ts]
        if any(b % 4 for b in nbytes):
            return None
        words = [b // 4 for b in nbytes]
        base = [0]
        for w in words[:-1]:
            base.append(base[-1] + _round16(w))
        if 4 * (base[-1] + words[-1]) > self.slot_bytes["ag"]:
            return None
        outs = [torch.empty((2 * rows,) + tuple(t.shape[1:]), dtype=t.dtype, device=t.device) for t in ts]
        src = [t.contiguous().view(-1).view(torch.int32) for t in ts]
        dst = [o.view(-1).view(torch.int32) for o in outs]
        while len(src) < 3:
            src.append(src[0])
            dst.append(dst[0])
            words.append(0)
            base.append(0)
        buf = self.mine["ag"].view(torch.int32)
        _ag_kernel[(self.ctas["ag"],)](
            src[0], src[1], src[2], dst[0], dst[1], dst[2], words[0], words[1], words[2], base[1], base[2],
            buf, self.delta["ag"] // 4, self.slot_bytes["ag"] // 4, self.counter["ag"], self.err, self.rank,
            FLAGS=HEADER_BYTES // 4, BLOCK=AG_BLOCK, SPIN=self.spin, num_warps=4)
        _LAST["op"] = "ag"
        return outs[0] if single else outs

    def _sum(self, kind: str, send, keep, n: int, out, gate: bool = False):
        mine = self.mine[kind]
        _sum_kernel[(self.ctas[kind],)](
            send, keep, out, n, mine[HEADER_BYTES:].view(torch.bfloat16), self.delta[kind] // 2,
            self.slot_bytes[kind] // 2, mine.view(torch.int32), self.delta[kind] // 4, self.counter[kind], self.err,
            BLOCK=SUM_BLOCK, SPIN=self.spin, GATE=bool(gate), NFLAG=MAX_CTAS, num_warps=4)
        _LAST["op"] = kind
        return out

    def reduce_scatter(self, x: torch.Tensor):
        """[2R, ...] bf16 partial sums -> [R, ...]: this rank's half summed over both ranks."""
        if "rs" not in self.kinds or x.dtype != torch.bfloat16 or x.dim() == 0 or x.shape[0] % 2 or x.shape[0] == 0:
            return None
        if x.device != self.device or x.numel() > self.slot_bytes["rs"]:  # half the rows, 2 bytes each
            return None
        rows = x.shape[0] // 2
        flat = x.contiguous().view(-1)
        n = flat.numel() // 2
        out = torch.empty((rows,) + tuple(x.shape[1:]), dtype=x.dtype, device=x.device)
        return self._sum("rs", flat[(1 - self.rank) * n:], flat[self.rank * n:], n, out.view(-1)).view(out.shape)

    def all_reduce(self, x: torch.Tensor, gate: bool | None = None):
        """gate None: ARC2_FNX_P2P_GATE's rule (rs: right after this process's reduce-scatter; all: always)."""
        if "ar" not in self.kinds or x.dtype != torch.bfloat16 or x.numel() == 0 or x.device != self.device:
            return None
        if 2 * x.numel() > self.slot_bytes["ar"]:
            return None
        if gate is None:
            gate = GATE == "all" or (GATE == "rs" and _LAST["op"] == "rs")
        flat = x.contiguous().view(-1)
        out = torch.empty_like(x)
        self._sum("ar", flat, flat, flat.numel(), out.view(-1), gate)
        return out


def _same(a, b) -> bool:
    if isinstance(a, torch.Tensor):
        return bool(torch.equal(a, b))
    return all(torch.equal(x, y) for x, y in zip(a, b))


def install(spec: str) -> None:
    from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator as CC

    kinds = tuple(k for k in KINDS if k in {s.strip() for s in spec.split(",")})
    bad = {s.strip() for s in spec.split(",")} - set(KINDS) - {""}
    if bad or not kinds:
        raise ValueError(f"ARC2_FNX_P2P={spec!r}: expected a comma list of {KINDS}")
    if getattr(CC, "_arc2_p2p", None):
        return
    init, agv, rsv, ar = CC.__init__, CC.all_gatherv, CC.reduce_scatterv, CC.all_reduce
    checks = {k: int(os.environ.get("ARC2_FNX_P2P_CHECK", "0")) for k in kinds}
    stats = {k: [0, 0] for k in kinds}  # checked, mismatched

    def check(self, kind, got, ref_fn):
        if checks[kind] <= 0 or torch.cuda.is_current_stream_capturing():
            return
        if getattr(getattr(self, "ca_comm", None), "_IS_CAPTURING", False):
            # graph-capture warm-up: the stock custom all-reduce returns an empty buffer here, not a sum
            # (comp-1023c's live check compared against that and logged false mismatches)
            return
        checks[kind] -= 1
        ref = ref_fn()
        same = _same(got, ref)
        stats[kind][0] += 1
        stats[kind][1] += not same
        if self.rank_in_group == 0 and (not same or checks[kind] == 0 or stats[kind][0] == 1):
            shape = tuple(got.shape) if isinstance(got, torch.Tensor) else [tuple(g.shape) for g in got]
            log.warning("arc2_fnx_plugins: p2p %s check %d (%s) %s: same=%s, mismatches %d, wait errors %d",
                        kind, stats[kind][0], self.unique_name, shape, same, stats[kind][1],
                        self.arc2_p2p.errors())

    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.arc2_p2p = None
        group = self.unique_name.split(":")[0]
        want = [k for k in kinds if GROUP_OF[k] == group]
        if want and self.world_size == 2 and self.device.type == "cuda":
            try:
                self.arc2_p2p = Pair(self.cpu_group, self.device, self.rank_in_group, want)
            except P2PUnavailable as exc:  # both ranks of the pair land here together
                log.warning("arc2_fnx_plugins: p2p %s off on %s, stock collectives instead: %s (pid %d)",
                            ",".join(want), self.unique_name, exc, os.getpid())
                return
            log.warning("arc2_fnx_plugins: p2p %s on %s (rank %d of 2, %s CTAs, slots %s bytes) (pid %d)",
                        ",".join(want), self.unique_name, self.rank_in_group, self.arc2_p2p.ctas,
                        self.arc2_p2p.slot_bytes, os.getpid())

    def all_gatherv(self, input_, dim: int = 0, sizes=None):
        p = self.arc2_p2p
        if p is not None and dim == 0 and (sizes is None or len(set(sizes)) == 1):
            out = p.all_gather(input_)
            if out is not None:
                check(self, "ag", out, lambda: agv(self, input_, dim, sizes))
                return out
        return agv(self, input_, dim, sizes)

    def reduce_scatterv(self, input_, dim: int = -1, sizes=None):
        p = self.arc2_p2p
        if p is not None and (dim == 0 or dim == -input_.dim()) and (sizes is None or len(set(sizes)) == 1):
            out = p.reduce_scatter(input_)
            if out is not None:
                check(self, "rs", out, lambda: rsv(self, input_, dim, sizes))
                return out
        return rsv(self, input_, dim, sizes)

    def all_reduce(self, input_):
        p = self.arc2_p2p
        if p is not None and input_.is_contiguous():
            out = p.all_reduce(input_)
            if out is not None:
                check(self, "ar", out, lambda: ar(self, input_))
                return out
        return ar(self, input_)

    __init__.__wrapped__ = init
    CC.__init__ = __init__
    CC.all_gatherv = all_gatherv
    CC.reduce_scatterv = reduce_scatterv
    CC.all_reduce = all_reduce
    CC._arc2_p2p = kinds
    log.warning("arc2_fnx_plugins: p2p collectives %s for 2-rank groups, all-reduce gate %s (pid %d)", ",".join(kinds),
                GATE or "off", os.getpid())
