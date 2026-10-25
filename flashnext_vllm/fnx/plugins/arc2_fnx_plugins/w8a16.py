"""INT8 dense GEMM backend for the GPTQ W8A16 layers (ARC2_FNX_W8A16=triton|humming|marlin).

`requant_dense.py --bits 8` checkpoints load through INC -> AutoGPTQLinearMethod, whose kernel is the first entry of
vLLM's mixed-precision list that can implement the layer (Marlin on L4). This moves one kernel to the front of that
list, for 8-bit symmetric layers only (the 4-bit routed experts go through the MoE path and are not touched):
  triton   Arc2W8A16Kernel below. Fresh code; the idea is our ARC-3 kw8 kernel's: int8 weights as a plain [K, N] int8
           matrix (the GPTQ bias of 128 removed at load), the checkpoint's per-group scales as fp32 [K/G, N], and a
           Triton tile loop that turns int8 into bf16 in registers, runs tl.dot over at most one group of K and
           applies that group's scale to the fp32 partial. Split-K adds into an fp32 buffer for narrow layers.
  humming  vLLM's own HummingLinearKernel (humming-kernels 0.1.12; its NVRTC JIT needs libnvrtc-builtins on
           LD_LIBRARY_PATH, see fnx_dp2.nvrtc_env)
  marlin   stock order (no change), so every arm of an A/B sets the switch
  mix      triton only for layers with K or N <= 512 (HC up 320 inputs, HC down/inject 336 outputs: where k8bench
           had it ahead of Marlin), stock order for the rest
Tile configs per layer shape and row count come from ARC2_FNX_W8A16_CONFIG (the JSON k8bench writes), else DEFAULTS.
Lossless against Marlin up to fp32 accumulation order: the same int8 values and the same (bf16-loaded) scales.
No `from __future__ import annotations`: torch infers the custom op's schema from real annotations.
"""
import json
import logging
import os

import torch

log = logging.getLogger("arc2_fnx_plugins")

# (m_max, BM, BN, BK, SPLIT_K, num_warps, num_stages): first row with m <= m_max wins; BK is capped at the group size
DEFAULTS = [(16, 16, 64, 128, 1, 4, 4), (32, 32, 64, 128, 1, 4, 4), (64, 64, 64, 64, 1, 4, 3),
            (256, 64, 128, 64, 1, 4, 3), (1 << 30, 128, 128, 64, 1, 8, 3)]
NARROW_N = 4096  # below this many output columns, decode rows split K in two (fewer tiles than L4's 58 SMs)
_TABLE: dict | None = None


def _table() -> dict:
    """{"<K>x<N>x<G>": [[m_max, BM, BN, BK, SPLIT_K, warps, stages], ...]} from ARC2_FNX_W8A16_CONFIG, read once."""
    global _TABLE
    if _TABLE is None:
        path = os.environ.get("ARC2_FNX_W8A16_CONFIG")
        _TABLE = {}
        if path and os.path.exists(path):
            _TABLE = {k: [tuple(r) for r in v] for k, v in json.load(open(path)).get("shapes", {}).items()}
    return _TABLE


def pick(m: int, k: int, n: int, g: int, forced=None) -> tuple:
    rows = forced or _table().get(f"{k}x{n}x{g}")
    if rows is None:
        sk = 8 if n < 1024 else 2
        rows = [r if not (n < NARROW_N and r[0] <= 32) else (r[0], r[1], 32 if n < 1024 else r[2], r[3], sk, *r[5:])
                for r in DEFAULTS]
    cfg = next((r for r in rows if m <= r[0]), rows[-1])
    m_max, bm, bn, bk, sk, warps, stages = cfg
    bk = min(bk, g)
    while g % bk:  # a K tile must not straddle two scale groups
        bk //= 2
    return bm, bn, bk, sk, warps, stages


def _kernel():
    from vllm.triton_utils import tl, triton

    @triton.jit
    def arc2_w8a16_gemm(a_ptr, w_ptr, s_ptr, c_ptr, M, N, K, G, stride_am, stride_wk, stride_sg, stride_cm,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT_K: tl.constexpr):
        """C[M, N] (+)= A[M, K] @ (W[K, N] * S[k // G, N]); W int8, S fp32, G % BK == 0 so a tile has one scale row."""
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        pid_k = tl.program_id(2)
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_k = tl.arange(0, BK)
        m_ok = offs_m < M
        n_ok = offs_n < N
        tiles = K // BK
        per = tl.cdiv(tiles, SPLIT_K)
        t0 = pid_k * per
        t1 = tl.minimum(t0 + per, tiles)
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + (t0 * BK + offs_k)[None, :]
        w_ptrs = w_ptr + (t0 * BK + offs_k)[:, None] * stride_wk + offs_n[None, :]
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for t in range(t0, t1):
            a = tl.load(a_ptrs, mask=m_ok[:, None], other=0.0)
            w = tl.load(w_ptrs, mask=n_ok[None, :], other=0)
            part = tl.dot(a, w.to(a.dtype))
            s = tl.load(s_ptr + ((t * BK) // G) * stride_sg + offs_n, mask=n_ok, other=0.0)
            acc += part * s[None, :]
            a_ptrs += BK
            w_ptrs += BK * stride_wk
        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :]
        if SPLIT_K == 1:
            tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=m_ok[:, None] & n_ok[None, :])
        else:
            tl.atomic_add(c_ptrs, acc, mask=m_ok[:, None] & n_ok[None, :], sem="relaxed")

    return arc2_w8a16_gemm


_K = {}


def w8a16_gemm(a: torch.Tensor, w: torch.Tensor, s: torch.Tensor, g: int, forced=None) -> torch.Tensor:
    """a [M, K] bf16/fp16 (rows contiguous), w [K, N] int8, s [K/g, N] fp32 -> [M, N] in a's dtype."""
    if "k" not in _K:
        _K["k"] = _kernel()
    from vllm.triton_utils import triton

    m, k = a.shape
    n = w.shape[1]
    if a.stride(1) != 1:
        a = a.contiguous()
    bm, bn, bk, sk, warps, stages = pick(m, k, n, g, forced)
    grid = (triton.cdiv(n, bn), triton.cdiv(m, bm), sk)
    if sk == 1:
        c = torch.empty((m, n), dtype=a.dtype, device=a.device)
    else:
        c = torch.zeros((m, n), dtype=torch.float32, device=a.device)
    _K["k"][grid](a, w, s, c, m, n, k, g, a.stride(0), w.stride(0), s.stride(0), c.stride(0),
                  BM=bm, BN=bn, BK=bk, SPLIT_K=sk, num_warps=warps, num_stages=stages)
    return c if sk == 1 else c.to(a.dtype)


def unpack_gptq8(qweight: torch.Tensor) -> torch.Tensor:
    """GPTQ int32 [K/4, N] (4 values per int32 along K, low byte first, bias 128) -> int8 [K, N]."""
    q = qweight.contiguous().view(torch.uint8)  # [K/4, 4N]: each int32 becomes its 4 bytes, little-endian
    kq, n4 = q.shape
    q = q.view(kq, n4 // 4, 4).permute(0, 2, 1).reshape(kq * 4, n4 // 4)  # byte i of row r is input row 4r + i
    return (q.to(torch.int16) - 128).to(torch.int8).contiguous()


def make_kernel_class():
    from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import MPLinearKernel, MPLinearLayerConfig
    from vllm.model_executor.parameter import permute_param_layout_
    from vllm.platforms import current_platform
    from vllm.scalar_type import scalar_types
    from vllm.utils.torch_utils import direct_register_custom_op

    def _impl(a: torch.Tensor, w: torch.Tensor, s: torch.Tensor, g: int) -> torch.Tensor:
        return w8a16_gemm(a, w, s, g)

    def _fake(a: torch.Tensor, w: torch.Tensor, s: torch.Tensor, g: int) -> torch.Tensor:
        return torch.empty((a.shape[0], w.shape[1]), dtype=a.dtype, device=a.device)

    direct_register_custom_op(op_name="arc2_w8a16_gemm", op_func=_impl, mutates_args=[], fake_impl=_fake)

    class Arc2W8A16Kernel(MPLinearKernel):
        """Triton W8A16 for GPTQ uint8b128 layers without act-order or zero points (see the module docstring)."""

        forced = None  # k8bench pins one config per instance
        only_small = False  # mode mix

        @classmethod
        def get_min_capability(cls) -> int:
            return 80

        @classmethod
        def can_implement(cls, c: MPLinearLayerConfig) -> tuple[bool, str | None]:
            if not current_platform.is_cuda():
                return False, "CUDA only"
            if c.weight_type != scalar_types.uint8b128 or c.zero_points:
                return False, f"only symmetric 8-bit GPTQ (uint8b128), got {c.weight_type}"
            if c.act_type not in (torch.bfloat16, torch.float16):
                return False, f"activations {c.act_type}"
            k, n = c.partition_weight_shape
            g = k if c.group_size == -1 else c.group_size
            if g % 16 or k % g or n % 8:
                return False, f"shape {k}x{n} group {g}"
            if cls.only_small and min(k, n) > 512:
                return False, "ARC2_FNX_W8A16=mix: Marlin keeps the wide layers"
            return True, None

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            k, n = self.config.partition_weight_shape
            self.g = k if self.config.group_size == -1 else self.config.group_size

            def to_w(x):
                permute_param_layout_(x, input_dim=0, output_dim=1, packed_dim=0)
                return unpack_gptq8(x.data)

            def to_s(x):
                permute_param_layout_(x, input_dim=0, output_dim=1)
                return x.data.float().contiguous()

            self._transform_param(layer, self.w_q_name, to_w)
            self._transform_param(layer, self.w_s_name, to_s)
            if self.w_zp_name and getattr(layer, self.w_zp_name, None) is not None:
                delattr(layer, self.w_zp_name)  # symmetric: GPTQ's qzeros are unused
            w = getattr(layer, self.w_q_name)
            assert tuple(w.shape) == (k, n), (tuple(w.shape), (k, n))

        def apply_weights(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None):
            w, s = getattr(layer, self.w_q_name), getattr(layer, self.w_s_name)
            x2 = x.reshape(-1, x.shape[-1])
            if self.forced is not None:
                out = w8a16_gemm(x2, w, s, self.g, forced=self.forced)
            else:
                out = torch.ops.vllm.arc2_w8a16_gemm(x2, w, s, self.g)
            if bias is not None:
                out.add_(bias)
            return out.reshape(*x.shape[:-1], w.shape[1])

    return Arc2W8A16Kernel


_INSTALLED = {}


def install(mode: str) -> None:
    if mode in _INSTALLED or mode == "marlin":
        return
    from vllm.model_executor.kernels import linear as lin
    from vllm.platforms import PlatformEnum

    kernels = lin._POSSIBLE_KERNELS[PlatformEnum.CUDA]
    if mode in ("triton", "mix"):
        first = make_kernel_class()
        first.only_small = mode == "mix"
    elif mode == "humming":
        first = lin.HummingLinearKernel if hasattr(lin, "HummingLinearKernel") else \
            next(k for k in kernels if k.__name__ == "HummingLinearKernel")
        stock_can = first.can_implement.__func__

        def can_implement(cls, c):  # 8-bit symmetric layers only; anything else keeps the stock order
            from vllm.scalar_type import scalar_types

            if c.weight_type != scalar_types.uint8b128 or c.zero_points:
                return False, "ARC2_FNX_W8A16=humming routes only the uint8b128 layers"
            return stock_can(cls, c)

        first = type("HummingW8A16Kernel", (first,), {"can_implement": classmethod(can_implement)})
    else:
        raise ValueError(f"ARC2_FNX_W8A16={mode!r}: expected triton, mix, humming or marlin")
    kernels.insert(0, first)
    _INSTALLED[mode] = first
    log.warning("arc2_fnx_plugins: INT8 dense kernel %s first for uint8b128 layers (pid %d)", first.__name__,
                os.getpid())
