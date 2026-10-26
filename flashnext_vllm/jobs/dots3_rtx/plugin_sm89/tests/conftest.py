"""Shared fixtures for the dots3_sm89 component tests.

Run (RTX 3090, sm86):
  /home/jcole75/venv-vllm030/bin/python -m pytest -q \
      /home/jcole75/arc2026/flashnext_vllm/jobs/dots3_rtx/plugin_sm89/tests

The tests import ``dots3_sm89`` from the source tree (no install needed).
"""

from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.dirname(HERE)
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

# real dots3-note-prev DSA shapes (config.json of dots-studio/dots3-note-prev-fp8)
DSA = dict(
    num_heads=128,
    kv_lora_rank=512,
    qk_rope_head_dim=64,
    qk_head_dim=576,
    swa_row=1088,  # swa_kv_lora_rank 1024 + swa_qk_rope_head_dim 64 (padded row)
    index_n_heads=64,
    index_head_dim=128,
    index_topk=2048,
    block_size=64,
)

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA GPU required", allow_module_level=True)


@pytest.fixture(scope="session")
def device():
    return torch.device("cuda")


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
    yield


@pytest.fixture(scope="session")
def fp8_dtype():
    return torch.float8_e4m3fn


def quant_fp8_rows(x: torch.Tensor, group: int = 128):
    """Per-row (per-token) fp8 e4m3 quantisation like indexer_k_quant_and_cache
    (one scale per ``group`` elements; the indexer uses head_dim == group so
    it is one scale per token).  Returns (fp8 values, fp32 scales [rows])."""
    assert x.shape[-1] == group
    amax = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
    scale = (amax / 448.0).to(torch.float32)
    q = (x / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q, scale.reshape(-1)


def pack_indexer_cache(k_fp8: torch.Tensor, k_scale: torch.Tensor, num_blocks, block_size, pad_bytes=0):
    """Build the indexer K cache layout used by vLLM ([num_blocks, block_size,
    1, D+4] uint8: D fp8 bytes then a little-endian fp32 scale), optionally
    with a padded block stride (NOTE packs other layers' pages in between)."""
    D = k_fp8.shape[-1]
    row_bytes = D + 4
    assert k_fp8.shape[0] == num_blocks * block_size
    rows = torch.empty((num_blocks * block_size, row_bytes), dtype=torch.uint8, device=k_fp8.device)
    rows[:, :D] = k_fp8.view(torch.uint8)
    rows[:, D:] = k_scale.to(torch.float32).contiguous().view(torch.uint8).reshape(-1, 4)
    page_bytes = block_size * row_bytes
    stride_bytes = page_bytes + pad_bytes
    buf = torch.zeros((num_blocks * stride_bytes,), dtype=torch.uint8, device=k_fp8.device)
    view = torch.as_strided(buf, (num_blocks, block_size, 1, row_bytes), (stride_bytes, row_bytes, row_bytes, 1))
    view.copy_(rows.view(num_blocks, block_size, 1, row_bytes))
    return view, buf
