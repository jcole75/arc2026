"""CPU check of the batch-aware expert refill (arc2_fnx_plugins.skip_experts.refill)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arc2_fnx_plugins.skip_experts import refill  # noqa: E402


def stock(logits, k):
    p = logits.float().softmax(-1)
    w, i = p.topk(k, dim=-1)
    return (w / w.sum(-1, keepdim=True)), i.to(torch.int32)


torch.manual_seed(0)
for experts, rows, skew in ((256, 32, 0.0), (256, 32, 1.5), (100, 48, 0.0), (100, 48, 1.5), (256, 1, 0.0)):
    bias = -skew * torch.log1p(torch.arange(experts, dtype=torch.float32))  # Zipf-like popularity
    logits = torch.randn(rows, experts) * 2 + bias
    w, ids = stock(logits, 10)
    nw, nids = refill(logits, w, ids, keep=4)
    own = ids.long().gather(-1, w.argsort(-1, descending=True))[:, :4]
    assert torch.equal(nids[:, :4].long(), own), "own top-4 must be kept"
    loaded = set(own.reshape(-1).tolist())
    p = logits.softmax(-1)
    for r in range(rows):
        tail = nids[r, 4:].tolist()
        assert len(set(nids[r].tolist())) == 10, "no duplicate experts per token"
        for e in tail:
            assert e in loaded or e in ids[r].tolist(), "refill comes from the loaded set (or the original pick)"
    assert torch.allclose(nw.sum(-1), torch.ones(rows)), "weights renormalized"
    assert nids.dtype == ids.dtype and nw.dtype == w.dtype
    before, after = len(set(ids.reshape(-1).tolist())), len(set(nids.reshape(-1).tolist()))
    kept_mass = (p.gather(-1, nids.long()).sum(-1) / p.gather(-1, ids.long()).sum(-1)).mean().item()
    print(f"experts {experts} rows {rows} skew {skew}: distinct {before} -> {after}, "
          f"routed prob mass kept {kept_mass:.3f}")
# padded CUDA-graph rows with sentinel ids (-1 or n_experts) pass through unchanged and stay out of the loaded set
logits = torch.randn(32, 256)
w, ids = stock(logits, 10)
ids[5] = -1
ids[7] = 256
nw, nids = refill(logits, w, ids, keep=4)
assert torch.equal(nids[5], ids[5]) and torch.equal(nids[7], ids[7]) and torch.equal(nw[5], w[5])
ok_rows = [r for r in range(32) if r not in (5, 7)]
assert bool(((nids[ok_rows] >= 0) & (nids[ok_rows] < 256)).all())
print("sentinel rows: OK")
print("test_skip_experts: OK")
