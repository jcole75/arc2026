"""CPU test of arc2_fnx_plugins.qsa_int4_views (needs torch only). Run: python fnx/plugins/tests/test_int4_views.py"""
import struct
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arc2_fnx_plugins.qsa_int4_views import int4_cache_views  # noqa: E402


def main():
    B, H, N, hd = 3, 1, 4, 256
    content = 2 * (hd // 2 + 4)
    for offset_blocks in (0, 2):  # also a view that starts inside a larger buffer
        raw = torch.zeros(B + offset_blocks, H, N, content, dtype=torch.uint8)
        kv = raw[offset_blocks:]
        b, n = 1, 2
        cell = kv[b, 0, n]
        cell[:128] = torch.arange(128, dtype=torch.uint8)  # K nibbles
        cell[128:132] = torch.tensor(list(struct.pack("<f", 0.125)), dtype=torch.uint8)  # K scale
        cell[132:260] = torch.arange(128, 256, dtype=torch.int64).to(torch.uint8)  # V nibbles
        cell[260:264] = torch.tensor(list(struct.pack("<f", -2.5)), dtype=torch.uint8)  # V scale
        kc, vc, ks, vs = int4_cache_views(kv, hd)
        assert kc.shape == (B, N, H, 128) and vc.shape == (B, N, H, 128), (kc.shape, vc.shape)
        assert ks.shape == (B, N, H) and vs.shape == (B, N, H)
        assert torch.equal(kc[b, n, 0], torch.arange(128, dtype=torch.uint8))
        assert torch.equal(vc[b, n, 0], torch.arange(128, 256, dtype=torch.int64).to(torch.uint8))
        assert float(ks[b, n, 0]) == 0.125 and float(vs[b, n, 0]) == -2.5
        assert float(ks.sum()) == 0.125 and float(vs.sum()) == -2.5, "no other cell aliases the scale"
        ks[2, 3, 0] = 7.0  # writes through the view land in the right bytes
        assert struct.unpack("<f", bytes(kv[2, 0, 3, 128:132].tolist()))[0] == 7.0
    print("test_int4_views: OK")


if __name__ == "__main__":
    main()
