"""Test the MoE capture plugin's buffering (fnx/plugins/arc2_fnx_plugins/moe_capture.py) without vLLM: same rows at
every layer, the per-layer row cap, outputs only for the y splits, files flushed on a split switch.
Run: python tests/test_moe_capture.py"""
import os
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fnx" / "plugins"))
from arc2_fnx_plugins import moe_capture as mc  # noqa: E402

H, LAYERS = 16, 3


def run_split(cap, d, name, steps, n):
    (d / "split.txt").write_text(name + "\n")
    time.sleep(0.02)  # a new mtime
    for step in range(steps):
        x = torch.randn(n + 3, H)  # 3 padding rows past num_actual_tokens
        mc._actual_tokens = lambda: n
        for layer in range(LAYERS):
            cap.before(layer, x)
            cap.after(layer, 2 * x)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        os.environ.update(ARC2_FNX_MOE_CAPTURE_FRAC="0.25", ARC2_FNX_MOE_CAPTURE_MAX="300",
                          ARC2_FNX_MOE_CAPTURE_FLUSH="64", ARC2_FNX_MOE_CAPTURE_Y="heldout")
        cap = mc._Capture(str(d))
        cap.GPU_ROWS = 16
        run_split(cap, d, "heldout", 40, 20)  # ~5 rows per forward -> ~200 rows, under the cap
        run_split(cap, d, "train", 400, 20)  # ~2000 rows drawn, capped at 300
        run_split(cap, d, "off", 1, 20)  # flushes "train"
        for split, has_y in (("heldout", True), ("train", False)):
            per = []
            for layer in range(LAYERS):
                parts = [torch.load(f) for f in sorted((d / split).glob(f"L{layer:02d}_*.pt"))]
                x = torch.cat([p["x"] for p in parts])
                assert all(("y" in p) == has_y for p in parts), split
                if has_y:
                    y = torch.cat([p["y"] for p in parts])
                    assert torch.allclose(y.float(), 2 * x.float(), rtol=1e-2, atol=1e-2)
                per.append(x)
            assert all(torch.equal(per[0], p) for p in per[1:]), split  # the same tokens at every layer
            if split == "train":
                assert per[0].shape[0] == 300, per[0].shape
            else:
                assert 100 < per[0].shape[0] < 300, per[0].shape
            assert (d / split / "meta.json").exists()
    print("ok")


if __name__ == "__main__":
    main()
