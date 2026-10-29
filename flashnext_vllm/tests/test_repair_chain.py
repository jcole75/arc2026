"""Test the pieces that chain MoE repair rounds: slice_patch.py (router rows carried to a smaller mask) and
jobs/fnx_repair/repair_masks.py (routing lifted back to the 512 ids; the new mask a subset of the old one).
Needs torch + safetensors (CPU). Run: python tests/test_repair_chain.py"""
import json
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "arc2vllm"))
sys.path.insert(0, str(ROOT / "jobs" / "fnx_repair"))
import repair_masks  # noqa: E402
import slice_patch  # noqa: E402

PRE = "model.language_model.layers.{}.mlp."


def main():
    old = {"0": [1, 3, 4, 7, 9], "1": [0, 2, 5, 6, 8]}
    new = {"0": [3, 7, 9], "1": [0, 6, 8]}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name, keep in (("old", old), ("new", new)):
            (tmp / f"{name}.json").write_text(json.dumps({"format": "arc2-keep-v1", "experts": 10, "keep": keep}))
        patch = {}
        for l in (0, 1):
            patch[PRE.format(l) + "gate.weight"] = torch.arange(5 * 4, dtype=torch.float32).reshape(5, 4).add(100 * l).to(torch.bfloat16)
            patch[PRE.format(l) + "shared_expert.down_proj.weight"] = torch.full((4, 2), float(l), dtype=torch.bfloat16)
        save_file(patch, str(tmp / "p.safetensors"))
        assert slice_patch.main([str(tmp / "p.safetensors"), str(tmp / "old.json"), str(tmp / "new.json"),
                                 str(tmp / "s.safetensors")]) == 0
        got = load_file(str(tmp / "s.safetensors"))
        for l in (0, 1):
            pos = [old[str(l)].index(e) for e in new[str(l)]]
            assert torch.equal(got[PRE.format(l) + "gate.weight"], patch[PRE.format(l) + "gate.weight"][pos]), l
            assert torch.equal(got[PRE.format(l) + "shared_expert.down_proj.weight"],
                               patch[PRE.format(l) + "shared_expert.down_proj.weight"])
        bad = {"0": [2, 3], "1": [0, 6]}  # expert 2 was dropped in layer 0
        (tmp / "bad.json").write_text(json.dumps({"format": "arc2-keep-v1", "experts": 10, "keep": bad}))
        try:
            slice_patch.main([str(tmp / "p.safetensors"), str(tmp / "old.json"), str(tmp / "bad.json"), str(tmp / "x.st")])
            raise AssertionError("slicing to a non-subset mask must fail")
        except ValueError:
            pass
        # routing over pruned ids lifts back through the old mask; a mask built from it stays a subset
        routing = {"format": "arc2-routing-v1", "split": "train", "tokens": {"0": 9, "1": 9},
                   "mass": {"0": [0.5, 0.1, 0.0, 0.3, 0.2], "1": [0.4, 0.0, 0.1, 0.3, 0.2]},
                   "counts": {"0": [5, 1, 0, 3, 2], "1": [4, 0, 1, 3, 2]}}
        lifted = repair_masks.lift(routing, json.loads((tmp / "old.json").read_text()), n_experts=10)
        assert lifted["mass"]["0"] == [0.0, 0.5, 0.0, 0.1, 0.0, 0.0, 0.0, 0.3, 0.0, 0.2]
        assert lifted["counts"]["1"] == [4, 0, 0, 0, 0, 1, 3, 0, 2, 0]
        o, n, b = (json.loads((tmp / f"{x}.json").read_text()) for x in ("old", "new", "bad"))
        assert repair_masks.subset_errors(o, n) == []
        assert repair_masks.subset_errors(o, b) and "layer 0" in repair_masks.subset_errors(o, b)[0]
    print("ok")


if __name__ == "__main__":
    main()
