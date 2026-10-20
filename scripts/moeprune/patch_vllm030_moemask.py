#!/usr/bin/env python3
"""Env-gated vLLM 0.30.0 patch: expert pruning by router masking + router weight override, for Qwen3.5/3.6 MoE
(Qwen3NextSparseMoeBlock, also used by Qwen3.6-35B-A3B). Proof-of-concept serving for scripts/moeprune (2026-10-20).

  ARC_MOE_MASK=/path/mask.json        {"num_experts": E, "keep": {"<layer>": [expert ids], ...}}
                                      Missing layers keep every expert. Dropped experts get router logit -1e9, so they
                                      are never selected and the kept top-k weights renormalize exactly as after a
                                      physical removal (softmax over the kept experts). Saves no memory (accuracy only).
  ARC_MOE_ROUTER=/path/router.safetensors
                                      tensors "<layer>" of shape [E, hidden]: replace that layer's router (gate) weight
                                      at load time (retrained routers from train_router.py). Rows of dropped experts
                                      are ignored because the mask hides them.
MTP drafter layers (prefix mtp.*) are never touched. Unset variables = stock vLLM. Idempotent; anchors asserted.
usage: patch_vllm030_moemask.py [--site /usr/local/lib/python3.12/dist-packages]
"""
import argparse
from pathlib import Path

MARK = "# ARC-MOEPRUNE patch"
ap = argparse.ArgumentParser()
ap.add_argument("--site", default="/usr/local/lib/python3.12/dist-packages")
V = Path(ap.parse_args().site) / "vllm"


def patch(rel, old, new, tag):
    p = V / rel; s = p.read_text()
    if f"{MARK}: {tag}" in s:
        print("already applied:", tag); return
    assert s.count(old) == 1, f"{tag}: anchor found {s.count(old)} times in {p}"
    p.write_text(s.replace(old, new, 1)); print("applied:", tag)


HELPER = f'''

def _arc_moe_install(gate, prefix, num_experts):  {MARK}: helper
    """Attach the ARC_MOE_MASK bias / ARC_MOE_ROUTER weight override to one MoE router (see patch_vllm030_moemask.py)."""
    import json, os, re
    m = re.search(r"layers\\.(\\d+)\\.mlp", prefix)
    if m is None or "mtp" in prefix:
        return
    layer = m.group(1)
    mpath = os.environ.get("ARC_MOE_MASK")
    if mpath:
        spec = json.load(open(mpath))
        assert int(spec["num_experts"]) == num_experts, (spec["num_experts"], num_experts)
        keep = spec["keep"].get(layer)
        if keep is not None:
            bias = torch.full((num_experts,), -1e9, dtype=torch.float32)
            bias[torch.tensor(sorted(set(int(k) for k in keep)), dtype=torch.long)] = 0.0
            gate.register_buffer("arc_mask_bias", bias, persistent=False)
    rpath = os.environ.get("ARC_MOE_ROUTER")
    if rpath:
        from safetensors import safe_open
        with safe_open(rpath, framework="pt") as f:
            new_w = f.get_tensor(layer) if layer in f.keys() else None
        if new_w is not None:
            orig = gate.weight.weight_loader

            def _loader(param, loaded_weight, _orig=orig, _new=new_w):
                assert _new.shape == loaded_weight.shape, (_new.shape, loaded_weight.shape)
                return _orig(param, _new.to(loaded_weight.dtype))
            gate.weight.weight_loader = _loader
'''

nxt = "model_executor/models/qwen3_next.py"
patch(nxt, "\n\nclass Qwen3NextSparseMoeBlock(nn.Module):", HELPER + "\n\nclass Qwen3NextSparseMoeBlock(nn.Module):", "helper")
patch(nxt, """            prefix=f"{prefix}.gate",
        )
""", f"""            prefix=f"{{prefix}}.gate",
        )
        _arc_moe_install(self.gate, prefix, config.num_experts)  {MARK}: install
""", "install")

patch("model_executor/layers/fused_moe/runner/moe_runner.py",
      """                router_logits, _ = self.gate(hidden_states)
""",
      f"""                router_logits, _ = self.gate(hidden_states)
            _arc_mb = getattr(self.gate, "arc_mask_bias", None)  {MARK}: mask
            if _arc_mb is not None:
                if _arc_mb.device != router_logits.device:
                    self.gate.arc_mask_bias = _arc_mb = _arc_mb.to(router_logits.device)
                _pad = router_logits.shape[-1] - _arc_mb.shape[0]
                router_logits = router_logits + (torch.nn.functional.pad(_arc_mb, (0, _pad)) if _pad else _arc_mb).to(router_logits.dtype)
""", "mask")
