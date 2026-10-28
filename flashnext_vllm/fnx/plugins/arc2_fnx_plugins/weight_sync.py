"""vLLM worker extension for the FN RL loop (--worker-extension-cls arc2_fnx_plugins.weight_sync.ArcWeightSync, 2026-10-25).

Port of the moeprune PoC's ArcWeightSync (scripts/moeprune/vllm_ext.py, Qwen3.6). With VLLM_SERVER_DEV_MODE=1:
  POST /collective_rpc {"method": "arc_load", "args": ["/path/merged.safetensors"]}
loads the given HF-named BF16 tensors (router_kd/sft.py / fn_rl.py merged dense: QSA q/k/v/o, GDN in_proj_qkv / in_proj_z / out_proj)
into the running model in place through the model's own load_weights (which fuses q/k/v and the GDN projections exactly as at startup),
so CUDA graphs stay valid.  Only for unquantized (BF16) dense targets: an INT8-requantized server would need requant, not a copy.
Call it while the engine is awake.  ``arc_fingerprint`` returns a float64 sum per parameter whose name contains any given substring
(cheap check that a load changed what it should and nothing else).
"""
from __future__ import annotations


class ArcWeightSync:
    def arc_load(self, path):
        import torch
        from safetensors import safe_open

        # one tensor at a time (not load_file's whole-file copy in host RAM: fnxrl192-002's worker died there on the 176 GB box)
        with safe_open(path, framework="pt", device="cpu") as f:
            names = list(f.keys())
            model = self.model_runner.model
            loaded = model.load_weights(((k, f.get_tensor(k).to("cuda")) for k in names))
        torch.cuda.synchronize()
        return {"tensors": len(names), "loaded": len(loaded) if loaded is not None else -1}

    def arc_fingerprint(self, substrings):
        model = self.model_runner.model
        out = {}
        for name, p in model.named_parameters():
            if any(s in name for s in substrings):
                out[name] = float(p.detach().double().sum())
        return out
