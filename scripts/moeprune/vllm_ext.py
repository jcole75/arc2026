"""vLLM worker extension for the moeprune RL loop (--worker-extension-cls moeprune.vllm_ext.ArcWeightSync, 2026-10-20).

POST /collective_rpc {"method": "arc_load", "args": ["/dev/shm/x.safetensors"]} (server started with
VLLM_SERVER_DEV_MODE=1) loads the given HF-named tensors into the running model in place via model.load_weights, so
CUDA graphs stay valid. Call it while the engine is awake.
"""
import torch


class ArcWeightSync:
    def arc_load(self, path):
        from safetensors.torch import load_file
        sd = load_file(path, device="cpu")
        model = self.model_runner.model
        loaded = model.load_weights(((k, v.to("cuda")) for k, v in sd.items()))
        torch.cuda.synchronize()
        return {"tensors": len(sd), "loaded": len(loaded) if loaded is not None else -1}
