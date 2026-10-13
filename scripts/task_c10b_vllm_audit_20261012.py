"""C10b load-time audits and an opt-in floating-point KV-scale repair."""
import json
import os
from pathlib import Path
import time

KV_SCALE_FIX_RECEIPTS = []


def reset_nonquantized_kv_scales(layer):
    """Remove quantization multipliers when physical KV storage is floating point.

    CompressedTensorsKVCacheMethod otherwise retains checkpoint FP8 scales even
    after kv_cache_scheme=None. FlashInfer native wrappers consume those scales
    for BF16 too. Quantized KV caches must retain their calibrated factors.
    """
    dtype = getattr(layer, "kv_cache_dtype", None)
    if dtype not in ("auto", "float16", "bfloat16"):
        return None
    floats = ("_q_scale_float", "_k_scale_float", "_v_scale_float")
    before = {name: float(getattr(layer, name)) for name in floats if hasattr(layer, name)}
    for name in ("_q_scale", "_k_scale", "_v_scale", "_prob_scale", "_k_scale_cpu", "_v_scale_cpu"):
        value = getattr(layer, name, None)
        if value is not None and hasattr(value, "fill_"):
            value.fill_(1.0)
    for name in floats:
        if hasattr(layer, name):
            setattr(layer, name, 1.0)
    return {"kv_cache_dtype": dtype, "before": before,
            "after": {name: getattr(layer, name) for name in before},
            "changed": any(abs(value - 1.0) > 1e-6 for value in before.values()),
            "layer": getattr(layer, "layer_name", getattr(layer, "prefix", None))}


def audit(model, role, config):
    from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
    parallel = getattr(config, "parallel_config", None)
    print("C10B_MODEL " + json.dumps({"role": role, "type": type(model).__name__,
        "tp_world": get_tensor_model_parallel_world_size(), "tp_rank": get_tensor_model_parallel_rank(),
        "configured_tp": getattr(parallel, "tensor_parallel_size", None),
        "configured_dp": getattr(parallel, "data_parallel_size", None)}, sort_keys=True), flush=True)
    seen = set()
    for name, module in model.named_modules():
        method = getattr(module, "quant_method", None)
        if method is None:
            continue
        scheme = getattr(module, "scheme", None)
        if scheme is None:
            scheme = getattr(method, "scheme", None)
        kernel = (getattr(scheme, "kernel", None) or getattr(scheme, "fp8_linear", None)
                  or getattr(scheme, "nvfp4_linear", None) or getattr(method, "kernel", None))
        category = ("linear_attn" if "linear_attn" in name else "full_attn" if "self_attn" in name
                    else "lm_head" if "lm_head" in name else "mlp" if "mlp" in name else "other")
        weight = getattr(module, "weight", None)
        if weight is None:
            weight = getattr(module, "weight_packed", None)
        row = {"role": role, "tp_world": get_tensor_model_parallel_world_size(),
               "tp_rank": get_tensor_model_parallel_rank(), "category": category, "name": name,
               "module": type(module).__name__, "method": type(method).__name__,
               "scheme": type(scheme).__name__ if scheme is not None else None,
               "kernel": type(kernel).__name__ if kernel is not None else None,
               "weight_shape": list(weight.shape) if weight is not None else None,
               "weight_dtype": str(weight.dtype) if weight is not None else None}
        signature = (category, row["module"], row["method"], row["scheme"], row["kernel"],
                     tuple(row["weight_shape"] or []), row["weight_dtype"])
        if signature not in seen:
            seen.add(signature)
            print("C10B_LINEAR " + json.dumps(row, sort_keys=True), flush=True)


def install():
    if os.environ.get("C10B_FIX_NONQUANT_KV_SCALES") == "1":
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsKVCacheMethod
        original_scales = CompressedTensorsKVCacheMethod.process_weights_after_loading
        def process_scales(self, layer):
            import torch
            original_scales(self, layer)
            with torch.no_grad():
                row = reset_nonquantized_kv_scales(layer)
            if row is not None:
                KV_SCALE_FIX_RECEIPTS.append(row)
                print("C10B_KV_SCALE_FIX " + json.dumps(row, sort_keys=True), flush=True)
        CompressedTensorsKVCacheMethod.process_weights_after_loading = process_scales
    # 0.30's image selects V2 by default. Hook the common loader used by both
    # runner generations, rather than the legacy runner/proposer methods.
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader
    original = BaseModelLoader.load_model
    def load(self, vllm_config, model_config, prefix=""):
        model = original(self, vllm_config, model_config, prefix)
        role = "drafter" if "MTP" in type(model).__name__ or prefix.startswith("mtp") else "target"
        audit(model, role, vllm_config)
        if role == "drafter":
            speculative = getattr(vllm_config, "speculative_config", None)
            print("C10B_DRAFT_CONFIG " + json.dumps({
                "num_speculative_tokens": getattr(speculative, "num_speculative_tokens", None),
                "quantization": getattr(model_config, "quantization", None)}, sort_keys=True), flush=True)
        return model
    BaseModelLoader.load_model = load
    from vllm.v1.worker.gpu_worker import Worker
    original_initialize = Worker.initialize_from_config
    def initialize(self, kv_cache_config):
        result = original_initialize(self, kv_cache_config)
        if os.environ.get("C10B_FIX_NONQUANT_KV_SCALES") == "1" and not any(r["changed"] for r in KV_SCALE_FIX_RECEIPTS):
            raise RuntimeError("no non-unit BF16 cache scales were reset; skip an unverified patch benchmark")
        for i, group in enumerate(kv_cache_config.kv_cache_groups):
            spec = group.kv_cache_spec
            expected = os.environ.get("C10B_EXPECT_CACHE_DTYPE")
            if expected and type(spec).__name__ == "FullAttentionSpec" and str(spec.dtype) != "torch." + expected:
                raise RuntimeError(f"intended {expected} KV cache resolved to {spec.dtype}; do not benchmark mislabeled storage")
            print("C10B_CACHE_SPEC " + json.dumps({"rank": self.rank, "group": i,
                "layers": len(group.layer_names), "first_layer": group.layer_names[0],
                "type": type(spec).__name__, "num_blocks": kv_cache_config.num_blocks,
                "block_size": spec.block_size, "page_size_bytes": spec.page_size_bytes,
                "dtype": str(getattr(spec, "dtype", None)), "dtypes": str(getattr(spec, "dtypes", None)),
                "shapes": str(getattr(spec, "shapes", None)),
                "extra_reserved_state_buffers": getattr(spec, "num_speculative_blocks", None)}, sort_keys=True), flush=True)
        models = [("target", self.model_runner.model)]
        speculator = getattr(self.model_runner, "speculator", None)
        if speculator is not None and hasattr(speculator, "model"):
            models.append(("drafter", speculator.model))
        seen = set()
        for role, model in models:
            for name, module in model.named_modules():
                cache = getattr(module, "kv_cache", None)
                tensors = cache if isinstance(cache, (tuple, list)) else [cache]
                for tensor in tensors:
                    if tensor is None or not hasattr(tensor, "numel") or tensor.numel() == 0:
                        continue
                    signature = (role, str(tensor.dtype), tuple(tensor.shape))
                    if signature in seen:
                        continue
                    seen.add(signature)
                    print("C10B_CACHE_TENSOR " + json.dumps({"rank": self.rank, "role": role,
                        "name": name, "dtype": str(tensor.dtype), "shape": list(tensor.shape),
                        "logical_bytes": tensor.numel() * tensor.element_size()}, sort_keys=True), flush=True)
        return result
    Worker.initialize_from_config = initialize
    if os.environ.get("C10B_NATIVE_TIMING") == "1":
        # Install a drafter range and CUDA events only while profiling. The
        # built-in V2 StepTimingCollector measures its dummy calibration path,
        # so enabling that collector alone yields no live step samples.
        original_profile = Worker.profile
        def profile(self, is_start=True, profile_prefix=None):
            if is_start:
                result = original_profile(self, is_start, profile_prefix)
                speculator = getattr(self.model_runner, "speculator", None)
                if speculator is not None:
                    import torch
                    original_propose = speculator.propose
                    samples = []
                    def propose(*args, **kwargs):
                        begin = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        begin.record()
                        cpu_start = time.perf_counter()
                        with torch.profiler.record_function("C10B_MTP_DRAFTER"):
                            value = original_propose(*args, **kwargs)
                        end.record()
                        samples.append((begin, end, (time.perf_counter() - cpu_start) * 1000))
                        return value
                    speculator.propose = propose
                    self._c10b_timing = (speculator, original_propose, samples, time.time())
                return result
            timing = getattr(self, "_c10b_timing", None)
            if timing is not None:
                speculator, original_propose, samples, started = timing
                speculator.propose = original_propose
                if samples:
                    samples[-1][1].synchronize()
                directory = Path(self.profiler_config.torch_profiler_dir)
                directory.mkdir(parents=True, exist_ok=True)
                (directory / f"native_timing_rank{self.rank}.json").write_text(json.dumps({
                    "rank": self.rank, "started_unix": started, "finished_unix": time.time(),
                    "method": "explicit MTP propose range; CUDA elapsed includes queued work and host launch gaps within that range",
                    "samples": [{"drafter_ms": begin.elapsed_time(end), "cpu_launch_ms": cpu_ms}
                                for begin, end, cpu_ms in samples]}, indent=2) + "\n")
                self._c10b_timing = None
            return original_profile(self, is_start, profile_prefix)
        Worker.profile = profile
    print("C10B_LOAD_AUDIT_INSTALLED", flush=True)
