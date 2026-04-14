#!/usr/bin/env python3
"""Run the Kaggle NVARC smoke probe and persist a report file."""

from __future__ import annotations

import gc
import importlib
import os
from pathlib import Path
import subprocess
import sys
import traceback
from contextlib import suppress


REPORT_PATH = Path(os.environ.get("NVARC_SMOKE_REPORT_PATH", "/kaggle/working/smoke_report.txt"))


def log(*parts: object) -> None:
    message = " ".join(str(part) for part in parts)
    print(message, flush=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REPORT_PATH.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def run_probe() -> None:
    REPORT_PATH.write_text("", encoding="utf-8")
    log(f"Smoke report path: {REPORT_PATH}")

    project_root = str(Path(__file__).resolve().parents[1])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    log(f"Project root: {project_root}")

    nvarc_path = str(Path("external/nvarc_notebook").resolve())
    if nvarc_path not in sys.path:
        sys.path.insert(0, nvarc_path)
    log(f"NVARC notebook path: {nvarc_path}")

    from nvarc_installer import detect_gpu, install_nvarc_runtime

    requested_backend = os.environ.get("NVARC_GLOBAL_INFERENCE_BACKEND", "unsloth").strip().lower()
    gpu_name, compute_cap = detect_gpu()
    log("Requested backend:", requested_backend)
    log("Detected GPU before install:", gpu_name or "unknown", "| compute capability:", compute_cap or "unknown")

    install_nvarc_runtime()

    resolved_backend = os.environ.get("NVARC_GLOBAL_INFERENCE_BACKEND", "unsloth").strip().lower()
    gpu_name, compute_cap = detect_gpu()
    log("Resolved backend after install:", resolved_backend)
    log("Detected GPU after install:", gpu_name or "unknown", "| compute capability:", compute_cap or "unknown")

    if requested_backend == "vllm" and resolved_backend != "vllm":
        raise RuntimeError(
            "Requested vLLM smoke run but the Kaggle runtime did not provide a vLLM-capable GPU. "
            f"Detected {gpu_name or 'unknown GPU'} / compute capability {compute_cap or 'unknown'}."
        )

    import unsloth
    from src.modules.hf_compat import apply_tokenizer_specials_compat_patch

    apply_tokenizer_specials_compat_patch("kaggle_smoke_probe")
    from transformers import AutoTokenizer
    from transformers.tokenization_utils import PreTrainedTokenizer
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase
    try:
        from transformers.tokenization_utils_base import SpecialTokensMixin
    except Exception:
        SpecialTokensMixin = None

    import torch
    import vllm
    from vllm import LLM, SamplingParams

    log("Torch:", torch.__version__, getattr(torch.version, "cuda", None), getattr(torch, "__file__", "<unknown>"))
    log("Unsloth:", getattr(unsloth, "__version__", "<unknown>"), getattr(unsloth, "__file__", "<unknown>"))
    log("vLLM:", getattr(vllm, "__file__", "<unknown>"))
    log(
        "Tokenizer compat classes:",
        f"SpecialTokensMixin={bool(SpecialTokensMixin) and hasattr(SpecialTokensMixin, 'all_special_tokens_extended')}",
        f"PreTrainedTokenizerBase={hasattr(PreTrainedTokenizerBase, 'all_special_tokens_extended')}",
        f"PreTrainedTokenizer={hasattr(PreTrainedTokenizer, 'all_special_tokens_extended')}",
    )

    import src.modules.unsloth_compat as unsloth_compat

    unsloth_compat = importlib.reload(unsloth_compat)
    log("unsloth_compat available:", unsloth_compat.unsloth_available())
    log("unsloth_compat reason:", unsloth_compat.unsloth_unavailable_reason())
    if not unsloth_compat.unsloth_available():
        raise RuntimeError(
            "Unsloth backend unavailable after NVARC runtime install: "
            f"{unsloth_compat.unsloth_unavailable_reason()}"
        )

    from src.modules.nvarc_notebook_runner import _build_vllm_subprocess_env

    probe = """
from src.modules.hf_compat import apply_tokenizer_specials_compat_patch

apply_tokenizer_specials_compat_patch("kaggle_smoke_probe.subprocess")
import torch
import vllm
from vllm import LLM, SamplingParams
print('subprocess torch:', torch.__version__, getattr(torch.version, 'cuda', None), getattr(torch, '__file__', '<unknown>'))
print('subprocess vllm:', getattr(vllm, '__file__', '<unknown>'))
"""
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
        env=_build_vllm_subprocess_env(),
    )
    if result.stdout.strip():
        log(result.stdout.rstrip())
    if result.stderr.strip():
        log(result.stderr.rstrip())

    tensor_parallel_size = int(os.environ.get("NVARC_VLLM_TENSOR_PARALLEL_SIZE", "1"))
    gpu_memory_utilization = float(os.environ.get("NVARC_VLLM_GPU_MEMORY_UTILIZATION", "0.90"))
    model_path = os.environ["NVARC_MODEL_PATH"]
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=False)
    log(
        "Manual tokenizer compat:",
        f"class={tokenizer.__class__.__name__}",
        f"instance={hasattr(tokenizer, 'all_special_tokens_extended')}",
        f"class_attr={hasattr(type(tokenizer), 'all_special_tokens_extended')}",
    )

    llm = LLM(
        model=model_path,
        tokenizer=model_path,
        trust_remote_code=True,
        tensor_parallel_size=tensor_parallel_size,
        max_model_len=1024,
        dtype="half",
        gpu_memory_utilization=gpu_memory_utilization,
        enforce_eager=True,
    )
    try:
        sampling_params = SamplingParams(
            n=1,
            temperature=0.0,
            max_tokens=1,
            skip_special_tokens=False,
        )
        outputs = llm.generate(["Return exactly one digit: 0"], sampling_params)
        completion = outputs[0].outputs[0]
        log("Smoke token ids:", list(getattr(completion, "token_ids", []) or []))
        log("Smoke text:", repr(getattr(completion, "text", "")))
        log("Smoke cumulative_logprob:", getattr(completion, "cumulative_logprob", None))
    finally:
        with suppress(Exception):
            llm.llm_engine.shutdown()
        del llm
        gc.collect()

    log("SMOKE_OK")


def main() -> int:
    try:
        run_probe()
        return 0
    except Exception:
        log("SMOKE_FAIL")
        log(traceback.format_exc().rstrip())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
