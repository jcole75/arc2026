#!/usr/bin/env python3
"""Run the bounded NVARC Uno tiny teacher/proposal correctness gate.

The script has three phases:
  --prepare       create a fresh full source fork and frozen manifest (CPU only);
  --validate-only verify that fork and manifest without importing CUDA/model code;
  --run           create a tiny local HF Qwen3 bundle and run the GPU gate.

The GPU phase is intentionally tiny and synthetic. It compares the always-on
teacher path with a matching HF reference, verifies proposal row masking, and
checks that both block CUDA-graph modes replay. It never loads the NVARC 4B
checkpoint or uses ARC labels/queries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PREPARER_DIR = ROOT / "scripts" / "experimental"
sys.path.insert(0, str(PREPARER_DIR))
from prepare_nvarc_uno_tiny_gpu_gate_20260909 import (  # noqa: E402
    DEFAULT_FORK,
    DEFAULT_PINNED_SOURCE,
    PATCH_SCHEMA,
    prepare_source_fork,
)

DEFAULT_RUN = Path(
    "/media/jcole75/8T/arc2026-runs/nvarc_uno_tiny_gpu_gate_20260909_r2"
)
PROMPTS = (
    [1, 2, 3, 4],
    [4, 3, 2, 1],
    [1, 5, 2, 6, 3],
)
NOISE_TOKEN = 6
VOCAB_SIZE = 16
TINY_SEED = 20260909
TOLERANCE = 5e-2
MIN_TEACHER_EFFECT = 1e-2
MIN_PROPOSAL_EFFECT = 1e-3
GRAPH_MASK_TOLERANCE = 5e-3
ADAPTER_STD = 0.10


def _teacher_reference_accepts(
    max_abs_logit_error: float,
    runtime_token: int,
    reference_token: int,
) -> bool:
    """Match the gate's joint numerical and greedy-token acceptance rule."""
    return (
        max_abs_logit_error <= TOLERANCE
        and int(runtime_token) == int(reference_token)
    )


def _negative_control_accepts(
    max_abs_logit_error: float,
    runtime_token: int,
    reference_token: int,
    teacher_effect: float,
) -> bool:
    """Require an omitted teacher to fail the actual teacher criterion."""
    return (
        not _teacher_reference_accepts(
            max_abs_logit_error,
            runtime_token,
            reference_token,
        )
        and max_abs_logit_error >= 0.5 * teacher_effect
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def validate_prepared(
    *,
    source_root: Path = DEFAULT_FORK,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    source_root = source_root.resolve()
    manifest_path = manifest_path or source_root.parent / "SOURCE_MANIFEST.json"
    if not source_root.is_dir():
        raise FileNotFoundError(f"prepared source fork is missing: {source_root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != PATCH_SCHEMA:
        raise ValueError(
            f"unexpected manifest schema {manifest.get('schema')!r}; "
            f"expected {PATCH_SCHEMA!r}"
        )
    if Path(manifest.get("output", "")).resolve() != source_root:
        raise ValueError("manifest output does not match requested source fork")
    if Path(manifest.get("pinned_source", "")).resolve() == source_root:
        raise ValueError("manifest would patch the pinned source in place")

    changed_files = manifest.get("changed_files")
    if not isinstance(changed_files, list) or not changed_files:
        raise ValueError("manifest has no changed_files")
    manifest_files = manifest.get("files")
    if not isinstance(manifest_files, list) or not manifest_files:
        raise ValueError("manifest has no complete source file list")
    for entry in manifest_files:
        if not isinstance(entry, dict):
            raise ValueError(f"invalid source manifest entry: {entry!r}")
        relative = entry.get("path")
        relative_path = Path(relative) if isinstance(relative, str) else None
        if (
            relative_path is None
            or relative_path.is_absolute()
            or ".." in relative_path.parts
        ):
            raise ValueError(f"invalid source manifest path: {relative!r}")
        source_file = source_root / relative
        if not source_file.is_file():
            raise FileNotFoundError(source_file)
        actual = sha256(source_file)
        if actual != entry.get("sha256"):
            raise ValueError(
                f"prepared source hash mismatch for {relative}: "
                f"{actual} != {entry.get('sha256')}"
            )
    for relative in changed_files:
        source_file = source_root / relative
        if not source_file.is_file():
            raise FileNotFoundError(source_file)
        expected = manifest["output_sha256"].get(relative)
        actual = sha256(source_file)
        if actual != expected:
            raise ValueError(
                f"prepared source hash mismatch for {relative}: "
                f"{actual} != {expected}"
            )
        compile(source_file.read_text(encoding="utf-8"), str(source_file), "exec")

    config_text = (source_root / "nano_vllm_uno/config.py").read_text(
        encoding="utf-8"
    )
    runner_text = (
        source_root / "nano_vllm_uno/engine/model_runner.py"
    ).read_text(encoding="utf-8")
    loader_text = (source_root / "nano_vllm_uno/utils/lora.py").read_text(
        encoding="utf-8"
    )
    required_contracts = {
        "teacher_config_field": "teacher_lora_path: str | None" in config_text,
        "teacher_config_resolution": 'artifact_name="teacher LoRA adapter"' in config_text,
        "teacher_load_before_warmup": (
            'role="teacher"' in runner_text
            and runner_text.index('role="teacher"')
            < runner_text.index("self.warmup_model()")
        ),
        "proposal_role_explicit": 'role="proposal"' in runner_text,
        "role_loader": 'role: str = "proposal"' in loader_text,
        "unconditional_teacher": "teacher_lora_slices" in (
            source_root / "nano_vllm_uno/layers/linear.py"
        ).read_text(encoding="utf-8"),
    }
    if not all(required_contracts.values()):
        raise ValueError(f"source contract failed: {required_contracts}")
    return {
        "source_root": str(source_root),
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": sha256(manifest_path),
        "changed_files": changed_files,
        "contracts": required_contracts,
    }


def _tiny_config():
    from transformers import Qwen3Config

    config = Qwen3Config(
        vocab_size=VOCAB_SIZE,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        attention_bias=False,
        hidden_act="silu",
        tie_word_embeddings=False,
    )
    config.torch_dtype = "bfloat16"
    return config


def _write_adapter(
    directory: Path,
    *,
    model_config,
    seed: int,
    scale: float,
) -> dict[str, Any]:
    import torch
    from safetensors.torch import save_file

    directory.mkdir(parents=True, exist_ok=False)
    rank = 2
    tensors: dict[str, torch.Tensor] = {}
    generator = torch.Generator(device="cpu").manual_seed(seed)
    q_size = model_config.num_attention_heads * model_config.head_dim
    for layer_index in range(model_config.num_hidden_layers):
        A = torch.randn(
            rank,
            model_config.hidden_size,
            generator=generator,
            dtype=torch.float32,
        ) * ADAPTER_STD
        B = torch.randn(
            q_size,
            rank,
            generator=generator,
            dtype=torch.float32,
        ) * ADAPTER_STD
        prefix = (
            "base_model.model."
            f"model.layers.{layer_index}.self_attn.q_proj"
        )
        tensors[f"{prefix}.lora_A.weight"] = A
        tensors[f"{prefix}.lora_B.weight"] = B
    save_file(tensors, str(directory / "adapter_model.safetensors"))
    config = {
        "base_model_name_or_path": "nvarc-uno-tiny-gpu-gate",
        "bias": "none",
        "lora_alpha": float(rank * scale),
        "peft_type": "LORA",
        "r": rank,
        "target_modules": ["q_proj"],
        "use_rslora": False,
    }
    (directory / "adapter_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "rank": rank,
        "alpha": float(rank * scale),
        "scaling": float(scale),
        "tensor_names": sorted(tensors),
        "sha256": {
            name: sha256(directory / name)
            for name in ("adapter_config.json", "adapter_model.safetensors")
        },
    }


def ensure_tiny_artifacts(run_root: Path) -> dict[str, Any]:
    import torch
    from transformers import Qwen3ForCausalLM

    artifacts = run_root / "tiny_artifacts"
    model_dir = artifacts / "model"
    teacher_dir = artifacts / "teacher_adapter"
    proposal_dir = artifacts / "proposal_adapter"
    marker = artifacts / "TINY_ARTIFACT_MANIFEST.json"
    if marker.exists():
        return json.loads(marker.read_text(encoding="utf-8"))
    if artifacts.exists():
        raise FileExistsError(
            f"partial tiny artifact directory exists; inspect before removing: {artifacts}"
        )
    artifacts.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(TINY_SEED)
    config = _tiny_config()
    model = Qwen3ForCausalLM(config)
    model_dir.mkdir()
    model.save_pretrained(model_dir, safe_serialization=True)
    teacher_info = _write_adapter(
        teacher_dir,
        model_config=config,
        seed=TINY_SEED + 1,
        scale=1.0,
    )
    proposal_info = _write_adapter(
        proposal_dir,
        model_config=config,
        seed=TINY_SEED + 2,
        scale=1.0,
    )
    model_files = sorted(
        path
        for path in model_dir.rglob("*")
        if path.is_file()
    )
    manifest = {
        "schema": "nvarc-uno-tiny-artifacts-v1",
        "seed": TINY_SEED,
        "adapter_std": ADAPTER_STD,
        "vocab_size": VOCAB_SIZE,
        "model": {
            "path": str(model_dir),
            "files": {
                str(path.relative_to(model_dir)): sha256(path)
                for path in model_files
            },
        },
        "teacher_adapter": {
            "path": str(teacher_dir),
            **teacher_info,
        },
        "proposal_adapter": {
            "path": str(proposal_dir),
            **proposal_info,
        },
        "query_or_label_data": False,
        "full_4b_checkpoint": False,
    }
    marker.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def _load_adapter_matrices(adapter_dir: Path) -> list[tuple[Any, Any]]:
    from safetensors import safe_open

    pairs: list[tuple[Any, Any]] = []
    with safe_open(str(adapter_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as handle:
        keys = sorted(key for key in handle.keys() if key.endswith(".lora_A.weight"))
        for key in keys:
            prefix = key[: -len(".lora_A.weight")]
            pairs.append(
                (
                    handle.get_tensor(key),
                    handle.get_tensor(prefix + ".lora_B.weight"),
                )
            )
    return pairs


def _adapter_scaling(adapter_dir: Path) -> float:
    config = json.loads(
        (adapter_dir / "adapter_config.json").read_text(encoding="utf-8")
    )
    rank = int(config["r"])
    alpha = float(config["lora_alpha"])
    use_rslora = config.get("use_rslora", False)
    if rank <= 0 or not math.isfinite(alpha):
        raise ValueError("tiny adapter has invalid rank or lora_alpha")
    if not isinstance(use_rslora, bool):
        raise ValueError("tiny adapter use_rslora must be a JSON boolean")
    return alpha / math.sqrt(rank) if use_rslora else alpha / rank


def _register_hf_teacher(model, adapter_dir: Path):
    """Install an additive low-rank forward hook without merging weights.

    The runtime teacher path computes the low-rank delta from the input hidden
    state and adds it to the base projection. Keeping the HF reference in this
    form avoids a BF16 ``B@A`` merge that could hide a missing runtime adapter.
    """
    import torch
    import torch.nn.functional as F

    matrices = _load_adapter_matrices(adapter_dir)
    scale = _adapter_scaling(adapter_dir)
    parameter = next(model.parameters())
    device = parameter.device
    dtype = parameter.dtype
    handles = []
    for layer, (A_cpu, B_cpu) in zip(model.model.layers, matrices, strict=True):
        A = A_cpu.to(device=device, dtype=dtype)
        B = B_cpu.to(device=device, dtype=dtype)

        def teacher_hook(module, inputs, output, *, A=A, B=B, scale=scale):
            del module
            x = inputs[0]
            x_2d = x.reshape(-1, x.shape[-1])
            hidden = F.linear(x_2d, A)
            delta = F.linear(hidden, B) * scale
            delta = delta.reshape(*x.shape[:-1], B.shape[0])
            return output + delta.to(dtype=output.dtype)

        handles.append(layer.self_attn.q_proj.register_forward_hook(teacher_hook))
    return handles


def _runtime_prefill_logits(runner, Sequence, reset_context, prompt: list[int]):
    import torch

    seq = Sequence(prompt)
    seq.block_table = [0]
    input_ids, positions = runner.stage_prefill([seq])
    try:
        with torch.inference_mode():
            hidden = runner.model(input_ids, positions)
            logits = runner.model.compute_logits(hidden)
        return logits[0].detach().float().cpu()
    finally:
        reset_context()


def _prepare_block_sequence(runner, Sequence, SamplingParams, prompt: list[int]):
    import torch

    seq = Sequence(prompt)
    seq.block_table = [0]
    params = SamplingParams(
        temperature=0.0,
        top_k=None,
        top_p=None,
        max_tokens=2,
        ignore_eos=True,
        diffusion_block_size=2,
    )
    with torch.inference_mode():
        runner._run_prefill([seq], params)
    tokens = torch.tensor(
        [[int(seq.last_token), NOISE_TOKEN]],
        dtype=torch.long,
        device="cuda",
    )
    return seq, tokens


def _hf_prefill_logits(model, prompt: list[int]):
    import torch

    with torch.inference_mode():
        return model(
            input_ids=torch.tensor([prompt], dtype=torch.long, device="cuda"),
        ).logits[0, -1].float().cpu()


def run_gpu_gate(*, source_root: Path, run_root: Path) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("GPU gate requires CUDA; use --validate-only for CPU checks")
    source_root = source_root.resolve()
    sys.path.insert(0, str(source_root))
    artifact_manifest = ensure_tiny_artifacts(run_root)
    model_dir = Path(artifact_manifest["model"]["path"])
    teacher_dir = Path(artifact_manifest["teacher_adapter"]["path"])
    proposal_dir = Path(artifact_manifest["proposal_adapter"]["path"])

    from nano_vllm_uno.config import Config
    from nano_vllm_uno.engine.model_runner import ModelRunner
    from nano_vllm_uno.engine.sequence import Sequence
    from nano_vllm_uno.sampling_params import SamplingParams
    from nano_vllm_uno.utils.context import reset_context

    from transformers import Qwen3ForCausalLM

    torch.manual_seed(TINY_SEED)
    torch.cuda.manual_seed_all(TINY_SEED)
    hf_base = None
    hf_teacher = None
    teacher_handles = []
    runner_base = None
    runner = None
    try:
        # Both references use the same saved base and the same additive
        # B@A teacher delta. This makes omission of the teacher measurable.
        hf_base = Qwen3ForCausalLM.from_pretrained(
            str(model_dir),
            local_files_only=True,
            torch_dtype=torch.bfloat16,
        ).to("cuda").eval()
        hf_teacher = Qwen3ForCausalLM.from_pretrained(
            str(model_dir),
            local_files_only=True,
            torch_dtype=torch.bfloat16,
        ).to("cuda").eval()
        teacher_handles = _register_hf_teacher(hf_teacher, teacher_dir)

        base_config = Config(
            str(model_dir),
            hf_local_files_only=True,
            max_num_batched_tokens=64,
            max_num_seqs=1,
            max_model_len=64,
            gpu_memory_utilization=0.60,
            num_kvcache_blocks=4,
            tensor_parallel_size=1,
            enforce_eager=True,
            attention_backend="fa2",
            max_diffusion_block_size=1,
            cuda_graph_block_sizes=[1],
            cuda_graph_batch_sizes=[1],
            kvcache_block_size=256,
            torch_compile=False,
        )
        runner_base = ModelRunner(base_config, 0, [])
        runtime_base_logits = [
            _runtime_prefill_logits(runner_base, Sequence, reset_context, prompt)
            for prompt in PROMPTS
        ]
        runner_base.exit()
        runner_base = None

        teacher_config = Config(
            str(model_dir),
            hf_local_files_only=True,
            max_num_batched_tokens=64,
            max_num_seqs=1,
            max_model_len=64,
            gpu_memory_utilization=0.60,
            num_kvcache_blocks=4,
            tensor_parallel_size=1,
            enforce_eager=False,
            attention_backend="fa2",
            gated_lora_path=str(proposal_dir),
            teacher_lora_path=str(teacher_dir),
            max_diffusion_block_size=2,
            cuda_graph_block_sizes=[1, 2],
            cuda_graph_batch_sizes=[1],
            kvcache_block_size=256,
            torch_compile=False,
        )
        runner = ModelRunner(teacher_config, 0, [])
        runtime_teacher_logits = [
            _runtime_prefill_logits(runner, Sequence, reset_context, prompt)
            for prompt in PROMPTS
        ]
        prompt_records = []
        for prompt, base_ref, teacher_ref, base_runtime, teacher_runtime in zip(
            PROMPTS,
            [_hf_prefill_logits(hf_base, p) for p in PROMPTS],
            [_hf_prefill_logits(hf_teacher, p) for p in PROMPTS],
            runtime_base_logits,
            runtime_teacher_logits,
            strict=True,
        ):
            base_error = float((base_runtime - base_ref).abs().max())
            teacher_error = float((teacher_runtime - teacher_ref).abs().max())
            teacher_effect = float((teacher_ref - base_ref).abs().max())
            unadapted_teacher_error = float((base_runtime - teacher_ref).abs().max())
            prompt_records.append(
                {
                    "prompt": prompt,
                    "base_runtime_max_abs_logit_error": base_error,
                    "teacher_runtime_max_abs_logit_error": teacher_error,
                    "hf_teacher_effect_max_abs_logit_delta": teacher_effect,
                    "unadapted_runtime_vs_teacher_max_abs_logit_error": unadapted_teacher_error,
                    "base_runtime_token": int(base_runtime.argmax()),
                    "base_hf_token": int(base_ref.argmax()),
                    "teacher_runtime_token": int(teacher_runtime.argmax()),
                    "teacher_hf_token": int(teacher_ref.argmax()),
                }
            )
        base_reference_pass = all(
            _teacher_reference_accepts(
                row["base_runtime_max_abs_logit_error"],
                row["base_runtime_token"],
                row["base_hf_token"],
            )
            for row in prompt_records
        )
        teacher_reference_pass = all(
            _teacher_reference_accepts(
                row["teacher_runtime_max_abs_logit_error"],
                row["teacher_runtime_token"],
                row["teacher_hf_token"],
            )
            for row in prompt_records
        )
        teacher_effect_pass = all(
            row["hf_teacher_effect_max_abs_logit_delta"] >= MIN_TEACHER_EFFECT
            for row in prompt_records
        )
        negative_control_pass = all(
            _negative_control_accepts(
                row["unadapted_runtime_vs_teacher_max_abs_logit_error"],
                row["base_runtime_token"],
                row["teacher_hf_token"],
                row["hf_teacher_effect_max_abs_logit_delta"],
            )
            for row in prompt_records
        )
        teacher_pass = (
            base_reference_pass
            and teacher_reference_pass
            and teacher_effect_pass
            and negative_control_pass
        )

        before_hits = int(runner.cuda_graph_hits)
        base_seq, base_tokens = _prepare_block_sequence(
            runner, Sequence, SamplingParams, PROMPTS[0]
        )
        zero_mask = torch.zeros((1, 2), device="cuda")
        with torch.inference_mode():
            base_logits = runner._run_block(
                [base_seq],
                base_tokens,
                lora_mask_batch=zero_mask,
            )[0].detach().float().cpu()
        after_base_hits = int(runner.cuda_graph_hits)

        mixed_seq, mixed_tokens = _prepare_block_sequence(
            runner, Sequence, SamplingParams, PROMPTS[0]
        )
        if not torch.equal(base_tokens.cpu(), mixed_tokens.cpu()):
            raise AssertionError("deterministic prefill seeds differ")
        mixed_mask = torch.tensor([[0.0, 1.0]], device="cuda")
        with torch.inference_mode():
            mixed_logits = runner._run_block(
                [mixed_seq],
                mixed_tokens,
                lora_mask_batch=mixed_mask,
            )[0].detach().float().cpu()
        after_mixed_hits = int(runner.cuda_graph_hits)
        seed_diff = float((base_logits[0] - mixed_logits[0]).abs().max())
        noise_diff = float((base_logits[1] - mixed_logits[1]).abs().max())
        proposal_mask_pass = (
            seed_diff <= GRAPH_MASK_TOLERANCE
            and noise_diff >= MIN_PROPOSAL_EFFECT
        )
        graph_count = (
            len(runner.block_graph_runner.graphs)
            if runner.block_graph_runner is not None
            else 0
        )
        base_graph_hit = after_base_hits > before_hits
        mixed_graph_hit = after_mixed_hits > after_base_hits
        graph_pass = (
            runner.block_graph_runner is not None
            and graph_count >= 2
            and base_graph_hit
            and mixed_graph_hit
        )
        result = {
            "status": "complete" if teacher_pass and proposal_mask_pass and graph_pass else "failed",
            "teacher_pass": teacher_pass,
            "base_reference_pass": base_reference_pass,
            "teacher_reference_pass": teacher_reference_pass,
            "teacher_effect_pass": teacher_effect_pass,
            "negative_control_pass": negative_control_pass,
            "prompt_records": prompt_records,
            "proposal_mask_pass": proposal_mask_pass,
            "proposal_seed_max_abs_delta": seed_diff,
            "proposal_noise_max_abs_delta": noise_diff,
            "cuda_graph_pass": graph_pass,
            "cuda_graph_count": graph_count,
            "cuda_graph_hits_before": before_hits,
            "cuda_graph_hits_after_base": after_base_hits,
            "cuda_graph_hits_after_mixed": after_mixed_hits,
            "cuda_graph_base_hit": base_graph_hit,
            "cuda_graph_mixed_hit": mixed_graph_hit,
            "tolerance": TOLERANCE,
            "min_teacher_effect": MIN_TEACHER_EFFECT,
            "min_proposal_effect": MIN_PROPOSAL_EFFECT,
            "graph_mask_tolerance": GRAPH_MASK_TOLERANCE,
            "model": str(model_dir),
            "teacher_adapter": str(teacher_dir),
            "proposal_adapter": str(proposal_dir),
            "synthetic_only": True,
            "full_4b_checkpoint": False,
            "arc_labels_or_queries": False,
        }
        return result
    finally:
        if runner is not None:
            runner.exit()
        if runner_base is not None:
            runner_base.exit()
        for handle in teacher_handles:
            handle.remove()
        del hf_base, hf_teacher
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--source-root", type=Path, default=DEFAULT_FORK)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    modes = sum(bool(value) for value in (args.prepare, args.validate_only, args.run))
    if modes != 1:
        parser.error("choose exactly one of --prepare, --validate-only, --run")
    if args.prepare:
        path = prepare_source_fork(output=args.source_root)
        print(path)
        return

    validation = validate_prepared(source_root=args.source_root)
    if args.validate_only:
        print(json.dumps(validation, indent=2, sort_keys=True))
        return

    if args.run_root.exists() and any(args.run_root.iterdir()):
        raise FileExistsError(
            "refusing to overwrite an existing tiny-gate run directory: "
            f"{args.run_root}"
        )
    args.run_root.mkdir(parents=True, exist_ok=True)
    started_unix = time.time()
    atomic_json(
        args.run_root / "STATUS.json",
        {
            "status": "running",
            "started_unix": started_unix,
            "source": validation,
            "scope": "tiny random Qwen3 teacher/proposal correctness and CUDA graph gate",
        },
    )
    try:
        result = run_gpu_gate(
            source_root=args.source_root,
            run_root=args.run_root,
        )
        result.update(
            {
                "source_manifest": validation,
                "started_unix": started_unix,
                "finished_unix": time.time(),
            }
        )
        atomic_json(args.run_root / "RESULT.json", result)
        atomic_json(
            args.run_root / "STATUS.json",
            {
                "status": result["status"],
                "started_unix": started_unix,
                "finished_unix": result["finished_unix"],
                "result": result,
            },
        )
        if result["status"] != "complete":
            raise SystemExit(2)
    except Exception as error:
        failure = {
            "status": "failed",
            "error": repr(error),
            "source": validation,
            "started_unix": started_unix,
            "finished_unix": time.time(),
        }
        atomic_json(args.run_root / "RESULT.json", failure)
        atomic_json(args.run_root / "STATUS.json", failure)
        raise


if __name__ == "__main__":
    main()
