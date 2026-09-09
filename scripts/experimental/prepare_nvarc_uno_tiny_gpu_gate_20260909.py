#!/usr/bin/env python3
"""Prepare a fresh full Uno source fork for the tiny teacher/proposal gate.

This preparation step is CPU-only. It copies the pinned Uno source tree to a
new 8T run directory, applies the already-tested dual-adapter linear/loader
patch, and adds only the Config/ModelRunner wiring needed to load an always-on
teacher adapter before warmup and CUDA-graph capture. It never copies model
weights, downloads artifacts, or edits the pinned source or the prior CPU
prototype fork.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Final


DEFAULT_PINNED_SOURCE = Path(
    "/media/jcole75/8T/arc2026-runs/uno_feasibility_20260908/source"
)
DEFAULT_FORK = Path(
    "/media/jcole75/8T/arc2026-runs/uno_ttt_tiny_gpu_gate_20260909_r2/source"
)
PATCH_SCHEMA: Final = "nvarc-uno-tiny-gpu-gate-source-v2"

_CPU_PATCHER = Path(__file__).resolve().parent / "prepare_uno_dual_adapter_cpu_20260909.py"
sys.path.insert(0, str(_CPU_PATCHER.parent))
from prepare_uno_dual_adapter_cpu_20260909 import (  # noqa: E402
    _patch_linear,
    _patch_lora_loader,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected one match, found {count}")
    return text.replace(old, new, 1)


def _patch_config(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    old = """    gated_lora_source: str | None = field(init=False, default=None)

    # Maximum runtime draft width. SamplingParams.diffusion_block_size selects
    # the actual width for each generate call.
"""
    new = """    gated_lora_source: str | None = field(init=False, default=None)

    # Experimental teacher role. This adapter is loaded before warmup and
    # CUDA-graph capture and is applied to every row by LinearBase.
    teacher_lora_path: str | None = None
    teacher_lora_revision: str | None = None
    teacher_lora_source: str | None = field(init=False, default=None)

    # Maximum runtime draft width. SamplingParams.diffusion_block_size selects
    # the actual width for each generate call.
"""
    text = _replace_once(text, old, new, "teacher Config fields")

    anchor = """        if is_native_k2_model(model_path):
"""
    insertion = """        if self.teacher_lora_path:
            self.teacher_lora_source = self.teacher_lora_path
            self.teacher_lora_path = resolve_hf_snapshot(
                self.teacher_lora_path,
                revision=self.teacher_lora_revision,
                cache_dir=self.hf_cache_dir,
                local_files_only=self.hf_local_files_only,
                allow_patterns=ADAPTER_ALLOW_PATTERNS,
                artifact_name="teacher LoRA adapter",
            )
"""
    text = _replace_once(text, anchor, insertion + anchor, "teacher Config resolution")
    path.write_text(text, encoding="utf-8")


def _patch_model_runner(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    old = """        load_model(self.model, config.model)
        if config.gated_lora:
            load_lora_adapter(self.model, config.gated_lora_path)

        self.sampler = Sampler()
"""
    new = """        load_model(self.model, config.model)
        # Teacher is resident for every row. It must be installed before
        # warmup and CUDA-graph capture so captured forwards include it.
        if config.teacher_lora_path:
            load_lora_adapter(
                self.model,
                config.teacher_lora_path,
                role="teacher",
            )
        if config.gated_lora:
            load_lora_adapter(
                self.model,
                config.gated_lora_path,
                role="proposal",
            )

        self.sampler = Sampler()
"""
    text = _replace_once(text, old, new, "teacher ModelRunner load order")
    path.write_text(text, encoding="utf-8")


def _manifest_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(part in {".git", ".cache", "__pycache__"} for part in path.parts):
            continue
        files.append(path)
    return sorted(files)


def prepare_source_fork(
    *,
    pinned_source: Path = DEFAULT_PINNED_SOURCE,
    output: Path = DEFAULT_FORK,
    replace: bool = False,
) -> Path:
    pinned_source = pinned_source.resolve()
    output = output.resolve()
    if not pinned_source.is_dir():
        raise FileNotFoundError(f"pinned source does not exist: {pinned_source}")
    if pinned_source == output:
        raise ValueError("refusing to patch the pinned source in place")
    if output.exists():
        if not replace:
            raise FileExistsError(
                f"fresh output already exists; refusing to mutate it: {output}"
            )
        shutil.rmtree(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        pinned_source,
        output,
        ignore=shutil.ignore_patterns(".git", ".cache", "__pycache__"),
    )

    _patch_linear(output / "nano_vllm_uno/layers/linear.py")
    _patch_lora_loader(output / "nano_vllm_uno/utils/lora.py")
    _patch_config(output / "nano_vllm_uno/config.py")
    _patch_model_runner(output / "nano_vllm_uno/engine/model_runner.py")

    changed_files = [
        "nano_vllm_uno/layers/linear.py",
        "nano_vllm_uno/utils/lora.py",
        "nano_vllm_uno/config.py",
        "nano_vllm_uno/engine/model_runner.py",
    ]
    manifest = {
        "schema": PATCH_SCHEMA,
        "pinned_source": str(pinned_source),
        "output": str(output),
        "source_tree_scope": "full Uno source tree only; no model/run recursion",
        "changed_files": changed_files,
        "source_sha256": {
            relative: _sha256(pinned_source / relative) for relative in changed_files
        },
        "output_sha256": {
            relative: _sha256(output / relative) for relative in changed_files
        },
        "files": [
            {
                "path": str(path.relative_to(output)),
                "sha256": _sha256(path),
            }
            for path in _manifest_files(output)
        ],
        "patches": {
            "linear": "teacher slices always-on; proposal slices retain row mask",
            "lora": "role routing, PEFT RS-LoRA scaling, fail-closed metadata",
            "config": "teacher_lora_path resolves as a local adapter before runner startup",
            "model_runner": "teacher loads after base weights and before warmup/graph capture",
        },
        "gpu_gate_scope": {
            "tiny_random_qwen3_only": True,
            "full_4b_checkpoint_loaded": False,
            "arc_labels_or_queries": False,
            "source_or_model_download": False,
            "proposal_mask_rows": True,
            "cuda_graph_replay": True,
        },
    }
    manifest_path = output.parent / "SOURCE_MANIFEST.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pinned-source", type=Path, default=DEFAULT_PINNED_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_FORK)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    print(
        prepare_source_fork(
            pinned_source=args.pinned_source,
            output=args.output,
            replace=args.replace,
        )
    )


if __name__ == "__main__":
    main()
