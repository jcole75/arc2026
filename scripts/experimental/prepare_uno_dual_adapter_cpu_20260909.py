#!/usr/bin/env python3
"""Prepare a narrow CPU-test source fork for Uno's two-role LoRA prototype.

Only four small Python files are copied from the pinned source checkout. The
pinned source is never patched, and no model or run directory is traversed.
This prototype covers teacher-always-on linear semantics, gated proposal
semantics, RS-LoRA scaling, and fixed-shape teacher refresh. It does not touch
ModelRunner, KV invalidation, CUDA graphs, or engine startup.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from typing import Final

DEFAULT_PINNED_SOURCE = Path(
    "/media/jcole75/8T/arc2026-runs/uno_feasibility_20260908/source"
)
DEFAULT_FORK = Path(
    "/media/jcole75/8T/arc2026-runs/uno_ttt_dual_adapter_cpu_20260909/source"
)
COPY_FILES: Final[tuple[str, ...]] = (
    "nano_vllm_uno/layers/linear.py",
    "nano_vllm_uno/layers/quantization.py",
    "nano_vllm_uno/utils/context.py",
    "nano_vllm_uno/utils/lora.py",
)
PATCH_SCHEMA = "nvarc-uno-dual-adapter-cpu-prototype-v1"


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


def _patch_linear(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    text = _replace_once(
        text,
        "import torch\n",
        "import math\nimport torch\n",
        "linear imports",
    )
    old = """        self.lora_slices = nn.ModuleList()
        self.lora_packed_groups = nn.ModuleList()
        self._lora_slices_packed = False
        self._lora_overlap_stream = None
"""
    new = """        # Existing proposal/noise-only role.
        self.lora_slices = nn.ModuleList()
        self.lora_packed_groups = nn.ModuleList()
        self._lora_slices_packed = False
        self._lora_overlap_stream = None
        # Experimental teacher role. Teacher slices are always applied.
        self.teacher_lora_slices = nn.ModuleList()
"""
    text = _replace_once(text, old, new, "linear role slots")

    teacher_methods = """    def add_teacher_lora_slice(
        self,
        lora_A: torch.Tensor,
        lora_B: torch.Tensor,
        scaling: float,
        output_start: int = 0,
    ) -> None:
        \"\"\"Add an always-on teacher slice for the CPU prototype.\"\"\"
        self.teacher_lora_slices.append(
            LoRALinearSlice(
                lora_A.to(
                    device=self.base_weight_device,
                    dtype=self.activation_dtype,
                ),
                lora_B.to(
                    device=self.base_weight_device,
                    dtype=self.activation_dtype,
                ),
                scaling,
                output_start,
            )
        )

    def refresh_teacher_lora_slice(
        self,
        index: int,
        lora_A: torch.Tensor,
        lora_B: torch.Tensor,
        scaling: float | None = None,
    ) -> None:
        \"\"\"Refresh one fixed-shape teacher slot without replacing buffers.\"\"\"
        try:
            target = self.teacher_lora_slices[index]
        except IndexError as error:
            raise IndexError(f"unknown teacher LoRA slot: {index}") from error
        if scaling is not None:
            requested_scaling = float(scaling)
            if not math.isfinite(requested_scaling):
                raise ValueError("teacher LoRA refresh scaling must be finite")
            if requested_scaling != target.scaling:
                raise ValueError(
                    "teacher LoRA refresh cannot change scaling without recapture: "
                    f"{target.scaling} -> {requested_scaling}"
                )
        new_A = lora_A.to(device=target.lora_A.device, dtype=target.lora_A.dtype)
        new_B = lora_B.to(device=target.lora_B.device, dtype=target.lora_B.dtype)
        if new_A.shape != target.lora_A.shape or new_B.shape != target.lora_B.shape:
            raise ValueError(
                "teacher LoRA refresh changes tensor shape; recapture is required: "
                f"A {tuple(target.lora_A.shape)} -> {tuple(new_A.shape)}, "
                f"B {tuple(target.lora_B.shape)} -> {tuple(new_B.shape)}"
            )
        with torch.no_grad():
            target.lora_A.copy_(new_A)
            target.lora_B.copy_(new_B)

"""
    text = _replace_once(
        text,
        "    def pack_lora_slices(self) -> dict[str, int]:\n",
        teacher_methods + "    def pack_lora_slices(self) -> dict[str, int]:\n",
        "teacher methods",
    )

    teacher_apply = """    def _apply_teacher_lora(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if not self.teacher_lora_slices:
            return y

        orig_y_shape = y.shape
        x_2d = x.reshape(-1, x.shape[-1])
        y_2d = y.reshape(-1, y.shape[-1])
        for lora_slice in self.teacher_lora_slices:
            lora_hidden = F.linear(x_2d, lora_slice.lora_A)
            if self.tp_size > 1 and self.tp_dim == 1:
                dist.all_reduce(lora_hidden)
            self._accumulate_lora_hidden(y_2d, lora_hidden, lora_slice)
        return y_2d.reshape(orig_y_shape)

"""
    text = _replace_once(
        text,
        "    def _linear_with_lora(\n",
        teacher_apply + "    def _linear_with_lora(\n",
        "teacher application",
    )

    old = """    ) -> torch.Tensor:
        if not self.lora_slices:
            return base_linear()
        context = get_context()
        if not getattr(context, "lora_enabled", False):
            return base_linear()
"""
    new = """    ) -> torch.Tensor:
        context = get_context()
        if self.teacher_lora_slices:
            # Teacher remains active when proposal LoRA is disabled.
            y = self._apply_teacher_lora(x, base_linear())
            if not self.lora_slices or not getattr(context, "lora_enabled", False):
                return y
            # The bounded prototype uses the existing proposal path after
            # the teacher contribution. CUDA overlap remains later work.
            return self._apply_lora(x, y)
        if not self.lora_slices:
            return base_linear()
        if not getattr(context, "lora_enabled", False):
            return base_linear()
"""
    text = _replace_once(text, old, new, "linear dispatch")
    path.write_text(text, encoding="utf-8")


def _patch_lora_loader(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    text = _replace_once(
        text,
        "import json\nimport os\n",
        "import json\nimport math\nimport os\n",
        "loader imports",
    )

    helper = """def adapter_scaling(adapter_config: dict[str, object]) -> dict[str, object]:
    \"\"\"Resolve PEFT-compatible global LoRA metadata, fail-closed.\"\"\"
    for pattern_name in ("rank_pattern", "alpha_pattern"):
        if adapter_config.get(pattern_name):
            raise ValueError(
                f"Unsupported per-module adapter metadata: {pattern_name}"
            )

    try:
        rank = int(adapter_config["r"])
        alpha = float(adapter_config["lora_alpha"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("LoRA rank and lora_alpha must be numeric") from error
    if rank <= 0:
        raise ValueError(f"LoRA rank must be positive, got {rank}")
    if not math.isfinite(alpha):
        raise ValueError(f"LoRA lora_alpha must be finite, got {alpha}")
    raw_use_rslora = adapter_config.get("use_rslora", False)
    if not isinstance(raw_use_rslora, bool):
        raise ValueError("LoRA use_rslora must be a JSON boolean")
    use_rslora = raw_use_rslora
    scaling = alpha / math.sqrt(rank) if use_rslora else alpha / rank
    return {
        "rank": rank,
        "alpha": alpha,
        "use_rslora": use_rslora,
        "scaling": scaling,
    }


"""
    text = _replace_once(
        text,
        "def load_lora_adapter(\n",
        helper + "def load_lora_adapter(\n",
        "adapter metadata helper",
    )
    text = _replace_once(
        text,
        """def load_lora_adapter(
    model: nn.Module,
    path: str,
) -> dict[str, object]:
""",
        """def load_lora_adapter(
    model: nn.Module,
    path: str,
    *,
    role: str = "proposal",
) -> dict[str, object]:
""",
        "loader role argument",
    )
    text = _replace_once(
        text,
        """    with open(config_path, "r", encoding="utf-8") as handle:
        adapter_config = json.load(handle)

    rank = int(adapter_config["r"])
    alpha = float(adapter_config["lora_alpha"])
    scaling = alpha / rank
    tensors = _load_adapter_tensors(path)
""",
        """    if role not in {"proposal", "teacher"}:
        raise ValueError(f"unsupported LoRA role: {role!r}")
    with open(config_path, "r", encoding="utf-8") as handle:
        adapter_config = json.load(handle)

    metadata = adapter_scaling(adapter_config)
    rank = int(metadata["rank"])
    alpha = float(metadata["alpha"])
    scaling = float(metadata["scaling"])
    tensors = _load_adapter_tensors(path)
""",
        "loader metadata",
    )
    text = _replace_once(
        text,
        """        module.add_lora_slice(lora_A, lora_B, scaling, output_start=output_start)
        applied += 1
""",
        """        add_slice = (
            module.add_teacher_lora_slice
            if role == "teacher"
            else module.add_lora_slice
        )
        add_slice(lora_A, lora_B, scaling, output_start=output_start)
        applied += 1
""",
        "loader role routing",
    )
    old = """    packed_groups = 0
    packed_slices = 0
    for module in touched_modules:
        pack_lora_slices = getattr(module, "pack_lora_slices", None)
        if not callable(pack_lora_slices):
            continue
        stats = pack_lora_slices()
        packed_groups += int(stats["packed_groups"])
        packed_slices += int(stats["packed_slices"])

    # TP=1 gated LoRA always overlaps its A projection with the base GEMM.
    # Sharing one stream across modules keeps multi-stream CUDA graphs compact.
    overlap_streams = {}
    for module in touched_modules:
"""
    new = """    packed_groups = 0
    packed_slices = 0
    if role == "proposal":
        for module in touched_modules:
            pack_lora_slices = getattr(module, "pack_lora_slices", None)
            if not callable(pack_lora_slices):
                continue
            stats = pack_lora_slices()
            packed_groups += int(stats["packed_groups"])
            packed_slices += int(stats["packed_slices"])

    # TP=1 gated LoRA always overlaps its A projection with the base GEMM.
    # Sharing one stream across modules keeps multi-stream CUDA graphs compact.
    overlap_streams = {}
    if role == "proposal":
        for module in touched_modules:
"""
    text = _replace_once(text, old, new, "loader packing role")
    old = """        device = module.base_weight_device
        if getattr(module, "tp_size", 1) != 1 or device.type != "cuda":
            continue
        device_index = (
            torch.cuda.current_device() if device.index is None else device.index
        )
        stream = overlap_streams.get(device_index)
        if stream is None:
            stream = torch.cuda.Stream(device=device_index)
            overlap_streams[device_index] = stream
        module.set_lora_overlap_stream(stream)
"""
    new = """            device = module.base_weight_device
            if getattr(module, "tp_size", 1) != 1 or device.type != "cuda":
                continue
            device_index = (
                torch.cuda.current_device() if device.index is None else device.index
            )
            stream = overlap_streams.get(device_index)
            if stream is None:
                stream = torch.cuda.Stream(device=device_index)
                overlap_streams[device_index] = stream
            module.set_lora_overlap_stream(stream)
"""
    text = _replace_once(text, old, new, "loader overlap indentation")
    text = _replace_once(
        text,
        """        "path": path,
        "rank": rank,
        "alpha": alpha,
        "scaling": scaling,
""",
        """        "path": path,
        "role": role,
        "rank": rank,
        "alpha": alpha,
        "use_rslora": bool(metadata["use_rslora"]),
        "scaling": scaling,
""",
        "loader metadata result",
    )
    path.write_text(text, encoding="utf-8")


def prepare_fork(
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
                f"output exists; pass --replace for the experimental fork: {output}"
            )
        shutil.rmtree(output)
    output.mkdir(parents=True)
    source_hashes = {}
    for relative in COPY_FILES:
        source_path = pinned_source / relative
        if not source_path.is_file() or source_path.suffix != ".py":
            raise FileNotFoundError(f"required source file missing: {source_path}")
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, destination)
        source_hashes[relative] = _sha256(source_path)

    _patch_linear(output / "nano_vllm_uno/layers/linear.py")
    _patch_lora_loader(output / "nano_vllm_uno/utils/lora.py")
    output_hashes = {
        relative: _sha256(output / relative) for relative in COPY_FILES
    }
    receipt = {
        "schema": PATCH_SCHEMA,
        "pinned_source": str(pinned_source),
        "output": str(output),
        "copied_files": list(COPY_FILES),
        "source_sha256": source_hashes,
        "output_sha256": output_hashes,
        "notes": [
            "CPU dual-role linear semantics only",
            "teacher always-on; proposal uses existing gated mask",
            "RS-LoRA scale and non-empty rank/alpha patterns are validated",
            "nonfinite alpha and non-boolean use_rslora are rejected",
            "teacher refresh rejects scaling or shape changes before copy",
            "no ModelRunner, engine, KV cache, CUDA graph, or model changes",
        ],
    }
    (output / "DUAL_ADAPTER_PATCH_RECEIPT.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pinned-source", type=Path, default=DEFAULT_PINNED_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_FORK)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    output = prepare_fork(
        pinned_source=args.pinned_source,
        output=args.output,
        replace=args.replace,
    )
    print(output)


if __name__ == "__main__":
    main()
