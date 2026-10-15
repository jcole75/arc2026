#!/usr/bin/env python3
"""C23 source-pinned Flash-Next pruning, stdlib until a tensor is needed.

GH200: mask target router logits after both normal and fused gate paths. MTP
weights/routing are unchanged. No forward hooks or decode-time host transfers.
v0.30 L4: construct the retained expert count, filter tensors and slice router rows.
Only disposable source copies are modified; checkpoint files remain unchanged.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re

PRUNE12_SHA256 = "e625b8b6b54e23d311b3a46a7d4573231569db4b8011da1beefe08babd093193"
GH200_RUNNER_SHA256 = "a19ecf2417c80b93c0fe5594e74528f686665847732196f9b29ef967b38110b0"
# The release image and the release wheel must match this audited source.
V030_MODEL_SHA256 = "2d9d98054dfa4e2c2c434526ef6fbdceede06b35c38a8ea6dccb42161a666dfb"
WEIGHT_NAME = re.compile(
    r"^(?P<base>(?:model\.)?(?:language_model\.)?(?:model\.)?layers\.)"
    r"(?P<layer>\d+)\.mlp\.(?:experts\.(?P<expert>\d+)\.(?P<suffix>.+)|gate\.weight)$"
)
RUNNER_NAME = re.compile(r"^(?:model\.)?(?:language_model\.)?(?:model\.)?layers\.(\d+)\.mlp\.experts$")
_PLAN = None


def load_plan(path, expected_sha256=PRUNE12_SHA256):
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 and digest != expected_sha256:
        raise ValueError("expert mask SHA256 mismatch")
    mask = json.loads(raw)
    if mask.get("format") != "arc-expert-prune-v1" or mask.get("experts") != 512:
        raise ValueError("expected the 512-expert ARC mask format")
    layers = mask.get("pruned", {})
    if set(layers) != {str(i) for i in range(48)}:
        raise ValueError("the mask must cover exactly 48 target layers")
    kept, dropped, remap = {}, {}, {}
    for layer in range(48):
        ids = layers[str(layer)]
        if (any(type(i) is not int or not 0 <= i < 512 for i in ids)
                or len(set(ids)) != len(ids) or len(ids) > 502):
            raise ValueError(f"invalid expert IDs in layer {layer}")
        dropped[layer] = sorted(ids)
        kept[layer] = [i for i in range(512) if i not in set(ids)]
        remap[layer] = {old: new for new, old in enumerate(kept[layer])}
    counts = {len(v) for v in kept.values()}
    if len(counts) != 1 or mask.get("pruned_per_layer") != len(dropped[0]):
        raise ValueError("C23 supports only uniform, correctly declared masks")
    count = counts.pop()
    if count % 4:
        raise ValueError("retained count must be divisible by EP4")
    return dict(experts=512, kept_count=count, kept=kept, dropped=dropped,
                remap=remap, sha256=digest)


def runtime_plan():
    global _PLAN
    if _PLAN is None:
        digest = os.environ.get("C23_PRUNE_SHA256", PRUNE12_SHA256)
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("a nonempty runtime mask SHA256 is required")
        _PLAN = load_plan(os.environ["C23_PRUNE_MASK"], digest)
    return _PLAN


def init_runner_mask(runner, layer_name, gate):
    """Allocate once during model construction, before CUDA graph capture."""
    match = RUNNER_NAME.fullmatch(layer_name)
    runner.register_buffer("_c23_dropped_experts", None, persistent=False)
    if match is None:
        if "layers." in layer_name and "mtp" not in layer_name:
            raise RuntimeError(f"unrecognized target MoE name: {layer_name}")
        return
    import torch

    p = runtime_plan()
    layer = int(match.group(1))
    if layer not in p["dropped"] or gate is None or gate.weight.shape[0] != 512:
        raise RuntimeError(f"router dimensions/mask do not match {layer_name}")
    runner._c23_dropped_experts = torch.tensor(
        p["dropped"][layer], device=gate.weight.device, dtype=torch.long)
    print("C23_ROUTER_MASK " + json.dumps(dict(
        layer=layer, kept=p["kept_count"], mask_sha256=p["sha256"],
        mode="target-logits-minus-inf", device=str(gate.weight.device))), flush=True)


def prepare_physical_config(vllm_config):
    """Called inside the target root constructor, before any child is built."""
    p = runtime_plan()
    if vllm_config.speculative_config is not None:
        raise RuntimeError("C23 physical pruning requires MTP0")
    if vllm_config.parallel_config.pipeline_parallel_size != 1:
        raise RuntimeError("native PLE requires PP1")
    config = vllm_config.model_config.hf_text_config
    if config.num_hidden_layers != 48 or config.num_experts_per_tok != 10:
        raise RuntimeError("unexpected Flash-Next architecture")
    if config.num_experts != 512:
        raise RuntimeError("physical pruning expects an unmodified checkpoint config")
    config.arc_unpruned_num_experts = 512
    config.num_experts = p["kept_count"]
    print("C23_PHYSICAL_PRUNE " + json.dumps(dict(
        original=512, kept=p["kept_count"], layers=48, mask_sha256=p["sha256"])), flush=True)


def filter_weights(weights, plan=None):
    """Drop original expert tensors, remap survivors, slice only router rows."""
    p = runtime_plan() if plan is None else plan
    stats = dict(dropped_tensors=0, retained_tensors=0, routers=0)
    for name, tensor in weights:
        match = WEIGHT_NAME.fullmatch(name)
        if match is None:
            # MTP/vision are skipped by the native target loader, not remapped.
            if ".mlp.experts." in name and "mtp" not in name:
                raise RuntimeError(f"unexpected expert checkpoint name: {name}")
            yield name, tensor
            continue
        layer = int(match["layer"])
        if layer not in p["remap"]:
            raise RuntimeError(f"uncovered layer: {name}")
        if match["expert"] is None:
            if tensor.shape[0] != 512:
                raise RuntimeError(f"router is not [512, H]: {name}")
            if hasattr(tensor, "index_select"):
                import torch

                index = torch.tensor(p["kept"][layer], device=tensor.device, dtype=torch.long)
                tensor = tensor.index_select(0, index).contiguous()
            else:  # ndarray, used by CPU-only tests
                tensor = tensor[p["kept"][layer]].copy()
            stats["routers"] += 1
            yield name, tensor
        else:
            new = p["remap"][layer].get(int(match["expert"]))
            if new is None:
                stats["dropped_tensors"] += 1
                continue
            stats["retained_tensors"] += 1
            yield f'{match["base"]}{layer}.mlp.experts.{new}.{match["suffix"]}', tensor
    if stats["retained_tensors"] and stats["routers"] != 48:
        raise RuntimeError(f"incomplete pruning stream: {stats}")
    print("C23_FILTER_RECEIPT " + json.dumps(stats), flush=True)


def _insert_in_method(source, class_name, method_name, addition):
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method_name)
    first = method.body[0]
    lines = source.splitlines(keepends=True)
    lines[first.lineno - 1:first.lineno - 1] = addition.splitlines(keepends=True)
    return "".join(lines)


def patch_source(source, mode):
    raw = source.encode() if isinstance(source, str) else source
    expected = GH200_RUNNER_SHA256 if mode == "gh200-logits" else V030_MODEL_SHA256
    if mode not in {"gh200-logits", "v030-physical"}:
        raise ValueError("unknown patch mode")
    if hashlib.sha256(raw).hexdigest() != expected:
        raise RuntimeError(f"refusing unrecognized {mode} source")
    source = raw.decode()
    if mode == "gh200-logits":
        anchor = "        self.layer_name = layer_name\n"
        replacement = (anchor + "        from c23_flashnext_prune import init_runner_mask\n"
                       "        init_runner_mask(self, layer_name, gate)\n")
        if source.count(anchor) != 1:
            raise RuntimeError("runner init anchor changed")
        source = source.replace(anchor, replacement)
        anchor = "        with self._sequence_parallel_context():\n"
        replacement = (
            "        # C23: after normal AND fused gates; shared-expert logit is untouched.\n"
            "        if self._c23_dropped_experts is not None:\n"
            "            router_logits = router_logits.index_fill(\n"
            "                -1, self._c23_dropped_experts, float('-inf'))\n\n" + anchor)
        if source.count(anchor) != 1:
            raise RuntimeError("runner post-gate anchor changed")
        source = source.replace(anchor, replacement)
    else:
        source = _insert_in_method(source, "Qwen4ExpForConditionalGeneration", "__init__",
                                  "        from c23_flashnext_prune import prepare_physical_config\n"
                                  "        prepare_physical_config(vllm_config)\n")
        source = _insert_in_method(source, "Qwen4ExpForConditionalGeneration", "load_weights",
                                  "        from c23_flashnext_prune import filter_weights\n"
                                  "        weights = filter_weights(weights)\n")
    compile(source, f"c23-{mode}.py", "exec")
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=["gh200-logits", "v030-physical"])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--mask-sha256", default=PRUNE12_SHA256,
                        help="explicit digest for a newly captured mask; default pins the original prune12")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{64}", args.mask_sha256):
        raise ValueError("a nonempty SHA256 digest is required")
    plan = load_plan(args.mask, args.mask_sha256)
    if args.output.resolve() == args.source.resolve():
        raise ValueError("write a disposable patch copy, not the source")
    raw = args.source.read_bytes()
    patched = patch_source(raw, args.mode)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(patched)
    receipt = dict(mode=args.mode, original_sha256=hashlib.sha256(raw).hexdigest(),
                   patched_sha256=hashlib.sha256(patched.encode()).hexdigest(),
                   mask_sha256=plan["sha256"], kept_per_layer=plan["kept_count"])
    args.output.with_suffix(".receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
