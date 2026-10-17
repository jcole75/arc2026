#!/usr/bin/env python3
"""C24's model-weight source edit: a pinned load-time expert iterator.

Checkpoint view changes config before construction; original tensors are never
rewritten. This module is embedded in the notebook, not an attached code dataset.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import re

MODEL_SHA = "ff90b28c4a16cdbae81f6157a3dba699c992483a952743d74c418a8da50fe0c8"
CONFIG_SHA = "e765305daba0951974308f4d32c075b52a6a45974730d273f2216718a994d624"
MASK_SHA = "e625b8b6b54e23d311b3a46a7d4573231569db4b8011da1beefe08babd093193"
PRUNE25_SHA = "036eb8cf380355ccbcf9cb5353e5266e4cd2852f44f99ce221cd4a0b678c86ce"
NAME = re.compile(r"^(?P<base>(?:model\.)?(?:language_model\.)?(?:model\.)?layers\.)(?P<layer>\d+)\.mlp\.(?:experts\.(?P<expert>\d+)\.(?P<suffix>.+)|gate\.weight)$")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_plan(path, expected=MASK_SHA):
    if not re.fullmatch(r"[a-f0-9]{64}", expected) or digest(path) != expected:
        raise ValueError("explicit frozen mask SHA256 required")
    obj = json.loads(Path(path).read_text())
    if obj.get("format") != "arc-expert-prune-v1" or obj.get("experts") != 512:
        raise ValueError("expected the 512-expert ARC mask")
    if set(obj["pruned"]) != {str(i) for i in range(48)}:
        raise ValueError("mask must cover exactly the 48 target layers")
    kept, remap = {}, {}
    for layer in range(48):
        ids = obj["pruned"][str(layer)]
        if (any(type(i) is not int or not 0 <= i < 512 for i in ids)
                or len(set(ids)) != len(ids) or len(ids) != obj["pruned_per_layer"]):
            raise ValueError("invalid or nonuniform dropped IDs")
        kept[layer] = [i for i in range(512) if i not in set(ids)]
        remap[layer] = {old: new for new, old in enumerate(kept[layer])}
    n = len(kept[0])
    if n not in (448, 384, 320, 256) or n % 4:
        raise ValueError("C24 permits separately frozen prune12/25/375/50 masks")
    return dict(kept=kept, remap=remap, count=n, sha256=expected)


def filter_weights(weights, plan=None):
    p = plan or load_plan(os.environ["C24_PRUNE_MASK"], os.environ["C24_PRUNE_SHA256"])
    routers, retained, dropped = set(), 0, 0
    for name, tensor in weights:
        if "mtp" in name or "visual" in name:
            continue
        m = NAME.fullmatch(name)
        if m is None:
            if ".mlp.experts." in name:
                raise ValueError(f"unrecognized expert name: {name}")
            yield name, tensor
            continue
        layer = int(m["layer"])
        if layer not in p["kept"]:
            raise ValueError(f"uncovered target layer: {name}")
        if m["expert"] is None:
            if tuple(tensor.shape) != (512, 2560) or layer in routers:
                raise ValueError(f"unexpected or duplicated router: {name}")
            # CPU safetensors iterator: never allocate the original GPU MoE.
            if hasattr(tensor, "index_select"):
                import torch
                ids = torch.tensor(p["kept"][layer], dtype=torch.long, device=tensor.device)
                tensor = tensor.index_select(0, ids).contiguous()
            else:
                tensor = tensor[p["kept"][layer]].copy()
            routers.add(layer)
            yield name, tensor
        else:
            new = p["remap"][layer].get(int(m["expert"]))
            if new is None:
                dropped += 1
                continue
            retained += 1
            yield f'{m["base"]}{layer}.mlp.experts.{new}.{m["suffix"]}', tensor
    if routers != set(range(48)) or not retained or not dropped:
        raise ValueError(f"incomplete pruning stream: routers={len(routers)}, kept={retained}, dropped={dropped}")
    print("C24_PRUNE_LOADED " + json.dumps(dict(pid=os.getpid(), routers=48, retained_tensors=retained,
          dropped_tensors=dropped, experts=p["count"], mask_sha256=p["sha256"])), flush=True)


def patch_model(source):
    if hashlib.sha256(source.encode()).hexdigest() != MODEL_SHA:
        raise ValueError("refusing a different stock SGLang model source")
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == "Qwen4ExpForConditionalGeneration")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "load_weights")
    lines = source.splitlines(keepends=True)
    at = method.body[0].lineno - 1
    lines[at:at] = ["        from c24_sglang_prune import filter_weights\n",
                   "        from c24_sglang_canary import model_memory_receipt\n",
                   "        model_memory_receipt(self, 'constructed')\n",
                   "        weights = filter_weights(weights)\n"]
    result = "".join(lines)
    anchor = "        return loaded_params\n"
    if result.count(anchor) != 1:
        raise ValueError("model load-completion anchor changed")
    result = result.replace(anchor, "        model_memory_receipt(self, 'loaded')\n" + anchor)
    compile(result, "c24-pruned-qwen4_exp.py", "exec")
    return result


def checkpoint_view(base, out, plan, topk=10):
    """10-17: topk < 10 routes fewer experts per token (speed-ceiling test); the base config must still say 10."""
    base, out = Path(base), Path(out)
    if digest(base / "config.json") != CONFIG_SHA:
        raise ValueError("wrong RadixArk checkpoint config")
    index = json.loads((base / "model.safetensors.index.json").read_text())
    files = set(index["weight_map"].values())
    for name in files:
        f = base / name
        if not f.is_file() or not f.resolve().is_relative_to(base.resolve()):
            raise ValueError(f"missing/escaping indexed shard: {name}")
    cfg = json.loads((base / "config.json").read_text())
    text = cfg["text_config"]
    if (text["num_experts"], text["num_hidden_layers"], text["num_experts_per_tok"]) != (512, 48, 10):
        raise ValueError("unexpected Flash-Next geometry")
    if text.get("ple_embedding_dtype") != "float8_e4m3fn":
        raise ValueError("FP8 PLE metadata required before pinned-host allocation")
    cfg["language_model_only"] = True
    text["num_experts"] = plan["count"]
    if not 1 <= int(topk) <= 10:
        raise ValueError("top-k must be between 1 and 10")
    text["num_experts_per_tok"] = int(topk)
    out.mkdir(parents=True, exist_ok=False)
    for f in base.rglob("*"):
        if not f.is_file() or f.name == "config.json":
            continue
        dest = out / f.relative_to(base)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(f.resolve())
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    receipt = dict(base_config_sha256=CONFIG_SHA, view_config_sha256=digest(out / "config.json"),
                   original_experts=512, retained_experts=plan["count"], mask_sha256=plan["sha256"], topk=int(topk),
                   indexed_shards=len(files), mtp_steps=0, language_model_only=True,
                   host_ple_dtype="float8_e4m3fn", stock_model_sha256=MODEL_SHA)
    (out / "c24-load-plan.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt
