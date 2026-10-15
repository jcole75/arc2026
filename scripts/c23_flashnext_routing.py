#!/usr/bin/env python3
"""C23b training-only routing capture for the source-pinned q33 runtime.

The eager-only hook observes the native selected IDs and renormalized top-10
weights in q33's modular Marlin path, after either gate path. It excludes shared
experts and MTP layers. GPU accumulators cover prefill and every target decode /
MTP verification token evaluated, including speculative tokens later rejected.
Only periodic small aggregate snapshots cross to the host; no activations do.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
import time

from c23_flashnext_prune import GH200_RUNNER_SHA256, RUNNER_NAME, load_plan

FORMAT = "arc-routing-mass-v1"
_COLLECTOR = None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def selected_weights(logits):
    """Same normalization as q33's softmax router; shared logit never enters."""
    values, ids = logits[..., :512].float().topk(10, dim=-1, sorted=False)
    return values.softmax(-1), ids


def real_logits(logits, context):
    """Skip profiling forwards and remove padding, using CPU metadata only."""
    if context.attn_metadata is None:
        return None
    if str(context.cudagraph_runtime_mode).split(".")[-1] != "NONE":
        raise RuntimeError("routing capture requires --enforce-eager")
    metadata = context.attn_metadata
    if not isinstance(metadata, dict):
        raise RuntimeError("C23b capture requires TP1/DP1 without microbatching")
    counts = {m.num_actual_tokens for m in metadata.values()
              if type(getattr(m, "num_actual_tokens", None)) is int}
    if len(counts) > 1:
        raise RuntimeError("attention groups disagree about actual token count")
    n = next(iter(counts)) if counts else logits.shape[0]
    if not 0 <= n <= logits.shape[0]:
        raise RuntimeError("invalid real token count")
    padding = getattr(context, "is_padding", None)
    if padding is not None:
        return logits[:n][~padding[:n]]
    return logits[:n]


class Collector:
    def __init__(self, directory, start_thread=True):
        self.directory = Path(directory)
        self.lock = threading.RLock()
        self.stats = {}
        self.phase = "off"
        self.last_layer = 47
        self.error = None
        self.thread = threading.Thread(target=self._snapshots, daemon=True)
        if start_thread:
            self.thread.start()

    def add(self, layer, weights, ids):
        import torch

        with self.lock:
            if self.error:
                raise RuntimeError(self.error)
            if layer == 0:
                self.phase = json.loads((self.directory / "control.json").read_text())["split"]
                if self.phase not in {"usage", "heldout", "off"}:
                    raise RuntimeError("unrecognized routing split")
            self.last_layer = layer
            if self.phase == "off" or weights.shape[0] == 0:
                return
            key = (self.phase, layer)
            if key not in self.stats:
                self.stats[key] = dict(
                    mass=torch.zeros(512, device=weights.device, dtype=torch.float64),
                    counts=torch.zeros(512, device=weights.device, dtype=torch.int64),
                    tokens=0, calls=0, max_batch_rows=0, min_batch_rows=2**63 - 1)
            s = self.stats[key]
            ids = ids.long()
            s["mass"].scatter_add_(0, ids.flatten(), weights.double().flatten())
            s["counts"].scatter_add_(0, ids.flatten(), torch.ones_like(ids.flatten()))
            s["tokens"] += weights.shape[0]
            s["calls"] += 1
            s["max_batch_rows"] = max(s["max_batch_rows"], weights.shape[0])
            s["min_batch_rows"] = min(s["min_batch_rows"], weights.shape[0])

    def snapshot(self):
        with self.lock:
            # Never publish a partial traversal of the 48 target layers.
            if self.last_layer != 47:
                return
            value = dict(format=FORMAT, pid=os.getpid(), updated_unix=time.time(),
                         population="prefill + target decode/MTP verification; rejected drafts included",
                         splits={"usage": {}, "heldout": {}})
            devices = {s["mass"].device for s in self.stats.values() if s["mass"].is_cuda}
            if devices:
                import torch

                for device in devices:
                    torch.cuda.synchronize(device)
            for (split, layer), s in self.stats.items():
                value["splits"][split][str(layer)] = {
                    k: v.cpu().tolist() if k in {"mass", "counts"} else v for k, v in s.items()}
            atomic_json(self.directory / f"routing_{os.getpid()}.json", value)

    def _snapshots(self):
        while True:
            time.sleep(5)
            try:
                self.snapshot()
            except Exception as exc:
                self.error = repr(exc)
                atomic_json(self.directory / "ERROR.json", dict(error=self.error))
                return


def reject_monolithic(runner):
    if RUNNER_NAME.fullmatch(runner.layer_name):
        raise RuntimeError("C23b requires q33's modular Marlin routing path")


def capture_runner_routes(runner, weights, ids):
    global _COLLECTOR
    match = RUNNER_NAME.fullmatch(runner.layer_name)
    if match is None:
        if "layers." in runner.layer_name and "mtp" not in runner.layer_name:
            raise RuntimeError("unrecognized target router: " + runner.layer_name)
        return
    if weights.ndim != 2 or weights.shape[-1] != 10 or weights.shape != ids.shape:
        raise RuntimeError("expected exactly ten routed experts, with no shared expert slots")
    if getattr(runner.router, "top_k", None) != 10 or not getattr(runner.router, "renormalize", False):
        raise RuntimeError("capture expects native renormalized top-10")
    if getattr(runner.router, "scoring_func", "softmax") != "softmax":
        raise RuntimeError("capture expects a softmax router")
    if getattr(runner.router, "eplb_state", None) is not None:
        raise RuntimeError("capture expects logical expert IDs without EPLB remapping")
    from vllm.forward_context import get_forward_context

    context = get_forward_context()
    real = real_logits(weights, context)
    if real is None:
        return
    if _COLLECTOR is None:
        _COLLECTOR = Collector(os.environ["C23_ROUTING_DIR"])
    _COLLECTOR.add(int(match[1]), real, real_logits(ids, context))


def patch_capture(source):
    if hashlib.sha256(source).hexdigest() != GH200_RUNNER_SHA256:
        raise RuntimeError("refusing unrecognized GH200 MoE runner")
    text = source.decode()
    anchor = "        if self.routed_experts.quant_method.is_monolithic:\n"
    if text.count(anchor) != 1:
        raise RuntimeError("monolithic branch anchor changed")
    text = text.replace(anchor, anchor +
                        "            from c23_flashnext_routing import reject_monolithic\n"
                        "            reject_monolithic(self)\n")
    anchor = "            fused_out = self.routed_experts.forward_modular(\n"
    if text.count(anchor) != 1:
        raise RuntimeError("native selected-routes capture anchor changed")
    text = text.replace(anchor,
                        "            from c23_flashnext_routing import capture_runner_routes\n"
                        "            capture_runner_routes(self, topk_weights, topk_ids)\n\n" + anchor)
    compile(text, "c23b-routing-runner.py", "exec")
    return text


def make_panel(training, count=60):
    """A frozen, size-independent hash sample; one test input per training task."""
    if len(training) < count:
        raise ValueError("not enough training tasks")
    ids = sorted(training, key=lambda t: hashlib.sha256(("C23b-20261015:" + t).encode()).digest())[:count]
    heldout = ids[:12]
    usage = ids[12:]
    challenges = {t: dict(train=training[t]["train"], test=[dict(input=training[t]["test"][0]["input"])]) for t in ids}
    return challenges, dict(usage=[[t, 0] for t in usage], heldout=[[t, 0] for t in heldout])


def validate_snapshot(value):
    if value.get("format") != FORMAT:
        raise ValueError("unknown routing snapshot")
    for split in ("usage", "heldout"):
        layers = value["splits"][split]
        if set(layers) != {str(i) for i in range(48)}:
            raise ValueError(f"missing target layers in {split}")
        if len({s["tokens"] for s in layers.values()}) != 1:
            raise ValueError("snapshot contains a partial target traversal")
        for s in layers.values():
            if s["tokens"] <= 0 or len(s["mass"]) != 512 or len(s["counts"]) != 512:
                raise ValueError("empty or malformed routing accumulation")
            if any(not math.isfinite(x) or x < 0 for x in s["mass"]):
                raise ValueError("invalid routing mass")
            if any(type(x) is not int or x < 0 for x in s["counts"]):
                raise ValueError("invalid routing counts")
            if sum(s["counts"]) != 10 * s["tokens"]:
                raise ValueError("routing count does not equal top-10 token count")
            if not math.isclose(sum(s["mass"]), s["tokens"], rel_tol=2e-5):
                raise ValueError("routing weights were not renormalized")


def derive_masks(value, provenance):
    validate_snapshot(value)
    result = {}
    for dropped in (128, 192, 256):
        pruned, weight, counts = {}, [], []
        for layer in range(48):
            use = value["splits"]["usage"][str(layer)]
            hold = value["splits"]["heldout"][str(layer)]
            ids = sorted(range(512), key=lambda i: (use["mass"][i], use["counts"][i], i))[:dropped]
            pruned[str(layer)] = sorted(ids)
            weight.append(sum(hold["mass"][i] for i in ids) / sum(hold["mass"]))
            counts.append(sum(hold["counts"][i] for i in ids) / sum(hold["counts"]))
        result[{128: "25", 192: "375", 256: "50"}[dropped]] = dict(
            format="arc-expert-prune-v1", experts=512, fraction=dropped / 512,
            pruned_per_layer=dropped, pruned=pruned,
            rank_by="usage-set gate-weight mass (renormalized top-10), routing count breaks ties, then expert ID",
            heldout_routing_on_pruned=dict(weight_mean=sum(weight) / 48, weight_max_layer=max(weight),
                                          count_mean=sum(counts) / 48, count_max_layer=max(counts),
                                          weight_by_layer=weight, count_by_layer=counts),
            source_run=provenance)
    return result


def validate_ready(directory, tag):
    directory = Path(directory)
    ready = json.loads((directory / "READY.json").read_text())
    if ready.get("format") != "arc-routing-masks-ready-v1" or not ready.get("training_only"):
        raise ValueError("missing completed training-only mask receipt")
    info = ready["masks"][tag]
    if not re.fullmatch(r"[0-9a-f]{64}", info["sha256"]):
        raise ValueError("missing mask SHA256 in completed receipt")
    path = directory / f"prune{tag}.json"
    plan = load_plan(path, info["sha256"])
    if plan["kept_count"] != {"25": 384, "375": 320, "50": 256}[tag]:
        raise ValueError("wrong deep-prune fraction")
    mask = json.loads(path.read_text())
    if mask["source_run"] != ready["provenance"]:
        raise ValueError("mask provenance differs from completed receipt")
    if sha(directory.parent / "panel.json") != ready["provenance"]["panel_sha256"]:
        raise ValueError("routing panel changed after capture")
    if sha(directory.parent / "routing_final.json") != ready["provenance"]["snapshot_sha256"]:
        raise ValueError("routing snapshot changed after mask generation")
    return path, plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    patch = sub.add_parser("patch")
    patch.add_argument("--source", type=Path, required=True)
    patch.add_argument("--output", type=Path, required=True)
    panel = sub.add_parser("panel")
    panel.add_argument("--training", type=Path, required=True)
    panel.add_argument("--output", type=Path, required=True)
    check = sub.add_parser("check-mask")
    check.add_argument("--directory", type=Path, required=True)
    check.add_argument("--tag", choices=["25", "375", "50"], required=True)
    args = parser.parse_args()
    if args.command == "patch":
        if args.source.resolve() == args.output.resolve():
            raise ValueError("patch only a disposable source copy")
        args.output.write_text(patch_capture(args.source.read_bytes()))
    elif args.command == "panel":
        challenges, targets = make_panel(json.loads(args.training.read_text()))
        args.output.mkdir(parents=True, exist_ok=True)
        atomic_json(args.output / "training60_challenges.json", challenges)
        for split, entries in targets.items():
            atomic_json(args.output / f"{split}_targets.json", entries)
        atomic_json(args.output / "panel.json", dict(
            format="arc-routing-panel-v1", training_only=True, training_sha256=sha(args.training),
            selection="SHA256(C23b-20261015:task_id), 60 tasks, test input 0; first 12 held out",
            splits=targets, challenge_sha256=sha(args.output / "training60_challenges.json")))
    else:
        path, plan = validate_ready(args.directory, args.tag)
        print(str(path) + " " + plan["sha256"])


if __name__ == "__main__":
    main()
