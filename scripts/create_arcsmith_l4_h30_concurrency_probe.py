#!/usr/bin/env python3
"""Private visible-run variant of the ARCsmith L4x4 notebook for a throughput/accuracy probe.

Changes vs notebooks/arc2026-opencode-l4-readable-20260922.ipynb (everything else byte-identical):
  * visible panel = the 30 holdout30 tasks from the public evaluation set (instead of 3 easy
    training tasks), scored host-side after the run from the evaluation solutions;
  * visible clock = --seconds (default 7200);
  * vLLM --max-num-seqs and agent concurrency = --concurrency (default 48).
Hidden-rerun behaviour is untouched, but this notebook is for visible runs only.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "arc2026-opencode-l4-readable-20260922.ipynb"
SRC_META = ROOT / "dist" / "kaggle-kernels" / "opencode-l4-readable-20260922" / "kernel-metadata.json"
HOLDOUT = ROOT / "dist" / "kaggle-datasets" / "arc2-holdout30-drm-test" / "arc-agi-2_evaluation_holdout30_challenges.json"


MODELS = {
    # source kind, Kaggle ref, quantization flag (None = let vLLM detect)
    "q27-nvfp4": ("dataset", "jcole75/qwen38-27b-nvfp4-hf-snapshot", "compressed-tensors"),
    "a3b-fp8": ("dataset", "nareshmeena07/qwen36-35b-a3b-fp8", None),
    "a3b-awq": ("model", "kojoes1234/qwen3-6-35b-a3b-awq/Transformers/awq/1", None),
}

RUN_CELL_PATCHES = [
    ('        Path("/kaggle/input/datasets") / slug,',
     '        Path("/kaggle/input/datasets") / slug,\n        Path("/kaggle/input/models") / slug,'),
    ('    if digest(model_config) != META["model_config_sha256"]:',
     '    if META.get("model_config_sha256") and digest(model_config) != META["model_config_sha256"]:'),
    ('"--served-model-name", MODEL_ID, "--quantization", "compressed-tensors",',
     '"--served-model-name", MODEL_ID, *(["--quantization", SETTINGS["quantization"]] if SETTINGS.get("quantization") else []),'),
    ('        "--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": SETTINGS["mtp_tokens"]}),',
     '        *(["--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": SETTINGS["mtp_tokens"]})]\n'
     '          if SETTINGS["mtp_tokens"] and _checkpoint_has_mtp(model_root) else []),'),
    ('def start_server(model_root, site, runtime, phase_deadline):',
     'def _checkpoint_has_mtp(model_root):\n'
     '    index = Path(model_root) / "model.safetensors.index.json"\n'
     '    if index.is_file():\n'
     '        has = any(k.startswith("mtp.") for k in json.loads(index.read_text()).get("weight_map", {}))\n'
     '    else:\n'
     '        has = (Path(model_root) / "model_mtp.safetensors").is_file()\n'
     '    print("checkpoint MTP weights present:", has, flush=True)\n'
     '    return has\n\n\n'
     'def start_server(model_root, site, runtime, phase_deadline):'),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--seconds", type=int, default=7200)
    ap.add_argument("--slug", default="arcsmith-l4x4-h30-probe")
    ap.add_argument("--model", choices=sorted(MODELS), default="q27-nvfp4")
    args = ap.parse_args()
    nb = json.loads(SRC.read_text())
    ids = sorted(json.loads(HOLDOUT.read_text()))

    cell1 = "".join(nb["cells"][1]["source"])
    old_src = 'source = next((p / "arc-agi_training_challenges.json" for p in roots\n                   if (p / "arc-agi_training_challenges.json").is_file()), None)'
    new_src = 'source = next((p / "arc-agi_evaluation_challenges.json" for p in roots\n                   if (p / "arc-agi_evaluation_challenges.json").is_file()), None)'
    old_ids = 'task_ids = ["67a3c6ac", "3c9b0459", "25ff71a9"]'
    for old, new in [(old_src, new_src), (old_ids, f"task_ids = {json.dumps(ids)}"),
                     ('"max_seconds": 2400', f'"max_seconds": {args.seconds}'),
                     ('source.with_name("arc-agi_training_solutions.json")',
                      'source.with_name("arc-agi_evaluation_solutions.json")'),
                     ('"public training engineering panel; not evaluation or leaderboard"',
                      '"visible holdout30 throughput/accuracy probe; not a leaderboard score"')]:
        assert old in cell1, old
        cell1 = cell1.replace(old, new)
    nb["cells"][1]["source"] = cell1

    cell3 = "".join(nb["cells"][3]["source"])
    ns = {}
    exec(cell3, ns)
    settings = ns["SETTINGS"]
    kind, ref, quant = MODELS[args.model]
    settings.update(visible_max_seconds=args.seconds, max_num_seqs=args.concurrency,
                    concurrency=args.concurrency, quantization=quant,
                    run_id=f"arcsmith_h30_{args.model}_c{args.concurrency}_probe")
    if args.model != "q27-nvfp4":
        settings.update(model_dataset=ref.split("/Transformers/")[0], model_config_sha256=None)

    cell31 = "".join(nb["cells"][31]["source"])
    for old, new in RUN_CELL_PATCHES:
        assert cell31.count(old) == 1, old
        cell31 = cell31.replace(old, new)
    nb["cells"][31]["source"] = cell31
    nb["cells"][3]["source"] = ("# Probe variant: holdout30 visible panel, raised concurrency.\n"
                                f"SETTINGS = {settings!r}\nMETA = SETTINGS\n")

    out = ROOT / "dist" / "kaggle-kernels" / args.slug
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.slug}.ipynb").write_text(json.dumps(nb, indent=1))
    meta = json.loads(SRC_META.read_text())
    meta.update(id=f"jcole75/{args.slug}", title=args.slug, code_file=f"{args.slug}.ipynb", is_private=True)
    if args.model != "q27-nvfp4":
        meta["dataset_sources"] = [d for d in meta["dataset_sources"] if "qwen38-27b-nvfp4" not in d]
        if kind == "dataset":
            meta["dataset_sources"].append(ref)
        else:
            meta["model_sources"] = [ref]
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print("wrote", out, "tasks", len(ids), settings["concurrency"], settings["visible_max_seconds"])


if __name__ == "__main__":
    main()
