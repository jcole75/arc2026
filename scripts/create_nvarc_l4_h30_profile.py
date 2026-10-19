#!/usr/bin/env python3
"""Private visible-run NVARC profile on Kaggle 4x L4: holdout30 panel, configurable model and budgets.

Base: the 28.89 notebook jcole75/nvarc93k-5e5-primary-2e5-unattempted-fill-20260921 (pulled to
/media/jcole75/8T/arc2026-runs/nvarc_profile). Only settings.py lines change:
  * EVAL_ONLY_KEYS -> the 30 holdout30 task ids (93k and 2B-step27200 both excluded holdout30);
  * PUBLIC_RUN_SECONDS -> --seconds; PUBLIC_EXERCISE_FILL -> False (primary pass only);
  * TRAIN/INFERENCE/RESCORE permute counts -> --train/--infer/--rescore (x8 geometry);
  * MODEL_PATH / model_sources -> --model.
The visible log reports per-task train/decode/total seconds; public_report scores the 50 outputs.
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = Path("/media/jcole75/8T/arc2026-runs/nvarc_profile/nvarc93k-5e5-primary-2e5-unattempted-fill-20260921")
HOLDOUT = ROOT / "dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json"
MODELS = {
    "4b93k": ("jcole75/nvarc-qwen3-4b-step93000/Transformers/bfloat16/1",
              "/kaggle/input/models/jcole75/nvarc-qwen3-4b-step93000/transformers/bfloat16/1"),
    "2b27200": ("jcole75/nvarc-qwen3-2b-nemo-rebuilt-step27200-hf/Transformers/step27200-bfloat16/1",
                "/kaggle/input/models/jcole75/nvarc-qwen3-2b-nemo-rebuilt-step27200-hf/transformers/step27200-bfloat16/1"),
}


def set_last(src, name, value):
    """Replace the LAST top-level assignment of `name` (later overrides win in settings.py)."""
    pat = re.compile(rf"^{name}(\s*:\s*[^=]+)?\s*=.*$", re.M)
    matches = list(pat.finditer(src))
    assert matches, name
    m = matches[-1]
    return src[:m.start()] + f"{name} = {value}" + src[m.end():]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--train", type=int, default=16, help="TRAIN_AUG_PERMUTE_N (x8 items)")
    ap.add_argument("--infer", type=int, default=2, help="INFERENCE_AUG_PERMUTE_N (x8 prompts)")
    ap.add_argument("--rescore", type=int, default=1)
    ap.add_argument("--seconds", type=int, default=9000)
    ap.add_argument("--max-seconds-per-key", type=int, default=1320)
    ap.add_argument("--tasks", type=int, default=30, help="first N holdout30 tasks (fewer = cheaper L4 quota)")
    args = ap.parse_args()
    slug = f"nvarc-h30-{args.model}-t{args.train}i{args.infer}r{args.rescore}"
    nb = json.loads(next(BASE.glob("*.ipynb")).read_text())
    ids = sorted(json.loads(HOLDOUT.read_text()))[: args.tasks]
    cell = next(c for c in nb["cells"] if "".join(c["source"]).startswith("%%writefile settings.py"))
    src = "".join(cell["source"])
    ref, path = MODELS[args.model]
    for name, value in [("EVAL_ONLY_KEYS", json.dumps(ids)), ("PUBLIC_RUN_SECONDS", args.seconds),
                        ("PUBLIC_EXERCISE_FILL", "False"), ("MODEL_PATH", json.dumps(path)),
                        ("TRAIN_AUG_PERMUTE_N", args.train), ("INFERENCE_AUG_PERMUTE_N", args.infer),
                        ("RESCORE_AUG_PERMUTE_N", args.rescore),
                        ("MAX_SECONDS_PER_KEY", args.max_seconds_per_key)]:
        src = set_last(src, name, value)
    cell["source"] = src
    out = ROOT / "dist/kaggle-kernels" / slug
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{slug}.ipynb").write_text(json.dumps(nb, indent=1))
    meta = json.loads((BASE / "kernel-metadata.json").read_text())
    for k in ("id_no",):
        meta.pop(k, None)
    meta.update(id=f"jcole75/{slug}", title=slug, code_file=f"{slug}.ipynb", is_private=True,
                model_sources=[ref], docker_image_pinning_type="original")
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
