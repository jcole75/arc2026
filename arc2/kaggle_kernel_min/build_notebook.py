"""Build the minimal-change Kaggle notebook from JC's notebook.

Strategy: keep JC's notebook EXACTLY as-is — same cells, same metadata, same
docker image, same kernel_source — and apply ONLY the precise line patches
that account for our +3.37pp accuracy lead from the local 120-task eval
(JC=29.11%, ours=32.48%).

Patches applied (all inside the `arc_solver.py` writefile cell only):
  1. nll dtype: bfloat16 → float32  — voting precision
  2. optim: adamw_torch_fused → adamw_torch  — TTT stability
  3. dtype=torch.bfloat16 in FastLanguageModel.from_pretrained — kept (safe)

We deliberately DO NOT change:
  - target_modules (keep JC's full set including embed_tokens/lm_head — fits on
    4× L4 with his config)
  - gradient_checkpointing (keep JC's False — works on 4× L4)
  - attention backend (keep JC's sdpa setup)
  - Any other env tweak (PYTORCH_CUDA_ALLOC_CONF, enable_flash_sdp, etc.)
  - starter.py, arc_loader.py, arc_decoder.py — JC's are byte-identical to ours
    (the diff is purely in arc_solver.py)

Output: arc2/kaggle_kernel_min/arc2026_our_min.ipynb
       arc2/kaggle_kernel_min/kernel-metadata.json (copied from JC's)

Usage:
    python3 -m arc2.kaggle_kernel_min.build_notebook
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
JC_NB = Path("/tmp/our_jc_kaggle/arc2026-jc-baseline.ipynb")  # OUR successful Kaggle deploy
OUT_NB = ROOT / "arc2026_our_min.ipynb"
OUT_META = ROOT / "kernel-metadata.json"


PATCHES = [
    # (description, needle, replacement, target_cell)
    (
        "nll dtype bf16 → fp32",
        'nll = torch.tensor(scores, dtype=torch.bfloat16).view(n, 1) - logits.float().cpu().log_softmax(-1)',
        'nll = torch.tensor(scores, dtype=torch.float32).view(n, 1) - logits.float().cpu().log_softmax(-1)',
        "arc_solver.py",
    ),
    (
        "optim adamw_torch_fused → adamw_torch",
        'optim = "adamw_torch_fused",',
        'optim="adamw_torch",',
        "arc_solver.py",
    ),
    (
        "wrap dev-mode benchmark in try/except — np.max([]) crashes when 0/4 dev tasks correct",
        'if not rerun_mode:\n    decoder.benchmark_selection_algos()\n    with open("submission.json", "r") as f:\n        reload_submission = json.load(f)\n    print("*** Reload score:", data.validate_submission(reload_submission))',
        'if not rerun_mode:\n    try:\n        decoder.benchmark_selection_algos()\n        with open("submission.json", "r") as f:\n            reload_submission = json.load(f)\n        print("*** Reload score:", data.validate_submission(reload_submission))\n    except Exception as _e:\n        print(f"*** dev-mode diagnostic skipped: {type(_e).__name__}: {_e}")',
        "submission_cell",
    ),
]


def main() -> None:
    if not JC_NB.exists():
        raise SystemExit(f"missing JC notebook at {JC_NB}")

    nb = json.loads(JC_NB.read_text())

    # Apply patches per their target cell.
    n_patched = 0
    for c in nb["cells"]:
        if c.get("cell_type") != "code":
            continue
        src = "".join(c.get("source", []))
        modified = False

        # arc_solver.py writefile cell
        if src.startswith("%%writefile arc_solver.py"):
            for desc, needle, replacement, target in PATCHES:
                if target != "arc_solver.py":
                    continue
                if needle not in src:
                    raise SystemExit(f"patch '{desc}' — needle not found in arc_solver cell")
                src = src.replace(needle, replacement)
                n_patched += 1
                modified = True
                print(f"[patch] {desc}")

        # final submission cell (no writefile, contains 'submission.json' + 'rerun_mode')
        elif "submission.json" in src and "benchmark_selection_algos" in src:
            for desc, needle, replacement, target in PATCHES:
                if target != "submission_cell":
                    continue
                if needle not in src:
                    raise SystemExit(f"patch '{desc}' — needle not found in submission cell")
                src = src.replace(needle, replacement)
                n_patched += 1
                modified = True
                print(f"[patch] {desc}")

        if modified:
            c["source"] = src.splitlines(keepends=True)
            c["outputs"] = []
            c["execution_count"] = None

    if n_patched != len(PATCHES):
        raise SystemExit(f"expected {len(PATCHES)} patches, applied {n_patched}")

    # Write notebook with our slug (everything else from JC's metadata).
    OUT_NB.write_text(json.dumps(nb, indent=1))
    print(f"\nwrote {OUT_NB} ({len(json.dumps(nb))} chars)")

    # Build kernel-metadata.json from OUR successful Kaggle deploy
    # (machine_shape="NvidiaL4" + BYOD docker image are the magic that made it run)
    base_meta = json.loads(Path("/tmp/our_jc_kaggle/kernel-metadata.json").read_text())

    our_meta = {
        "id": "sonphamorg/arc2026-our-min-v1",
        "title": "arc2026-our-min-v1",
        "code_file": "arc2026_our_min.ipynb",
        "language": base_meta.get("language", "python"),
        "kernel_type": base_meta.get("kernel_type", "notebook"),
        "is_private": "true",
        "enable_gpu": base_meta.get("enable_gpu", True),
        "enable_tpu": base_meta.get("enable_tpu", False),
        "enable_internet": base_meta.get("enable_internet", False),
        "keywords": base_meta.get("keywords", ["gpu"]),
        "kernel_sources": base_meta.get("kernel_sources", []),
        "competition_sources": base_meta.get("competition_sources", []),
        "model_sources": base_meta.get("model_sources", []),
        "docker_image": base_meta.get("docker_image", ""),  # BYOD image
        "machine_shape": base_meta.get("machine_shape", "NvidiaL4"),  # the magic
    }
    OUT_META.write_text(json.dumps(our_meta, indent=2))
    print(f"wrote {OUT_META}")


if __name__ == "__main__":
    main()
