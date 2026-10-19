#!/usr/bin/env python3
"""Build a public-evaluation L4 validation notebook for either frozen policy."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import create_nvarc93k_nvfp4_multitest_first_notebook as notebook_tools
import create_nvarc93k_nvfp4_opencode_outpututility_20260919 as routed
import create_nvarc93k_nvfp4_opencode_quickconclusion_20260919 as baseline
import create_opencode_kaggle_repair_20260918 as repair


ROOT = Path(__file__).resolve().parents[1]


def build(policy: str) -> tuple[dict, Path, Path, str, str]:
    if policy == "router":
        notebook = routed.build_notebook()
        policy_name = "outpututility"
    elif policy == "baseline":
        notebook = baseline.build_notebook()
        policy_name = "quickconclusion"
    else:
        raise ValueError(policy)

    run_id = f"nvarc93k_nvfp4_opencode_{policy_name}_l4_public_validation_20260919"
    output = ROOT / f"notebooks/arc2026-nvarc93k-nvfp4-opencode-{policy_name}-l4-public-validation-20260919.ipynb"
    dist = ROOT / f"dist/kaggle-kernels/nvarc93k-nvfp4-opencode-{policy_name}-l4-public-validation-20260919"
    slug = f"jcole75/nvarc93k-nvfp4-opencode-{policy_name}-l4-public-validation-20260919"

    source = notebook_tools._text(notebook["cells"][17])
    constants, _ = notebook_tools._literal_assignment(source, "CONSTANTS")
    constants["METADATA"].update(
        run_id=run_id,
        l4_public_validation=True,
        l4_public_validation_policy=policy,
        l4_public_validation_scope="full visible ARC2 public evaluation with NVARC handoff",
        hidden_submission_candidate=False,
    )
    source = baseline._replace_constant(source, constants)
    hidden_anchor = (
        'HIDDEN_RERUN = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower() '
        'in {"1", "true", "yes", "on"}\n'
    )
    source = repair.replace_once(
        source,
        hidden_anchor,
        hidden_anchor + "PUBLIC_L4_VALIDATION = True\n",
    )
    source = repair.replace_once(
        source,
        '        if not HIDDEN_RERUN:\n            STATE["status"] = "visible_structural_preflight_only"\n',
        '        if not HIDDEN_RERUN and not PUBLIC_L4_VALIDATION:\n            STATE["status"] = "visible_structural_preflight_only"\n',
    )
    source = repair.replace_once(
        source,
        '            "mode": "hidden_test",\n',
        '            "mode": ("public_l4_validation" if PUBLIC_L4_VALIDATION and not HIDDEN_RERUN else "hidden_test"),\n',
    )
    compile(source, f"<nvarc-{policy_name}-l4-public-validation>", "exec")
    notebook_tools._set_text(notebook["cells"][17], source)

    intro = notebook_tools._text(notebook["cells"][0])
    intro += (
        "\n\n## Four-L4 public validation build\n\n"
        "This diagnostic executes the competition rerun path against the complete visible public "
        "evaluation set under the visible 7,200-second clock. It is for runtime and host-side "
        "score validation only and is not the hidden submission notebook.\n"
    )
    notebook_tools._set_text(notebook["cells"][0], intro)
    notebook.setdefault("metadata", {})["arc2026_l4_public_validation"] = {
        "enabled": True,
        "policy": policy,
        "run_id": run_id,
    }
    return notebook, output, dist, slug, policy_name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("baseline", "router"), required=True)
    args = parser.parse_args()
    notebook, output, dist, slug, policy_name = build(args.policy)
    payload = json.dumps(notebook, indent=1) + "\n"
    output.write_text(payload)
    dist.mkdir(parents=True, exist_ok=True)
    (dist / output.name).write_text(payload)
    base_metadata_path = baseline.DIST / "kernel-metadata.json"
    metadata = json.loads(base_metadata_path.read_text())
    metadata.update(
        id=slug,
        title=f"NVARC93K plus {policy_name} OpenCode L4 public validation 20260919",
        code_file=output.name,
        machine_shape="NvidiaL4",
    )
    (dist / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Generated {output} (sha256={hashlib.sha256(payload.encode()).hexdigest()})")


if __name__ == "__main__":
    main()
