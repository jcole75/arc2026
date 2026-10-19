#!/usr/bin/env python3
"""Build the production NVARC + promoted quick-conclusion OpenCode notebook."""

from __future__ import annotations

import ast
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile

import create_nvarc93k_nvfp4_multitest_first_notebook as base
import create_nvarc93k_nvfp4_opencode_bounded_20260919 as bounded
import create_opencode_kaggle_repair_20260918 as repair
import opencode_kaggle_runtime_overlay_20260922 as runtime_overlay


ROOT = Path(__file__).resolve().parents[1]
PROMOTED_BUNDLE = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_rlm27_quickconclusion_disjointconfirm_n30_c15_1200_seed31_20260919_v1_prepared/bundle"
)
OUTPUT = ROOT / "notebooks/arc2026-nvarc93k-nvfp4-opencode-quickconclusion-20260919.ipynb"
DIST = ROOT / "dist/kaggle-kernels/nvarc93k-nvfp4-opencode-quickconclusion-20260919"
DIST_OUTPUT = DIST / OUTPUT.name
SLUG = "jcole75/nvarc93k-nvfp4-opencode-quickconclusion-20260919"
RUN_ID = "nvarc93k_nvfp4_opencode_quickconclusion_20260919"
PUBLIC2H_DONOR_NOTEBOOK = ROOT / "notebooks/arc2026-opencode-public2h-c16-bounded-20260919.ipynb"

# Cell 14 imports this module before the packed fallback bundle is unpacked.
# Keep that early import on the same audited implementation as the bundle so
# the notebook parent process and worker subprocesses exercise one contract.
AUDITED_ENSEMBLE_SOURCE = ROOT / "src/modules/nvarc_opencode_ensemble.py"

PROMOTED_FILES = (
    "scripts/arc_opencode_autonomous_contract.py",
    "scripts/eval_opencode_precommit_reconcile_arc2.py",
    "scripts/run_nvarc_opencode_fallback.py",
    "src/modules/opencode_arc_efficiency.py",
    "src/modules/opencode_arc_runner.py",
)


def _patch_embedded_ensemble_module(notebook: dict) -> str:
    raw = AUDITED_ENSEMBLE_SOURCE.read_text()
    digest = hashlib.sha256(raw.encode()).hexdigest()
    cell14 = base._text(notebook["cells"][14])
    embedded, _ = base._literal_assignment(cell14, "embedded")
    expected, _ = base._literal_assignment(cell14, "expected")
    if "src/modules/arc_tools.py" not in embedded:
        raise RuntimeError("cell14 frozen arc_tools module is missing")
    embedded["src/modules/nvarc_opencode_ensemble.py"] = raw
    expected["src/modules/nvarc_opencode_ensemble.py"] = digest
    cell14 = base._replace_assignment(cell14, "embedded", embedded)
    cell14 = base._replace_assignment(cell14, "expected", expected)
    compile(cell14, "<embedded-handoff-modules>", "exec")
    base._set_text(notebook["cells"][14], cell14)

    # Cell 11 records the source digest in the clock receipt.  Keep it aligned
    # with the module written by cell 14 while preserving all other frozen
    # fallback source hashes.
    cell11 = base._text(notebook["cells"][11])
    old_digest = "11e5e2946638e3d3d362dd8d7f52dd072ea13c0ee237a9cdcb261a1a8cf962c7"
    if old_digest not in cell11:
        raise RuntimeError("cell11 pinned ensemble source digest anchor changed")
    cell11 = cell11.replace(old_digest, digest)
    base._set_text(notebook["cells"][11], cell11)
    return digest


def _unpack_bundle(value: str) -> tuple[dict[str, bytes], dict[str, int]]:
    packed = gzip.decompress(base64.b64decode(value))
    with tarfile.open(fileobj=io.BytesIO(packed), mode="r:gz") as archive:
        files = {
            member.name: archive.extractfile(member).read()
            for member in archive.getmembers()
            if member.isfile()
        }
        modes = {member.name: member.mode for member in archive.getmembers() if member.isfile()}
    return files, modes


def _replace_constant(source: str, value: dict) -> str:
    tree = ast.parse(source)
    node = next(
        item
        for item in tree.body
        if isinstance(item, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "CONSTANTS" for target in item.targets)
    )
    lines = source.splitlines(keepends=True)
    return "".join(lines[: node.lineno - 1]) + "CONSTANTS = " + repr(value) + "\n" + "".join(lines[node.end_lineno :])


def _donor_function_source(name: str) -> str:
    """Extract one complete top-level runtime helper from the audited donor cell."""
    notebook = json.loads(PUBLIC2H_DONOR_NOTEBOOK.read_text())
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        text = "".join(cell.get("source", []))
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
                segment = ast.get_source_segment(text, node)
                if not segment:
                    raise RuntimeError(f"donor function has no source segment: {name}")
                compile(segment, f"<{PUBLIC2H_DONOR_NOTEBOOK.name}:{name}>", "exec")
                return segment
    raise RuntimeError(f"audited donor function is missing: {name}")


def _patch_proot_bridge_cpu_probe(source: str) -> tuple[str, str]:
    """Embed and invoke the real PRoot-to-relay CPU probe before model startup."""
    if "def proot_bridge_cpu_probe(" in source:
        raise RuntimeError("quick notebook already contains proot bridge probe")
    probe = _donor_function_source("proot_bridge_cpu_probe")
    if "import threading\n" not in source:
        source = repair.replace_once(
            source,
            "import subprocess\n",
            "import subprocess\nimport threading\n",
        )
    source = repair.replace_once(
        source,
        "\ndef prepare_assets():",
        "\n\n" + probe + "\n\n\ndef prepare_assets():",
    )
    source = repair.replace_once(
        source,
        "        proot_cpu_probe(bundle)\n        model_root, site, runtime = prepare_assets()",
        "        proot_cpu_probe(bundle)\n"
        "        proot_bridge_cpu_probe(bundle)\n"
        "        model_root, site, runtime = prepare_assets()",
    )
    compile(source, "<quick-conclusion-proot-bridge-probe>", "exec")
    return source, hashlib.sha256(probe.encode()).hexdigest()


def build_notebook() -> dict:
    notebook = bounded.build_notebook()
    ensemble_digest = _patch_embedded_ensemble_module(notebook)
    source = base._text(notebook["cells"][17])
    constants, _ = base._literal_assignment(source, "CONSTANTS")
    files, modes = _unpack_bundle(constants["BUNDLE_B64"])

    promoted_hashes = {}
    for name in PROMOTED_FILES:
        raw = (PROMOTED_BUNDLE / name).read_bytes()
        files[name] = raw
        promoted_hashes[name] = hashlib.sha256(raw).hexdigest()
    # Keep the historical repair scoped to the frozen promoted inputs.  The
    # current runner/evaluator have moved past its source anchors, so applying
    # it to checked-in files can produce a malformed bundle.  Once the repair
    # has added its publication/deadline assets, transplant only the audited
    # current functions and ensemble module onto that frozen result.
    files = repair.patch_bundle(files)
    files = runtime_overlay.patch_bundle(files)
    packed = repair.archive(files, modes)
    constants["BUNDLE_B64"] = base64.b64encode(gzip.compress(packed, mtime=0)).decode()

    source, proot_bridge_probe_digest = _patch_proot_bridge_cpu_probe(source)

    metadata = constants["METADATA"]
    metadata.update(
        run_id=RUN_ID,
        opencode_policy="quick-conclusion-step6-multitest-first",
        opencode_stage_timeout_seconds=None,
        opencode_max_unmodified_solver_steps=6,
        opencode_rescue_timeout_seconds=None,
        opencode_rescue_timeout_policy="shared absolute generation deadline",
        opencode_rescue_variant="xhigh",
        opencode_rescue_max_steps=0,
        opencode_rescue_disable_thinking=True,
        opencode_autonomous_artifact_contract=True,
        opencode_repeated_observation_guard=True,
        opencode_quick_conclusion_prompt=True,
        promoted_source_run_id=(
            "opencode_rlm27_quickconclusion_disjointconfirm_n30_c15_1200_seed31_20260919_v1"
        ),
        promoted_source_files_sha256=promoted_hashes,
        audited_ensemble_source_sha256=ensemble_digest,
        proot_bridge_cpu_probe_source_sha256=proot_bridge_probe_digest,
        proot_bridge_cpu_probe_donor=str(PUBLIC2H_DONOR_NOTEBOOK.relative_to(ROOT)),
        bundle_archive_sha256=hashlib.sha256(packed).hexdigest(),
        transport_manifest_sha256=hashlib.sha256(files["SHA256SUMS"]).hexdigest(),
    )
    source = _replace_constant(source, constants)

    old_policy = (
        '        "--stop-on-training-pass", "--detailed-training-feedback",\n'
        '        "--stage-timeout", "4200",\n'
        '        "--max-unmodified-solver-steps", "10",\n'
        '        "--no-write-rescue-timeout", "600",\n'
        '        "--no-write-rescue-variant", "medium",\n'
        '        "--no-write-rescue-max-steps", "8",\n'
        '        "--solver-tool-first",\n'
    )
    new_policy = (
        '        "--stop-on-training-pass", "--detailed-training-feedback", "--no-task-timeout",\n'
        '        "--autonomous-artifact-contract", "--repeated-observation-guard",\n'
        '        "--max-unmodified-solver-steps", "6",\n'
        '        "--no-write-rescue-timeout", "inf",\n'
        '        "--no-write-rescue-variant", "xhigh",\n'
        '        "--no-write-rescue-max-steps", "0",\n'
        '        "--no-write-rescue-disable-thinking", "--solver-tool-first",\n'
    )
    source = repair.replace_once(source, old_policy, new_policy)
    compile(source, "<nvarc-opencode-quickconclusion>", "exec")
    base._set_text(notebook["cells"][17], source)

    intro = base._text(notebook["cells"][0])
    intro += (
        "\n\n## Promoted quick-conclusion residual\n\n"
        "OpenCode keeps the multi-test-first residual order and uses the promoted step-6 "
        "quick-conclusion policy: write a runnable hypothesis early, verify it against every "
        "training pair, recover repeated observations once, and allow one nonthinking rescue "
        "within the shared absolute generation deadline. Durable publication retains a "
        "120-second reserve and valid NVARC predictions remain protected.\n"
    )
    base._set_text(notebook["cells"][0], intro)
    notebook.setdefault("metadata", {})["arc2026_nvarc_opencode_quickconclusion"] = metadata.copy()
    return notebook


def main() -> None:
    notebook = build_notebook()
    payload = json.dumps(notebook, indent=1) + "\n"
    OUTPUT.write_text(payload)
    DIST.mkdir(parents=True, exist_ok=True)
    DIST_OUTPUT.write_text(payload)
    base_metadata_path = bounded.DIST / "kernel-metadata.json"
    metadata = json.loads(base_metadata_path.read_text())
    metadata.update(
        id=SLUG,
        title="NVARC93K NVFP4 plus quick-conclusion OpenCode 20260919",
        code_file=OUTPUT.name,
        machine_shape="NvidiaL4",
    )
    (DIST / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Generated {OUTPUT} (sha256={hashlib.sha256(payload.encode()).hexdigest()})")


if __name__ == "__main__":
    main()
