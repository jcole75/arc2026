#!/usr/bin/env python3
"""Build the production NVARC + bounded OpenCode residual notebook."""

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
import create_opencode_kaggle_repair_20260918 as repair


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks/arc2026-nvarc93k-nvfp4-opencode-bounded-20260919.ipynb"
DIST = ROOT / "dist/kaggle-kernels/nvarc93k-nvfp4-opencode-bounded-20260919"
DIST_OUTPUT = DIST / OUTPUT.name
SLUG = "jcole75/nvarc93k-nvfp4-opencode-bounded-20260919"
RUN_ID = "nvarc93k_nvfp4_opencode_bounded_20260919"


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


def build_notebook() -> dict:
    notebook = base.build_notebook()
    source = base._text(notebook["cells"][17])
    constants, _ = base._literal_assignment(source, "CONSTANTS")

    files, modes = _unpack_bundle(constants["BUNDLE_B64"])
    files = repair.patch_bundle(files)
    packed = repair.archive(files, modes)
    constants["BUNDLE_B64"] = base64.b64encode(gzip.compress(packed, mtime=0)).decode()

    metadata = constants["METADATA"]
    metadata.update(
        run_id=RUN_ID,
        opencode_policy="c16-stage70-rescue10-multitest-first",
        opencode_stage_timeout_seconds=4200,
        opencode_max_unmodified_solver_steps=10,
        opencode_rescue_timeout_seconds=600,
        opencode_rescue_variant="medium",
        opencode_rescue_max_steps=8,
        opencode_solver_tool_first=True,
        publication_drain_seconds=120,
        repair_version="deadline-publication-v1",
        bundle_archive_sha256=hashlib.sha256(packed).hexdigest(),
        transport_manifest_sha256=hashlib.sha256(files["SHA256SUMS"]).hexdigest(),
    )
    source = _replace_constant(source, constants)

    helper = (ROOT / "scripts/opencode_kaggle_deadline_20260918.py").read_text()
    helper = helper.replace("from __future__ import annotations\n", "")
    source = repair.replace_once(source, "def runner_command(", helper + "\n\ndef runner_command(")

    old_policy = (
        '        "--stop-on-training-pass", "--detailed-training-feedback", "--no-task-timeout",\n'
        '        # The outer phase watchdog is the only deadline.  Keeping the runner\'s\n'
        '        # legacy internal deadline disabled avoids a hidden second cutoff.\n'
        '        "--deadline-seconds", "0", "--final-buffer-seconds", "0",\n'
    )
    new_policy = (
        '        "--stop-on-training-pass", "--detailed-training-feedback",\n'
        '        "--stage-timeout", "4200",\n'
        '        "--max-unmodified-solver-steps", "10",\n'
        '        "--no-write-rescue-timeout", "600",\n'
        '        "--no-write-rescue-variant", "medium",\n'
        '        "--no-write-rescue-max-steps", "8",\n'
        '        "--solver-tool-first",\n'
        '        "--deadline-seconds", "0", "--final-buffer-seconds", "0",\n'
    )
    source = repair.replace_once(source, old_policy, new_policy)
    source = repair.replace_once(
        source,
        '        "--board-encoding", "digits", "--concurrency", str(concurrency),\n',
        '        "--board-encoding", "digits", "--concurrency", str(concurrency),\n'
        '        "--global-stop-unix", str(publication_deadline(STARTED, MAX_SECONDS, ARCHIVE_RESERVE, now(), budget)),\n',
    )

    publication = (ROOT / "scripts/opencode_kaggle_publication_20260918.py").read_text()
    source = repair.replace_node(source, "_mirror_submission", publication)
    validation_anchor = (
        '        if any(not isinstance(row, dict) or "attempt_1" not in row or "attempt_2" not in row for row in rows):\n'
        '            return False\n'
    )
    source = repair.replace_once(
        source,
        validation_anchor,
        validation_anchor
        + '        if any(not _valid_grid(row[attempt]) for row in rows for attempt in ("attempt_1", "attempt_2")):\n'
        + '            return False\n',
    )
    compile(source, "<nvarc-opencode-bounded>", "exec")
    base._set_text(notebook["cells"][17], source)

    intro = base._text(notebook["cells"][0])
    intro += (
        "\n\n## Bounded production residual\n\n"
        "OpenCode uses concurrency 16 with a 4,200-second primary ceiling, a ten-step "
        "unchanged-source guard, and one 600-second medium rescue of at most eight steps. "
        "Every generation stage shares an absolute stop that leaves 120 seconds for durable, "
        "cumulative publication. Valid NVARC predictions remain protected.\n"
    )
    base._set_text(notebook["cells"][0], intro)
    notebook.setdefault("metadata", {})["arc2026_nvarc_opencode_bounded"] = metadata.copy()
    return notebook


def main() -> None:
    notebook = build_notebook()
    payload = json.dumps(notebook, indent=1) + "\n"
    OUTPUT.write_text(payload)
    DIST.mkdir(parents=True, exist_ok=True)
    DIST_OUTPUT.write_text(payload)
    base_metadata_path = (
        ROOT
        / "dist/kaggle-kernels/nvarc93k-nvfp4-opencode-multi-test-first-20260915/kernel-metadata.json"
    )
    metadata = json.loads(base_metadata_path.read_text())
    metadata.update(
        id=SLUG,
        title="NVARC93K NVFP4 plus bounded OpenCode 20260919",
        code_file=OUTPUT.name,
        machine_shape="NvidiaL4",
    )
    (DIST / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Generated {OUTPUT} (sha256={hashlib.sha256(payload.encode()).hexdigest()})")


if __name__ == "__main__":
    main()
