#!/usr/bin/env python3
"""Build the decision-bearing two-hour c16 bounded OpenCode L4 diagnostic.

The source is the verified September 18 public-only notebook, retaining its
deadline, atomic publication, lifecycle, HTTP-capture, and host-only scoring
repairs.  This builder changes only the solver allocation policy requested for
the September 19 physical-L4 test.
"""

from __future__ import annotations

import ast
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "notebooks/arc2026-opencode-public2h-live-verified-20260918.ipynb"
BASE_SHA256 = "707647e87f0e62f18fd7b2d0b1f5aa168d56800166f6868c725646e938dad020"
OUT = ROOT / "notebooks/arc2026-opencode-public2h-c16-bounded-20260919.ipynb"
DIST = ROOT / "dist/kaggle-kernels/opencode-public2h-c16-bounded-20260919"
SLUG = "jcole75/opencode-public2h-c16-bounded-20260919"
RUN_ID = "opencode_public2h_c16_bounded_20260919"

VISIBLE_MAX_SECONDS = 7200.0
CONCURRENCY = 16
STAGE_TIMEOUT_SECONDS = 4200
MAX_UNMODIFIED_SOLVER_STEPS = 10
RESCUE_TIMEOUT_SECONDS = 600
RESCUE_VARIANT = "medium"
RESCUE_MAX_STEPS = 8


def replace_once(text: str, old: str, new: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f"expected one patch anchor, found {count}: {old[:100]!r}")
    return text.replace(old, new, 1)


def constant_assignment(source: str) -> tuple[ast.Assign, dict]:
    node = next(
        item
        for item in ast.parse(source).body
        if isinstance(item, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "CONSTANTS" for target in item.targets)
    )
    return node, ast.literal_eval(node.value)


def replace_constants(source: str, node: ast.Assign, constants: dict) -> str:
    lines = source.splitlines(keepends=True)
    return (
        "".join(lines[: node.lineno - 1])
        + "CONSTANTS = "
        + repr(constants)
        + "\n"
        + "".join(lines[node.end_lineno :])
    )


def unpack_bundle(value: str) -> tuple[dict[str, bytes], dict[str, int]]:
    packed = gzip.decompress(base64.b64decode(value))
    with tarfile.open(fileobj=io.BytesIO(packed), mode="r:gz") as archive:
        files = {
            member.name: archive.extractfile(member).read()
            for member in archive.getmembers()
            if member.isfile()
        }
        modes = {member.name: member.mode for member in archive.getmembers() if member.isfile()}
    return files, modes


def pack_bundle(files: dict[str, bytes], modes: dict[str, int]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for name, raw in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            info.mode = modes.get(name, 0o644)
            info.mtime = 0
            archive.addfile(info, io.BytesIO(raw))
    return gzip.compress(buffer.getvalue(), mtime=0)


def patch_policy(files: dict[str, bytes]) -> dict:
    command = json.loads(files["COMMANDS.json"])
    argv = command["actual_argv"]

    def remove_flag(flag: str, takes_value: bool = False) -> None:
        while flag in argv:
            index = argv.index(flag)
            del argv[index : index + (2 if takes_value else 1)]

    def set_value(flag: str, value: str) -> None:
        if flag not in argv or argv.index(flag) + 1 >= len(argv):
            raise ValueError(f"missing command flag: {flag}")
        argv[argv.index(flag) + 1] = value

    remove_flag("--no-task-timeout")
    remove_flag("--autonomous-artifact-contract")
    remove_flag("--rlm-compaction-policy", takes_value=True)
    remove_flag("--no-write-rescue-disable-thinking")
    remove_flag("--disable-first-candidate-thinking-repair")
    set_value("--context-size", "65536")
    set_value("--concurrency", str(CONCURRENCY))
    set_value("--max-unmodified-solver-steps", str(MAX_UNMODIFIED_SOLVER_STEPS))
    set_value("--no-write-rescue-timeout", str(RESCUE_TIMEOUT_SECONDS))
    set_value("--no-write-rescue-variant", RESCUE_VARIANT)
    set_value("--no-write-rescue-max-steps", str(RESCUE_MAX_STEPS))
    argv.extend(["--stage-timeout", str(STAGE_TIMEOUT_SECONDS)])
    argv.append("--disable-first-candidate-thinking-repair")
    files["COMMANDS.json"] = (json.dumps(command, indent=2, sort_keys=True) + "\n").encode()

    runner_name = "scripts/run_nvarc_opencode_fallback.py"
    runner = files[runner_name].decode()
    runner = replace_once(
        runner,
        '    parser.add_argument("--no-write-rescue-disable-thinking", action="store_true")\n',
        '    parser.add_argument("--no-write-rescue-disable-thinking", action="store_true")\n'
        '    parser.add_argument("--disable-first-candidate-thinking-repair", action="store_true")\n',
    )
    files[runner_name] = runner.encode()

    evaluator_name = "scripts/eval_opencode_precommit_reconcile_arc2.py"
    evaluator = files[evaluator_name].decode()
    evaluator = replace_once(
        evaluator,
        "        if first_candidate.get('captured') and not first_candidate.get('training_passed'):\n",
        "        if (not bool(getattr(args, 'disable_first_candidate_thinking_repair', False))\n"
        "                and first_candidate.get('captured')\n"
        "                and not first_candidate.get('training_passed')):\n",
    )
    files[evaluator_name] = evaluator.encode()

    for name, raw in files.items():
        if name.endswith(".py"):
            compile(raw, name, "exec")
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(raw).hexdigest()}  {name}\n"
        for name, raw in sorted(files.items())
        if name != "SHA256SUMS"
    ).encode()
    return command


def build() -> dict:
    if hashlib.sha256(BASE.read_bytes()).hexdigest() != BASE_SHA256:
        raise ValueError("verified September 18 public notebook changed")
    notebook = json.loads(BASE.read_text())
    source = "".join(notebook["cells"][1]["source"])
    node, constants = constant_assignment(source)
    files, modes = unpack_bundle(constants["BUNDLE_B64"])
    command = patch_policy(files)
    packed = pack_bundle(files, modes)
    constants["BUNDLE_B64"] = base64.b64encode(gzip.compress(packed, mtime=0)).decode()
    metadata = constants["METADATA"]
    metadata.update(
        run_id=RUN_ID,
        visible_max_seconds=VISIBLE_MAX_SECONDS,
        hidden_rerun_enabled=False,
        public_only_diagnostic=True,
        competition_submit=False,
        concurrency=CONCURRENCY,
        context_size=65536,
        output_limit=32768,
        job_order="multi-test-first",
        stage_timeout_seconds=STAGE_TIMEOUT_SECONDS,
        max_unmodified_solver_steps=MAX_UNMODIFIED_SOLVER_STEPS,
        no_write_rescue_timeout_seconds=RESCUE_TIMEOUT_SECONDS,
        no_write_rescue_variant=RESCUE_VARIANT,
        no_write_rescue_max_steps=RESCUE_MAX_STEPS,
        first_candidate_thinking_repair=False,
        autonomous_artifact_contract=False,
        rlm_compaction_policy=None,
        policy="c16-ctx65k-multitest-first-stage70-rescue10-medium",
        bundle_archive_sha256=hashlib.sha256(packed).hexdigest(),
        transport_manifest_sha256=hashlib.sha256(files["SHA256SUMS"]).hexdigest(),
    )
    source = replace_constants(source, node, constants)
    source = replace_once(
        source,
        '        phase, phase_dir = run_runner("competition", ordered_path, baseline, ids, 8, budget, challenges)\n',
        f'        phase, phase_dir = run_runner("competition", ordered_path, baseline, ids, {CONCURRENCY}, budget, challenges)\n',
    )
    compile(source, "<public2h-c16-bounded>", "exec")

    notebook["cells"][0]["source"] = [
        "# Public-only OpenCode c16 bounded two-hour diagnostic\n",
        "Qwen3.8-27B NVFP4 on four L4s (TP4/MTP2), concurrency 16, 65,536-token agent context,\n",
        "multi-test-output tasks first with continuous replacement. Primary work is bounded at 4,200 seconds\n",
        "with a ten-step unchanged-source guard and one 600-second medium rescue capped at eight steps.\n",
        "Unlimited first-candidate thinking repair, autonomous artifact contract, and forced compaction are disabled.\n",
        "The 7,200-second startup-through-cleanup clock includes durable cumulative publication and live host-only scoring.\n",
        "This notebook refuses hidden competition reruns and does not create a competition submission.\n",
    ]
    notebook["cells"][1].update(source=source.splitlines(keepends=True), execution_count=None, outputs=[])
    notebook["metadata"]["arc2026_opencode_c16_bounded"] = dict(metadata)
    payload = json.dumps(notebook, indent=1) + "\n"
    OUT.write_text(payload)

    DIST.mkdir(parents=True, exist_ok=True)
    target = DIST / OUT.name
    target.write_text(payload)
    kernel_metadata = {
        "id": SLUG,
        "title": "OpenCode Public2h c16 Bounded 20260919",
        "code_file": target.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [
            metadata["model_dataset"],
            metadata["wheel_dataset"],
            metadata["runtime_dataset"],
        ],
        "competition_sources": ["arc-prize-2026-arc-agi-2"],
        "kernel_sources": [],
        "model_sources": [],
        "machine_shape": "NvidiaL4",
        "docker_image": metadata["docker_image"],
    }
    (DIST / "kernel-metadata.json").write_text(json.dumps(kernel_metadata, indent=2) + "\n")
    receipt = {
        "run_id": RUN_ID,
        "kernel": SLUG,
        "notebook": str(OUT),
        "notebook_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
        "bundle_sha256": metadata["bundle_archive_sha256"],
        "command_argv": command["actual_argv"],
        "public_budget_seconds": VISIBLE_MAX_SECONDS,
        "concurrency": CONCURRENCY,
        "context_size": 65536,
        "output_limit": 32768,
        "stage_timeout_seconds": STAGE_TIMEOUT_SECONDS,
        "max_unmodified_solver_steps": MAX_UNMODIFIED_SOLVER_STEPS,
        "rescue_timeout_seconds": RESCUE_TIMEOUT_SECONDS,
        "rescue_variant": RESCUE_VARIANT,
        "rescue_max_steps": RESCUE_MAX_STEPS,
        "first_candidate_thinking_repair": False,
        "job_order": "multi-test-first",
        "competition_submit": False,
    }
    (DIST / "BUILD_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    return receipt


if __name__ == "__main__":
    build()
