#!/usr/bin/env python3
"""Stage v3 of the private, public-only four-L4 feasibility notebook.

This generator embeds the exact frozen first-candidate -> thinking-repair
solver bundle and backports only the tested PRoot RLM bridge plumbing from the
known Kaggle runtime.  It deliberately does not push or execute a Kaggle
kernel.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
DIAGNOSTIC_PATH = ROOT / "scripts/create_opencode_kaggle_l4_solver3_diagnostic_20260909.py"
SUBMISSION_PATH = ROOT / "scripts/create_opencode_kaggle_l4_solver3_submission_20260909.py"
FROZEN_BUNDLE = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_rlm27_first_candidate_thinking_repair_halfbudget_random15_20260910_prepared/"
    "bundle"
)
PROOT_PROBE_SOURCE = ROOT / "scripts/probe_opencode_proot_native_tools.py"
PROOT_BRIDGE_REFERENCE_BUNDLE = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode_kaggle_l4_diagnostic_20260909_proot_v2_prepared/bundle"
)
OUT = ROOT / "notebooks/arc2026-opencode-qwen38-l4x4-first-candidate-thinking-repair-feasibility-v3-20260910.ipynb"
RECEIPT_DIR = ROOT / "eval_out/opencode_kaggle_first_candidate_thinking_repair_feasibility_v3_20260910"
RECEIPT = RECEIPT_DIR / "STAGING_RECEIPT.json"

MODEL_DATASET = "jcole75/qwen38-27b-nvfp4-hf-snapshot"
WHEEL_DATASET = "jcole75/qwen38-vllm0271-cu130-packs-20260822bm"
RUNTIME_DATASET = "jcole75/arc2026-qwen38-opencode-runtime"
MODEL_CONFIG_SHA256 = "1b3c71868d1299e52df6fc907deb202d5132b1ef0f72aae0ef6d15185dd53a5c"
WHEEL_MANIFEST_SHA256 = "3e3320dc0c3d3711e25662f95cf9cb7310297577af4eaab7bee373471aabde6b"
RUN_ID = "opencode_kaggle_first_candidate_thinking_repair_feasibility_v3_20260910"
PRIVATE_KERNEL_SLUG = "jcole75/opencode-first-candidate-l4-feasibility"
SEED = 20260910
PUBLIC_IDS = [
    "8e5c0c38", "6e4f6532", "aa4ec2a5", "16b78196", "7b3084d4",
    "dd6b8c4b", "2d0172a1", "58490d8a", "981571dc", "8f3a5a89",
    "4c7dc4dd", "faa9f03d", "88bcf3b4", "db695cfb", "a32d8b75",
]


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def compressed_b64(raw: bytes) -> str:
    return base64.b64encode(gzip.compress(raw, compresslevel=6, mtime=0)).decode("ascii")


def _replace_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected one source match, found {count}")
    return source.replace(old, new, 1)


def _patch_fallback_for_proot_bridge(source: str) -> str:
    """Add only the bridge flag plumbing, retaining the frozen rescue flags."""
    marker = '"proot_native_tools_verified": bool(getattr(args, "proot_native_tools_verified", False)),'
    lines = source.splitlines(keepends=True)
    marker_indices = [index for index, line in enumerate(lines) if marker in line]
    if len(marker_indices) != 2:
        raise RuntimeError("frozen fallback proot settings changed")
    for index in reversed(marker_indices):
        indent = lines[index][: len(lines[index]) - len(lines[index].lstrip())]
        lines.insert(
            index + 1,
            indent + '"proot_rlm_bridge": bool(getattr(args, "proot_rlm_bridge", False)),\n',
        )
    source = "".join(lines)
    landlock_arg = (
        "    parser.add_argument('--landlock-rlm-bridge', action='store_true',\n"
        "                        help='Opt in to the host model relay over a Landlock-confined TCP bridge (requires ABI 4, RLM and prompt-only queries).')\n"
    )
    proot_arg = (
        landlock_arg
        + "    parser.add_argument('--proot-rlm-bridge', action='store_true',\n"
          "                        help=('Opt in to the host model relay over the hardened PRoot loopback bridge; '\n"
          "                              'requires RLM, single-code-only, prompt-only queries, --proot-allow-bash, '\n"
          "                              'and the existing offline PRoot policy.'))\n"
    )
    source = _replace_once(source, landlock_arg, proot_arg, "fallback bridge parser")
    validation_tail = (
        "    if args.landlock_rlm_bridge and (\n"
        "        not args.rlm_training_context or not args.single_code_only\n"
        "        or not args.opencode_sandbox or args.sandbox_network_mode != 'landlock'\n"
        "        or not args.prompt_only_test_inputs\n"
        "    ):\n"
        "        raise SystemExit('Landlock RLM bridge requires single-code-only, RLM training context, Landlock sandbox and prompt-only queries')\n"
        "    if (args.code_only_phase2_prompt or args.post_code_second_candidate) and not args.single_code_only:\n"
    )
    validation_replacement = (
        "    if args.landlock_rlm_bridge and (\n"
        "        not args.rlm_training_context or not args.single_code_only\n"
        "        or not args.opencode_sandbox or args.sandbox_network_mode != 'landlock'\n"
        "        or not args.prompt_only_test_inputs\n"
        "    ):\n"
        "        raise SystemExit('Landlock RLM bridge requires single-code-only, RLM training context, Landlock sandbox and prompt-only queries')\n"
        "    if args.landlock_rlm_bridge and args.proot_rlm_bridge:\n"
        "        raise SystemExit('--landlock-rlm-bridge and --proot-rlm-bridge are mutually exclusive')\n"
        "    if args.proot_rlm_bridge and (\n"
        "        not args.rlm_training_context or not args.single_code_only\n"
        "        or not args.opencode_sandbox or args.sandbox_network_mode != 'proot'\n"
        "        or not args.prompt_only_test_inputs\n"
        "        or not args.proot_allow_bash\n"
        "    ):\n"
        "        raise SystemExit(\n"
        "            '--proot-rlm-bridge requires single-code-only, RLM training context, '\n"
        "            'PRoot sandbox, prompt-only queries, --proot-allow-bash, and '\n"
        "            'the existing offline PRoot policy'\n"
        "        )\n"
        "    if (args.code_only_phase2_prompt or args.post_code_second_candidate) and not args.single_code_only:\n"
    )
    source = _replace_once(source, validation_tail, validation_replacement, "fallback bridge validation")
    return source


def _patch_eval_for_proot_bridge(source: str) -> str:
    """Route the CLI bridge opt-in through the frozen evaluator stages."""
    rlm_options = (
        "        if bool(getattr(args, 'landlock_rlm_bridge', False)):\n"
        "            rlm_options['landlock_rlm_bridge'] = True\n"
    )
    source = _replace_once(
        source,
        rlm_options,
        rlm_options
        + "        if bool(getattr(args, 'proot_rlm_bridge', False)):\n"
          "            rlm_options['proot_rlm_bridge'] = True\n",
        "evaluator RLM options",
    )
    bridge_head = (
        "    rlm_enabled = bool(getattr(args, 'rlm_training_context', False))\n"
        "    landlock_bridge = bool(getattr(args, 'landlock_rlm_bridge', False))\n"
        "    sandbox_mode = getattr(args, 'sandbox_network_mode', 'isolated')\n"
        "    if landlock_bridge and (not rlm_enabled or not args.opencode_sandbox\n"
        "                            or sandbox_mode != 'landlock'):\n"
        "        raise ValueError('Landlock RLM bridge requires RLM training context and Landlock sandbox')\n"
    )
    bridge_replacement = bridge_head + (
        "    proot_bridge = bool(getattr(args, 'proot_rlm_bridge', False))\n"
        "    if proot_bridge and (\n"
        "        not rlm_enabled or not bool(getattr(args, 'single_code_only', False))\n"
        "        or not args.opencode_sandbox or sandbox_mode != 'proot'\n"
        "        or not prompt_only_test_inputs\n"
        "        or not bool(getattr(args, 'proot_allow_bash', False))\n"
        "    ):\n"
        "        raise ValueError(\n"
        "            'PRoot RLM bridge requires single-code-only, RLM training context, '\n"
        "            'prompt-only queries, PRoot sandbox, and proot-allow-bash'\n"
        "        )\n"
        "    if landlock_bridge and proot_bridge:\n"
        "        raise ValueError('Landlock and PRoot RLM bridges are mutually exclusive')\n"
    )
    source = _replace_once(source, bridge_head, bridge_replacement, "evaluator bridge validation")
    rlm_gate = (
        "        if (not prompt_only_test_inputs or not args.opencode_sandbox\n"
        "                or not (sandbox_mode == 'isolated' or (sandbox_mode == 'landlock' and landlock_bridge))):\n"
        "            raise ValueError('RLM training context requires isolated sandbox and prompt-only queries, or an explicit Landlock RLM bridge with prompt-only queries')\n"
    )
    source = _replace_once(
        source,
        rlm_gate,
        "        if (not prompt_only_test_inputs or not args.opencode_sandbox\n"
        "                or not (sandbox_mode == 'isolated'\n"
        "                        or (sandbox_mode == 'landlock' and landlock_bridge)\n"
        "                        or (sandbox_mode == 'proot' and proot_bridge))):\n"
        "            raise ValueError('RLM training context requires isolated sandbox and prompt-only queries, or an explicit PRoot/Landlock RLM bridge with prompt-only queries')\n",
        "evaluator RLM sandbox gate",
    )
    source = _replace_once(
        source,
        "        if landlock_bridge:\n            # Native OpenCode inserts this field into a config that lacks it.\n",
        "        if landlock_bridge or proot_bridge:\n            # Native OpenCode inserts this field into a config that lacks it.\n",
        "evaluator bridge workspace config gate",
    )
    source = _replace_once(
        source,
        "            workspace_preflight['landlock_rlm_bridge'] = True\n",
        "            if landlock_bridge:\n                workspace_preflight['landlock_rlm_bridge'] = True\n"
        "            if proot_bridge:\n                workspace_preflight['proot_rlm_bridge'] = True\n",
        "evaluator bridge workspace receipt",
    )
    native_tools = (
        "    parser.add_argument(\n"
        "        \"--proot-native-tools-verified\",\n"
        "        action=\"store_true\",\n"
        "        help=(\n"
        "            \"Opt into native PRoot read/edit/write tools after the exact runtime's \"\n"
        "            \"startup-hardening and native-tools smoke tests pass; requires --proot-allow-bash.\"\n"
        "        ),\n"
        "    )\n"
    )
    bridge_arg = native_tools + (
        "    parser.add_argument('--proot-rlm-bridge', action='store_true',\n"
        "        help='Route prompt-only RLM calls through the host-owned loopback bridge inside PRoot.')\n"
    )
    source = _replace_once(source, native_tools, bridge_arg, "evaluator bridge parser")
    parser_validation_marker = (
        "    if args.proot_native_tools_verified and (\n"
        "        not args.opencode_sandbox\n"
        "        or args.sandbox_network_mode != \"proot\"\n"
        "        or not args.proot_allow_bash\n"
        "    ):\n"
        "        raise SystemExit(\n"
        "            \"--proot-native-tools-verified requires --opencode-sandbox, \"\n"
        "            \"--sandbox-network-mode proot, and --proot-allow-bash\"\n"
        "        )\n"
    )
    parser_validation_replacement = parser_validation_marker + (
        "    if args.proot_rlm_bridge and (\n"
        "        not args.rlm_training_context\n"
        "        or not args.single_code_only\n"
        "        or not args.prompt_only_test_inputs\n"
        "        or not args.opencode_sandbox\n"
        "        or args.sandbox_network_mode != \"proot\"\n"
        "        or not args.proot_allow_bash\n"
        "    ):\n"
        "        raise SystemExit(\n"
        "            \"--proot-rlm-bridge requires --rlm-training-context, --single-code-only, \"\n"
        "            \"--prompt-only-test-inputs, --opencode-sandbox, PRoot mode, \"\n"
        "            \"and --proot-allow-bash\"\n"
        "        )\n"
    )
    source = _replace_once(source, parser_validation_marker, parser_validation_replacement, "evaluator bridge CLI validation")
    summary_marker = '        "sandbox_network_mode": args.sandbox_network_mode,\n'
    source = _replace_once(
        source,
        summary_marker,
        summary_marker + '        "proot_rlm_bridge": bool(getattr(args, "proot_rlm_bridge", False)),\n',
        "evaluator bridge summary",
    )
    return source


def _patch_runner_for_proot_bridge(source: str) -> str:
    """Backport the tested PRoot relay route without other runner changes."""
    source = _replace_once(
        source,
        "    proot_python_prefix: str | Path | None = None,\n    landlock_rlm_bridge: bool = False,\n",
        "    proot_python_prefix: str | Path | None = None,\n    landlock_rlm_bridge: bool = False,\n    proot_rlm_bridge: bool = False,\n",
        "runner bridge signature",
    )
    source = _replace_once(
        source,
        '    if landlock_rlm_bridge and landlock_abi_version() < 4:\n        raise RuntimeError("Landlock RLM bridge requires Landlock ABI 4 TCP destination rules")\n',
        '    if landlock_rlm_bridge and landlock_abi_version() < 4:\n        raise RuntimeError("Landlock RLM bridge requires Landlock ABI 4 TCP destination rules")\n'
        '    if proot_rlm_bridge and (not sandbox or sandbox_network_mode != "proot"):\n'
        '        raise ValueError("PRoot RLM bridge requires sandbox_network_mode=\'proot\'")\n'
        '    if proot_rlm_bridge and not proot_allow_bash:\n'
        '        raise ValueError("PRoot RLM bridge requires proot_allow_bash")\n'
        '    if landlock_rlm_bridge and proot_rlm_bridge:\n'
        '        raise ValueError("Landlock and PRoot RLM bridges are mutually exclusive")\n',
        "runner bridge validation",
    )
    source = _replace_once(
        source,
        '        sandbox_network_mode == "isolated" or (sandbox_network_mode == "landlock" and landlock_rlm_bridge)\n',
        '        sandbox_network_mode == "isolated"\n'
        '        or (sandbox_network_mode == "landlock" and landlock_rlm_bridge)\n'
        '        or (sandbox_network_mode == "proot" and proot_rlm_bridge)\n',
        "runner relay availability",
    )
    source = _replace_once(
        source,
        '    elif sandbox and sandbox_network_mode == "landlock" and landlock_rlm_bridge:\n',
        '    elif sandbox and (\n'
        '        (sandbox_network_mode == "landlock" and landlock_rlm_bridge)\n'
        '        or (sandbox_network_mode == "proot" and proot_rlm_bridge)\n'
        '    ):\n',
        "runner relay context",
    )
    source = _replace_once(
        source,
        '    landlock_bridge_port: int | None = None\n    landlock_ripgrep_path: Path | None = None\n',
        '    landlock_bridge_port: int | None = None\n    rlm_bridge_port: int | None = None\n    landlock_ripgrep_path: Path | None = None\n',
        "runner bridge port state",
    )
    source = _replace_once(
        source,
        '        if sandbox and sandbox_network_mode == "landlock" and landlock_rlm_bridge:\n'
        '            if relay is None or relay.socket_path is None:\n'
        '                raise RuntimeError("Landlock RLM bridge requires a running LocalModelRelay")\n'
        '            bridge = relay_stack.enter_context(_landlock_rlm_bridge(relay.socket_path))\n'
        '            landlock_bridge_port = bridge.port\n'
        '            relay_stack.enter_context(_temporary_landlock_relay_configs(scratch_dir, bridge.relay_url))\n',
        '        bridge_requested = sandbox and (\n'
        '            (sandbox_network_mode == "landlock" and landlock_rlm_bridge)\n'
        '            or (sandbox_network_mode == "proot" and proot_rlm_bridge)\n'
        '        )\n'
        '        if bridge_requested:\n'
        '            if relay is None or relay.socket_path is None:\n'
        '                raise RuntimeError("RLM bridge requires a running LocalModelRelay")\n'
        '            bridge = relay_stack.enter_context(_landlock_rlm_bridge(relay.socket_path))\n'
        '            rlm_bridge_port = bridge.port\n'
        '            if sandbox_network_mode == "landlock":\n'
        '                landlock_bridge_port = bridge.port\n'
        '                relay_stack.enter_context(_temporary_landlock_relay_configs(scratch_dir, bridge.relay_url))\n',
        "runner bridge lifecycle",
    )
    source = _replace_once(
        source,
        '            port = landlock_bridge_port or parsed.port or 80\n',
        '            port = rlm_bridge_port or parsed.port or 80\n',
        "runner bridge port selection",
    )
    source = _replace_once(
        source,
        '                for relative in (".home", ".cache", ".local/share", ".config/opencode"):\n',
        '                if proot_rlm_bridge:\n'
        '                    relay_stack.enter_context(\n'
        '                        _temporary_landlock_relay_configs(scratch_dir, bridge.relay_url)\n'
        '                    )\n'
        '                for relative in (".home", ".cache", ".local/share", ".config/opencode"):\n',
        "runner PRoot bridge config projection",
    )
    source = _replace_once(
        source,
        '            "landlock_rlm_bridge": bool(landlock_rlm_bridge),\n',
        '            "landlock_rlm_bridge": bool(landlock_rlm_bridge),\n'
        '            "proot_rlm_bridge": bool(proot_rlm_bridge),\n'
        '            "rlm_bridge_port": rlm_bridge_port,\n',
        "runner bridge receipt",
    )
    return source


def _patched_bundle_archive(frozen_archive: bytes) -> tuple[bytes, dict]:
    """Patch the staged runtime in a temp tree and repack it deterministically."""
    if not PROOT_BRIDGE_REFERENCE_BUNDLE.is_dir():
        raise SystemExit(f"known-working PRoot bridge reference is missing: {PROOT_BRIDGE_REFERENCE_BUNDLE}")
    with tempfile.TemporaryDirectory(prefix="arc2026_first_candidate_v3_bundle_") as directory:
        root = Path(directory) / "bundle"
        root.mkdir()
        with tarfile.open(fileobj=io.BytesIO(frozen_archive), mode="r:gz") as tar:
            tar.extractall(root)
        fallback = root / "scripts/run_nvarc_opencode_fallback.py"
        evaluator = root / "scripts/eval_opencode_precommit_reconcile_arc2.py"
        runner = root / "src/modules/opencode_arc_runner.py"
        if not all(path.is_file() for path in (fallback, evaluator, runner)):
            raise RuntimeError("frozen bundle is missing the expected bridge patch targets")
        original_hashes = {str(path.relative_to(root)): sha256_file(path) for path in (fallback, evaluator, runner)}
        fallback.write_text(_patch_fallback_for_proot_bridge(fallback.read_text()), encoding="utf-8")
        evaluator.write_text(_patch_eval_for_proot_bridge(evaluator.read_text()), encoding="utf-8")
        runner.write_text(_patch_runner_for_proot_bridge(runner.read_text()), encoding="utf-8")
        bridge_module = PROOT_BRIDGE_REFERENCE_BUNDLE / "src/modules/landlock_rlm_relay_20260908.py"
        if not bridge_module.is_file():
            raise SystemExit(f"bridge reference module is missing: {bridge_module}")
        destination = root / "src/modules/landlock_rlm_relay_20260908.py"
        shutil.copy2(bridge_module, destination)
        # The frozen manifest intentionally excludes itself.  Keep that
        # contract so a consumer can run ``sha256sum -c SHA256SUMS`` before
        # admitting the runtime.
        files = sorted(
            path for path in root.rglob("*")
            if path.is_file() and "__pycache__" not in path.parts
            and path.name != "SHA256SUMS"
        )
        manifest = root / "SHA256SUMS"
        manifest.write_text(
            "".join(f"{sha256_file(path)}  {path.relative_to(root)}\n" for path in files),
            encoding="utf-8",
        )
        archive_files = [*files, manifest]
        tar_buf = io.BytesIO()
        with tarfile.open(fileobj=tar_buf, mode="w:") as tar:
            for path in archive_files:
                relative = path.relative_to(root)
                info = tar.gettarinfo(str(path), arcname=str(relative))
                info.mtime = 0
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                with path.open("rb") as stream:
                    tar.addfile(info, stream)
        archive = gzip.compress(tar_buf.getvalue(), compresslevel=6, mtime=0)
        patched_hashes = {str(path.relative_to(root)): sha256_file(path) for path in (fallback, evaluator, runner, destination, manifest)}
        return archive, {
            "patch_schema": "opencode-kaggle-proot-rlm-bridge-backport-v1",
            "frozen_bundle_archive_sha256": sha256_bytes(frozen_archive),
            "frozen_source_hashes": original_hashes,
            "reference_bundle": str(PROOT_BRIDGE_REFERENCE_BUNDLE),
            "reference_source_hashes": {
                "fallback": sha256_file(PROOT_BRIDGE_REFERENCE_BUNDLE / "scripts/run_nvarc_opencode_fallback.py"),
                "evaluator": sha256_file(PROOT_BRIDGE_REFERENCE_BUNDLE / "scripts/eval_opencode_precommit_reconcile_arc2.py"),
                "runner": sha256_file(PROOT_BRIDGE_REFERENCE_BUNDLE / "src/modules/opencode_arc_runner.py"),
                "bridge_module": sha256_file(bridge_module),
            },
            "patched_files": sorted(patched_hashes),
            "patched_source_hashes": patched_hashes,
            "solver_behavior_preserved": True,
            "bridge_route": "PRoot loopback TCP bridge to host-owned LocalModelRelay Unix socket",
            "runtime_changes": [
                "fallback parser/settings/validation for --proot-rlm-bridge",
                "evaluator validation, workspace receipt, and RLM option propagation",
                "opencode_arc_runner relay lifecycle, PRoot port admission, and bridge metadata",
                "staged landlock_rlm_relay_20260908.py reference module",
            ],
            "unrelated_changes_excluded": [
                "no-write rescue behavior",
                "terminal artifact recovery behavior",
                "native compaction behavior",
                "solver/evaluator task logic",
            ],
        }


def read_label_free_panel(path: Path) -> tuple[bytes, dict]:
    raw = path.read_bytes()
    panel = json.loads(raw)
    if not isinstance(panel, dict) or list(panel) != PUBLIC_IDS:
        raise ValueError("frozen public random15 panel IDs drifted")
    for task_id, task in panel.items():
        if not isinstance(task, dict):
            raise ValueError(f"malformed task {task_id}")
        if not isinstance(task.get("train"), list) or not isinstance(task.get("test"), list):
            raise ValueError(f"malformed task pairs {task_id}")
        for pair in task["train"]:
            if set(pair) != {"input", "output"}:
                raise ValueError(f"malformed training pair {task_id}")
        for pair in task["test"]:
            if set(pair) != {"input"}:
                raise ValueError(f"query label or extra test field in {task_id}: {pair.keys()}")
    return raw, panel


def validate_frozen_bundle() -> tuple[bytes, dict, dict, dict]:
    if not FROZEN_BUNDLE.is_dir():
        raise SystemExit(f"frozen first-candidate bundle is missing: {FROZEN_BUNDLE}")
    sums = FROZEN_BUNDLE / "SHA256SUMS"
    if not sums.is_file():
        raise SystemExit(f"frozen bundle manifest is missing: {sums}")
    checked = subprocess.run(
        ["sha256sum", "-c", "--quiet", str(sums)],
        cwd=FROZEN_BUNDLE, check=False, capture_output=True, text=True,
    )
    if checked.returncode != 0:
        raise SystemExit("frozen bundle SHA256SUMS validation failed: " + checked.stderr[-2000:])
    plan = json.loads((FROZEN_BUNDLE / "PLAN.json").read_text())
    commands = json.loads((FROZEN_BUNDLE / "COMMANDS.json").read_text())
    argv = commands.get("actual_argv") or commands.get("argv")
    if not isinstance(argv, list):
        raise ValueError("frozen COMMANDS.json has no argv")
    required = {
        "--context-size": "262144",
        "--output-limit": "32768",
        "--concurrency": "15",
        "--max-unmodified-solver-steps": "6",
        "--no-write-rescue-timeout": "inf",
        "--no-write-rescue-variant": "xhigh",
        "--no-write-rescue-max-steps": "0",
        "--rlm-compaction-policy": "qwen27_nonthinking_matched",
    }
    for flag, value in required.items():
        if flag not in argv or argv[argv.index(flag) + 1] != value:
            raise ValueError(f"frozen argv lost required {flag}={value}")
    for flag in (
        "--single-code-only", "--airv-mode", "--prompt-only-test-inputs",
        "--autonomous-artifact-contract", "--detailed-training-feedback",
        "--disable-runtime-recovery", "--disable-direct-candidates",
        "--rlm-training-context", "--no-task-timeout", "--stop-on-training-pass",
        "--solver-tool-first", "--no-write-rescue-disable-thinking",
    ):
        if flag not in argv:
            raise ValueError(f"frozen argv lost required flag {flag}")
    panel_raw = (FROZEN_BUNDLE / "challenges.json").read_bytes()
    _, panel = read_label_free_panel(FROZEN_BUNDLE / "challenges.json")
    base = load_module(DIAGNOSTIC_PATH, "_kaggle_l4_diag_for_first_candidate_v2")
    base.BUNDLE_ROOT = FROZEN_BUNDLE
    frozen_archive = base.bundle_archive()
    bundle_archive, patch_report = _patched_bundle_archive(frozen_archive)
    return bundle_archive, plan, commands, patch_report


def runner_command_source() -> str:
    return r'''
def runner_command(panel, baseline, output_dir, ids, concurrency, budget):
    bundle = Path(STATE["bundle"]["path"])
    output_dir.mkdir(parents=True, exist_ok=True)
    return [
        sys.executable, "-u", str(bundle / "scripts/run_nvarc_opencode_fallback.py"),
        "--single-code-only", "--airv-mode", "single", "--prompt-only-test-inputs",
        "--board-encoding", "digits", "--context-size", "262144",
        "--output-limit", "32768", "--opencode-variant", "xhigh",
        "--autonomous-artifact-contract", "--detailed-training-feedback",
        "--concurrency", str(concurrency), "--deadline-seconds", "0",
        "--final-buffer-seconds", "0", "--challenges", str(panel),
        "--nvarc-submission", str(baseline),
        "--output", str(output_dir / "submission.json"),
        "--records-output", str(output_dir / "records.json"),
        "--scratch-root", str(output_dir / "scratch"),
        "--base-url", f"http://127.0.0.1:{SERVER_PORT}",
        "--model-id", MODEL_ID,
        "--opencode-bin", STATE["runtime"]["binaries"]["opencode"],
        "--bwrap-bin", STATE["runtime"]["binaries"]["bwrap"],
        "--opencode-sandbox", "--sandbox-network-mode", "proot",
        "--proot-rlm-bridge", "--proot-bin", STATE["runtime"]["binaries"]["proot"],
        "--sandbox-python-bin", sys.executable, "--proot-allow-bash",
        "--rlm-training-context", "--disable-runtime-recovery",
        "--disable-direct-candidates", "--no-task-timeout",
        "--stop-on-training-pass", "--solver-tool-first",
        "--max-unmodified-solver-steps", "6",
        "--no-write-rescue-timeout", "inf",
        "--no-write-rescue-variant", "xhigh",
        "--no-write-rescue-max-steps", "0",
        "--no-write-rescue-disable-thinking",
        "--rlm-compaction-policy", "qwen27_nonthinking_matched",
    ]
'''


def validate_runner_contract(commands: dict) -> dict:
    """Compare exported command behavior to frozen COMMANDS after path mapping."""
    frozen = commands.get("actual_argv") or commands.get("argv")
    if not isinstance(frozen, list):
        raise ValueError("frozen command argv is not a list")

    def option_map(argv: list[str]) -> dict[str, object]:
        result: dict[str, object] = {}
        i = 0
        while i < len(argv):
            item = argv[i]
            if not isinstance(item, str) or not item.startswith("--"):
                i += 1
                continue
            if i + 1 < len(argv) and isinstance(argv[i + 1], str) and not argv[i + 1].startswith("--"):
                result[item] = argv[i + 1]
                i += 2
            else:
                result[item] = True
                i += 1
        return result

    with tempfile.TemporaryDirectory(prefix="arc2026_first_candidate_argv_") as tmp:
        namespace = {
            "Path": Path,
            "STATE": {
                "bundle": {"path": "/normalized/bundle"},
                "runtime": {"binaries": {
                    "opencode": "/normalized/opencode",
                    "bwrap": "/normalized/bwrap",
                    "proot": "/normalized/proot",
                }},
            },
            "SERVER_PORT": 8042,
            "MODEL_ID": "qwen38-nvfp4",
            "sys": SimpleNamespace(executable="/normalized/python"),
        }
        exec(runner_command_source(), namespace)
        exported = namespace["runner_command"](
            Path("/normalized/panel.json"), Path("/normalized/empty_baseline.json"),
            Path(tmp) / "public_random15", PUBLIC_IDS, 15, 1200,
        )
    frozen_map = option_map(frozen)
    exported_map = option_map(exported)
    path_or_endpoint_flags = {
        "--challenges", "--nvarc-submission", "--output", "--records-output",
        "--scratch-root", "--base-url", "--model-id", "--opencode-bin",
        "--bwrap-bin", "--proot-bin", "--sandbox-python-bin",
        "--sandbox-network-mode",
    }
    preserved = {}
    for flag, value in frozen_map.items():
        if flag in path_or_endpoint_flags:
            continue
        if exported_map.get(flag) != value:
            raise ValueError(
                f"frozen solver argv drifted for {flag}: {value!r} -> {exported_map.get(flag)!r}"
            )
        preserved[flag] = value
    expected_adaptations = {
        "--sandbox-network-mode": "proot",
        "--proot-rlm-bridge": True,
        "--proot-allow-bash": True,
    }
    for flag, value in expected_adaptations.items():
        if exported_map.get(flag) != value:
            raise ValueError(f"expected Kaggle PRoot adaptation missing: {flag}={value!r}")
    return {
        "frozen_behavior_flags_preserved": True,
        "preserved_flag_count": len(preserved),
        "path_runtime_flags_normalized": sorted(path_or_endpoint_flags),
        "expected_adaptations": expected_adaptations,
        "exported_base_url": exported_map["--base-url"],
        "exported_model_id": exported_map["--model-id"],
        "exported_concurrency": exported_map["--concurrency"],
    }


def proot_bridge_cpu_probe_source() -> str:
    return r'''
def proot_bridge_cpu_probe(bundle):
    """Exercise the real PRoot child -> TCP bridge -> Unix relay path before GPU startup."""
    import http.server
    from src.modules.landlock_rlm_relay_20260908 import LandlockRLMRelayBridge
    from src.modules.opencode_arc_runner import (
        LocalModelRelay,
        build_proot_sandbox_command,
        proot_launcher_env,
    )

    class _FakeModel(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(length)
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            body = b'{"bridge_probe":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            return

    fake = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeModel)
    fake_thread = threading.Thread(target=fake.serve_forever, daemon=True)
    fake_thread.start()
    scratch = WORK / "proot_bridge_cpu_probe"
    scratch.mkdir(parents=True, exist_ok=True)
    budget_path = scratch / "rlm_call_budget"
    budget_path.write_text("0\n")
    source = (
        "import urllib.request\n"
        "request=urllib.request.Request(\n"
        "    'http://127.0.0.1:%d/v1/arc-rlm/chat/completions',\n"
        "    data=b'{}', headers={'Content-Type':'application/json'}, method='POST')\n"
        "with urllib.request.urlopen(request, timeout=10) as response:\n"
        "    body=response.read()\n"
        "assert b'\\\"bridge_probe\\\":true' in body, body\n"
        "print('PROOT_RLM_BRIDGE_CPU_SMOKE=true')\n"
    ) % 0
    result = {}
    try:
        with LocalModelRelay(
            "http://127.0.0.1:%d" % fake.server_port,
            rlm_budget_path=budget_path,
            rlm_deadline_unix=time.time() + 60,
        ) as relay:
            with LandlockRLMRelayBridge(relay.socket_path) as bridge:
                child_source = source.replace(
                    "127.0.0.1:0",
                    "127.0.0.1:%d" % bridge.port,
                )
                command = build_proot_sandbox_command(
                    scratch_dir=scratch,
                    command=["/opt/arc-python/bin/python3", "-I", "-c", child_source],
                    proot_bin=STATE["runtime"]["binaries"]["proot"],
                    trusted_python_bin=sys.executable,
                )
                completed = subprocess.run(
                    command,
                    cwd=scratch,
                    env=proot_launcher_env(),
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                result = {
                    "returncode": completed.returncode,
                    "stdout": completed.stdout,
                    "stderr": completed.stderr,
                    "command": command,
                    "bridge_port": bridge.port,
                    "rlm_budget_value": budget_path.read_text().strip(),
                    "network_policy": "outer-offline-loopback-only",
                    "query_labels_deployed": False,
                }
    finally:
        fake.shutdown()
        fake.server_close()
        fake_thread.join(timeout=5)
    write_json("PROOT_RLM_BRIDGE_CPU_PROBE.json", result)
    if result.get("returncode") != 0 or "PROOT_RLM_BRIDGE_CPU_SMOKE=true" not in result.get("stdout", ""):
        raise RuntimeError("PRoot RLM bridge CPU probe failed: " + result.get("stderr", "")[-2000:])
    STATE.setdefault("sandbox", {})["proot_rlm_bridge_cpu_probe"] = {
        "passed": True,
        "returncode": result["returncode"],
        "rlm_budget_value": result["rlm_budget_value"],
        "network_policy": result["network_policy"],
        "query_labels_deployed": False,
    }
'''



def workspace_admission_cpu_probe_source() -> str:
    """Return an evaluator-faithful synthetic workspace admission probe."""
    return r'''
def workspace_admission_cpu_probe(bundle):
    """Run the real evaluator setup through policy/config admission, no model call."""
    import importlib.util as _importlib_util
    import json as _json
    import shutil as _shutil
    from types import SimpleNamespace as _SimpleNamespace

    bundle = Path(bundle).resolve()
    evaluator_path = bundle / "scripts/eval_opencode_precommit_reconcile_arc2.py"
    if not evaluator_path.is_file():
        raise RuntimeError("frozen evaluator is missing for workspace admission")
    for _path in (str(bundle), str(bundle / "scripts")):
        if _path not in sys.path:
            sys.path.insert(0, _path)
    _spec = _importlib_util.spec_from_file_location(
        "_kaggle_workspace_admission_evaluator", evaluator_path
    )
    if _spec is None or _spec.loader is None:
        raise RuntimeError("cannot load frozen evaluator for workspace admission")
    _evaluator = _importlib_util.module_from_spec(_spec)
    _spec.loader.exec_module(_evaluator)
    from src.modules import opencode_arc_runner as _harness
    from qwen38_compaction_routing import apply_compaction_thinking_only_policy

    _task = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[3]]}],
    }
    _scratch = WORK / "workspace_admission_cpu"
    _shutil.rmtree(_scratch, ignore_errors=True)
    _harness.seed_task_code_workspace(
        _task,
        _scratch,
        base_url=f"http://127.0.0.1:{SERVER_PORT}",
        model_id=MODEL_ID,
        include_test_inputs=False,
        board_encoding="digits",
    )
    _seed_audit = _evaluator.audit_seeded_workspace(
        _task, _scratch, prompt_only_test_inputs=True
    )
    _evaluator.set_workspace_phase(
        _scratch,
        bash_allowed=True,
        edit_allowed=True,
        read_allowed=True,
        context_size=262144,
        output_limit=32768,
        model_id=MODEL_ID,
    )
    _config_path = _scratch / "opencode.json"
    _config = _json.loads(_config_path.read_text(encoding="utf-8"))
    _config = apply_compaction_thinking_only_policy(
        _config, provider_id="llama.cpp", served_model_id="qwen38-nvfp4"
    )
    # The frozen evaluator relies on OpenCode's implicit build-agent default
    # for this minimal seeded config. Materialize that effective default so
    # the same alias binding is checked explicitly before startup.
    _config.setdefault("agent", {}).setdefault(
        "build",
        {
            "model": "llama.cpp/qwen38-nvfp4",
            "variant": "xhigh",
            "options": {
                "reasoningEffort": "xhigh",
                "max_tokens": 32768,
                "chat_template_kwargs": {"enable_thinking": True},
            },
        },
    )
    _config_path.write_text(_json.dumps(_config, indent=2) + "\n", encoding="utf-8")
    def _validate_matched_config(config):
        _provider = (config.get("provider") or {}).get("llama.cpp") or {}
        _models = _provider.get("models") or {}
        _agents = config.get("agent") or {}
        _build = _agents.get("build") or {}
        _compact = _agents.get("compaction") or {}
        _compact_options = _compact.get("options") or {}
        if config.get("model") != "llama.cpp/qwen38-nvfp4":
            raise RuntimeError("effective root alias is not qwen38-nvfp4")
        if (_models.get("qwen38-nvfp4") or {}).get("id", "qwen38-nvfp4") != "qwen38-nvfp4":
            raise RuntimeError("root provider alias is not bound to qwen38-nvfp4")
        if (_models.get("qwen38-nvfp4-compact") or {}).get("id") != "qwen38-nvfp4":
            raise RuntimeError("compaction provider alias is not bound to qwen38-nvfp4")
        if _build.get("model") != "llama.cpp/qwen38-nvfp4":
            raise RuntimeError("build agent is not bound to the canonical root alias")
        if _compact.get("model") != "llama.cpp/qwen38-nvfp4-compact":
            raise RuntimeError("compaction agent is not bound to the canonical compact alias")
        if _compact_options.get("chat_template_kwargs", {}).get("enable_thinking") is not False:
            raise RuntimeError("compaction agent lacks explicit non-thinking setting")
        if any(key in _compact_options for key in ("max_tokens", "reasoningEffort", "reasoning_effort")):
            raise RuntimeError("matched compaction agent acquired a stale output/reasoning override")

    _validate_matched_config(_config)
    _args = _SimpleNamespace(
        autonomous_artifact_contract=False,
        early_runnable_hypothesis=False,
        opencode_sandbox=True,
        sandbox_network_mode="proot",
        proot_allow_bash=True,
        proot_native_tools_verified=False,
    )
    _fixture = _evaluator.create_agent_stage_host_fixture(_scratch, _args)
    _config = _json.loads(_config_path.read_text(encoding="utf-8"))
    _validate_matched_config(_config)
    _root_ref = _config.get("model")
    _compact_ref = (_config.get("agent") or {}).get("compaction", {}).get("model")
    _models = ((_config.get("provider") or {}).get("llama.cpp") or {}).get("models") or {}
    _permission = _config.get("permission") or {}
    if _root_ref != "llama.cpp/qwen38-nvfp4":
        raise RuntimeError(f"workspace root model identity drifted: {_root_ref!r}")
    if _compact_ref != "llama.cpp/qwen38-nvfp4-compact":
        raise RuntimeError(f"workspace compaction route drifted: {_compact_ref!r}")
    if (_models.get("qwen38-nvfp4") or {}).get("id", "qwen38-nvfp4") != "qwen38-nvfp4":
        raise RuntimeError("workspace root provider model is not bound to qwen38-nvfp4")
    if (_models.get("qwen38-nvfp4-compact") or {}).get("id") != "qwen38-nvfp4":
        raise RuntimeError("workspace compact provider model is not bound to qwen38-nvfp4")
    result = {
        "schema": "opencode-kaggle-workspace-admission-cpu-v1",
        "passed": True,
        "model_id": MODEL_ID,
        "served_model_id": "qwen38-nvfp4",
        "synthetic_task": {"train_pairs": 1, "test_inputs": 1},
        "seed_audit": _seed_audit,
        "workspace_policy": {
            "sandbox_network_mode": "proot",
            "bash": _permission.get("bash"),
            "edit": _permission.get("edit"),
            "read": _permission.get("read"),
            "external_directory": _permission.get("external_directory"),
            "webfetch": _permission.get("webfetch"),
            "websearch": _permission.get("websearch"),
        },
        "root_model_ref": _root_ref,
        "compaction_model_ref": _compact_ref,
        "provider_model_ids": {
            "qwen38-nvfp4": (_models.get("qwen38-nvfp4") or {}).get("id", "qwen38-nvfp4"),
            "qwen38-nvfp4-compact": (_models.get("qwen38-nvfp4-compact") or {}).get("id"),
        },
        "host_fixture": {
            "protected_files": _fixture.get("protected_files", []),
            "sha256": _fixture.get("sha256", {}),
        },
        "model_started": False,
        "query_labels_available": False,
    }
    write_json("WORKSPACE_ADMISSION_CPU.json", result)
    return result
'''


def fixed_main_source() -> str:
    return r'''
def _classify_all_worker_infrastructure_failure(phase_dir, challenges):
    """Classify a zero-return runner with all workers failing before delivery."""
    records_path = Path(phase_dir) / "records.json"
    expected_queries = sum(len(task.get("test", [])) for task in challenges.values())
    result = {
        "expected_query_count": expected_queries,
        "records_path": str(records_path),
        "records_read": False,
        "all_workers_infrastructure_failed": False,
        "reason": "not_checked",
    }
    if not records_path.is_file():
        result["reason"] = "records_missing"
        return result
    try:
        payload = json.loads(records_path.read_text())
        rows = payload.get("records", [])
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, AttributeError, TypeError) as exc:
        result["reason"] = f"records_unreadable:{type(exc).__name__}"
        return result
    if not isinstance(rows, list):
        result["reason"] = "records_not_a_list"
        return result
    result["records_read"] = True
    result["record_count"] = len(rows)
    errors = [str(row.get("error") or "") for row in rows if isinstance(row, dict)]
    result["error_count"] = len([error for error in errors if error])
    result["error_types"] = sorted({error.split(":", 1)[0] for error in errors if error})[:20]
    infra_markers = (
        "RoutingIdentityError",
        "ConnectionRefusedError",
        "ConnectionResetError",
        "model alias",
        "served model",
        "provider",
        "vLLM",
        "infrastructure",
    )
    all_rows_are_pre_delivery_failures = bool(rows) and len(rows) == expected_queries and all(
        isinstance(row, dict)
        and bool(row.get("error"))
        and not bool(row.get("source_written"))
        and not bool((row.get("audit") or {}).get("protocol_clean"))
        for row in rows
    )
    marker_match = all(any(marker in error for marker in infra_markers) for error in errors)
    if all_rows_are_pre_delivery_failures and marker_match:
        result["all_workers_infrastructure_failed"] = True
        result["reason"] = "all_query_workers_failed_before_source_delivery"
    else:
        result["reason"] = "mixed_or_model_quality_failure"
    return result


def _fixed_public_context(challenge_path, challenges):
    global PUBLIC_SCORE_CONTEXT
    score_dir = WORK / "score_observations"
    score_dir.mkdir(parents=True, exist_ok=True)
    panel_raw = json.dumps(challenges, sort_keys=True, separators=(",", ":"),
                            ensure_ascii=False).encode() + b"\n"
    panel_copy = _immutable_write_bytes(
        score_dir / "public_evaluation_challenges.json", panel_raw,
    )
    solution_path = Path(
        "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/"
        "arc-agi_evaluation_solutions.json"
    )
    if not solution_path.is_file():
        STATE["public_scorer"] = {
            "available": False, "mode": "visible_evaluation",
            "reason": "matching public solution attachment is absent",
            "workspace": str(score_dir),
            "generation_query_labels_read": False,
            "public_scorer_query_labels_read": False,
            "solver_query_labels_available": False,
        }
        PUBLIC_SCORE_CONTEXT = None
        return
    PUBLIC_SCORE_CONTEXT = {
        "mode": "visible_evaluation",
        "panel_path": str(panel_copy),
        "solutions_path": str(solution_path),
        "panel_sha256": hashlib.sha256(panel_raw).hexdigest(),
        "solutions_sha256": None,
        "directory": str(score_dir),
    }
    STATE["public_scorer"] = {
        "available": True, "mode": "visible_evaluation",
        "workspace": str(score_dir),
        "workspace_scope": "outside all PRoot solver scratch directories",
        "panel_sha256": PUBLIC_SCORE_CONTEXT["panel_sha256"],
        "solutions_path_scope": "read only by isolated scorer child",
        "solutions_sha256": None,
        "generation_query_labels_read": False,
        "public_scorer_query_labels_read": False,
        "solver_query_labels_available": False,
        "score_curve": str(score_dir / "score_curve.json"),
    }


def _write_embedded_proot_probe():
    helper_raw = gzip.decompress(
        base64.b64decode(META["proot_probe_source_b64"])
    )
    helper = WORK / "probe_opencode_proot_native_tools.py"
    helper.write_bytes(helper_raw)
    observed = digest(helper)
    if observed != META["proot_probe_source_sha256"]:
        raise RuntimeError("embedded PRoot probe helper hash mismatch")
    sys.path.insert(0, str(WORK))
    STATE["proot_probe_helper"] = {
        "path": str(helper), "sha256": observed, "source_scope": "model-free runtime probe",
    }
    write_json("PROOT_PROBE_HELPER.json", STATE["proot_probe_helper"])


def main():
    global PUBLIC_SCORE_CONTEXT
    try:
        rerun = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower()
        if rerun in {"1", "true", "yes", "on"}:
            raise RuntimeError("public feasibility artifact refuses hidden competition reruns")
        if rerun not in {"", "0", "false", "no", "off"}:
            raise RuntimeError("unknown KAGGLE_IS_COMPETITION_RERUN value")
        public_raw = gzip.decompress(base64.b64decode(CONSTANTS["PUBLIC_B64"]))
        public_path = WORK / "arc-agi_evaluation_challenges.json"
        public_path.write_bytes(public_raw)
        challenges = _load_challenges(public_path)
        ids = list(META["public_task_ids"])
        if list(challenges) != ids or len(ids) != 15:
            raise RuntimeError("embedded public random15 panel does not match frozen IDs")
        ordered_path = WORK / "ordered_challenges.json"
        ordered_path.write_bytes(public_raw)
        if digest(ordered_path) != digest(public_path):
            raise RuntimeError("active runner challenge bytes drifted from the frozen public panel")
        STATE["competition"] = {
            "mode": "visible_evaluation",
            "path": str(public_path),
            "sha256": digest(public_path),
            "task_count": len(challenges),
            "selected_task_ids": ids,
            "selection": "frozen public random15 panel; seed 20260910",
            "task_order_seed": 20260910,
            "ordered_challenges_sha256": digest(ordered_path),
            "query_labels_read": False,
            "generation_query_labels_read": False,
            "public_scorer_query_labels_read": False,
        }
        STATE["training_task_ids"] = []
        STATE["public_task_ids"] = ids
        _fixed_public_context(public_path, challenges)
        _atomic_submission(_empty_submission(challenges), challenges)
        write_json("COMPETITION_INPUT.json", STATE["competition"])
        enforce_four_l4()
        bundle = unpack_embedded_bundle()
        # Exercise the real evaluator's synthetic task workspace, policy
        # hardening, and model-alias admission before any GPU/model process.
        workspace_admission_cpu_probe(bundle)
        baseline = bundle / "empty_baseline.json"
        if not baseline.is_file():
            raise FileNotFoundError("frozen bundle empty_baseline.json is missing")
        if digest(baseline) != META["empty_baseline_sha256"]:
            raise RuntimeError("frozen empty_baseline.json hash mismatch")
        prepare_runtime()
        _write_embedded_proot_probe()
        proot_cpu_probe(bundle)
        proot_bridge_cpu_probe(bundle)
        model_root, site, runtime = prepare_assets()
        phase_deadline = STARTED + MAX_SECONDS - ARCHIVE_RESERVE
        start_server(model_root, site, runtime, phase_deadline)
        model_admission_request()
        budget = max(1, int(phase_deadline - now()))
        phase, phase_dir = run_runner(
            "public_random15", ordered_path, baseline, ids, 15, budget, challenges,
        )
        phase["infrastructure_classification"] = _classify_all_worker_infrastructure_failure(
            phase_dir, challenges
        )
        if phase["infrastructure_classification"]["all_workers_infrastructure_failed"]:
            phase["outcome_class"] = "infrastructure_failed_all_workers"
            STATE["status"] = "infrastructure_failed"
            STATE["infrastructure_failure"] = phase["infrastructure_classification"]
            write_json("PUBLIC_RANDOM15_PHASE.json", phase)
        STATE["phases"]["public_random15"]["prediction_bank"] = {
            "submission": str(phase_dir / "submission.json"),
            "records": str(phase_dir / "records.json"),
            "raw_runner_log": str(phase_dir / "runner.log"),
            "partial_predictions_preserved": True,
        }
        if STATE.get("status") == "infrastructure_failed":
            pass
        elif phase.get("outcome_class") == "budget_censored":
            STATE["status"] = "public_phase_budget_censored"
        elif phase.get("returncode") == 0:
            STATE["status"] = "public_predictions_banked"
        else:
            STATE["status"] = "public_phase_failed"
    except BaseException as exc:
        STATE["status"] = "budget_censored" if STATE.get("watchdog_fired") else "error"
        STATE["error"] = f"{type(exc).__name__}: {exc}"
        write_json("ERROR.json", STATE)
    finally:
        archive_and_finish()
        print(json.dumps(STATE, indent=2, sort_keys=True))
        print("ARC_KAGGLE_FIRST_CANDIDATE_FEASIBILITY_COMPLETE=true")
'''


def build_source(base, dynamic_module, bundle_raw: bytes, panel_raw: bytes, metadata: dict) -> str:
    empty_training = b"{}\n"
    source = base.source_cell(
        compressed_b64(empty_training), compressed_b64(panel_raw),
        compressed_b64(bundle_raw), metadata,
    )
    old_clock = "MAX_SECONDS = 6000.0\nTRAIN_SECONDS = 1800.0\nARCHIVE_RESERVE = 180.0"
    new_clock = (
        '_RERUN_ENV = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower()\n'
        'if _RERUN_ENV not in {"", "0", "false", "no", "off"}:\n'
        '    if _RERUN_ENV in {"1", "true", "yes", "on"}:\n'
        '        raise RuntimeError("public feasibility artifact refuses hidden reruns")\n'
        '    raise RuntimeError("unknown KAGGLE_IS_COMPETITION_RERUN value")\n'
        'HIDDEN_RERUN = False\n'
        'MAX_SECONDS = float(META["visible_max_seconds"])\n'
        'TRAIN_SECONDS = 0.0\n'
        'ARCHIVE_RESERVE = float(META["archive_reserve_seconds"])'
    )
    if old_clock not in source:
        raise RuntimeError("diagnostic source clock marker changed")
    source = source.replace(old_clock, new_clock, 1)
    # Keep the inherited diagnostic helpers available for provenance, but make
    # the active fixed-panel path unambiguous.  The dynamic runtime below owns
    # the only names used by its run loop.
    source = source.replace("\ndef runner_command(", "\ndef legacy_runner_command(", 1)
    source = source.replace("\ndef run_runner(", "\ndef legacy_run_runner(", 1)
    main_start = source.index("def main():")
    dynamic = dynamic_module.DYNAMIC_RUNTIME.replace(
        "__PUBLIC_SCORE_WORKER_SOURCE__",
        repr((ROOT / "scripts/score_opencode_public_live.py").read_text(encoding="utf-8")),
    )
    dynamic_main_start = dynamic.index("def main():")
    dynamic_prefix = (
        runner_command_source() + "\n"
        + proot_bridge_cpu_probe_source() + "\n"
        + workspace_admission_cpu_probe_source() + "\n"
        + dynamic[:dynamic_main_start]
    )
    source = source[:main_start] + dynamic_prefix + fixed_main_source() + "\nmain()\n"
    # The frozen bundle's routing policy is pinned to the served model ID.
    # v2 used a notebook-local alias here, which passed server startup but
    # failed when the evaluator applied its compaction policy.  Keep the
    # notebook server and every task workspace on the canonical ID.
    source = source.replace(
        'MODEL_ID = "qwen38-l4-tp4-context262144-v2"',
        'MODEL_ID = "qwen38-nvfp4"',
    )
    if "qwen38-l4-tp4-context262144-v2" in source:
        raise RuntimeError("stale v2 model alias remains in generated notebook")
    source = source.replace(
        'env["ARC_OPENCODE_SAMPLING_SEED"] = "20260909"',
        'env["ARC_OPENCODE_SAMPLING_SEED"] = "20260910"',
    )
    if 'env["ARC_OPENCODE_SAMPLING_SEED"] = "20260910"' not in source:
        raise RuntimeError("sampling seed patch did not apply")
    return source


def notebook(source: str, metadata: dict) -> dict:
    return {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Public-only Qwen3.8 NVFP4 first-candidate feasibility on four L4s\n",
                    "\n",
                    "This private diagnostic stages the frozen first-candidate -> thinking-repair solver (v3 model-identity admission) for the fixed seed-20260910 random15 panel. Model startup, PRoot admission, and public generation share one 1,800-second clock; partial prediction checkpoints and records are preserved when the clock censors completion. The solver receives prompt-only test inputs and no query labels. Any public score is produced only by an isolated host-side child from immutable checkpoints. This notebook is a separate diagnostic artifact and does not modify or represent pending submission 56135363.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": source.splitlines(keepends=True),
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "arc2026_standalone": metadata,
            "kaggle": {
                "accelerator": "nvidiaL4",
                "dataSources": [
                    {"source": MODEL_DATASET, "datasetId": 0},
                    {"source": WHEEL_DATASET, "datasetId": 1},
                    {"source": RUNTIME_DATASET, "datasetId": 2},
                ],
                "dockerImagePinnings": [
                    "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
                ],
                "isGpuEnabled": True,
                "isInternetEnabled": False,
                "kernelRunTimeout": 1800,
                "language": "python",
                "sourceType": "notebook",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--receipt", type=Path, default=RECEIPT)
    args = parser.parse_args()

    panel_raw, panel = read_label_free_panel(FROZEN_BUNDLE / "challenges.json")
    bundle_raw, plan, commands, bridge_patch = validate_frozen_bundle()
    argv_validation = validate_runner_contract(commands)
    helper_raw = PROOT_PROBE_SOURCE.read_bytes()
    helper_sha = sha256_bytes(helper_raw)
    base = load_module(DIAGNOSTIC_PATH, "_kaggle_l4_diag_first_candidate_v2_main")
    dynamic = load_module(SUBMISSION_PATH, "_kaggle_l4_submission_runtime_v2")

    metadata = {
        "run_id": RUN_ID,
        "private_kernel_slug": PRIVATE_KERNEL_SLUG,
        "artifact_scope": "private public-only Kaggle feasibility staging; not pushed",
        "export_invocation": (
            'PATH="$PWD/.venv/bin:$PATH" .venv/bin/python '
            'scripts/push_kaggle_kernel.py '
            '--source notebooks/arc2026-opencode-qwen38-l4x4-first-candidate-thinking-repair-feasibility-v3-20260910.ipynb '
            '--kernel-id jcole75/opencode-first-candidate-l4-feasibility '
            '--title "OpenCode First Candidate L4 Feasibility" '
            '--competition-source arc-prize-2026-arc-agi-2 '
            '--dataset-source jcole75/qwen38-27b-nvfp4-hf-snapshot '
            '--dataset-source jcole75/qwen38-vllm0271-cu130-packs-20260822bm '
            '--dataset-source jcole75/arc2026-qwen38-opencode-runtime '
            '--machine-shape NvidiaL4 --accelerator NvidiaL4 '
            '--no-default-datasets --no-default-models --offline --timeout 1800 '
            '--min-remaining-gpu-hours 2.1'
        ),
        "solver_arm": "frozen first-candidate -> thinking repair",
        "sampling_seed": SEED,
        "panel": "fixed public random15",
        "public_task_ids": PUBLIC_IDS,
        "training_task_ids": [],
        "public_panel_sha256": sha256_bytes(panel_raw),
        "training_panel_sha256": sha256_bytes(b"{}\n"),
        "bundle_archive_sha256": sha256_bytes(bundle_raw),
        "bundle_plan_sha256": sha256_file(FROZEN_BUNDLE / "PLAN.json"),
        "bundle_commands_sha256": sha256_file(FROZEN_BUNDLE / "COMMANDS.json"),
        "bundle_manifest_sha256": sha256_file(FROZEN_BUNDLE / "SHA256SUMS"),
        "bridge_patch": bridge_patch,
        "bundle_source_runner_sha256": commands.get("source_runner_sha256"),
        "bundle_run_id": plan.get("run_id"),
        "empty_baseline_sha256": sha256_file(FROZEN_BUNDLE / "empty_baseline.json"),
        "argv_validation": argv_validation,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "embedded_payload_contains_query_labels": False,
        "solver_query_labels_available": False,
        "public_scoring": "host-only isolated child; labels never enter solver",
        "partial_prediction_policy": "immutable hash-bound checkpoints and full-shape atomic submission",
        "visible_max_seconds": 1800.0,
        "provider_timeout_seconds": 1800,
        "kernel_run_timeout_seconds": 1800,
        "archive_reserve_seconds": 180.0,
        "startup_inclusive": True,
        "outer_clock_scope": "model startup, PRoot admission, solver, checkpointing, cleanup",
        "workspace_admission": {
            "cpu_probe": "real frozen evaluator synthetic task through seed, workspace policy, compaction routing, and host fixture setup",
            "runs_before_model_startup": True,
            "model_id": "qwen38-nvfp4",
            "query_labels_available": False,
        },
        "frozen_source_budget_seconds": plan.get("external_budget_seconds"),
        "matched_frozen_cutoff_enforced": False,
        "feasibility_runtime_note": "outer public cap is 1800 seconds; frozen runner deadline remains disabled",
        "context_size": 262144,
        "output_limit": 32768,
        "concurrency": 15,
        "max_unmodified_solver_steps": 6,
        "no_write_rescue_timeout": "inf",
        "no_write_rescue_max_steps": 0,
        "no_write_rescue_disable_thinking": True,
        "rlm_compaction_policy": "qwen27_nonthinking_matched",
        "sandbox_protocol": "hardened-proot-offline-loopback-rlm-bridge-v2",
        "proot_probe_source_sha256": helper_sha,
        "proot_probe_source_b64": compressed_b64(helper_raw),
        "model_dataset": MODEL_DATASET,
        "wheel_dataset": WHEEL_DATASET,
        "runtime_dataset": RUNTIME_DATASET,
        "model_config_sha256": MODEL_CONFIG_SHA256,
        "wheel_manifest_sha256": WHEEL_MANIFEST_SHA256,
        "server_protocol": {
            "model_id": "qwen38-nvfp4",
            "port": 8042,
            "tensor_parallel_size": 4,
            "server_max_model_len": 262144,
            "max_num_seqs": 15,
            "max_num_batched_tokens": 8192,
            "kv_cache_memory_bytes": 8589934592,
            "speculative_config": {"method": "mtp", "num_speculative_tokens": 2},
        },
    }
    source = build_source(base, dynamic, bundle_raw, panel_raw, metadata)
    sentinel = "__QUERY_LABEL_SENTINEL_20260910__"
    if sentinel in source or sentinel in json.dumps(panel):
        raise RuntimeError("source purity sentinel unexpectedly present")
    if "arc-agi_evaluation_solutions.json" not in source:
        raise RuntimeError("host-side public scoring path is missing")
    if "WORKSPACE_ADMISSION_CPU.json" not in source:
        raise RuntimeError("CPU workspace admission receipt is missing")
    if "infrastructure_failed_all_workers" not in source:
        raise RuntimeError("all-worker infrastructure classification is missing")
    compile(source, str(args.output), "exec")
    notebook_payload = notebook(source, metadata)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(notebook_payload, indent=1) + "\n")
    receipt = {
        "schema": "opencode-kaggle-feasibility-staging-v1",
        "run_id": RUN_ID,
        "artifact_scope": metadata["artifact_scope"],
        "private_kernel_slug": PRIVATE_KERNEL_SLUG,
        "notebook": str(args.output),
        "notebook_sha256": sha256_file(args.output),
        "notebook_bytes": args.output.stat().st_size,
        "bundle_root": str(FROZEN_BUNDLE),
        "bundle_archive_sha256": metadata["bundle_archive_sha256"],
        "bundle_plan_sha256": metadata["bundle_plan_sha256"],
        "bundle_commands_sha256": metadata["bundle_commands_sha256"],
        "bundle_manifest_sha256": metadata["bundle_manifest_sha256"],
        "bridge_patch": bridge_patch,
        "workspace_admission": metadata["workspace_admission"],
        "served_model_id": metadata["server_protocol"]["model_id"],
        "all_worker_infrastructure_failure_classification": "records with every expected query failing before source delivery are infrastructure_failed even when runner returncode is zero",
        "empty_baseline_sha256": metadata["empty_baseline_sha256"],
        "public_panel_sha256": metadata["public_panel_sha256"],
        "proot_probe_source_sha256": helper_sha,
        "public_task_ids": PUBLIC_IDS,
        "accelerator": "nvidiaL4",
        "gpu_count": 4,
        "max_seconds": 1800.0,
        "provider_timeout_seconds": 1800,
        "kernel_run_timeout_seconds": 1800,
        "startup_inclusive": True,
        "archive_reserve_seconds": 180.0,
        "pending_submission_reference": 56135363,
        "pending_submission_modified": False,
        "kaggle_push_performed": False,
        "kaggle_execution_performed": False,
        "vast_execution_performed": False,
        "export_invocation": metadata["export_invocation"],
        "argv_validation": argv_validation,
        "source_purity": {
            "query_labels_deployed": False,
            "query_outputs_available": False,
            "distinctive_sentinel_absent": True,
            "host_scoring_isolated": True,
        },
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
