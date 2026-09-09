#!/usr/bin/env python3
"""Prepare a small, label-safe v25 Vast smoke bundle.

The bundle is assembled from the generated v25 notebook's embedded runtime,
not from a broad repository copy.  It contains the pinned challenge inputs,
the empty NVARC baseline, frozen local OpenCode/bwrap binaries, and the pinned
llama.cpp source archive.  The 18 GB model is deliberately absent; the remote
runner downloads and verifies it directly from the pinned Hugging Face commit.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / (
    "notebooks/arc2026-opencode-qwen38-l4x4-standalone-"
    "v25-execution-fix-kaggle.ipynb"
)
DEFAULT_OUTPUT = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "opencode-qwen38-v25-execution-fix-vast-bundle-20260907"
)
CHALLENGES = ROOT / (
    "dist/kaggle-datasets/arc2-holdout30-drm-test/"
    "arc-agi-2_evaluation_holdout30_challenges.json"
)
EMPTY_SUBMISSION = ROOT / "eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json"
OPENCODE = Path.home() / ".opencode/bin/opencode"
BWRAP = Path("/usr/bin/bwrap")
RUN_SCRIPT = ROOT / "scripts/run_vast_qwen38_v25_execution_fix_l4x4_20260907.sh"
PROMPT_ONLY_PATCHER = ROOT / "scripts/patch_opencode_v25_prompt_only_runtime.py"
LLAMA_SOURCE_ARCHIVE = Path(
    "/media/jcole75/8T/arc2026-runs/source-cache/"
    "llama.cpp-fe8156f789011f6ea0baf6917ea09f88b89d9554.tar.gz"
)
LLAMA_SOURCE_SHA256 = "e26beb2d3e45ea6fc3d611fa98b69159e1c3ca15473197375bd2af8b1cd281c1"
LLAMA_SOURCE_BYTES = 36871166
V23_RUNTIME = ROOT / "eval_out/qwen38_kaggle_v23_visible_l4_smoke_20260831/visible_output/qwen38-runtime"
PROOT = V23_RUNTIME / "proot"
PROOT_SHA256 = "198525ee66c651cb9f93a4122509d0d9b767ff14e8bc17dab635993c836deb6a"
PROOT_NATIVE_PROBE = ROOT / "eval_out/opencode_proot_native_tools_probe_20260907.json"
PROOT_HARDENING_RECEIPT = ROOT / "eval_out/qwen38_kaggle_v23_visible_l4_smoke_20260831/visible_output/opencode_server_state.json"
PREBUILT_RUNTIME_RECEIPT = ROOT / "eval_out/opencode_v25_vast_l4x4_smoke_20260907/PREBUILT_RUNTIME_VERIFIED.json"
PREBUILT_LLAMA_VERSION = "0.2.0-dev (build 1, commit bb4caa7)"
PREBUILT_LLAMA_ASSET_NAMES = (
    "llama-server",
    "libggml-base.so.0",
    "libggml-cpu.so.0",
    "libggml-cuda.so.0",
    "libggml.so.0",
    "libllama-common.so.0",
    "libllama-server-impl.so",
    "libllama.so.0",
    "libmtmd.so.0",
)
MODEL_URL = (
    "https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/"
    "f4480441d4fb4fe2e283c5d1e05d230195afd939/"
    "Qwen3.8-27B-UD-Q4_K_XL.gguf"
)
MODEL_SHA256 = "bee238bbeb3dc0a34bde4d0dedbaee1f98c009e8bb4226f03070054c12fb1372"
MODEL_BYTES = 17923394624
PANEL_TASK_IDS = ["16de56c4", "221dfab4", "247ef758", "4a21e3da"]

EMBEDDED_FILES = (
    "src/modules/nvarc_opencode_ensemble.py",
    "src/modules/opencode_arc_runner.py",
    "src/modules/arc_tools.py",
    "scripts/arc_eval_parse.py",
    "scripts/eval_opencode_precommit_reconcile_arc2.py",
    "scripts/run_nvarc_opencode_fallback.py",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verified_prebuilt_runtime() -> tuple[str, dict[str, str], dict[str, str]]:
    """Load and re-hash every frozen v23 runtime file used by the runner.

    The receipt is the independent source of truth.  Keeping the generated
    runner expectations derived from these files avoids a second hand-copied
    SHA-256 value silently diverging from the deployed runtime.
    """
    receipt = json.loads(PREBUILT_RUNTIME_RECEIPT.read_text(encoding="utf-8"))
    if receipt.get("all_files_match") is not True:
        raise SystemExit("frozen prebuilt runtime receipt is not affirmative")
    receipt_files = receipt.get("files") or {}
    if set(receipt_files) != {
        "opencode",
        "llama-server",
        "libmtmd.so.0",
        "libggml.so.0",
        "proot",
        "libllama.so.0",
        "libggml-cpu.so.0",
        "libllama-common.so.0",
        "bwrap",
        "libggml-cuda.so.0",
        "libggml-base.so.0",
        "libllama-server-impl.so",
    }:
        raise SystemExit("frozen prebuilt runtime receipt file set changed")
    for name, expected in receipt_files.items():
        path = V23_RUNTIME / name
        if not path.is_file():
            raise SystemExit(f"frozen prebuilt runtime file is missing: {path}")
        actual = sha256(path)
        if actual != expected:
            raise SystemExit(
                f"frozen prebuilt runtime SHA-256 mismatch for {name}: "
                f"expected={expected} actual={actual}"
            )
    version = receipt.get("reported_llama_version")
    if version != PREBUILT_LLAMA_VERSION:
        raise SystemExit(
            "frozen prebuilt runtime version changed: "
            f"expected={PREBUILT_LLAMA_VERSION!r} actual={version!r}"
        )
    llama_assets = {name: receipt_files[name] for name in PREBUILT_LLAMA_ASSET_NAMES}
    return version, llama_assets, receipt_files


def _write_prebuilt_runtime_hashes(
    output: Path, version: str, llama_assets: dict[str, str], receipt_files: dict[str, str]
) -> None:
    """Write the exact runtime expectations consumed by the shell runner."""
    bundle_assets = {
        name: sha256(output / "runtime" / name)
        for name in ("opencode", "bwrap", "proot")
    }
    if bundle_assets["proot"] != PROOT_SHA256:
        raise SystemExit("generated bundle PRoot SHA-256 does not match the frozen PRoot")
    lines = [
        "# Generated from PREBUILT_RUNTIME_VERIFIED.json and locally re-hashed files.",
        "# Do not edit by hand; rebuild the bundle instead.",
        f"readonly prebuilt_opencode_sha={bundle_assets['opencode']}",
        f"readonly prebuilt_bwrap_sha={bundle_assets['bwrap']}",
        f"readonly prebuilt_proot_sha={bundle_assets['proot']}",
        "readonly prebuilt_llama_version=" + repr(version),
        "readonly prebuilt_llama_assets=(",
    ]
    lines.extend(f"  {name}" for name in PREBUILT_LLAMA_ASSET_NAMES)
    lines.append(")")
    lines.append("readonly prebuilt_llama_asset_shas=(")
    lines.extend(f"  {llama_assets[name]}" for name in PREBUILT_LLAMA_ASSET_NAMES)
    lines.append(")")
    lines.append("readonly prebuilt_runtime_receipt_files=(")
    for name in sorted(receipt_files):
        lines.append(f'  "{name}={receipt_files[name]}"')
    lines.append(")")
    path = output / "eval_out/opencode_v25_prebuilt_runtime_hashes.sh"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _notebook_embedded_sources() -> dict[str, str]:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cell = notebook["cells"][2]
    cell_source = "".join(cell.get("source") or [])
    tree = ast.parse(cell_source)
    assignment = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "embedded"
            for target in node.targets
        )
    )
    embedded = ast.literal_eval(assignment.value)
    if not isinstance(embedded, dict):
        raise RuntimeError("v25 notebook embedded source is not a dict")
    result = {name: embedded[name] for name in EMBEDDED_FILES}
    if any(not isinstance(value, str) for value in result.values()):
        raise RuntimeError("v25 notebook embedded source contains a non-string")
    return result


def _panel(challenges_sha256: str) -> dict:
    return {
        "format_version": 1,
        "protocol": "arc-label-free-fixed-panels-v1",
        "selection_contract": (
            "Frozen four-task visible L4 regression panel from the v24 OpenCode "
            "candidate. IDs and source hash are pinned; no solution file or "
            "historical score is sent to generation."
        ),
        "source": {
            "path": "dist/kaggle-datasets/arc2-holdout30-drm-test/"
            "arc-agi-2_evaluation_holdout30_challenges.json",
            "sha256": challenges_sha256,
            "task_count": 30,
        },
        "dev_task_ids": PANEL_TASK_IDS,
        "task_ids": PANEL_TASK_IDS,
        "task_count": len(PANEL_TASK_IDS),
        "selection_used_solution_labels": False,
        "selection_used_historical_scores": False,
        "unbiased_holdout_estimate": False,
        "role": "actual_l4_execution_and_quality_smoke",
    }


def build_bundle(output: Path) -> Path:
    if output.exists():
        raise SystemExit(f"refusing to overwrite existing bundle: {output}")
    if not NOTEBOOK.is_file():
        raise SystemExit(f"v25 notebook is missing: {NOTEBOOK}")
    for path in (
        CHALLENGES,
        EMPTY_SUBMISSION,
        OPENCODE,
        BWRAP,
        PROOT,
        PROOT_NATIVE_PROBE,
        PROOT_HARDENING_RECEIPT,
        PREBUILT_RUNTIME_RECEIPT,
        LLAMA_SOURCE_ARCHIVE,
        RUN_SCRIPT,
        PROMPT_ONLY_PATCHER,
    ):
        if not path.is_file():
            raise SystemExit(f"required bundle input is missing: {path}")
    if LLAMA_SOURCE_ARCHIVE.stat().st_size != LLAMA_SOURCE_BYTES:
        raise SystemExit("llama.cpp source archive size mismatch")
    if sha256(LLAMA_SOURCE_ARCHIVE) != LLAMA_SOURCE_SHA256:
        raise SystemExit("llama.cpp source archive SHA-256 mismatch")
    if PROOT.stat().st_size != 1193368 or sha256(PROOT) != PROOT_SHA256:
        raise SystemExit("frozen patched PRoot SHA-256 or size mismatch")
    prebuilt_version, prebuilt_llama_assets, prebuilt_receipt_files = (
        _verified_prebuilt_runtime()
    )

    # Keep only affirmative, label-free evidence from the v23 runtime receipt.
    # The remote runner uses these fields as a launch gate before enabling the
    # explicitly hardened bash policy.
    hardening_source = json.loads(PROOT_HARDENING_RECEIPT.read_text(encoding="utf-8"))
    runtime_bundle = hardening_source.get("runtime_bundle") or {}
    hardening = runtime_bundle.get("proot_hardening") or {}
    self_test = hardening.get("self_test") or {}
    sandbox_probe = hardening_source.get("sandbox_probe_evidence") or {}
    if (
        (runtime_bundle.get("assets") or {}).get("proot", {}).get("sha256") != PROOT_SHA256
        or self_test.get("foreign_proc_fd_blocked") is not True
        or sandbox_probe.get("foreign_proc_fd_blocked") is not True
        or sandbox_probe.get("hidden_paths_blocked") is not True
        or sandbox_probe.get("python_runtime_write_denied") is not True
    ):
        raise SystemExit("v23 PRoot hardening receipt is not an affirmative self-test")

    embedded = _notebook_embedded_sources()
    # The v25 notebook intentionally embeds a frozen legacy evaluator. Apply
    # only the audited prompt-only/host-execution backport to those selected
    # definitions; do not copy the modern research harness wholesale.
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from patch_opencode_v25_prompt_only_runtime import patch_embedded_sources

    embedded, prompt_only_receipt = patch_embedded_sources(embedded)
    (output / "src/modules").mkdir(parents=True)
    (output / "scripts").mkdir()
    (output / "dist/kaggle-datasets/arc2-holdout30-drm-test").mkdir(parents=True)
    (output / "eval_out").mkdir()
    (output / "runtime").mkdir()
    (output / "src/__init__.py").write_text("", encoding="utf-8")
    (output / "src/modules/__init__.py").write_text(
        "from . import arc_tools, nvarc_opencode_ensemble, opencode_arc_runner\n",
        encoding="utf-8",
    )
    for relative, content in embedded.items():
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    shutil.copy2(
        PROMPT_ONLY_PATCHER,
        output / "scripts/patch_opencode_v25_prompt_only_runtime.py",
    )
    shutil.copy2(CHALLENGES, output / "dist/kaggle-datasets/arc2-holdout30-drm-test/")
    shutil.copy2(EMPTY_SUBMISSION, output / "eval_out/")
    shutil.copy2(OPENCODE, output / "runtime/opencode")
    shutil.copy2(BWRAP, output / "runtime/bwrap")
    shutil.copy2(PROOT, output / "runtime/proot")
    shutil.copy2(LLAMA_SOURCE_ARCHIVE, output / "runtime/")
    shutil.copy2(PROOT_NATIVE_PROBE, output / "eval_out/opencode_proot_native_tools_probe_20260907.json")
    hardening_receipt = {
        "schema": "opencode_proot_hardening_receipt.v1",
        "source": str(PROOT_HARDENING_RECEIPT.relative_to(ROOT)),
        "proot": {
            "path": "runtime/proot",
            "sha256": PROOT_SHA256,
            "upstream": "PRoot 5.1.0 with ARC foreign-proc hardening patch",
            "hardening": hardening,
            "self_test": self_test,
        },
        "sandbox_probe_evidence": sandbox_probe,
        "native_tools_probe": {
            "path": "eval_out/opencode_proot_native_tools_probe_20260907.json",
            "sha256": sha256(PROOT_NATIVE_PROBE),
            "required_validation": {
                "native_write_did_not_require_native_read": True,
                "native_write_replaced_existing_file": True,
            },
        },
    }
    (output / "eval_out/opencode_proot_hardening_receipt_20260907.json").write_text(
        json.dumps(hardening_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    prompt_only_receipt_path = output / "eval_out/opencode_v25_prompt_only_runtime_receipt_20260907.json"
    prompt_only_receipt_path.write_text(
        json.dumps(prompt_only_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_prebuilt_runtime_hashes(
        output, prebuilt_version, prebuilt_llama_assets, prebuilt_receipt_files
    )
    shutil.copy2(RUN_SCRIPT, output / RUN_SCRIPT.name)
    (output / RUN_SCRIPT.name).chmod(0o755)
    (output / "runtime/opencode").chmod(0o755)
    (output / "runtime/bwrap").chmod(0o755)
    (output / "runtime/proot").chmod(0o755)

    challenges_sha256 = sha256(CHALLENGES)
    if challenges_sha256 != "5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c":
        raise SystemExit("challenge source SHA-256 is not the frozen holdout30 source")
    panel_path = output / "panel.json"
    panel_path.write_text(
        json.dumps(_panel(challenges_sha256), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema": "opencode-qwen38-v25-vast-bundle.v1",
        "status": "prepared_not_started",
        "bundle_role": "portable_actual_l4_smoke",
        "source_notebook": str(NOTEBOOK.relative_to(ROOT)),
        "embedded_files": list(EMBEDDED_FILES),
        "embedded_runner_probe_receipt": "eval_out/opencode_proot_native_tools_probe_20260907.json",
        "proot_hardening_receipt": "eval_out/opencode_proot_hardening_receipt_20260907.json",
        "prompt_only_runtime_receipt": "eval_out/opencode_v25_prompt_only_runtime_receipt_20260907.json",
        "prompt_only_patcher": "scripts/patch_opencode_v25_prompt_only_runtime.py",
        "panel": {
            "path": "panel.json",
            "task_ids": PANEL_TASK_IDS,
            "challenge_sha256": challenges_sha256,
            "generation_solution_files": 0,
        },
        "model": {
            "repository": "unsloth/Qwen3.8-27B-GGUF",
            "revision": "f4480441d4fb4fe2e283c5d1e05d230195afd939",
            "filename": "Qwen3.8-27B-UD-Q4_K_XL.gguf",
            "url": MODEL_URL,
            "bytes": MODEL_BYTES,
            "sha256": MODEL_SHA256,
            "local_model_staged": False,
        },
        "llama_cpp": {
            "commit": "fe8156f789011f6ea0baf6917ea09f88b89d9554",
            "source_archive": "runtime/llama.cpp-fe8156f789011f6ea0baf6917ea09f88b89d9554.tar.gz",
            "source_archive_bytes": LLAMA_SOURCE_BYTES,
            "source_archive_sha256": LLAMA_SOURCE_SHA256,
            "build_flags": [
                "-DGGML_CUDA=ON",
                "-DGGML_CUDA_FA_ALL_QUANTS=ON",
                "-DCMAKE_CUDA_ARCHITECTURES=89",
            ],
        },
        "frozen_binaries": {
            "opencode": {
                "path": "runtime/opencode",
                "sha256": sha256(output / "runtime/opencode"),
            },
            "bwrap": {
                "path": "runtime/bwrap",
                "sha256": sha256(output / "runtime/bwrap"),
            },
            "proot": {
                "path": "runtime/proot",
                "sha256": PROOT_SHA256,
                "source": "eval_out/qwen38_kaggle_v23_visible_l4_smoke_20260831/visible_output/qwen38-runtime/proot",
                "hardening_receipt": "eval_out/opencode_proot_hardening_receipt_20260907.json",
                "remote_copy_and_hash": True,
            },
            "llama_server": {
                "prebuilt_runtime": {
                    "path": "remote runtime/llama-server",
                    "version": prebuilt_version,
                    "assets_sha256": prebuilt_llama_assets,
                    "receipt_files_sha256": prebuilt_receipt_files,
                    "receipt": "eval_out/opencode_v25_vast_l4x4_smoke_20260907/PREBUILT_RUNTIME_VERIFIED.json",
                    "deployment_match": "v23-qwen38-kaggle-runtime",
                },
                "fallback_source": {
                    "path": "remote build/bin/llama-server",
                    "build_from_pinned_source": True,
                    "source_commit": "fe8156f789011f6ea0baf6917ea09f88b89d9554",
                },
            },
        },
        "runtime": {
            "gpu_count": 4,
            "gpu_type": "NVIDIA L4",
            "replicas": 4,
            "context_size": 65536,
            "parallel_per_replica": 1,
            "concurrency": 4,
            "airv_mode": "single",
            "reasoning_effort": "xhigh",
            "stage_timeout_seconds": 1200,
            "precommit_timeout_seconds": 1,
            "visible_panel_only": True,
            "total_wall_cap_seconds_after_artifacts_ready": 1500,
            "cleanup_budget_seconds": 60,
            "hard_wall_clock_recorded": True,
        },
        "python_runtime": {
            "selection_policy": (
                "prefer /opt/conda/bin/python3 only when its trusted prefix is "
                "symlink-complete; otherwise use /usr/bin/python3"
            ),
            "vast_observed": {
                "preferred_path": "/opt/conda/bin/python3",
                "preferred_version": "Python 3.11.13",
                "preferred_numpy": "2.2.6",
                "preferred_scipy": "1.15.3",
                "preferred_prefix_status": "rejected_dangling_compiler_compat_symlink",
                "selected_path": "/usr/bin/python3",
                "selected_version": "Python 3.10.12",
                "selected_numpy": "1.21.5",
                "selected_scipy": "1.8.0",
                "probe_receipt": "bootstrap/cpu-probe-20260907/python_selection_receipt.json",
            },
            "kaggle_v23_observed": {
                "path": "/usr/bin/python3.12",
                "prefix": None,
            },
        },
        "label_safety": {
            "test_inputs_in_generation_files": False,
            "solutions_in_generation_bundle": False,
            "solution_file_count": 0,
            "test_outputs_sent_to_model": False,
        },
        "files": {
            "challenge": str(
                (output / "dist/kaggle-datasets/arc2-holdout30-drm-test/"
                 "arc-agi-2_evaluation_holdout30_challenges.json").relative_to(output)
            ),
            "empty_submission": "eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json",
            "panel": "panel.json",
        },
    }
    (output / "v25_runtime_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    entries = []
    for path in sorted(p for p in output.rglob("*") if p.is_file()):
        if path.name in {"SHA256SUMS", "PARTIAL_SHA256SUMS"}:
            continue
        entries.append(f"{sha256(path)}  {path.relative_to(output)}")
    (output / "SHA256SUMS").write_text("\n".join(entries) + "\n", encoding="utf-8")
    return output


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = build_bundle(args.output.resolve())
    print("Prepared", output)
    print("Bundle SHA256", sha256(output / "SHA256SUMS"))
    print("Embedded files", len(EMBEDDED_FILES))
    print("Model staged locally: false")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
