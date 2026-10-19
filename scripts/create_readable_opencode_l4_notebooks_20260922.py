#!/usr/bin/env python3
"""Expose the frozen Kaggle solver sources as readable, independently checked cells.

The source notebooks contain a compressed Python source archive. This builder
transcribes that archive into ordinary %%writefile cells. Model weights, wheels,
and the offline OpenCode/PRoot/Bubblewrap binary attachment are unchanged.
"""

from __future__ import annotations

import ast
import base64
import copy
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile

from opencode_kaggle_runtime_overlay_20260922 import _replace_top_level_function


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
DIST = ROOT / "dist/kaggle-kernels"
RUNTIME_DATASET = "jcole75/arc2026-qwen38-opencode-runtime"
MODEL_DATASET = "jcole75/qwen38-27b-nvfp4-hf-snapshot"
WHEEL_DATASET = "jcole75/qwen38-vllm0271-cu130-packs-20260822bm"
DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
)
SPECS = {
    "opencode": {
        "source": "arc2026-opencode-l4-audited-20260922.ipynb",
        "output": "arc2026-opencode-l4-readable-20260922.ipynb",
        "slug": "arcsmith-l4x4",
        "title": "ARCsmith L4x4",
        "run_id": "opencode_l4_readable_20260922",
        "runtime_cell": 1,
    },
    "ensemble": {
        "source": "arc2026-nvarc-opencode-l4-ensemble-20260922.ipynb",
        "output": "arc2026-nvarc-opencode-l4-readable-20260922.ipynb",
        "slug": "nvarc-arcsmith-l4x4",
        "title": "NVARC + ARCsmith L4x4",
        "run_id": "nvarc_opencode_l4_readable_20260922",
        "runtime_cell": 17,
    },
}

# These are experiment drivers and smoke tools, not dependencies of the
# competition runner. The main runner, evaluator, sandbox, relay, publication,
# and all of their helpers remain frozen from the source bundle, except for the
# standalone runner's deadline split repaired below.
EXCLUDE_PREFIXES = ("scripts/smoke_", "scripts/verify_")
EXCLUDE = {
    "scripts/account_rlm_crossmodel_timing.py",
    "scripts/prepare_opencode_autonomous_artifact_ablation.py",
    "scripts/run_opencode_fixed_run_budget.py",
    "scripts/run_opencode_rlm_pseudocode_teacher.py",
    "scripts/run_opencode_rlm_pseudocode_teacher_panel.py",
    "scripts/run_rlm_halfbudget_controller.py",
    "scripts/run_rlm_pseudocode_coder_arm.py",
    "scripts/run_rlm_pseudocode_crossmodel_queue.py",
    "scripts/run_rlm_shared_pair.py",
    "scripts/run_rlm_vision_pair.py",
    "scripts/opencode_matched_eval_policy.py",
}


def source(cell: dict) -> str:
    value = cell["source"]
    return "".join(value) if isinstance(value, list) else value


def code(value: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": value.splitlines(keepends=True)}


def markdown(value: str) -> dict:
    return {"cell_type": "markdown", "metadata": {},
            "source": value.splitlines(keepends=True)}


def assignment(tree: ast.Module, name: str):
    for item in tree.body:
        if isinstance(item, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in item.targets
        ):
            return item
    raise ValueError(f"assignment missing: {name}")


def decode_bundle(runtime: str) -> tuple[dict, dict[str, bytes]]:
    tree = ast.parse(runtime)
    constants = ast.literal_eval(assignment(tree, "CONSTANTS").value)
    packed = gzip.decompress(base64.b64decode(constants["BUNDLE_B64"]))
    with tarfile.open(fileobj=io.BytesIO(packed), mode="r:gz") as archive:
        files = {}
        for member in archive.getmembers():
            if not member.isfile() or Path(member.name).is_absolute() or ".." in Path(member.name).parts:
                raise ValueError(f"invalid source archive member: {member.name}")
            files[member.name] = archive.extractfile(member).read()
    if not files or "scripts/run_nvarc_opencode_fallback.py" not in files:
        raise ValueError("incomplete OpenCode source archive")
    return constants["METADATA"], files


def select_files(files: dict[str, bytes]) -> dict[str, bytes]:
    selected = {}
    for name, payload in sorted(files.items()):
        if name in EXCLUDE or name.startswith(EXCLUDE_PREFIXES):
            continue
        if name in {"SHA256SUMS", "challenges.json", "empty_baseline.json"}:
            continue
        if name.endswith(".py") or name == "COMMANDS.json":
            selected[name] = payload
    return selected


def patch_standalone_rescue_budget(files: dict[str, bytes]) -> None:
    """Reserve rescue time for late standalone tasks under the shared clock."""
    name = "scripts/run_nvarc_opencode_fallback.py"
    source = files[name].decode("utf-8")
    donor = (ROOT / name).read_text(encoding="utf-8")
    patched = _replace_top_level_function(source, donor, "_bounded_worker_args")
    compile(patched, name, "exec")
    files[name] = patched.encode("utf-8")


def replace_top_level(runtime: str, target_name: str, replacement: str) -> str:
    tree = ast.parse(runtime)
    item = next(
        (node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
         and node.name == target_name), None,
    )
    if item is None:
        raise ValueError(f"runtime function missing: {target_name}")
    lines = runtime.splitlines(keepends=True)
    return "".join(lines[:item.lineno - 1]) + replacement.rstrip() + "\n\n" + "".join(lines[item.end_lineno:])


def patch_ensemble_slot_report(files: dict[str, bytes]) -> None:
    """An explicitly supplied admission report must never fall back to inference."""
    name = "scripts/run_nvarc_opencode_fallback.py"
    replacement = '''def _load_saved_slot_report(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    payload = _load_json(path)  # Missing/unreadable explicit reports are fatal.
    if not isinstance(payload, dict):
        raise ValueError("explicit NVARC slot report must be an object")
    if "slots" in payload:
        if not isinstance(payload["slots"], dict):
            raise ValueError("explicit NVARC slot report has invalid slots")
        return payload["slots"]
    return payload
'''
    patched = replace_top_level(files[name].decode(), "_load_saved_slot_report", replacement)
    compile(patched, name, "exec")
    files[name] = patched.encode()


def remove_assignment(runtime: str, name: str) -> str:
    node = assignment(ast.parse(runtime), name)
    lines = runtime.splitlines(keepends=True)
    return "".join(lines[:node.lineno - 1] + lines[node.end_lineno:])


def common_settings(metadata: dict, spec: dict) -> dict:
    keys = (
        "model_dataset", "wheel_dataset", "runtime_dataset", "model_config_sha256",
        "wheel_manifest_sha256",
        "hidden_max_seconds", "visible_max_seconds",
        "hidden_archive_reserve_seconds", "visible_archive_reserve_seconds",
    )
    result = {key: metadata[key] for key in keys}
    result["run_id"] = spec["run_id"]
    return result


STANDALONE_RUNNER_COMMAND = '''def runner_command(panel, baseline, output_dir, ids, concurrency, budget):
    """Launch the pinned solver policy using only Kaggle paths and settings."""
    bundle = Path(STATE["bundle"]["path"])
    return [
        sys.executable, "-u", str(bundle / "scripts/run_nvarc_opencode_fallback.py"),
        "--single-code-only", "--airv-mode", "single",
        "--prompt-only-test-inputs", "--board-encoding", "digits",
        "--context-size", str(SETTINGS["agent_context_tokens"]),
        "--output-limit", str(SETTINGS["agent_output_tokens"]),
        "--opencode-variant", "xhigh", "--detailed-training-feedback",
        "--concurrency", str(concurrency),
        "--deadline-seconds", "0", "--final-buffer-seconds", "0",
        "--challenges", str(panel), "--nvarc-submission", str(baseline),
        "--output", str(output_dir / "submission.json"),
        "--records-output", str(output_dir / "records.json"),
        "--scratch-root", str(output_dir / "scratch"),
        "--base-url", f"http://127.0.0.1:{SERVER_PORT}", "--model-id", MODEL_ID,
        "--opencode-bin", STATE["runtime"]["binaries"]["opencode"],
        "--bwrap-bin", STATE["runtime"]["binaries"]["bwrap"],
        "--opencode-sandbox", "--sandbox-network-mode", "proot",
        "--disable-runtime-recovery", "--disable-direct-candidates",
        "--rlm-training-context", "--stop-on-training-pass",
        "--solver-tool-first", "--max-unmodified-solver-steps", "10",
        "--no-write-rescue-timeout", "600",
        "--no-write-rescue-variant", "medium",
        "--no-write-rescue-max-steps", "8",
        "--stage-timeout", "4200", "--disable-first-candidate-thinking-repair",
        "--global-stop-unix", str(publication_deadline(
            STARTED, MAX_SECONDS, ARCHIVE_RESERVE, now(), budget,
        )),
        "--proot-bin", STATE["runtime"]["binaries"]["proot"],
        "--sandbox-python-bin", sys.executable,
        "--proot-allow-bash", "--proot-rlm-bridge",
        "--job-order", "multi-test-first",
    ]
'''


def runtime_source(original: str, spec: dict, kind: str) -> str:  # noqa: PLR0912
    result = remove_assignment(original, "CONSTANTS")
    result = remove_assignment(result, "META")
    result = replace_top_level(result, "write_panels", "")
    for name in (
        "stage_remaining_seconds", "scheduler_stop_unix", "clean_canary",
        "_competition_mode_from_value", "_empty_submission",
    ):
        if f"def {name}(" in result and result.count(name) == 1:
            result = replace_top_level(result, name, "")
    # These imports supported only the removed compressed source archive.
    for old in ("import base64\n", "import gzip\n"):
        if result.count(old) != 1:
            raise ValueError(f"expected one archive-only import: {old.strip()}")
        result = result.replace(old, "", 1)
    if "PUBLIC_SCORE_WORKER_SOURCE" in original:
        result = remove_assignment(result, "PUBLIC_SCORE_WORKER_SOURCE")
        if result.count('sys.executable, "-I", "-c", PUBLIC_SCORE_WORKER_SOURCE,') != 1:
            raise ValueError("expected one isolated in-memory public scorer launch")
    run_id = spec["run_id"]
    verify_source = '''def unpack_embedded_bundle():
    """Verify the readable source cells before starting either model."""
    bundle = INLINE_ROOT
    for name, expected in INLINE_SOURCE_SHA256.items():
        path = bundle / name
        if not path.is_file() or digest(path) != expected:
            raise RuntimeError(f"inline source mismatch: {name}")
    manifest_hash = hashlib.sha256(json.dumps(
        INLINE_SOURCE_SHA256, sort_keys=True
    ).encode()).hexdigest()
    STATE["bundle"] = {
        "path": str(bundle), "source": "readable notebook cells",
        "manifest_sha256": manifest_hash, "file_count": len(INLINE_SOURCE_SHA256),
    }
    return bundle
'''
    result = replace_top_level(result, "unpack_embedded_bundle", verify_source)
    if kind == "opencode":
        result = replace_top_level(result, "runner_command", STANDALONE_RUNNER_COMMAND)
        result = replace_top_level(result, "start_capture_proxy", "")
        result = remove_assignment(result, "CAPTURE_PROXY")
        for old in (
            "        start_capture_proxy()\n",
            "    terminate_process(CAPTURE_PROXY, grace=5)\n",
        ):
            if result.count(old) != 1:
                raise ValueError(f"expected one capture-proxy call: {old.strip()}")
            result = result.replace(old, "", 1)
    result = result.replace('META = CONSTANTS["METADATA"]', "")
    result = result.replace(
        "# Private ARC-AGI-2 OpenCode L4x4 diagnostic.\n"
        "# This cell owns the entire run: setup and model startup are inside the same\n"
        "# 6,000-second clock, and the training canary must pass before public random15.\n",
        "# Run the configured ARC solver and write its final Kaggle submission.\n",
    )
    result = result.replace('MODEL_ID = "qwen38-l4-tp4-context262144-v2"',
                            'MODEL_ID = SETTINGS["served_model_name"]')
    result = result.replace('SERVER_PORT = 8042', 'SERVER_PORT = SETTINGS["server_port"]')
    # Keep defaults identical while making the practical L4 tuning knobs
    # visible in one place, rather than scattered through the launch cell.
    launch_values = {
        '"--tensor-parallel-size", "4"': '"--tensor-parallel-size", str(SETTINGS["tensor_parallel_size"])',
        '"--max-model-len", "262144"': '"--max-model-len", str(SETTINGS["server_context_tokens"])',
        '"--max-num-seqs", "16"': '"--max-num-seqs", str(SETTINGS["max_num_seqs"])',
        '"--max-num-batched-tokens", "8192"': '"--max-num-batched-tokens", str(SETTINGS["max_batched_tokens"])',
        "'{\"method\":\"mtp\",\"num_speculative_tokens\":2}'":
            'json.dumps({"method": "mtp", "num_speculative_tokens": SETTINGS["mtp_tokens"]})',
        '"tensor_parallel_size": 4': '"tensor_parallel_size": SETTINGS["tensor_parallel_size"]',
    }
    if kind == "opencode":
        # The explicit runner command above already reads these settings.
        pass
    elif '"--context-size", "65536"' in result:
        launch_values['"--context-size", "65536"'] = (
            '"--context-size", str(SETTINGS["agent_context_tokens"])'
        )
        launch_values['"--output-limit", "32768"'] = (
            '"--output-limit", str(SETTINGS["agent_output_tokens"])'
        )
    else:
        launch_values['set_after("--context-size", 65536)'] = (
            'set_after("--context-size", SETTINGS["agent_context_tokens"])\n'
            '    set_after("--output-limit", SETTINGS["agent_output_tokens"])'
        )
    if '"--kv-cache-memory-bytes", "8589934592"' in result:
        launch_values['"--kv-cache-memory-bytes", "8589934592"'] = (
            '"--kv-cache-memory-bytes", str(SETTINGS["kv_cache_bytes"])'
        )
    if '"--gpu-memory-utilization", "0.90"' in result:
        launch_values['"--gpu-memory-utilization", "0.90"'] = (
            '"--gpu-memory-utilization", str(SETTINGS["gpu_memory_fraction"])'
        )
    for old, new in launch_values.items():
        if old not in result:
            raise ValueError(f"expected frozen launch knob not found: {old}")
        result = result.replace(old, new)
    server_launch = '    SERVER = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,'
    if result.count(server_launch) != 1:
        raise ValueError("expected one vLLM launch site")
    result = result.replace(
        server_launch,
        '    if SETTINGS["skip_trtllm_artifact_probe"]:\n'
        '        cmd += ["--attention-config", json.dumps({"use_trtllm_attention": False})]\n'
        + server_launch,
    )
    if 'CONSTANTS[' in result or 'BUNDLE_B64' in result:
        raise ValueError("opaque source payload remains in runtime")
    if 'def main(' not in result or 'main()' not in result:
        raise ValueError("main run was lost")
    compile(result, f"<{run_id} runtime>", "exec")
    return result


def writefile_cell(path: str, payload: bytes) -> dict:
    if not payload.endswith(b"\n"):
        raise ValueError(f"source must end with a newline: {path}")
    decoded = payload.decode("utf-8")
    return code(f"%%writefile {path}\n" + decoded)


def readable_notebook(kind: str) -> tuple[dict, dict]:  # noqa: PLR0912
    spec = SPECS[kind]
    original = json.loads((NOTEBOOKS / spec["source"]).read_text())
    runtime = source(original["cells"][spec["runtime_cell"]])
    metadata, original_files = decode_bundle(runtime)
    files = select_files(original_files)
    if kind == "opencode":
        files.pop("COMMANDS.json")
        files.pop("scripts/capture_openai_http_traffic.py")
        patch_standalone_rescue_budget(files)
    if kind == "ensemble":
        # The residual path does not import or launch the HTTP capture utility.
        files.pop("scripts/capture_openai_http_traffic.py", None)
    worker = None
    if kind == "opencode":
        worker = ast.literal_eval(
            assignment(ast.parse(runtime), "PUBLIC_SCORE_WORKER_SOURCE").value
        )
        compile(worker, "<visible public scorer>", "exec")
        if "'''" in worker or not worker.endswith("\n"):
            raise ValueError("public scorer cannot be displayed as a raw source cell")
    if kind == "ensemble":
        extra = ast.literal_eval(assignment(ast.parse(source(original["cells"][14])), "embedded").value)
        for name, value in extra.items():
            if files[name] != value.encode():
                raise ValueError(f"primary and OpenCode source disagree for {name}")
        patch_ensemble_slot_report(files)
    manifest = {name: hashlib.sha256(payload).hexdigest() for name, payload in files.items()}
    settings = common_settings(metadata, spec)
    settings.update(
        served_model_name="qwen38-l4-tp4-context262144-v2", server_port=8042,
        tensor_parallel_size=4, server_context_tokens=262144,
        max_num_seqs=16, max_batched_tokens=8192, mtp_tokens=2,
        agent_context_tokens=65536, agent_output_tokens=32768,
        concurrency=16, skip_trtllm_artifact_probe=True,
    )
    if kind == "opencode":
        settings["gpu_memory_fraction"] = 0.90
    else:
        settings["kv_cache_bytes"] = 8 * 1024**3
    setting_code = "# Edit these values for a new Kaggle version.\nSETTINGS = {\n"
    setting_code += "".join(f"    {key!r}: {value!r},\n" for key, value in settings.items())
    setting_code += "}\nMETA = SETTINGS\n"
    manifest_code = "# Exact checksums of the readable source cells.\nINLINE_SOURCE_SHA256 = {\n"
    manifest_code += "".join(f"    {name!r}: {digest!r},\n" for name, digest in manifest.items())
    manifest_code += "}\n"
    # A tiny bootstrap creates directories before any %%writefile source cell.
    bootstrap = (
        "from pathlib import Path\n"
        f'INLINE_ROOT = Path("/kaggle/working/{spec["run_id"]}/bundle")\n'
        f"for relative_name in INLINE_SOURCE_SHA256:\n"
        "    (INLINE_ROOT / relative_name).parent.mkdir(parents=True, exist_ok=True)\n"
    )
    intro = (
        "# ARCsmith: ARC Prize 2026 on four L4 GPUs\n\n"
        if kind == "opencode" else
        "# NVARC + ARCsmith: ARC Prize 2026 on four L4 GPUs\n\n"
    )
    intro += (
        "**ARCsmith — Tool-Guided Program Synthesis for ARC.** "
        "ARCsmith uses the OpenCode tool runner to build executable solvers and "
        "verify them against the task's training examples before generating predictions.\n\n"
        "All project Python source is visible below as normal notebook cells. "
        "The binary runtime, NVFP4 model, and offline vLLM wheels remain separate pinned inputs. "
        "Kaggle runs offline. Only the attached challenge inputs reach the solver; "
        "query labels and scores are never available to its sandbox.\n\n"
        "Defaults use four L4s with tensor parallelism 4, two MTP draft tokens, "
        "a 262k-token server context, and at most 16 agent jobs. "
    )
    intro += (
        "A visible OpenCode run has a two-hour budget and scores in a separate "
        "host process. The hidden solver budget is 11 hours 45 minutes.\n\n"
        if kind == "opencode" else
        "The full NVARC and ARCsmith path runs on the competition rerun under "
        "one shared twelve-hour clock. Visible runs perform structural checks. "
        "The ARCsmith phase reserves time for a valid final submission.\n\n"
    )
    intro += (
        "Edit the settings cell at the top. The source checksums detect missing or "
        "changed cells before model startup. The final cell writes `/kaggle/working/submission.json` "
        "and a receipt under the run directory.\n"
    )
    cells = [markdown(intro)]
    if kind == "ensemble":
        cells.append(markdown(
            "## NVARC primary\n\nThe first code cell starts the shared hidden-rerun clock. "
            "The settings module immediately after it is the authoritative NVARC training "
            "configuration. The primary writes its raw prediction and provenance before "
            "the residual ARCsmith phase. Existing valid NVARC grids stay unchanged.\n"
        ))
        cells.append(copy.deepcopy(original["cells"][2]))
        cells.append(copy.deepcopy(original["cells"][3]))
        cells.append(markdown(
            "## ARCsmith settings\n\nOffline input identities, run time, and the served model name.\n"
        ))
        cells.append(code(setting_code))
        cells.append(code(manifest_code))
        cells.append(code(bootstrap))
        for old_index in (4, 5, 6, 7, 8, 9, 11, 12, 13):
            cells.append(copy.deepcopy(original["cells"][old_index]))
        # The old dictionary of escaped source strings is replaced by the
        # readable modules below; this validation still runs before import.
        cells.append(markdown(
            "## Shared solver source\n\nEach module below is ordinary Python, not a compressed archive.\n"
        ))
    else:
        cells.append(markdown(
            "## Settings\n\nKeep input hashes pinned and choose the run time and served model here.\n"
        ))
        cells.append(code(setting_code))
        cells.append(code(manifest_code))
        cells.append(code(bootstrap))
        cells.append(markdown(
            "## Visible-only scoring worker\n\nReadable source held in notebook memory. "
            "The solver bundle receives no evaluation labels or scorer executable.\n"
        ))
        cells.append(code("PUBLIC_SCORE_WORKER_SOURCE = r'''" + worker + "'''\n"))
        cells.append(markdown(
            "## Solver and sandbox source\n\nThese modules implement the host runner, "
            "verified sandbox, and publication.\n"
        ))

    inline_root = f"/kaggle/working/{spec['run_id']}/bundle"
    for name, payload in files.items():
        if not payload:
            continue  # empty __init__.py files are created by the bootstrap below
        if not name.endswith(".py"):
            continue
        cells.append(writefile_cell(f"{inline_root}/{name}", payload))
    missing_empty = [name for name, payload in files.items() if not payload]
    if missing_empty:
        cells.append(code("from pathlib import Path\n" + "\n".join(
            f"(INLINE_ROOT / {name!r}).touch()" for name in missing_empty
        ) + "\n"))
    for name, payload in files.items():
        if not name.endswith(".py"):
            cells.append(code(
                f"from pathlib import Path\n"
                f"(INLINE_ROOT / {name!r}).write_bytes({payload!r})\n"
            ))
    if kind == "ensemble":
        cells.append(code("import sys\nsys.path.insert(0, str(INLINE_ROOT))\n"))
        cells.append(copy.deepcopy(original["cells"][15]))
        cells.append(copy.deepcopy(original["cells"][16]))
    cells.append(markdown(
        "## Kaggle execution\n\nThis cell verifies source hashes, runs model setup, "
        "and publishes the final submission.\n"
    ))
    generated_runtime = runtime_source(runtime, spec, kind)
    generated_runtime = generated_runtime.replace(
        'run_runner("competition", ordered_path, baseline, ids, 16, budget, challenges)',
        'run_runner("competition", ordered_path, baseline, ids, SETTINGS["concurrency"], budget, challenges)',
    )
    generated_runtime = generated_runtime.replace(
        '"competition", ordered_path, primary_path, hole_ids, 16, budget, challenges',
        '"competition", ordered_path, primary_path, hole_ids, SETTINGS["concurrency"], budget, challenges',
    )
    compile(generated_runtime, f"<{kind} readable runtime>", "exec")
    cells.append(code(generated_runtime))
    for index, cell in enumerate(cells):
        cell["id"] = f"arc26-{kind}-{index:02d}-{hashlib.sha256(source(cell).encode()).hexdigest()[:8]}"
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": original["metadata"].get("kernelspec", {}),
            "language_info": original["metadata"].get("language_info", {}),
            "kaggle": {
                "accelerator": "nvidiaL4", "isGpuEnabled": True,
                "isInternetEnabled": False, "language": "python", "sourceType": "notebook",
            },
            "arc2026_readable_source": {
                "kind": kind, "source_notebook": spec["source"],
                "inline_source_files": manifest,
                "binary_runtime_dataset": RUNTIME_DATASET,
                "quality_validation": "pending physical L4x4 integration run",
            },
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    from complete_readable_opencode_notebooks_20260923 import finalise
    notebook = finalise(notebook, kind)
    settings.update(visible_max_seconds=2400, visible_archive_reserve_seconds=120)
    return notebook, {"settings": settings, "manifest": manifest, "source_files": len(files)}


def build(kind: str) -> Path:
    spec = SPECS[kind]
    notebook, details = readable_notebook(kind)
    destination = NOTEBOOKS / spec["output"]
    destination.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")
    package = DIST / spec["slug"]
    package.mkdir(parents=True, exist_ok=True)
    (package / spec["output"]).write_bytes(destination.read_bytes())
    kernel_sources = ["sorokin/pip-install-unsloth-flash-patch"] if kind == "ensemble" else []
    kernel_metadata = {
        "id": f"jcole75/{spec['slug']}", "title": spec["title"],
        "code_file": spec["output"], "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_tpu": False,
        "enable_internet": False, "machine_shape": "NvidiaL4",
        "dataset_sources": [MODEL_DATASET, WHEEL_DATASET, RUNTIME_DATASET],
        "competition_sources": ["arc-prize-2026-arc-agi-2"],
        "kernel_sources": kernel_sources,
        "model_sources": (
            ["jcole75/nvarc-qwen3-4b-step93000/Transformers/bfloat16/1"]
            if kind == "ensemble" else []
        ),
        "docker_image": DOCKER_IMAGE, "docker_image_pinning_type": "original",
    }
    (package / "kernel-metadata.json").write_text(json.dumps(kernel_metadata, indent=2) + "\n")
    print(json.dumps({"kind": kind, "notebook": str(destination),
                      "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                      "bytes": destination.stat().st_size,
                      "cells": len(notebook["cells"]), **details}, indent=2))
    return destination


if __name__ == "__main__":
    build("opencode")
    build("ensemble")
