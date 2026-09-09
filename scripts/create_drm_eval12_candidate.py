#!/usr/bin/env python3
"""Build the label-safe DRM eval12 diagnostic and production notebooks.

The generated notebook is deliberately a small wrapper around the audited DRM
candidate.  Its visible path freezes the first twelve evaluation tasks under a
test-challenge filename and runs the exact competition-rerun code path.  The
hidden path leaves the platform supplied test file and deadline untouched.  A
visible score is calculated only after the generation subprocess has reached a
terminal state.

The fixed CLI variant defaults to the verified compiled runtime.  To explicitly
rebuild the separate compiled probe without replacing the fixed notebook, use::

    .venv/bin/python scripts/create_drm_eval12_candidate.py --variant fixed \\
        --compile --output notebooks/arc-2026-drm-eval12-compiled-kaggle.ipynb
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
import textwrap
from typing import Any

import create_drm_audited_candidate as audited


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"
DEFAULT_RUNTIME_CODE_SLUG = "arc2026-drm-audited-code-20260905"
DEFAULT_FIXED_RUNTIME_CODE_SLUG = "arc2026-drm-verified-code-20260907"
DEFAULT_PLAN_PATHS = (
    Path("/media/jcole75/8T/arc2026-runs/drm569_local_reproduction_20260904/plan.json"),
    ROOT / "docs/experiments/drm1361_reference_plan_20260905.json",
)
DEFAULT_FIXED_MANIFEST_PATHS = (
    ROOT / "dist/drm-verified-runtime-20260907/runtime_manifest.json",
)
DEFAULT_NOTEBOOKS = {
    "baseline": NOTEBOOK_DIR / "arc-2026-drm-eval12-diagnostic-kaggle.ipynb",
    "fixed": NOTEBOOK_DIR / "arc-2026-drm-eval12-fixed-kaggle.ipynb",
}
DEFAULT_SCRIPTS = {
    "baseline": NOTEBOOK_DIR / "arc-2026-drm-eval12-diagnostic-kaggle.py",
    "fixed": NOTEBOOK_DIR / "arc-2026-drm-eval12-fixed-kaggle.py",
}

TRUEISH = {"1", "true", "t", "yes", "y", "on"}
NONFINITE_RE = re.compile(r"(?<![A-Za-z])(?:nan|inf(?:inity)?)(?![A-Za-z])", re.I)
STRUCTURE_SCORE_SENTINEL_RE = re.compile(
    r"(?:^|[/\\])candidate_diagnostics\.json\.queries\[\d+\]"
    r"\.ranked_candidates\[\d+\]\.structure_score$"
)


def _default_manifest_path(variant: str = "baseline") -> Path:
    if variant == "fixed":
        candidates = DEFAULT_FIXED_MANIFEST_PATHS
        missing_message = (
            "No verified fixed DRM runtime manifest was found; pass "
            "--runtime-manifest explicitly"
        )
    elif variant == "baseline":
        candidates = DEFAULT_PLAN_PATHS
        missing_message = (
            "No frozen DRM runtime plan was found; pass --runtime-manifest explicitly"
        )
    else:
        raise ValueError("variant must be 'baseline' or 'fixed'")
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(missing_message)


def _hash_map_from_payload(payload: Any, *, source: Path) -> dict[str, str]:
    """Accept the frozen plan, a JSON runtime manifest, or SHA256SUMS."""

    # Prefer explicit runtime fields.  A frozen plan also contains unrelated
    # metadata (for example a source-plan path) that must not be interpreted
    # as a file/hash map before ``runtime_sha256`` is considered.
    if isinstance(payload, dict):
        candidates: list[Any] = [
            payload[key]
            for key in ("runtime_sha256", "runtime", "hashes", "files")
            if key in payload
        ]
        candidates.append(payload)
    else:
        candidates = [payload]

    for candidate in candidates:
        result: dict[str, str] = {}
        if isinstance(candidate, dict):
            for relative, digest in candidate.items():
                if isinstance(relative, str) and isinstance(digest, str):
                    result[relative.removeprefix("./")] = digest.lower()
        elif isinstance(candidate, list):
            for item in candidate:
                if not isinstance(item, dict):
                    continue
                relative = item.get("path", item.get("name", item.get("file")))
                digest = item.get("sha256", item.get("digest", item.get("hash")))
                if isinstance(relative, str) and isinstance(digest, str):
                    result[relative.removeprefix("./")] = digest.lower()
        if result:
            invalid = {
                relative: digest
                for relative, digest in result.items()
                if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
            }
            if invalid:
                raise ValueError(f"Invalid SHA256 entries in {source}: {sorted(invalid)[:3]}")
            return dict(sorted(result.items()))

    raise ValueError(f"No runtime SHA256 map found in {source}")


def load_runtime_hashes(
    manifest: Path | None = None, *, variant: str = "baseline"
) -> dict[str, str]:
    """Load a frozen runtime map used by ``verify_runtime``."""

    path = (manifest or _default_manifest_path(variant)).expanduser().resolve()
    if path.is_dir():
        for name in ("manifest.json", "runtime-manifest.json", "plan.json", "SHA256SUMS"):
            candidate = path / name
            if candidate.is_file():
                path = candidate
                break
        else:
            raise FileNotFoundError(f"No runtime manifest below {path}")
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.name == "SHA256SUMS":
        result: dict[str, str] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            fields = line.strip().split(maxsplit=1)
            if len(fields) != 2 or fields[0].startswith("#"):
                continue
            digest, relative = fields
            result[relative.removeprefix("*").removeprefix("./")] = digest.lower()
        return _hash_map_from_payload(result, source=path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Runtime manifest is not JSON or SHA256SUMS: {path}") from exc
    return _hash_map_from_payload(payload, source=path)


def _line_offsets(source: str) -> list[int]:
    offsets = [0]
    for line in source.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    return offsets


def _replace_node(source: str, node: ast.AST, replacement: str) -> str:
    lineno = node.lineno
    end_lineno = node.end_lineno
    col_offset = node.col_offset
    end_col_offset = node.end_col_offset
    offsets = _line_offsets(source)
    start = offsets[lineno - 1] + col_offset
    end = offsets[end_lineno - 1] + end_col_offset
    return source[:start] + replacement + source[end:]


def _top_level_assignment(tree: ast.Module, name: str) -> ast.Assign:
    matches = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)
    ]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one top-level assignment for {name}, found {len(matches)}")
    return matches[0]


def _set_config_values(source: str, settings: dict[str, str]) -> str:
    tree = ast.parse(source)
    assignment = _top_level_assignment(tree, "USER_CONFIG")
    if not isinstance(assignment.value, ast.Dict):
        raise TypeError("USER_CONFIG must be a literal dictionary")
    present: set[str] = set()
    for key in assignment.value.keys:
        if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
            continue
        present.add(key.value)
    for index, key in enumerate(assignment.value.keys):
        if isinstance(key, ast.Constant) and key.value in settings:
            assignment.value.values[index] = ast.Constant(value=settings[key.value])
    missing = set(settings) - present
    if missing:
        raise RuntimeError(f"USER_CONFIG is missing expected keys: {sorted(missing)}")
    return _replace_node(source, assignment, ast.unparse(assignment))


def _set_code_dataset_default(source: str, slug: str) -> str:
    tree = ast.parse(source)
    assignment = _top_level_assignment(tree, "CODE_DATASET_SLUG")
    call = assignment.value
    if not isinstance(call, ast.Call) or len(call.args) != 2:
        raise RuntimeError("CODE_DATASET_SLUG no longer has an environment default")
    call.args[1] = ast.Constant(value=slug)
    return _replace_node(source, assignment, ast.unparse(assignment))


def _set_runtime_hashes(source: str, hashes: dict[str, str]) -> str:
    tree = ast.parse(source)
    assignment = _top_level_assignment(tree, "EXPECTED_RUNTIME_HASHES")
    assignment.value = ast.parse(repr(hashes), mode="eval").body
    return _replace_node(source, assignment, ast.unparse(assignment))


def _cut_before_existing_main(source: str) -> str:
    """Drop the audited wrapper's main while preserving its runtime helpers."""

    tree = ast.parse(source)
    main_nodes: list[ast.AST] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "main":
            main_nodes.append(node)
        elif isinstance(node, ast.If):
            text = ast.get_source_segment(source, node) or ""
            if "__name__" in text and "main(" in text:
                main_nodes.append(node)
    if not main_nodes:
        raise RuntimeError("Audited candidate main entrypoint was not found")
    cut = min(main_nodes, key=lambda node: node.lineno).lineno
    return source[: _line_offsets(source)[cut - 1]].rstrip() + "\n\n"


def _embedded_entrypoint(variant: str) -> str:
    cleanup_default = "true" if variant == "fixed" else "false"
    return textwrap.dedent(
        f'''
        # ----------------------------------------------------------------------
        # Eval12 diagnostic / production wrapper
        # ----------------------------------------------------------------------
        import math
        import platform
        import re
        import threading
        import time

        EVAL12_VARIANT = {variant!r}
        EXPECTED_TTT_OPTIMIZER_STEPS = 1750
        EVAL12_COUNT = 12
        PRODUCTION_DEADLINE_SECONDS = 12 * 60 * 60
        VISIBLE_DEADLINE_SECONDS = 2 * 60 * 60
        PRODUCTION_DEADLINE_BUFFER_SECONDS = 600
        VISIBLE_DEADLINE_BUFFER_SECONDS = 300
        CLEANUP_ENABLED_DEFAULT = {cleanup_default!r}
        NONFINITE_RE = re.compile(r"(?<![A-Za-z])(?:nan|inf(?:inity)?)(?![A-Za-z])", re.I)
        STRUCTURE_SCORE_SENTINEL_RE = re.compile(
            r"(?:^|[/\\\\])candidate_diagnostics\\.json\\.queries\\[\\d+\\]"
            r"\\.ranked_candidates\\[\\d+\\]\\.structure_score$"
        )


        def _write_json(path, payload):
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + f".tmp-{{os.getpid()}}")
            temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\\n")
            os.replace(temporary, path)


        def _truthy(value):
            return str(value or "").strip().lower() in {sorted(TRUEISH)!r}


        def _input_json_paths(filename):
            root = Path("/kaggle/input")
            if not root.is_dir():
                return []
            return sorted(path for path in root.rglob(filename) if path.is_file())


        def _evaluation_challenges_path():
            explicit = os.getenv("DRM_EVALUATION_CHALLENGES_PATH", "").strip()
            if explicit:
                path = Path(explicit).expanduser().resolve()
                if path.name != "arc-agi_evaluation_challenges.json" or not path.is_file():
                    raise ValueError("DRM_EVALUATION_CHALLENGES_PATH must name evaluation challenges")
                return path
            paths = _input_json_paths("arc-agi_evaluation_challenges.json")
            if not paths:
                raise FileNotFoundError("arc-agi_evaluation_challenges.json was not mounted")
            return paths[0]


        def _freeze_eval12():
            source_path = _evaluation_challenges_path()
            challenges = json.loads(source_path.read_text(encoding="utf-8"))
            if not isinstance(challenges, dict) or not challenges:
                raise ValueError("evaluation challenges must be a non-empty JSON object")
            task_ids = sorted(challenges)[:EVAL12_COUNT]
            if len(task_ids) != EVAL12_COUNT:
                raise ValueError(f"expected at least {{EVAL12_COUNT}} evaluation tasks")
            selected = {{task_id: challenges[task_id] for task_id in task_ids}}
            target_dir = WORKING_ROOT / "eval12"
            target_dir.mkdir(parents=True, exist_ok=True)
            target = target_dir / "arc-agi_test_challenges.json"
            _write_json(target, selected)
            _write_json(
                target_dir / "selection.json",
                {{
                    "format_version": 1,
                    "source_path": str(source_path),
                    "source_sha256": sha256_file(source_path),
                    "task_ids": task_ids,
                    "task_count": len(selected),
                    "query_count": sum(len(value.get("test", [])) for value in selected.values()),
                    "label_free": True,
                }},
            )
            return target, selected, source_path


        def _install_authoritative_config(*, visible):
            # The notebook environment can contain stale DRM_* settings from a
            # prior cell or attached dataset.  Install one recipe atomically.
            for key in list(os.environ):
                if key.startswith("DRM_"):
                    del os.environ[key]
            os.environ.update({{key: str(value) for key, value in USER_CONFIG.items()}})
            os.environ["DRM_PUBLIC_MAX_TASKS"] = "0"
            os.environ["DRM_DEADLINE_SECONDS"] = str(
                VISIBLE_DEADLINE_SECONDS if visible else PRODUCTION_DEADLINE_SECONDS
            )
            os.environ["DRM_DEADLINE_BUFFER_SECONDS"] = str(
                VISIBLE_DEADLINE_BUFFER_SECONDS if visible else PRODUCTION_DEADLINE_BUFFER_SECONDS
            )
            os.environ["DRM_FAIL_ON_PARTIAL"] = "true"
            os.environ["DRM_TTT_DETERMINISTIC"] = "true" if EVAL12_VARIANT == "fixed" else "false"
            if EVAL12_VARIANT == "fixed":
                os.environ["DRM_TTT_DETERMINISTIC_SDPA_BACKEND"] = "flash"
            else:
                os.environ.pop("DRM_TTT_DETERMINISTIC_SDPA_BACKEND", None)
            os.environ["DRM_BALANCE_COHORT_COSTS"] = "false" if EVAL12_VARIANT == "fixed" else "true"
            # The patched runtime uses this opt-in switch.  Keeping the key in
            # the wrapper makes the baseline/fixed distinction explicit while
            # older runtimes simply ignore it.
            os.environ["DRM_CLEANUP_COMPLETED_COHORTS"] = os.getenv(
                "DRM_CLEANUP_COMPLETED_COHORTS", {cleanup_default!r}
            )


        def _environment_report():
            report = {{
                "format_version": 1,
                "python": sys.version,
                "python_implementation": platform.python_implementation(),
                "platform": platform.platform(),
                "executable": sys.executable,
                "variant": EVAL12_VARIANT,
                "torch": {{"available": False}},
                "numpy": {{"available": False}},
                "gpu": {{"available": False, "devices": []}},
            }}
            try:
                import numpy as np
                report["numpy"] = {{"available": True, "version": np.__version__}}
            except Exception as exc:
                report["numpy"] = {{"available": False, "error": f"{{type(exc).__name__}}: {{exc}}"}}
            try:
                import torch
                torch_report = {{
                    "available": True,
                    "version": torch.__version__,
                    "cuda_version": getattr(torch.version, "cuda", None),
                }}
                report["torch"] = torch_report
                if torch.cuda.is_available():
                    devices = []
                    for index in range(torch.cuda.device_count()):
                        props = torch.cuda.get_device_properties(index)
                        devices.append({{
                            "index": index,
                            "name": props.name,
                            "total_memory_bytes": int(props.total_memory),
                        }})
                    report["gpu"] = {{
                        "available": True,
                        "count": len(devices),
                        "devices": devices,
                    }}
            except Exception as exc:
                report["torch"] = {{"available": False, "error": f"{{type(exc).__name__}}: {{exc}}"}}
            try:
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=10,
                )
                report["gpu"]["nvidia_smi"] = {{
                    "returncode": result.returncode,
                    "stdout": result.stdout[-20000:],
                    "stderr": result.stderr[-20000:],
                }}
            except Exception as exc:
                report["gpu"]["nvidia_smi"] = {{"error": f"{{type(exc).__name__}}: {{exc}}"}}
            return report


        class _DiskTelemetry:
            def __init__(self, root, interval=15):
                self.root = Path(root)
                self.interval = max(1, int(interval))
                self.samples = []
                self.stop_event = threading.Event()
                self.thread = None

            def sample(self, label):
                try:
                    usage = shutil.disk_usage(self.root)
                    row = {{
                        "label": label,
                        "unix": time.time(),
                        "total_bytes": int(usage.total),
                        "used_bytes": int(usage.used),
                        "free_bytes": int(usage.free),
                    }}
                except OSError as exc:
                    row = {{"label": label, "unix": time.time(), "error": f"{{type(exc).__name__}}: {{exc}}"}}
                self.samples.append(row)

            def start(self):
                self.sample("startup")
                def worker():
                    while not self.stop_event.wait(self.interval):
                        self.sample("interval")
                self.thread = threading.Thread(target=worker, name="drm-disk-telemetry", daemon=True)
                self.thread.start()

            def stop(self):
                self.stop_event.set()
                if self.thread is not None:
                    self.thread.join(timeout=max(2, self.interval + 1))
                self.sample("completion")
                used = [row["used_bytes"] for row in self.samples if "used_bytes" in row]
                startup = next((row.get("used_bytes") for row in self.samples if row.get("label") == "startup"), None)
                completion = next(
                    (row.get("used_bytes") for row in reversed(self.samples)
                     if row.get("label") == "completion"),
                    None,
                )
                maximum = max(used) if used else None
                payload = {{
                    "format_version": 1,
                    "samples": self.samples,
                    "startup_used_bytes": startup,
                    "completion_used_bytes": completion,
                    "maximum_used_bytes": maximum,
                    "maximum_used_delta_bytes": (
                        maximum - startup
                        if maximum is not None and startup is not None
                        else None
                    ),
                    "cleanup_reclaimed_bytes": 0,
                }}
                _write_json(WORKING_ROOT / "disk_telemetry.json", payload)


        def _find_run_report():
            output_dir = Path(os.environ["DRM_OUTPUT_DIR"])
            path = output_dir / "run_report.json"
            if not path.is_file():
                raise FileNotFoundError(f"DRM run report missing: {{path}}")
            report = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(report, dict):
                raise ValueError("DRM run report must be a JSON object")
            return output_dir, report


        def _candidate_paths_for_report(output_dir, details):
            paths = []
            for key in ("finetune_report", "finetune_report_path", "adapted_checkpoint", "adapted_checkpoint_path"):
                value = details.get(key)
                if isinstance(value, str):
                    path = Path(value)
                    if key.startswith("finetune"):
                        paths.append(path)
                    else:
                        paths.append(path.parent / "finetune_report.json")
            fingerprint = details.get("run_fingerprint")
            label = details.get("label")
            if isinstance(fingerprint, str):
                paths.append(
                    output_dir
                    / "cohorts"
                    / str(label)
                    / "runs"
                    / fingerprint
                    / "adapt"
                    / "finetune_report.json"
                )
            for path in list(paths):
                paths.append(path.parent / "cleanup_receipt.json")
            return paths


        def _find_finetune_report(output_dir, label, details):
            local = dict(details)
            local["label"] = label
            candidates = _candidate_paths_for_report(output_dir, local)
            for candidate in candidates:
                if candidate.name == "finetune_report.json" and candidate.is_file():
                    return candidate
            # Reports survive the fixed-runtime checkpoint cleanup, so this
            # bounded search remains valid when the checkpoint itself is gone.
            cohort_root = output_dir / "cohorts" / label
            if cohort_root.is_dir():
                found = sorted(cohort_root.rglob("finetune_report.json"))
                if found:
                    return found[-1]
            raise FileNotFoundError(f"finetune_report.json missing for {{label}}")


        def _find_cleanup_receipt(output_dir, label, details, finetune_path):
            candidates = []
            for key in ("cleanup_receipt", "cleanup_receipt_path"):
                value = details.get(key)
                if isinstance(value, str):
                    candidates.append(Path(value))
            candidates.extend((
                finetune_path.parent / "cleanup_receipt.json",
                finetune_path.parent / "cleanup_report.json",
                output_dir / "cohorts" / label / "cleanup_receipt.json",
            ))
            return next((path for path in candidates if path.is_file()), None)


        def _checkpoint_step(value):
            if not isinstance(value, str):
                return None
            match = re.fullmatch(r"step_(\\d+)(?:\\.json)?", Path(value).name)
            return int(match.group(1)) if match else None


        def _audit_cohorts(output_dir, report, expected_task_ids):
            failures = []
            cohort_reports = report.get("cohorts")
            if not isinstance(cohort_reports, dict) or not cohort_reports:
                return {{"passed": False, "failures": ["run report has no cohorts"], "cohorts": {{}}}}
            seen = []
            audited_cohorts = {{}}
            cleanup_reclaimed = 0
            for label, details in cohort_reports.items():
                if not isinstance(details, dict):
                    failures.append(f"{{label}}: cohort details are not an object")
                    continue
                task_ids = details.get("task_ids")
                if not isinstance(task_ids, list):
                    failures.append(f"{{label}}: missing task_ids")
                    task_ids = []
                seen.extend(str(task_id) for task_id in task_ids)
                if details.get("status") != "complete":
                    failures.append(f"{{label}}: status={{details.get('status')}}")
                try:
                    finetune_path = _find_finetune_report(output_dir, label, details)
                    finetune = json.loads(finetune_path.read_text(encoding="utf-8"))
                    adaptation = finetune.get("adaptation", {{}})
                    actual_steps = int(adaptation.get("optimizer_steps", -1))
                    if actual_steps != EXPECTED_TTT_OPTIMIZER_STEPS:
                        failures.append(f"{{label}}: optimizer_steps={{actual_steps}}")
                    checkpoint_values = [
                        details.get("adapted_checkpoint"),
                        adaptation.get("checkpoint"),
                    ]
                    snapshots = adaptation.get("snapshots", [])
                    if isinstance(snapshots, list):
                        checkpoint_values.extend(
                            item.get("checkpoint") for item in snapshots if isinstance(item, dict)
                        )
                    steps = [_checkpoint_step(value) for value in checkpoint_values]
                    steps = [step for step in steps if step is not None]
                    final_snapshot_step = None
                    if isinstance(snapshots, list) and snapshots:
                        final_snapshot_step = _checkpoint_step(
                            snapshots[-1].get("checkpoint")
                            if isinstance(snapshots[-1], dict)
                            else None
                        )
                    adaptation_step = _checkpoint_step(adaptation.get("checkpoint"))
                    if (
                        not steps
                        or adaptation_step != EXPECTED_TTT_OPTIMIZER_STEPS
                        or final_snapshot_step != EXPECTED_TTT_OPTIMIZER_STEPS
                    ):
                        failures.append(f"{{label}}: checkpoint basename steps={{steps}}")
                    if EVAL12_VARIANT == "fixed":
                        deterministic = finetune.get("deterministic_cuda")
                        deterministic_enabled = (
                            deterministic.get("enabled")
                            if isinstance(deterministic, dict)
                            else deterministic
                        )
                        deterministic_backend = None
                        if isinstance(deterministic, dict):
                            deterministic_backend = deterministic.get(
                                "sdpa_backend", deterministic.get("backend")
                            )
                        deterministic_backend = deterministic_backend or finetune.get(
                            "deterministic_sdpa_backend"
                        )
                        if deterministic_enabled is not True or deterministic_backend != "flash":
                            failures.append(
                                f"{{label}}: deterministic CUDA policy={{deterministic!r}} "
                                f"backend={{deterministic_backend!r}}"
                            )
                        latest_metadata_path = Path(adaptation.get("checkpoint", "")).parent / "latest_checkpoint.json"
                        if not latest_metadata_path.is_file():
                            failures.append(f"{{label}}: latest checkpoint metadata missing")
                        else:
                            latest_metadata = json.loads(
                                latest_metadata_path.read_text(encoding="utf-8")
                            )
                            if (
                                not isinstance(latest_metadata, dict)
                                or latest_metadata.get("is_final") is not True
                                or latest_metadata.get("ema") is not True
                                or int(latest_metadata.get("step", -1))
                                != EXPECTED_TTT_OPTIMIZER_STEPS
                                or int(latest_metadata.get("total_steps", -1))
                                != EXPECTED_TTT_OPTIMIZER_STEPS
                            ):
                                failures.append(f"{{label}}: latest checkpoint metadata is inconsistent")
                    repair = details.get("submission_repair")
                    if not isinstance(repair, dict):
                        failures.append(f"{{label}}: submission_repair missing")
                    elif int(repair.get("fallback_attempt_count", -1)) != 0:
                        failures.append(
                            f"{{label}}: fallback_attempt_count={{repair.get('fallback_attempt_count')}}"
                        )
                    run_fingerprint = details.get("run_fingerprint")
                    cohort_submission = None
                    if isinstance(run_fingerprint, str):
                        cohort_root = output_dir / "cohorts" / label / "runs" / run_fingerprint
                        cohort_submission_path = cohort_root / "submission.json"
                        if cohort_submission_path.is_file():
                            cohort_submission = json.loads(
                                cohort_submission_path.read_text(encoding="utf-8")
                            )
                            expected_rows = {{task_id: cohort_submission.get(task_id) for task_id in task_ids}}
                            if any(task_id not in cohort_submission for task_id in task_ids):
                                failures.append(f"{{label}}: cohort submission task coverage missing")
                            else:
                                # The merged rows must be the exact rows that
                                # the completed cohort committed to its run root.
                                merged_path = Path(os.environ["DRM_SUBMISSION_PATH"])
                                if merged_path.is_file():
                                    merged = json.loads(merged_path.read_text(encoding="utf-8"))
                                    if any(merged.get(task_id) != expected_rows[task_id] for task_id in task_ids):
                                        failures.append(f"{{label}}: merged submission differs from cohort commit")
                        else:
                            failures.append(f"{{label}}: cohort submission.json missing")
                    else:
                        failures.append(f"{{label}}: run_fingerprint missing")
                    raw_submission = details.get("nested_submission")
                    if not isinstance(raw_submission, str):
                        raw_submission = None
                        if isinstance(run_fingerprint, str):
                            run_root = output_dir / "cohorts" / label / "runs" / run_fingerprint
                            raw_candidates = sorted(
                                path for path in run_root.rglob("submission.json")
                                if "evaluators" in path.parts
                            )
                            if raw_candidates:
                                raw_submission = str(raw_candidates[-1])
                    if raw_submission is None or not Path(raw_submission).is_file():
                        failures.append(f"{{label}}: AIRV raw submission missing")
                    cleanup_path = _find_cleanup_receipt(output_dir, label, details, finetune_path)
                    receipt = None
                    storage_cleanup = details.get("storage_cleanup")
                    if isinstance(storage_cleanup, dict):
                        removed = storage_cleanup.get("removed_bytes", 0)
                        retained = storage_cleanup.get("retained_bytes", 0)
                        if not isinstance(removed, (int, float)) or removed < 0:
                            failures.append(f"{{label}}: invalid storage_cleanup.removed_bytes")
                        else:
                            cleanup_reclaimed += int(removed)
                        if not isinstance(retained, (int, float)) or retained < 0:
                            failures.append(f"{{label}}: invalid storage_cleanup.retained_bytes")
                        if storage_cleanup.get("status") in {{"failed", "error"}}:
                            failures.append(f"{{label}}: storage cleanup failed")
                        if EVAL12_VARIANT == "fixed":
                            if storage_cleanup.get("status") != "cleaned":
                                failures.append(
                                    f"{{label}}: storage cleanup status={{storage_cleanup.get('status')}}"
                                )
                            if not isinstance(removed, (int, float)) or removed <= 0:
                                failures.append(f"{{label}}: storage cleanup reclaimed no bytes")
                            if storage_cleanup.get("errors"):
                                failures.append(f"{{label}}: storage cleanup has errors")
                    elif EVAL12_VARIANT == "fixed":
                        failures.append(f"{{label}}: storage cleanup receipt missing")
                    if _truthy(os.getenv("DRM_CLEANUP_COMPLETED_COHORTS", CLEANUP_ENABLED_DEFAULT)):
                        if cleanup_path is None:
                            if not isinstance(storage_cleanup, dict):
                                failures.append(f"{{label}}: cleanup receipt missing")
                        else:
                            receipt = json.loads(cleanup_path.read_text(encoding="utf-8"))
                            if isinstance(receipt, dict):
                                if receipt.get("success") is False or receipt.get("status") in {{"failed", "error"}}:
                                    failures.append(f"{{label}}: cleanup failed")
                                for key in ("predictions_persisted", "report_persisted"):
                                    if key in receipt and receipt[key] is not True:
                                        failures.append(f"{{label}}: {{key}}={{receipt[key]!r}}")
                                reclaimed = receipt.get("reclaimed_bytes", receipt.get("bytes_reclaimed", 0))
                                if isinstance(reclaimed, (int, float)) and reclaimed >= 0:
                                    cleanup_reclaimed += int(reclaimed)
                    audited_cohorts[label] = {{
                        "status": details.get("status"),
                        "task_ids": task_ids,
                        "finetune_report": str(finetune_path),
                        "optimizer_steps": actual_steps,
                        "checkpoint_steps": steps,
                        "final_snapshot_step": final_snapshot_step,
                        "checkpoint_exists_after_run": any(
                            isinstance(value, str) and Path(value).is_file() for value in checkpoint_values
                        ),
                        "airv_raw_submission": raw_submission,
                        "cleanup_receipt": str(cleanup_path) if cleanup_path else None,
                        "storage_cleanup": storage_cleanup,
                        "cleanup": receipt,
                    }}
                except Exception as exc:
                    failures.append(f"{{label}}: {{type(exc).__name__}}: {{exc}}")
            if seen != list(expected_task_ids) and set(seen) != set(expected_task_ids):
                failures.append("cohort task partition differs from active challenges")
            if len(seen) != len(set(seen)):
                failures.append("cohort task partition contains duplicate task ids")
            if report.get("status") != "complete":
                failures.append(f"run report status={{report.get('status')}}")
            if EVAL12_VARIANT == "fixed":
                if report.get("ttt_deterministic_cuda") is not True:
                    failures.append("run report deterministic CUDA flag is not true")
                if report.get("ttt_deterministic_sdpa_backend") != "flash":
                    failures.append("run report deterministic SDPA backend is not flash")
                if report.get("cohort_balance") != "input_order":
                    failures.append("run report cohort balance is not input_order")
            return {{
                "passed": not failures,
                "failures": failures,
                "cohorts": audited_cohorts,
                "cleanup_reclaimed_bytes": cleanup_reclaimed,
            }}


        def _is_expected_structure_score_sentinel(value, path):
            """Recognize only ARC's deliberate missing-critic-score sentinel."""
            return (
                isinstance(value, float)
                and math.isinf(value)
                and value < 0
                and STRUCTURE_SCORE_SENTINEL_RE.search(path) is not None
            )


        def _collect_nonfinite(value, path, result, allowed, allow_structure_score_sentinel):
            if isinstance(value, float) and not math.isfinite(value):
                if (
                    allow_structure_score_sentinel
                    and _is_expected_structure_score_sentinel(value, path)
                ):
                    allowed.append(path)
                else:
                    result.append(path)
            elif isinstance(value, dict):
                for key, child in value.items():
                    _collect_nonfinite(
                        child,
                        f"{{path}}.{{key}}",
                        result,
                        allowed,
                        allow_structure_score_sentinel,
                    )
            elif isinstance(value, list):
                for index, child in enumerate(value):
                    _collect_nonfinite(
                        child,
                        f"{{path}}[{{index}}]",
                        result,
                        allowed,
                        allow_structure_score_sentinel,
                    )


        def _audit_nonfinite(output_dir, run_report=None):
            json_values = []
            json_allowed_values = []
            log_values = []
            if run_report is None:
                report_path = Path(output_dir) / "run_report.json"
                try:
                    run_report = json.loads(report_path.read_text(encoding="utf-8"))
                except Exception:
                    run_report = None
            report_support_aux = (
                run_report.get("support_aux")
                if isinstance(run_report, dict)
                else None
            )
            for path in sorted(output_dir.rglob("*.json")):
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                locations = []
                allowed_locations = []
                allow_structure_score_sentinel = (
                    path.name == "candidate_diagnostics.json"
                    and payload.get("candidate_ranking") == "votes"
                    and report_support_aux == "none"
                )
                _collect_nonfinite(
                    payload,
                    str(path),
                    locations,
                    allowed_locations,
                    allow_structure_score_sentinel,
                )
                json_values.extend(locations)
                json_allowed_values.extend(allowed_locations)
            for path in sorted(output_dir.rglob("*.log")):
                for line_number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                    if NONFINITE_RE.search(line):
                        log_values.append({{"path": str(path), "line": line_number}})
            payload = {{
                "format_version": 1,
                "json_nonfinite_values": json_values,
                "json_allowed_structure_score_sentinels": json_allowed_values,
                "json_nonfinite_value_count": len(json_values) + len(json_allowed_values),
                "log_nonfinite_lines": log_values,
                "passed": not json_values and not log_values,
            }}
            _write_json(WORKING_ROOT / "nonfinite_audit.json", payload)
            return payload


        def _solution_path(evaluation_path):
            sibling = evaluation_path.with_name("arc-agi_evaluation_solutions.json")
            if sibling.is_file():
                return sibling
            paths = _input_json_paths("arc-agi_evaluation_solutions.json")
            if not paths:
                raise FileNotFoundError("arc-agi_evaluation_solutions.json was not mounted")
            return paths[0]


        def _score_eval12(submission, solutions, challenges):
            if set(submission) != set(challenges):
                raise ValueError("eval12 submission task coverage mismatch")
            query_hits = 0
            top2_hits = 0
            whole_task_hits = 0
            top2_whole_task_hits = 0
            query_count = 0
            task_macro_points = 0.0
            top2_task_macro_points = 0.0
            per_task = {{}}
            for task_id, challenge in challenges.items():
                expected_rows = solutions.get(task_id)
                predicted_rows = submission[task_id]
                if (
                    not isinstance(expected_rows, list)
                    or not isinstance(predicted_rows, list)
                    or len(expected_rows) != len(predicted_rows)
                ):
                    raise ValueError(f"solution row count mismatch for {{task_id}}")
                attempt_hits = []
                top2 = []
                for predicted, expected in zip(predicted_rows, expected_rows, strict=True):
                    if not isinstance(predicted, dict):
                        raise ValueError(f"submission row is not an object for {{task_id}}")
                    first = predicted.get("attempt_1") == expected
                    second = predicted.get("attempt_2") == expected
                    attempt_hits.append(first)
                    top2.append(first or second)
                    query_hits += int(first)
                    top2_hits += int(first or second)
                    query_count += 1
                task_query_count = len(expected_rows)
                if task_query_count <= 0:
                    raise ValueError(f"task has no query rows: {{task_id}}")
                task_first_hits = sum(attempt_hits)
                task_top2_hits = sum(top2)
                # Official ARC task-macro is the unweighted mean of each
                # task's query accuracy.  Keep exact whole-task hits as a
                # separate diagnostic because the two differ when tasks have
                # unequal query counts.
                task_macro_points += task_first_hits / task_query_count
                top2_task_macro_points += task_top2_hits / task_query_count
                whole_task_hits += int(all(attempt_hits))
                top2_whole_task_hits += int(all(top2))
                per_task[task_id] = {{
                    "query_count": task_query_count,
                    "attempt_1_query_hits": task_first_hits,
                    "top_2_query_hits": task_top2_hits,
                    "attempt_1_query_accuracy": task_first_hits / task_query_count,
                    "top_2_query_accuracy": task_top2_hits / task_query_count,
                    "attempt_1_task_solved": all(attempt_hits),
                    "top_2_task_solved": all(top2),
                }}
            if not query_count:
                raise ValueError("eval12 has no query rows")
            return {{
                "status": "scored",
                "task_count": len(challenges),
                "query_count": query_count,
                "attempt_1_query_hits": query_hits,
                "top_2_query_hits": top2_hits,
                "attempt_1_query_accuracy": query_hits / query_count,
                "top_2_query_accuracy": top2_hits / query_count,
                "attempt_1_task_macro_points": task_macro_points,
                "top_2_task_macro_points": top2_task_macro_points,
                "attempt_1_task_macro": task_macro_points / len(challenges),
                "top_2_task_macro": top2_task_macro_points / len(challenges),
                "attempt_1_task_macro_percent": 100 * task_macro_points / len(challenges),
                "top_2_task_macro_percent": 100 * top2_task_macro_points / len(challenges),
                # These names are retained for compatibility with the
                # runner's exact-whole-task score report.
                "attempt_1_task_hits": whole_task_hits,
                "top_2_task_hits": top2_whole_task_hits,
                "attempt_1_whole_task_hits": whole_task_hits,
                "top_2_whole_task_hits": top2_whole_task_hits,
                "attempt_1_whole_task_macro": whole_task_hits / len(challenges),
                "top_2_whole_task_macro": top2_whole_task_hits / len(challenges),
                "task_results": per_task,
            }}


        def _run_eval12():
            original_rerun = _truthy(os.getenv("KAGGLE_IS_COMPETITION_RERUN"))
            visible = not original_rerun
            evaluation_override = os.getenv("DRM_EVALUATION_CHALLENGES_PATH", "").strip()
            WORKING_ROOT.mkdir(parents=True, exist_ok=True)
            _install_authoritative_config(visible=visible)
            if evaluation_override:
                # This is a label-free challenge source override, so retain
                # it across the authoritative DRM_* reset.
                os.environ["DRM_EVALUATION_CHALLENGES_PATH"] = evaluation_override
            source_path = None
            selected = None
            if visible:
                challenge_path, selected, source_path = _freeze_eval12()
                os.environ["KAGGLE_IS_COMPETITION_RERUN"] = "true"
                os.environ["DRM_CHALLENGES_PATH"] = str(challenge_path)
            else:
                # A stale visible override must never narrow the scored hidden run.
                os.environ.pop("DRM_CHALLENGES_PATH", None)
                os.environ["KAGGLE_IS_COMPETITION_RERUN"] = "true"

            _write_json(WORKING_ROOT / "environment.json", _environment_report())
            telemetry = _DiskTelemetry(
                WORKING_ROOT,
                int(os.getenv("DRM_DISK_TELEMETRY_INTERVAL_SECONDS", "15")),
            )
            telemetry.start()
            generation_error = None
            generation_returncode = 0
            try:
                generation_returncode = int(run_drm_pipeline() or 0)
            except BaseException as exc:
                generation_error = f"{{type(exc).__name__}}: {{exc}}"
                generation_returncode = 1
                print("DRM generation failed; preserving all available outputs:", generation_error, flush=True)
            finally:
                telemetry.stop()

            verification = {{
                "format_version": 1,
                "variant": EVAL12_VARIANT,
                "visible_diagnostic": visible,
                "generation_terminal": True,
                "generation_returncode": generation_returncode,
                "generation_error": generation_error,
                "challenge_source_path": str(source_path) if source_path else None,
                "active_challenge_path": None,
                "active_task_ids": sorted(selected) if selected else None,
                "label_free_generation": True,
                "score": {{"status": "not_scored_before_generation_terminal"}},
                "passed": False,
                "failures": [],
            }}
            output_dir = Path(os.environ["DRM_OUTPUT_DIR"])
            try:
                output_dir, report = _find_run_report()
                active_path = Path(report["challenge_path"])
                active = json.loads(active_path.read_text(encoding="utf-8"))
                verification["active_challenge_path"] = str(active_path)
                verification["active_task_ids"] = sorted(active)
                verification["run_report_status"] = report.get("status")
                audit = _audit_cohorts(output_dir, report, sorted(active))
                verification["cohort_audit"] = audit
                verification["nonfinite_audit"] = _audit_nonfinite(output_dir, report)
                submission_path = Path(os.environ["DRM_SUBMISSION_PATH"])
                submission = json.loads(submission_path.read_text(encoding="utf-8"))
                # Ground truth is intentionally resolved only here, after the
                # runner subprocess and its durable report have terminated.
                audits_passed = (
                    audit.get("passed")
                    and verification["nonfinite_audit"].get("passed")
                )
                if visible and generation_returncode == 0 and audits_passed:
                    solutions_path = _solution_path(Path(verification["challenge_source_path"]))
                    solutions = json.loads(solutions_path.read_text(encoding="utf-8"))
                    verification["score"] = _score_eval12(submission, solutions, active)
                    verification["score"]["solutions_path"] = str(solutions_path)
                elif visible:
                    verification["score"] = {{
                        "status": "not_scored_incomplete_generation",
                        "solutions_path": None,
                        "reason": "generation coverage/audits must pass before reading labels",
                    }}
                else:
                    verification["score"] = {{
                        "status": "skipped_hidden_rerun",
                        "solutions_path": None,
                        "reason": "hidden competition generation never reads labels",
                    }}
                telemetry_payload = json.loads((WORKING_ROOT / "disk_telemetry.json").read_text())
                telemetry_payload["cleanup_reclaimed_bytes"] = audit.get("cleanup_reclaimed_bytes", 0)
                _write_json(WORKING_ROOT / "disk_telemetry.json", telemetry_payload)
                verification["disk_telemetry"] = telemetry_payload
                score_ok = (
                    not visible or verification["score"].get("status") == "scored"
                )
                verification["passed"] = bool(
                    generation_returncode == 0
                    and audit.get("passed")
                    and verification["nonfinite_audit"].get("passed")
                    and score_ok
                )
                if not verification["passed"]:
                    verification["failures"].extend(audit.get("failures", []))
                    if not verification["nonfinite_audit"].get("passed"):
                        verification["failures"].append("nonfinite values were logged")
                    if generation_returncode:
                        verification["failures"].append("generation subprocess failed")
                    if visible and not score_ok:
                        verification["failures"].append("eval12 score was unavailable")
            except BaseException as exc:
                verification["failures"].append(f"{{type(exc).__name__}}: {{exc}}")
            _write_json(WORKING_ROOT / "verification.json", verification)
            print("DRM_EVAL12_VERIFICATION", json.dumps({{
                "variant": EVAL12_VARIANT,
                "passed": verification["passed"],
                "generation_returncode": generation_returncode,
                "score": verification["score"].get("status"),
            }}, sort_keys=True), flush=True)
            result = 0 if verification["passed"] else 1
            if result and visible:
                raise RuntimeError(
                    "DRM eval12 verification failed; see "
                    f"{{WORKING_ROOT / 'verification.json'}}"
                )
            return result


        if __name__ == "__main__":
            _run_eval12()
        '''
    ).lstrip()


def build_code(
    variant: str = "fixed",
    *,
    runtime_code_slug: str | None = None,
    runtime_manifest: Path | None = None,
    compile_enabled: bool = False,
) -> str:
    """Return one self-contained notebook cell without writing artifacts."""

    variant = variant.strip().lower()
    if variant not in {"baseline", "fixed"}:
        raise ValueError("variant must be 'baseline' or 'fixed'")
    default_slug = (
        DEFAULT_FIXED_RUNTIME_CODE_SLUG
        if variant == "fixed"
        else DEFAULT_RUNTIME_CODE_SLUG
    )
    slug = (runtime_code_slug or default_slug).strip()
    if not slug:
        raise ValueError("runtime code slug must not be empty")
    hashes = load_runtime_hashes(runtime_manifest, variant=variant)
    code = audited.build()
    code = _set_code_dataset_default(code, slug)
    settings = {
        "DRM_TASK_GROUP_SIZE": "3",
        "DRM_TTT_TASK_EPOCHS_PER_PARENT": "3500",
        "DRM_TTT_MAX_STEPS": "1750",
        "DRM_TTT_SAMPLING_MODE": "materialized_epochs",
        "DRM_TTT_BUDGET_MODE": "per-cohort",
        "DRM_TTT_BATCH_SIZE": "12",
        "DRM_TTT_AUGMENTATION_POOL_PER_PARENT": "0",
        "DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM": "128",
        "DRM_EVAL_BATCH_SIZE": "32",
        "DRM_SEED": "20260817",
        "DRM_EVAL_SEED": "20260817",
        "DRM_DEADLINE_SECONDS": "43200",
        # The embedded entrypoint applies the 300-second visible override;
        # keep the production default at the published 600-second buffer.
        "DRM_DEADLINE_BUFFER_SECONDS": "600",
        "DRM_RESUME": "false",
        "DRM_PUBLIC_MAX_TASKS": "0",
    }
    if variant == "fixed":
        settings.update(
            {
                "DRM_BALANCE_COHORT_COSTS": "false",
            }
        )
    else:
        settings.update(
            {
                "DRM_BALANCE_COHORT_COSTS": "true",
            }
        )
    if compile_enabled:
        # ``build_code`` keeps compilation explicit for reproducible historical
        # comparisons; the CLI selects it by default for the fixed variant.
        # Keep every published recipe setting identical and change only this
        # switch.
        settings["DRM_COMPILE"] = "true"
    code = _set_config_values(code, settings)
    code = _set_runtime_hashes(code, hashes)
    code = _cut_before_existing_main(code)
    code += _embedded_entrypoint(variant)
    compile(code, f"drm-eval12-{variant}", "exec")
    return code


def build_notebook(
    variant: str = "fixed",
    *,
    runtime_code_slug: str | None = None,
    runtime_manifest: Path | None = None,
    compile_enabled: bool = False,
) -> dict[str, Any]:
    code = build_code(
        variant,
        runtime_code_slug=runtime_code_slug,
        runtime_manifest=runtime_manifest,
        compile_enabled=compile_enabled,
    )
    return {
        "cells": [
            {
                "cell_type": "markdown",
                "id": "eval12-protocol",
                "metadata": {},
                "source": [
                    (
                        "DRM eval12 "
                        + variant
                        + ": first 12 lexicographic ARC2 evaluation tasks, "
                        "group3, 1750 optimizer steps, batch12, pool0, AIRV128. "
                        "Visible generation uses the competition-rerun branch and "
                        "scores only after terminal generation."
                    )
                ],
            },
            {
                "cell_type": "code",
                "id": "eval12-runner",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": code.splitlines(keepends=True),
            },
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.12.13"},
            "kaggle": {
                "accelerator": "nvidiaL4",
                "dataSources": [],
                "isGpuEnabled": True,
                "isInternetEnabled": False,
                "language": "python",
                "sourceType": "notebook",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _write_variant(
    variant: str,
    *,
    output_dir: Path,
    runtime_code_slug: str | None,
    runtime_manifest: Path | None,
    output: Path | None,
    compile_enabled: bool,
) -> tuple[Path, Path | None]:
    notebook = build_notebook(
        variant,
        runtime_code_slug=runtime_code_slug,
        runtime_manifest=runtime_manifest,
        compile_enabled=compile_enabled,
    )
    notebook_path = output or output_dir / DEFAULT_NOTEBOOKS[variant].name
    notebook_path.parent.mkdir(parents=True, exist_ok=True)
    notebook_path.write_text(json.dumps(notebook, indent=2) + "\n", encoding="utf-8")
    script_path = None
    if output is None:
        script_path = output_dir / DEFAULT_SCRIPTS[variant].name
        header = (
            "# ---\n# jupyter:\n#   jupytext:\n#     text_representation:\n"
            "#       extension: .py\n#       format_name: percent\n"
            "#       format_version: '1.3'\n#   kernelspec:\n"
            "#     display_name: Python 3\n#     language: python\n#     name: python3\n# ---\n\n"
        )
        script_path.write_text(header + "".join(notebook["cells"][1]["source"]), encoding="utf-8")
    print(f"Wrote {notebook_path}")
    if script_path:
        print(f"Wrote {script_path}")
    return notebook_path, script_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        choices=("baseline", "fixed", "both"),
        default="both",
        help="Generate the published baseline, fixed candidate, or both (default).",
    )
    parser.add_argument(
        "--runtime-code-slug",
        "--code-slug",
        dest="runtime_code_slug",
        default=None,
        help=(
            "Optional Kaggle code dataset slug. Baseline defaults to the "
            "audited 20260905 dataset; fixed defaults to the verified "
            "20260907 dataset."
        ),
    )
    parser.add_argument(
        "--runtime-manifest",
        "--manifest",
        type=Path,
        default=None,
        help=(
            "Optional frozen plan/runtime manifest or SHA256SUMS file. "
            "Fixed defaults to the verified runtime manifest and fails closed "
            "if that manifest is unavailable."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=NOTEBOOK_DIR,
        help="Directory for the generated notebook and companion script.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Exact notebook path; valid only when --variant is baseline or fixed.",
    )
    parser.add_argument(
        "--compile",
        dest="compile_enabled",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Control DRM_COMPILE in the generated runtime. If omitted, fixed "
            "defaults to true and baseline defaults to false; pass "
            "--no-compile for an explicit historical comparison."
        ),
    )
    args = parser.parse_args(argv)
    if args.output is not None and args.variant == "both":
        parser.error("--output requires --variant baseline or fixed")
    variants = ("baseline", "fixed") if args.variant == "both" else (args.variant,)
    for variant in variants:
        _write_variant(
            variant,
            output_dir=args.output_dir,
            runtime_code_slug=args.runtime_code_slug,
            runtime_manifest=args.runtime_manifest,
            output=args.output,
            compile_enabled=(
                args.compile_enabled
                if args.compile_enabled is not None
                else variant == "fixed"
            ),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
