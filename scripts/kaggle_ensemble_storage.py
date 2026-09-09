"""Embed a narrow, verified DRM retention overlay in ensemble notebooks.

The mounted ensemble package remains unchanged. Only its copied runner is
patched, after checking the exact published source; solver settings are not
part of this overlay.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
from pathlib import Path


try:
    from .patch_drm_runtime_retention import patch_runner
except ImportError:
    from patch_drm_runtime_retention import patch_runner


ROOT = Path(__file__).resolve().parents[1]
PUBLISHED_RUNNER_SHA256 = (
    "b14158e1a5d84daecb568c1cd93b963d212b64f2f60908cc29c4042e80ebfbdf"
)
MARKER = "# Verified ensemble DRM storage overlay"


def audit_nvarc_storage_policy(notebook: dict) -> dict:
    """Check the embedded primary's real trainer without importing GPU libraries."""
    sources = [
        "".join(cell.get("source", []))
        for cell in notebook.get("cells", [])
        if cell.get("cell_type") == "code"
    ]
    solvers = [source for source in sources if "def make_train_args():" in source]
    if len(solvers) != 1:
        raise ValueError("Expected one embedded NVARC training-arguments implementation")
    source = solvers[0]
    if source.startswith("%%writefile "):
        source = source.split("\n", 1)[1]
    tree = ast.parse(source)
    function = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "make_train_args"
    )
    returns = [node for node in function.body if isinstance(node, ast.Return)]
    if len(returns) != 1 or not isinstance(returns[0].value, ast.Call):
        raise ValueError("NVARC training-arguments implementation changed")
    call = returns[0].value
    if not isinstance(call.func, ast.Name) or call.func.id != "dict":
        raise ValueError("NVARC training arguments must remain an explicit dict")
    policies = {}
    for keyword in call.keywords:
        if keyword.arg in {"save_strategy", "eval_strategy", "logging_strategy"}:
            policies[keyword.arg] = ast.literal_eval(keyword.value)
    if policies != {"save_strategy": "no", "eval_strategy": "no", "logging_strategy": "no"}:
        raise ValueError("NVARC ensemble trainer must disable checkpoint/eval/logging saves")
    save_calls = [
        node.func.attr for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr in {"save_pretrained", "save_model", "save_checkpoint", "save_state"}
    ]
    if save_calls:
        raise ValueError("NVARC primary gained explicit model/state saves: " + repr(save_calls))
    return {
        "status": "PASS",
        "trainer_policy": policies,
        "explicit_model_save_calls": save_calls,
        "solver_source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "interpretation": "Embedded NVARC adapters remain in memory; no model checkpoint writes",
    }


def patch_reused_cohort_cleanup(source: str) -> str:
    """Add cleanup for cached cohorts after the merged resume commit."""
    patched = source
    old = (
        "    _atomic_write_json(submission_path, merged_submission)\n"
        "    _atomic_write_json(report_path, run_report)\n\n"
        "    work_queue: queue.Queue[Cohort] = queue.Queue()\n"
    )
    new = (
        "    _atomic_write_json(submission_path, merged_submission)\n"
        "    _atomic_write_json(report_path, run_report)\n"
        "    for cohort in cohorts:\n"
        "        if cohort.label in prehydrated_cohorts:\n"
        '            details = run_report["cohorts"][cohort.label]\n'
        '            details["storage_cleanup"] = _cleanup_cohort_after_commit(\n'
        "                cohort, details, enabled=args.cleanup_completed_cohorts\n"
        "            )\n"
        "    _atomic_write_json(report_path, run_report)\n\n"
        "    work_queue: queue.Queue[Cohort] = queue.Queue()\n"
    )
    if patched.count(old) != 1:
        raise ValueError("Ensemble DRM cached-result commit point changed")
    patched = patched.replace(old, new, 1)
    compile(patched, "kaggle_drm_runner.py", "exec")
    return patched


def patch_ensemble_runner(source: str) -> str:
    """Apply cohort retention to the archived ensemble runner."""
    return patch_reused_cohort_cleanup(patch_runner(source))


def drm_overlay_source() -> str:
    helper = (ROOT / "drm/DenoisingRecursionModels/drm_runtime_retention.py").read_text()
    helper_hash = hashlib.sha256(helper.encode()).hexdigest()
    patch_source = "\n\n".join(
        inspect.getsource(function)
        for function in (patch_runner, patch_reused_cohort_cleanup, patch_ensemble_runner)
    )
    return f'''{MARKER}
import hashlib as _storage_hashlib

_ENSEMBLE_DRM_ORIGINAL_SHA256 = {PUBLISHED_RUNNER_SHA256!r}
_ENSEMBLE_DRM_RETENTION_SOURCE = {helper!r}
_ENSEMBLE_DRM_RETENTION_SHA256 = {helper_hash!r}

{patch_source}

def install_ensemble_drm_retention(drm_root):
    """Patch the owned runtime copy before any DRM worker starts."""
    root = Path(drm_root)
    runner = root / "kaggle_drm_runner.py"
    original = runner.read_bytes()
    original_hash = _storage_hashlib.sha256(original).hexdigest()
    if original_hash != _ENSEMBLE_DRM_ORIGINAL_SHA256:
        raise RuntimeError(
            "Ensemble DRM runtime changed; refusing an unverified retention patch: "
            + original_hash
        )
    patched = patch_ensemble_runner(original.decode("utf-8"))
    helper_bytes = _ENSEMBLE_DRM_RETENTION_SOURCE.encode("utf-8")
    if _storage_hashlib.sha256(helper_bytes).hexdigest() != _ENSEMBLE_DRM_RETENTION_SHA256:
        raise RuntimeError("Ensemble DRM retention helper hash mismatch")
    compile(_ENSEMBLE_DRM_RETENTION_SOURCE, "drm_runtime_retention.py", "exec")
    # Install the dependency first. An interrupted install leaves an unchanged
    # runner, never one that imports a missing helper.
    helper = root / "drm_runtime_retention.py"
    temporary = helper.with_suffix(".py.storage-tmp")
    temporary.write_bytes(helper_bytes)
    temporary.replace(helper)
    temporary = runner.with_suffix(".py.storage-tmp")
    temporary.write_text(patched, encoding="utf-8")
    temporary.replace(runner)
    receipt = {{
        "format_version": 1,
        "policy": "cleanup_completed_cohorts_after_prediction_and_report_commit",
        "original_runner_sha256": original_hash,
        "patched_runner_sha256": _storage_hashlib.sha256(runner.read_bytes()).hexdigest(),
        "retention_helper_sha256": _ENSEMBLE_DRM_RETENTION_SHA256,
        "solver_recipe_changed": False,
    }}
    receipt_path = root / "ensemble_storage_overlay.json"
    temporary = receipt_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(receipt, sort_keys=True) + "\\n", encoding="utf-8")
    temporary.replace(receipt_path)
    print("Ensemble DRM storage overlay:", json.dumps(receipt, sort_keys=True), flush=True)
    return receipt

'''


def patch_drm_cell(source: str) -> str:
    """Add cleanup to the progressive ensemble runner without changing its recipe."""
    if MARKER in source:
        return source
    entrypoint = "def ensemble_drm_main() -> int:\n"
    if source.count(entrypoint) != 1:
        raise ValueError("Ensemble storage patch point changed: " + entrypoint.strip())
    prefix, body = source.split(entrypoint, 1)
    source = entrypoint + body
    replacements = (
        (
            "def ensemble_drm_main() -> int:\n",
            drm_overlay_source() + "def ensemble_drm_main() -> int:\n",
        ),
        (
            "    drm_root = copy_code_dataset()\n    ensure_dependencies()\n",
            "    drm_root = copy_code_dataset()\n"
            "    install_ensemble_drm_retention(drm_root)\n"
            "    ensure_dependencies()\n",
        ),
        (
            '                "DRM_CHECKPOINT_PATH": str(checkpoint),\n',
            '                "DRM_CHECKPOINT_PATH": str(checkpoint),\n'
            '                "DRM_CLEANUP_COMPLETED_COHORTS": "true",\n',
        ),
    )
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError("Ensemble storage patch point changed: " + old.strip())
        source = source.replace(old, new, 1)
    source = prefix + source
    compile(source, "ensemble-drm-storage", "exec")
    return source
