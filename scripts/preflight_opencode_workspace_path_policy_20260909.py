#!/usr/bin/env python3
"""Run a read-only path-policy preflight for a frozen OpenCode ARC bundle.

This check is deliberately static.  It reads only the small harness and prompt
files named below; it never starts OpenCode, contacts a model, mounts a
sandbox, dispatches a GPU job, or changes the bundle.  Its purpose is to catch
the common failure where a model writes to an absolute ``/tmp`` path even
though the task workspace is mounted at ``/workspace`` and external-directory
access is denied.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from typing import Any


SOURCE_FILES = (
    "src/modules/opencode_arc_runner.py",
    "scripts/eval_opencode_precommit_reconcile_arc2.py",
    "scripts/arc_rlm_support.py",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _contains_all(text: str, fragments: tuple[str, ...]) -> bool:
    return all(fragment in text for fragment in fragments)


def _has_scoped_external_directory_policy(text: str) -> bool:
    """Recognize the actual nested path policy without matching unrelated literals.

    The runner source contains several other permission maps (including the
    intentionally strict proot override).  A substring check for ``"*":
    "deny"`` can therefore report a false pass.  Parse the source and require
    both external-directory entries to occur in the same dictionary literal.
    """
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        entries: dict[str, ast.AST] = {}
        for key, value in zip(node.keys, node.values):
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                entries[key.value] = value
        external = entries.get("external_directory")
        if not isinstance(external, ast.Dict):
            continue
        nested: dict[str, ast.AST] = {}
        for key, value in zip(external.keys, external.values):
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                nested[key.value] = value
        wildcard = nested.get("*")
        tmpfs = nested.get("/tmp/opencode/*")
        if (
            isinstance(wildcard, ast.Constant)
            and wildcard.value == "deny"
            and isinstance(tmpfs, ast.Constant)
            and tmpfs.value == "allow"
        ):
            return True
    return False


def audit_bundle(bundle: Path) -> dict[str, Any]:
    """Inspect the frozen path policy and return a JSON-serializable report."""

    bundle = bundle.expanduser().resolve()
    sources: dict[str, str] = {}
    texts: dict[str, str] = {}
    missing: list[str] = []
    for relative in SOURCE_FILES:
        path = bundle / relative
        if not path.is_file():
            missing.append(relative)
            continue
        sources[relative] = _sha256(path)
        texts[relative] = path.read_text(encoding="utf-8")

    runner = texts.get(SOURCE_FILES[0], "")
    evaluator = texts.get(SOURCE_FILES[1], "")
    rlm = texts.get(SOURCE_FILES[2], "")
    prompt_text = evaluator + "\n" + rlm

    checks = {
        "sources_present": not missing,
        # Accept the legacy scalar rule and the fixed nested path policy.  The
        # AST check prevents an unrelated strict permission map from making
        # the fixed source appear compliant.
        "external_directory_denied": (
            '"external_directory": "deny"' in runner
            or '("external_directory", "deny")' in runner
            or _has_scoped_external_directory_policy(runner)
        ),
        "bwrap_tmp_isolated": _contains_all(runner, ('"--tmpfs"', '"/tmp"')),
        "bwrap_workspace_bind": _contains_all(
            runner, ('"--bind"', '"/workspace"', '"--chdir"')
        ),
        "proot_workspace_tmpdir": _contains_all(
            runner,
            ('"TMPDIR": "/workspace/.tmp"', '"TMP": "/workspace/.tmp"',
             '"TEMP": "/workspace/.tmp"'),
        ),
        "prompt_relative_paths": "Work from the current workspace using relative file paths" in evaluator,
        "prompt_rejects_absolute_host_paths": "do not probe absolute host paths" in evaluator,
        "prompt_has_workspace_solver_contract": _contains_all(
            evaluator, ("solver.py", "python3 tests.py")
        ) and _contains_all(rlm, ("solver.py", "tests.py")),
        "prompt_does_not_recommend_tmp_opencode": "/tmp/opencode" not in prompt_text,
        "pure_mode_present": '"--pure"' in runner,
        "auto_mode_present": '"--auto"' in runner,
    }

    failed = [name for name, passed in checks.items() if not passed]
    return {
        "status": "passed" if not failed else "attention",
        "bundle": str(bundle),
        "read_only": True,
        "gpu_dispatched": False,
        "remote_mutation": False,
        "source_sha256": sources,
        "missing_sources": missing,
        "checks": checks,
        "failed_checks": failed,
        "future_fix": {
            "minimum": (
                "Add a future-only prompt/README guard: use workspace-relative paths; "
                "put temporary files under /workspace/.tmp or ./.tmp; never use "
                "/tmp/opencode or an absolute host path."
            ),
            "defense_in_depth": (
                "For future bwrap launches, set TMPDIR, TMP and TEMP to "
                "/workspace/.tmp after creating that directory; retain the explicit "
                "external_directory deny rule."
            ),
            "prohibited_shortcut": (
                "Do not relax external_directory, bind host /tmp, or treat --auto "
                "as an override for an explicit deny."
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--json-out", type=Path,
                        help="Optional new JSON report path; no output is written otherwise")
    args = parser.parse_args()
    report = audit_bundle(args.bundle)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        with args.json_out.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, sort_keys=True)
            handle.write("\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
