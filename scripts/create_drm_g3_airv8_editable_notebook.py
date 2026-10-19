#!/usr/bin/env python3
"""Expose and correct the recipe settings for the exact DRM G3 AIRV8 kernel."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks/arc-2026-drm-audited-candidate.ipynb"
OUTPUT = ROOT / "notebooks/drm-g3-1750-pool0-airv8-kaggle.ipynb"
EXPECTED_RUNNER_SHA256 = "02f61ddde07e22a582c8b3c34678bf3d0bc72f08a1f4b54cf0985aceb8c200a4"

SETTINGS = {
    "DRM_TASK_GROUP_SIZE": 3,
    "DRM_TTT_MAX_STEPS": 1750,
    "DRM_TTT_BATCH_SIZE": 12,
    "DRM_TTT_AUGMENTATION_POOL_PER_PARENT": 0,
    "DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM": 8,
    "DRM_COMPILE": True,
}


def _settings_cell() -> dict:
    lines = [
        "# Editable DRM recipe settings. The runner below reads these values.\n",
        "# AIRV is the number of reversible inference views per test item.\n",
    ]
    for key, value in SETTINGS.items():
        lines.append(f"{key} = {value!r}\n")
    lines.extend(
        [
            "\nprint('DRM editable recipe:')\n",
            "for _name in (\n",
            *[f"    {key!r},\n" for key in SETTINGS],
            "):\n",
            "    print(f'  {_name}={globals()[_name]}')\n",
        ]
    )
    return {
        "cell_type": "code",
        "id": "editable-drm-recipe",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def build_notebook() -> dict:
    notebook = json.loads(SOURCE.read_text(encoding="utf-8"))
    runner = "".join(notebook["cells"][1]["source"])
    if hashlib.sha256(runner.encode()).hexdigest() != EXPECTED_RUNNER_SHA256:
        raise ValueError("Audited DRM runner changed; refusing an unreviewed recipe patch")

    original_runner = runner
    defaults = {
        "DRM_TASK_GROUP_SIZE": "3",
        "DRM_TTT_MAX_STEPS": "1750",
        "DRM_TTT_BATCH_SIZE": "12",
        "DRM_TTT_AUGMENTATION_POOL_PER_PARENT": "0",
        "DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM": "128",
        "DRM_COMPILE": "true",
    }
    for key, old_value in defaults.items():
        old = f"{key!r}: {old_value!r}"
        default = SETTINGS[key]
        new = f"{key!r}: str(globals().get({key!r}, {default!r})).lower()"
        if runner.count(old) != 1:
            raise ValueError(f"Expected one frozen setting for {key}, found {runner.count(old)}")
        runner = runner.replace(old, new, 1)

    compile(runner, "drm-g3-airv8-runner", "exec")
    result = copy.deepcopy(notebook)
    result["cells"][0]["source"] = [
        "DRM eval12 fixed: first 12 lexicographic ARC2 evaluation tasks, "
        "group3, 1750 optimizer steps, batch12, pool0, AIRV8. The next cell "
        "contains the editable recipe settings. Visible generation uses the "
        "competition-rerun branch and scores only after terminal generation."
    ]
    result["cells"][1:2] = [
        _settings_cell(),
        {
            **result["cells"][1],
            "id": "eval12-runner",
            "execution_count": None,
            "outputs": [],
            "source": runner.splitlines(keepends=True),
        },
    ]

    # Prove that only the six recipe values changed inside the runner.
    normalized = runner
    for key, old_value in defaults.items():
        replacement = f"{key!r}: str(globals().get({key!r}, {SETTINGS[key]!r})).lower()"
        normalized = normalized.replace(replacement, f"{key!r}: {old_value!r}", 1)
    if normalized != original_runner:
        raise ValueError("Runner patch changed code outside the editable recipe")
    return result


def effective_user_config(notebook: dict) -> dict[str, str]:
    """Evaluate only the literal USER_CONFIG expression with the settings cell."""
    scope: dict[str, object] = {}
    exec(compile("".join(notebook["cells"][1]["source"]), "settings", "exec"), scope)
    scope["WORKING_ROOT"] = Path("/kaggle/working")
    runner = "".join(notebook["cells"][2]["source"])
    tree = ast.parse(runner)
    assignment = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "USER_CONFIG" for target in node.targets)
    )
    return eval(compile(ast.Expression(assignment.value), "USER_CONFIG", "eval"), scope)


def main() -> None:
    notebook = build_notebook()
    OUTPUT.write_text(json.dumps(notebook, indent=2) + "\n", encoding="utf-8")
    config = effective_user_config(notebook)
    print(f"Wrote {OUTPUT}")
    print("Effective AIRV:", config["DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM"])


if __name__ == "__main__":
    main()
