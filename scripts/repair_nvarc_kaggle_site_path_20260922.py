"""Repair Kaggle package precedence and challenge mounts in NVARC notebooks.

The utility kernel contains pure-Python numpy/torch trees without their C
extensions. Kaggle puts its path before system dist-packages, so subprocesses
must promote the real site directories before importing either package.
"""

from __future__ import annotations

import ast
import hashlib
import re


MARKER = "pip_install_unsloth_flash_patch"
START = "sys.path[:] = _other + _sorokin"
REPLACEMENT = (
    "_site_first = [p for p in _other if ('site-packages' in p or 'dist-packages' in p)]\n"
    "sys.path[:] = _site_first + [p for p in _other if p not in _site_first] + _sorokin"
)
CHALLENGE_PATH_ORIGINAL = (
    "def challenges_path() -> str:\n"
    "    return TEST_CHALLENGES_PATH if is_rerun() else EVALUATION_CHALLENGES_PATH\n"
)
CHALLENGE_PATH_REPLACEMENT = (
    "def challenges_path() -> str:\n"
    "    configured = TEST_CHALLENGES_PATH if is_rerun() else EVALUATION_CHALLENGES_PATH\n"
    "    if os.path.isfile(configured):\n"
    "        return configured\n"
    "    # Kaggle exposes the competition at either mount in saved runs/reruns.\n"
    "    for root in (\"/kaggle/input/arc-prize-2026-arc-agi-2\",\n"
    "                 \"/kaggle/input/competitions/arc-prize-2026-arc-agi-2\"):\n"
    "        candidate = os.path.join(root, os.path.basename(configured))\n"
    "        if os.path.isfile(candidate):\n"
    "            return candidate\n"
    "    return configured\n"
)
GRID_VALIDATOR_ANCHOR = "def _valid_submission(payload, challenges):\n"
GRID_VALIDATOR_SOURCE = (
    "def _valid_grid(grid):\n"
    "    if not isinstance(grid, list) or not 1 <= len(grid) <= 30:\n"
    "        return False\n"
    "    width = len(grid[0]) if isinstance(grid[0], list) else 0\n"
    "    return (1 <= width <= 30 and all(\n"
    "        isinstance(row, list) and len(row) == width\n"
    "        and all(type(value) is int and 0 <= value <= 9 for value in row)\n"
    "        for row in grid\n"
    "    ))\n\n\n"
)
BOUND_RECORDS_READER_SOURCE = (
    "def _read_bound_records(path, submission_sha):\n"
    "    \"\"\"Read a stable records checkpoint bound to the candidate submission.\"\"\"\n"
    "    records_path = path.with_name(\"records.json\")\n"
    "    try:\n"
    "        first_raw = records_path.read_bytes()\n"
    "        first_payload = json.loads(first_raw)\n"
    "        second_raw = records_path.read_bytes()\n"
    "    except (OSError, UnicodeDecodeError, ValueError, TypeError):\n"
    "        return None\n"
    "    if first_raw != second_raw or not isinstance(first_payload, dict):\n"
    "        return None\n"
    "    metadata = first_payload.get(\"metadata\")\n"
    "    if not isinstance(metadata, dict):\n"
    "        return None\n"
    "    if metadata.get(\"last_checkpoint_submission_sha256\") != submission_sha:\n"
    "        return None\n"
    "    return {\n"
    "        \"path\": records_path, \"raw\": first_raw, \"payload\": first_payload,\n"
    "        \"metadata\": metadata, \"sha256\": hashlib.sha256(first_raw).hexdigest(),\n"
    "    }\n\n\n"
)
SOLVER_PACKAGE_ANCHOR = (
    "    sys.path.insert(0, str(bundle))\n"
    "    sys.path.insert(0, str(bundle / \"scripts\"))\n"
)
SOLVER_PACKAGE_ACTIVATOR = (
    "def _activate_solver_package(bundle):\n"
    "    \"\"\"Find solver modules even if earlier cells cached another src package.\"\"\"\n"
    "    import importlib\n"
    "    bundle = Path(bundle)\n"
    "    for entry in (bundle, bundle / \"scripts\"):\n"
    "        text = str(entry)\n"
    "        if text in sys.path:\n"
    "            sys.path.remove(text)\n"
    "        sys.path.insert(0, text)\n"
    "    for name, relative in ((\"src\", \"src\"), (\"src.modules\", \"src/modules\")):\n"
    "        loaded = sys.modules.get(name)\n"
    "        if loaded is None:\n"
    "            continue\n"
    "        path = str(bundle / relative)\n"
    "        if not hasattr(loaded, \"__path__\") or not Path(path).is_dir():\n"
    "            raise RuntimeError(f\"invalid cached solver package: {name}\")\n"
    "        loaded.__path__ = [path, *(str(p) for p in loaded.__path__ if str(p) != path)]\n"
    "    importlib.invalidate_caches()\n\n\n"
)


def _source(cell: dict) -> str:
    value = cell["source"]
    return "".join(value) if isinstance(value, list) else value


def _set_source(cell: dict, source: str) -> None:
    cell["source"] = source.splitlines(keepends=True)


def _replace_assignment(source: str, name: str, value: object) -> str:
    tree = ast.parse(source)
    node = next(
        item for item in tree.body
        if isinstance(item, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == name for target in item.targets)
    )
    lines = source.splitlines(keepends=True)
    return "".join(lines[:node.lineno - 1]) + f"{name} = {value!r}\n" + "".join(lines[node.end_lineno:])


def _repair_challenge_path(source: str) -> str:
    if source.count(CHALLENGE_PATH_ORIGINAL) != 1:
        raise RuntimeError("NVARC settings challenge-path anchor is not unique")
    return source.replace(CHALLENGE_PATH_ORIGINAL, CHALLENGE_PATH_REPLACEMENT)


def _repair_runtime_helpers(source: str) -> str:
    if (source.count(GRID_VALIDATOR_ANCHOR) != 1
            or "def _valid_grid(" in source
            or "def _read_bound_records(" in source):
        raise RuntimeError("OpenCode runtime-helper anchor is missing or already patched")
    source = source.replace(GRID_VALIDATOR_ANCHOR,
                            GRID_VALIDATOR_SOURCE + BOUND_RECORDS_READER_SOURCE
                            + GRID_VALIDATOR_ANCHOR)
    if source.count("def proot_cpu_probe(bundle):\n") != 1:
        raise RuntimeError("OpenCode PRoot probe anchor is missing")
    if source.count(SOLVER_PACKAGE_ANCHOR) != 1:
        raise RuntimeError("OpenCode solver-package path anchor is missing")
    source = source.replace("def proot_cpu_probe(bundle):\n",
                            SOLVER_PACKAGE_ACTIVATOR + "def proot_cpu_probe(bundle):\n")
    source = source.replace(SOLVER_PACKAGE_ANCHOR,
                            "    _activate_solver_package(bundle)\n")
    bridge_anchor = (
        "def proot_bridge_cpu_probe(bundle):\n"
        "    \"\"\"Exercise the real PRoot child -> TCP bridge -> Unix relay path before GPU startup.\"\"\"\n"
    )
    if source.count(bridge_anchor) != 1:
        raise RuntimeError("OpenCode PRoot bridge anchor is missing")
    return source.replace(bridge_anchor, bridge_anchor + "    _activate_solver_package(bundle)\n")


def repair_notebook(notebook: dict) -> int:  # noqa: PLR0912
    """Repair every NVARC Python entrypoint and refresh its writefile gates."""
    changed = 0
    grid_validator_changed = 0
    written: dict[str, bytes] = {}
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = _source(cell)
        if MARKER in source:
            # Kaggle's PYTHONPATH uses underscores, but symlink targets and
            # traceback paths may use the hyphenated kernel slug.
            for quote in ("'", '"'):
                source = source.replace(
                    f"{quote}{MARKER}{quote} not in p",
                    f"{quote}{MARKER}{quote} not in p.replace('-', '_')",
                )
                source = source.replace(
                    f"{quote}{MARKER}{quote} in p",
                    f"{quote}{MARKER}{quote} in p.replace('-', '_')",
                )
            source, count = re.subn(
                r"(?m)^([ \t]*)" + re.escape(START) + r"$",
                lambda match: match.group(1) + REPLACEMENT.replace("\n", "\n" + match.group(1)),
                source,
            )
            if count != 1:
                raise RuntimeError("NVARC Sorokin path guard has no unique sys.path anchor")
            changed += 1
            _set_source(cell, source)
        if source.startswith("%%writefile settings.py\n"):
            source = _repair_challenge_path(source)
            _set_source(cell, source)
        if GRID_VALIDATOR_ANCHOR in source:
            source = _repair_runtime_helpers(source)
            grid_validator_changed += 1
            _set_source(cell, source)
        if source.startswith("%%writefile "):
            header, body = source.split("\n", 1)
            written[header.split(None, 1)[1].strip()] = body.encode()
    if changed != 5:
        raise RuntimeError(f"expected five NVARC import guards, found {changed}")
    if grid_validator_changed != 1:
        raise RuntimeError(f"expected one OpenCode grid validator, found {grid_validator_changed}")

    for cell in notebook["cells"]:
        source = _source(cell)
        if cell.get("cell_type") != "code" or "expected_runtime_hashes" not in source:
            continue
        tree = ast.parse(source)
        node = next(
            item for item in tree.body
            if isinstance(item, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "expected_runtime_hashes"
                    for target in item.targets)
        )
        hashes = ast.literal_eval(node.value)
        for name in ("settings.py", "starter.py", "run_all.py"):
            payload = written[name]
            hashes[name] = [
                hashlib.sha256(payload).hexdigest(),
                hashlib.sha256(payload + b"\n").hexdigest(),
            ]
        source = _replace_assignment(source, "expected_runtime_hashes", hashes)
        _set_source(cell, source)
        break
    else:
        raise RuntimeError("NVARC runtime hash gate missing")
    return changed
