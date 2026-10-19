#!/usr/bin/env python3
"""Apply audited runtime fixes to the deployed bounded OpenCode L4 notebook.

The frozen solver policy and serving parameters remain those of the source
artifact. Serving experiments are separate until their results justify a change.
"""

import ast
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile

import create_opencode_kaggle_repair_20260918 as repair
import opencode_kaggle_runtime_overlay_20260922 as overlay


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks/arc2026-opencode-public2h-c16-bounded-20260919.ipynb"
OUTPUT = ROOT / "notebooks/arc2026-opencode-l4-audited-20260922.ipynb"


def replace_assignment(source, name, value):
    nodes = [node for node in ast.parse(source).body
             if isinstance(node, ast.Assign)
             and any(isinstance(target, ast.Name) and target.id == name
                     for target in node.targets)]
    if len(nodes) != 1:
        raise ValueError(f"expected one {name} assignment, got {len(nodes)}")
    node = nodes[0]
    lines = source.splitlines(keepends=True)
    return "".join(lines[:node.lineno - 1]) + f"{name} = {value!r}\n" + "".join(lines[node.end_lineno:])


def unpack_bundle(value):
    packed = gzip.decompress(base64.b64decode(value))
    with tarfile.open(fileobj=io.BytesIO(packed), mode="r:gz") as archive:
        members = [member for member in archive.getmembers() if member.isfile()]
        files = {member.name: archive.extractfile(member).read() for member in members}
        modes = {member.name: member.mode for member in members}
    return files, modes


def build_notebook():
    notebook = json.loads(SOURCE.read_text())
    source = "".join(notebook["cells"][1]["source"])
    original_code_sha = hashlib.sha256(source.encode()).hexdigest()
    constants = next(ast.literal_eval(node.value) for node in ast.parse(source).body
                     if isinstance(node, ast.Assign)
                     and any(isinstance(target, ast.Name) and target.id == "CONSTANTS"
                             for target in node.targets))
    files, modes = unpack_bundle(constants["BUNDLE_B64"])
    before_hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    files = overlay.patch_bundle(files)
    after_hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    for name, data in files.items():
        if name.endswith(".py"):
            compile(data, name, "exec")
    packed = repair.archive(files, modes)
    constants["BUNDLE_B64"] = base64.b64encode(gzip.compress(packed, mtime=0)).decode()
    constants["METADATA"].update(
        run_id="opencode_l4_audited_20260922",
        audit_source_code_sha256=original_code_sha,
        audit_source_notebook=str(SOURCE.relative_to(ROOT)),
        audit_version="runtime-correctness-20260922",
        audit_changed_files={name: {"before": before_hashes.get(name), "after": sha}
                             for name, sha in after_hashes.items()
                             if before_hashes.get(name) != sha},
        bundle_archive_sha256=hashlib.sha256(packed).hexdigest(),
        pip_install_no_compile=True,
        serving_optimization_promoted=False,
    )
    source = replace_assignment(source, "CONSTANTS", constants)
    publication = (ROOT / "scripts/opencode_kaggle_publication_20260918.py").read_text()
    source = repair.replace_node(source, "_mirror_submission", publication)
    source = source.replace('"--no-index", "--no-deps",',
                            '"--no-index", "--no-deps", "--no-compile",')
    compile(source, str(OUTPUT), "exec")
    notebook["cells"][1]["source"] = source.splitlines(keepends=True)
    notebook["cells"][0]["source"] = [
        "# OpenCode L4 runtime audit candidate — September 22\n",
        "Audited process shutdown, request relay, checkpoint publication, and ensemble runtime fixes. "
        "The deployed bounded c16 policy and TP4/MTP2 serving configuration are preserved. "
        "This artifact carries no new competition score claim.\n",
    ]
    notebook.setdefault("metadata", {})["arc2026_runtime_audit"] = {
        "source_code_sha256": original_code_sha,
        "changed_files": constants["METADATA"]["audit_changed_files"],
        "serving_optimization_promoted": False,
    }
    return notebook


if __name__ == "__main__":
    notebook = build_notebook()
    payload = json.dumps(notebook, indent=1) + "\n"
    OUTPUT.write_text(payload)
    print(json.dumps({"notebook": str(OUTPUT),
                      "sha256": hashlib.sha256(payload.encode()).hexdigest()}, indent=2))
