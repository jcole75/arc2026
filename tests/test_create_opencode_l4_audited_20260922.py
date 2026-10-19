"""Guard the frozen solver policy while deploying the runtime overlay."""

import ast
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import create_opencode_l4_audited_20260922 as builder


def function(source, name):
    node = next(node for node in ast.parse(source).body
                if isinstance(node, ast.FunctionDef) and node.name == name)
    return ast.get_source_segment(source, node)


def test_audited_notebook_preserves_policy_and_binds_all_bundle_sources():
    notebook = builder.build_notebook()
    source = "".join(notebook["cells"][1]["source"])
    original = "".join(json.loads(builder.SOURCE.read_text())["cells"][1]["source"])
    for name in ("start_server", "runner_command", "main", "_competition_mode_from_value"):
        assert function(source, name) == function(original, name)
    assert "unchanged_publication_cache" in function(source, "_mirror_submission")
    assert source.count('"--no-compile"') == 1
    constants = next(ast.literal_eval(node.value) for node in ast.parse(source).body
                     if isinstance(node, ast.Assign)
                     and any(isinstance(target, ast.Name) and target.id == "CONSTANTS"
                             for target in node.targets))
    files, _ = builder.unpack_bundle(constants["BUNDLE_B64"])
    manifest = dict(line.split("  ", 1)[::-1]
                    for line in files["SHA256SUMS"].decode().splitlines())
    assert set(manifest) == set(files) - {"SHA256SUMS"}
    assert all(manifest[name] == hashlib.sha256(data).hexdigest()
               for name, data in files.items() if name != "SHA256SUMS")
    assert b"_signal_opencode_process_group" in files["src/modules/opencode_arc_runner.py"]
    assert b"body_prefix.extend(chunk)" in files["src/modules/opencode_arc_runner.py"]
    assert b"RESPONSE_FILE_FLUSH_INTERVAL_SECONDS" in files["scripts/capture_openai_http_traffic.py"]
    assert b"baseline_submission=nvarc_submission" in files["scripts/run_nvarc_opencode_fallback.py"]
    assert constants["METADATA"]["serving_optimization_promoted"] is False
