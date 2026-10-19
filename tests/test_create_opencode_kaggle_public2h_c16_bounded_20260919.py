from __future__ import annotations

import ast
import base64
import gzip
import io
import json
from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import create_opencode_kaggle_public2h_c16_bounded_20260919 as builder  # noqa: E402


def _built():
    builder.build()
    notebook = json.loads(builder.OUT.read_text())
    source = "".join(notebook["cells"][1]["source"])
    node = next(
        item
        for item in ast.parse(source).body
        if isinstance(item, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "CONSTANTS" for target in item.targets)
    )
    constants = ast.literal_eval(node.value)
    packed = gzip.decompress(base64.b64decode(constants["BUNDLE_B64"]))
    with tarfile.open(fileobj=io.BytesIO(packed), mode="r:gz") as archive:
        files = {
            member.name: archive.extractfile(member).read()
            for member in archive.getmembers()
            if member.isfile()
        }
    command = json.loads(files["COMMANDS.json"])["actual_argv"]
    return notebook, source, constants, files, command


def _value(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def test_exact_policy_and_public_only_gate():
    notebook, source, constants, files, argv = _built()
    assert 'if HIDDEN_RERUN:\n    raise RuntimeError("Public-only diagnostic refuses competition reruns")' in source
    assert 'run_runner("competition", ordered_path, baseline, ids, 16, budget, challenges)' in source
    assert '"--job-order", "multi-test-first"' in source
    assert _value(argv, "--context-size") == "65536"
    assert _value(argv, "--concurrency") == "16"
    assert _value(argv, "--stage-timeout") == "4200"
    assert _value(argv, "--max-unmodified-solver-steps") == "10"
    assert _value(argv, "--no-write-rescue-timeout") == "600"
    assert _value(argv, "--no-write-rescue-variant") == "medium"
    assert _value(argv, "--no-write-rescue-max-steps") == "8"
    assert "--solver-tool-first" in argv
    assert "--stop-on-training-pass" in argv
    assert "--no-task-timeout" not in argv
    assert "--autonomous-artifact-contract" not in argv
    assert "--rlm-compaction-policy" not in argv
    assert "--no-write-rescue-disable-thinking" not in argv
    assert "--disable-first-candidate-thinking-repair" in argv
    assert constants["METADATA"]["visible_max_seconds"] == 7200.0
    assert constants["METADATA"]["first_candidate_thinking_repair"] is False
    assert notebook["metadata"]["arc2026_opencode_c16_bounded"]["competition_submit"] is False


def test_repairs_scoring_and_bundle_compile():
    _, source, _, files, _ = _built()
    assert "publication_deadline(STARTED, MAX_SECONDS, ARCHIVE_RESERVE" in source
    assert "live_tick(force=True)" in source
    assert "query_top2_hits" in source
    assert "_atomic_submission" in source
    evaluator = files["scripts/eval_opencode_precommit_reconcile_arc2.py"].decode()
    assert "disable_first_candidate_thinking_repair" in evaluator
    runner = files["scripts/run_nvarc_opencode_fallback.py"].decode()
    assert 'parser.add_argument("--disable-first-candidate-thinking-repair", action="store_true")' in runner
    for name, raw in files.items():
        if name.endswith(".py"):
            compile(raw, name, "exec")


def test_kaggle_metadata_is_private_offline_l4():
    _built()
    metadata = json.loads((builder.DIST / "kernel-metadata.json").read_text())
    assert metadata["id"] == builder.SLUG
    assert metadata["is_private"] is True
    assert metadata["enable_internet"] is False
    assert metadata["machine_shape"] == "NvidiaL4"
    assert metadata["competition_sources"] == ["arc-prize-2026-arc-agi-2"]
