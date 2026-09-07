#!/usr/bin/env python3
"""Build a scored-equivalent NVARC93K primary with a residual-time fallback.

The historical NVARC notebook is the primary artifact.  Its settings cell is
normalized from two contradictory assignment blocks into one authoritative
block with the exact effective values used by the scored notebook.  The
canonical runtime files remain hash-gated; a small execution wrapper adds
fail-closed process/content receipts, deadline accounting, and ownership-safe
cleanup around the primary and residual fallback.  No fixed OpenCode reserve is
subtracted from NVARC.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import textwrap


ROOT = Path(__file__).resolve().parents[1]
CANONICAL_SOURCE_NOTEBOOK = ROOT / "notebooks/baselines/nvarc93k-ref55728713-v3-scored-28_61.ipynb"
CANONICAL_SOURCE_SHA256 = "8b06c5ab5626c93345f58f972d06493fb3c95db0725f23a7f2b5949bf5cf22a8"
USER_CLONE_NOTEBOOK = ROOT / "notebooks/baselines/nvarc93k-kaggle-canonical-clone-20260902.ipynb"
USER_CLONE_SHA256 = "4cb3600c2111904711e49da55e712e1d9ce5f26cb9e866b02f25d0dd4b6f579d"
OUTPUT_NOTEBOOK = ROOT / "notebooks/arc2026-nvarc93k-canonical-opencode-residual-l4x4-kaggle.ipynb"
FALLBACK_BUILDER_SHA256 = "0620efce5f99d21067af3bc5b6ecdde1afedecae6efb774a0a11428457d56eba"
FALLBACK_SOURCE_SHA256 = {
    "src/modules/nvarc_opencode_ensemble.py": ("11e5e2946638e3d3d362dd8d7f52dd072ea13c0ee237a9cdcb261a1a8cf962c7"),
    "src/modules/opencode_arc_runner.py": ("b959d2d29de5b4f6a54329b49d95aa40aa8c95450b74e5245a5d8baa046545c8"),
    "src/modules/arc_tools.py": ("59e1a4d3fbf8ea7f7c0afc4f8015281f55d79d3eaa1411f9354c33d8d73001a3"),
    "scripts/arc_eval_parse.py": ("95ffd37dc837639d8125bfd2c73a52fd46f9a1ee74217ffb5ee591c6883de3f0"),
    "scripts/eval_opencode_precommit_reconcile_arc2.py": (
        "d31a19b7f899be49542d8214f506837d3b3ac93b2a834599d761f5d40131a037"
    ),
    "scripts/run_nvarc_opencode_fallback.py": ("d7120f129ffe6aa7de80578e273d68fdd5b65c10713ae61caf33f00458842d97"),
}
SCORED_EFFECTIVE_SETTINGS = {
    "NUM_GPUS": 4,
    "TOTAL_RUN_SECONDS": 12 * 3600,
    "TIMEOUT_SAFETY_SECONDS": 10 * 60,
    "MIN_SECONDS_TO_START_GROUP": 120,
    "MAX_SECONDS_PER_KEY": 1320,
    "MAX_SECONDS_PER_GROUP": None,
    "GROUP_SIZE": 1,
    "TTT_GROUP_SIZE": 1,
    "INFERENCE_GROUP_SIZE": 1,
    "MAX_SEQ_LENGTH": 8192,
    "N_GUESSES": 2,
    "TRAIN_AUG_PERMUTE_N": 4,
    "TRAIN_AUG_EXACT_COUNT": None,
    "TRAIN_AUG_COUNT": 32,
    "INFERENCE_AUG_PERMUTE_N": 2,
    "INFERENCE_AUG_EXACT_COUNT": None,
    "INFERENCE_AUG_COUNT": 16,
    "INFERENCE_PROMPTS_PER_BASE_BATCH": 4,
    "RESCORE_AUG_PERMUTE_N": 2,
    "RESCORE_AUG_EXACT_COUNT": None,
    "RESCORE_AUG_COUNT": 16,
    "KGMON_RESCORING_MODE": "both",
    "RESCORE_BATCH_SIZE": 4,
    "SELECTION_ALGORITHM": "score_kgmon",
}
OPENCODE_RUNTIME_MANIFEST_SHA256 = "177b776917d4bd105dd03578c916cc48a4d7464609e264f0594b1ae062c8bc7a"
OPENCODE_GGUF_BYTES = 17_923_394_624
OPENCODE_GGUF_SHA256 = "bee238bbeb3dc0a34bde4d0dedbaee1f98c009e8bb4226f03070054c12fb1372"

# Reuse the audited holes-only merge, sandbox, server, and fallback cells.  Do
# not reuse that builder's primary-settings patch or its fixed time split.
import create_nvarc_opencode_ensemble_notebook as fallback_builder  # noqa: E402


APPENDIX = """## Residual-time, holes-only appendix

The runtime from Kaggle submission ref 55728713 (public score 28.61) remains
scored-equivalent.  Its duplicated, contradictory settings blocks are
collapsed into one authoritative block with the same effective values: 32
training augmentations, 16 inference prompts, 16 kgmon rescore prompts,
single-task groups, 1,320 seconds per task, and combined inference-plus-rescore
ranking.  The canonical runtime files remain hash-gated; the execution
wrapper adds fail-closed receipts and cleanup around the primary and fallback.
The primary retains lexicographic task order and the full 12-hour deadline.

On the hidden competition rerun, the shared 12-hour deadline starts in the
first executable cell.  OpenCode may start only after the NVARC process returns
successfully with a zero starter return code and a validated nonzero primary
submission, and after server readiness leaves at least 70 minutes.  If the
post-readiness budget is too small, the server is shut down and fallback is
skipped cleanly.  It can fill explicit placeholder slots only; retained NVARC
grids are hash-verified after every merge.  Input-copy grids remain primary
answers rather than being silently overwritten.  A `[[0]]` grid is a
placeholder only when it has no matching NVARC occurrence sidecar, so a decoded
all-zero answer remains retained.  No execution result or test solution is
returned to the model.  Host-network fallback is permitted only with an
explicit Kaggle offline assertion recorded in the server receipt; automatic
fallback otherwise stays in isolated modes.  The visible notebook run writes
a structural placeholder and skips both GPU solvers to conserve Kaggle quota.
"""

VISIBLE_RUN_ALL = """from __future__ import annotations

import json
from pathlib import Path

import settings as CFG


def main() -> None:
    challenges = json.loads(Path(CFG.challenges_path()).read_text())
    submission = {
        str(task_id): [
            {"attempt_1": [[0]], "attempt_2": [[0]]}
            for _query in task.get("test", [])
        ]
        for task_id, task in challenges.items()
    }
    output = Path(CFG.SUBMISSION_PATH)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(submission) + "\\n")
    temporary.replace(output)
    print(
        "VISIBLE_FAST_COMPLETE: wrote structural output without starting "
        "NVARC or OpenCode; hidden competition reruns use the scored-equivalent primary",
        "tasks=", len(submission),
    )


if __name__ == "__main__":
    main()
"""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _text(source: object) -> str:
    if isinstance(source, list):
        return "".join(str(part) for part in source)
    return str(source or "")


def _lines(source: str) -> list[str]:
    return source.splitlines(keepends=True)


def _markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(source)}


def _code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(source),
    }


def _early_deadline_cell() -> dict:
    """Start the competition clock before any model/runtime setup work.

    The original notebook only started its wall clock after all ``%%writefile``
    cells had run.  That made the residual budget depend on notebook setup and
    made a long setup appear free.  This cell is deliberately independent of
    ``settings.py`` so it can be the first executable cell while preserving the
    scored NVARC assignments exactly.
    """
    return _code(r"""import json
import os
import time
from pathlib import Path

_EARLY_CLOCK_PATH = Path("/kaggle/working/nvarc_opencode_clock.json")
_EARLY_TOTAL_SECONDS = 12 * 3600

if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
    if _EARLY_CLOCK_PATH.is_file():
        try:
            _early_clock = json.loads(_EARLY_CLOCK_PATH.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError("existing shared deadline receipt is unreadable") from exc
        if (
            not isinstance(_early_clock, dict)
            or int(_early_clock.get("total_seconds", -1)) != _EARLY_TOTAL_SECONDS
            or float(_early_clock.get("hard_stop", 0)) <= float(_early_clock.get("start", 0))
            or _early_clock.get("deadline_started_in_first_execution_cell") is not True
        ):
            raise RuntimeError("existing shared deadline receipt is invalid or stale")
    else:
        _early_start = time.time()
        _early_clock = {
            "format_version": 2,
            "start": _early_start,
            "hard_stop": _early_start + _EARLY_TOTAL_SECONDS,
            "total_seconds": _EARLY_TOTAL_SECONDS,
            "deadline_started_in_first_execution_cell": True,
            "deadline_source": "first-execution-cell",
        }
        _early_temporary = _EARLY_CLOCK_PATH.with_name(_EARLY_CLOCK_PATH.name + ".tmp")
        _early_temporary.write_text(json.dumps(_early_clock, sort_keys=True) + "\n")
        _early_temporary.replace(_EARLY_CLOCK_PATH)
    print("Shared Kaggle deadline started before primary setup:", json.dumps(_early_clock, sort_keys=True))
else:
    print("Visible run: shared hidden-rerun deadline is not started")
""")


def _runtime_file_hashes(source: dict) -> dict[str, list[str]]:
    """Return accepted hashes for files emitted by the canonical magics.

    IPython versions differ in whether ``%%writefile`` receives a final line
    ending.  Both representations preserve the cell text, so the runtime gate
    accepts exactly those two byte encodings and nothing else.
    """
    expected: dict[str, list[str]] = {}
    for index in range(2, 9):
        cell_source = _text(source["cells"][index].get("source"))
        first, separator, body = cell_source.partition("\n")
        if separator != "\n" or not first.startswith("%%writefile "):
            raise RuntimeError(f"canonical cell {index} is not a writefile cell")
        name = first.removeprefix("%%writefile ").strip()
        if not name or Path(name).name != name:
            raise RuntimeError(f"unsafe canonical runtime filename: {name!r}")
        candidates = {
            hashlib.sha256(body.encode()).hexdigest(),
            hashlib.sha256((body + "\n").encode()).hexdigest(),
        }
        expected[name] = sorted(candidates)
    return expected


def _normalized_settings_cell(source: dict) -> dict:
    """Collapse historical override debris without changing effective values."""
    original = _text(source["cells"][2].get("source"))
    expected_old = {
        "MAX_SECONDS_PER_KEY = 1200": 1,
        "TRAIN_AUG_PERMUTE_N = 16": 1,
        "RESCORE_AUG_PERMUTE_N = 1": 1,
        'KGMON_RESCORING_MODE = "rescore"': 1,
    }
    for marker, count in expected_old.items():
        if original.count(marker) != count:
            raise RuntimeError(f"historical settings marker changed: {marker!r}")

    override_start = original.index("# Time / timeout\n", original.index("RUN_LOCAL_BENCHMARK"))
    override_end = original.index(
        "# These are still environment variables internally",
        override_start,
    )
    normalized = original[:override_start] + original[override_end:]
    historical_explanation = """The 8 geometry variants come from identity/transpose times four rotations.
So the old TRAIN_AUG_N=16 means 8 * 16 = 128 training items per source key,
and the old EVAL_AUG_N=2 means 8 * 2 = 16 inference prompts per source test
item.

Use the *_AUG_EXACT_COUNT knobs to request an exact number of produced items.
Leave them as None to use the legacy 8 * PERMUTE_N method.
"""
    authoritative_explanation = """The 8 geometry variants come from identity/transpose times four rotations.
This notebook uses 4 training permutation passes (32 items), 2 inference
passes (16 prompts), and 2 rescore passes (16 prompts).  The *_EXACT_COUNT
knobs remain None, so these legacy products are the authoritative counts.
"""
    if normalized.count(historical_explanation) != 1:
        raise RuntimeError("historical augmentation explanation changed")
    normalized = normalized.replace(
        historical_explanation,
        authoritative_explanation,
    )
    replacements = {
        "MAX_SECONDS_PER_KEY = 1200": "MAX_SECONDS_PER_KEY = 1320",
        "3 * 1200 sec": "3 * 1320 sec",
        "TRAIN_AUG_PERMUTE_N = 16": "TRAIN_AUG_PERMUTE_N = 4",
        "8 * 16 = 128 training items per source puzzle": ("8 * 4 = 32 training items per source puzzle"),
        "RESCORE_AUG_PERMUTE_N = 1": "RESCORE_AUG_PERMUTE_N = 2",
        "8 * 1 = 8 rescoring prompts": "8 * 2 = 16 rescoring prompts",
        'KGMON_RESCORING_MODE = "rescore"': 'KGMON_RESCORING_MODE = "both"',
    }
    for old, new in replacements.items():
        if normalized.count(old) != 1:
            raise RuntimeError(f"normalized settings replacement is ambiguous: {old!r}")
        normalized = normalized.replace(old, new)

    header = (
        "# AUTHORITATIVE SCORED-EQUIVALENT SETTINGS\n"
        "# This cell intentionally contains one assignment per runtime knob.\n"
        "# Effective values match Kaggle ref 55728713; stale overrides removed.\n\n"
    )
    magic, separator, body = normalized.partition("\n")
    if magic != "%%writefile settings.py" or not separator:
        raise RuntimeError("historical settings cell lost its writefile magic")
    normalized = magic + "\n" + header + body
    return _code(normalized)


def _clock_and_visible_guard_cell(
    runtime_hashes: dict[str, list[str]],
    normalized_settings_cell_sha256: str,
) -> dict:
    source = """import hashlib
import json
import time
from pathlib import Path

import settings as CFG

expected_runtime_hashes = __RUNTIME_HASHES__
observed_runtime_hashes = {}
for name, accepted in expected_runtime_hashes.items():
    path = Path(name)
    if not path.is_file():
        raise RuntimeError(f"canonical NVARC runtime file is missing: {name}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest not in accepted:
        raise RuntimeError(
            f"canonical NVARC runtime file changed: {name} sha256={digest}"
        )
    observed_runtime_hashes[name] = digest

resolved_primary_settings = {
    "NUM_GPUS": int(CFG.NUM_GPUS),
    "TOTAL_RUN_SECONDS": int(CFG.TOTAL_RUN_SECONDS),
    "TIMEOUT_SAFETY_SECONDS": int(CFG.TIMEOUT_SAFETY_SECONDS),
    "MIN_SECONDS_TO_START_GROUP": int(CFG.MIN_SECONDS_TO_START_GROUP),
    "MAX_SECONDS_PER_KEY": CFG.MAX_SECONDS_PER_KEY,
    "MAX_SECONDS_PER_GROUP": CFG.MAX_SECONDS_PER_GROUP,
    "GROUP_SIZE": CFG.GROUP_SIZE,
    "TTT_GROUP_SIZE": CFG.TTT_GROUP_SIZE,
    "INFERENCE_GROUP_SIZE": CFG.INFERENCE_GROUP_SIZE,
    "MAX_SEQ_LENGTH": int(CFG.MAX_SEQ_LENGTH),
    "N_GUESSES": int(CFG.N_GUESSES),
    "TRAIN_AUG_PERMUTE_N": int(CFG.TRAIN_AUG_PERMUTE_N),
    "TRAIN_AUG_EXACT_COUNT": CFG.TRAIN_AUG_EXACT_COUNT,
    "TRAIN_AUG_COUNT": int(CFG.train_aug_count()),
    "INFERENCE_AUG_PERMUTE_N": int(CFG.INFERENCE_AUG_PERMUTE_N),
    "INFERENCE_AUG_EXACT_COUNT": CFG.INFERENCE_AUG_EXACT_COUNT,
    "INFERENCE_AUG_COUNT": int(CFG.inference_aug_count()),
    "INFERENCE_PROMPTS_PER_BASE_BATCH": int(CFG.INFERENCE_PROMPTS_PER_BASE_BATCH),
    "RESCORE_AUG_PERMUTE_N": int(CFG.RESCORE_AUG_PERMUTE_N),
    "RESCORE_AUG_EXACT_COUNT": CFG.RESCORE_AUG_EXACT_COUNT,
    "RESCORE_AUG_COUNT": int(CFG.rescore_aug_count()),
    "KGMON_RESCORING_MODE": str(CFG.KGMON_RESCORING_MODE),
    "RESCORE_BATCH_SIZE": int(CFG.RESCORE_BATCH_SIZE),
    "SELECTION_ALGORITHM": str(CFG.SELECTION_ALGORITHM),
}
expected_primary_settings = __SCORED_SETTINGS__
if resolved_primary_settings != expected_primary_settings:
    raise RuntimeError(
        "resolved NVARC settings differ from scored ref 55728713: "
        f"observed={resolved_primary_settings!r} expected={expected_primary_settings!r}"
    )
resolved_primary_settings_sha256 = hashlib.sha256(
    (json.dumps(resolved_primary_settings, sort_keys=True) + "\\n").encode()
).hexdigest()

if CFG.is_rerun():
    if not Path(CFG.MODEL_PATH).is_dir():
        raise RuntimeError(f"canonical NVARC model mount is missing: {CFG.MODEL_PATH}")
    clock_path = Path("/kaggle/working/nvarc_opencode_clock.json")
    if not clock_path.is_file():
        raise RuntimeError("shared deadline receipt is missing; refusing to start primary")
    try:
        clock = json.loads(clock_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("shared deadline receipt is unreadable") from exc
    if (
        not isinstance(clock, dict)
        or int(clock.get("total_seconds", -1)) != 12 * 3600
        or float(clock.get("hard_stop", 0)) <= float(clock.get("start", 0))
        or clock.get("deadline_started_in_first_execution_cell") is not True
    ):
        raise RuntimeError("shared deadline receipt was not started by the first execution cell")
    clock.update(
        {
            "format_version": 2,
            "historical_scored_source_notebook_sha256": __CANONICAL_SHA__,
            "normalized_settings_cell_sha256": __NORMALIZED_SETTINGS_SHA__,
            "resolved_primary_settings": resolved_primary_settings,
            "resolved_primary_settings_sha256": resolved_primary_settings_sha256,
            "canonical_primary_runtime_file_sha256": observed_runtime_hashes,
            "fallback_source_sha256": __FALLBACK_HASHES__,
            "policy": "scored-equivalent-primary-then-residual-time-holes-only",
        }
    )
    temporary = clock_path.with_name(clock_path.name + ".tmp")
    temporary.write_text(json.dumps(clock, sort_keys=True) + "\\n")
    temporary.replace(clock_path)
    print("Canonical NVARC primary clock:", json.dumps(clock, sort_keys=True))
else:
    Path("run_all.py").write_text(__VISIBLE_RUN_ALL__)
    print("Installed visible-only quota-saving runner; hidden primary is unchanged")
"""
    source = source.replace("__RUNTIME_HASHES__", repr(runtime_hashes))
    source = source.replace("__CANONICAL_SHA__", repr(CANONICAL_SOURCE_SHA256))
    source = source.replace("__SCORED_SETTINGS__", repr(SCORED_EFFECTIVE_SETTINGS))
    source = source.replace(
        "__NORMALIZED_SETTINGS_SHA__",
        repr(normalized_settings_cell_sha256),
    )
    source = source.replace("__FALLBACK_HASHES__", repr(FALLBACK_SOURCE_SHA256))
    source = source.replace("__VISIBLE_RUN_ALL__", repr(VISIBLE_RUN_ALL))
    return _code(source)


def _embedded_payload() -> dict[str, str]:
    payload = {target: path.read_text(encoding="utf-8") for target, path in fallback_builder.EMBEDDED_FILES.items()}
    protocol_target = "scripts/eval_opencode_precommit_reconcile_arc2.py"
    protocol_source = payload[protocol_target]
    constants_start = protocol_source.index("DEFAULT_CHALLENGES =")
    constants_end = protocol_source.index("TRAIN_ONLY_TESTS =")
    protocol_source = protocol_source[:constants_start] + protocol_source[constants_end:]
    protocol_source = protocol_source[: protocol_source.index("def score_record(")]
    payload[protocol_target] = protocol_source
    return payload


def _verified_embedded_files_cell() -> dict:
    payload = _embedded_payload()
    payload_hashes = {target: hashlib.sha256(content.encode()).hexdigest() for target, content in payload.items()}
    source = """import hashlib
from pathlib import Path

embedded = __EMBEDDED__
expected_embedded_sha256 = __EMBEDDED_HASHES__
for relative, content in embedded.items():
    path = Path(relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    if path.suffix == ".py":
        path.chmod(0o755)
    observed = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = expected_embedded_sha256.get(relative)
    if observed != expected:
        raise RuntimeError(
            f"embedded fallback file changed while writing: {relative} "
            f"sha256={observed} expected={expected}"
        )
print("Embedded verified OpenCode fallback files:", sorted(embedded))
"""
    source = source.replace("__EMBEDDED__", repr(payload))
    source = source.replace("__EMBEDDED_HASHES__", repr(payload_hashes))
    return _code(source)


def _fallback_configuration_cell() -> dict:
    source = """import json
import hashlib
import time
from pathlib import Path

import settings as CFG

# These attributes are installed only after the scored-equivalent primary exits.
# They cannot change NVARC training, inference, ordering, or rescoring.
ENSEMBLE_TOTAL_SECONDS = 12 * 3600
ENSEMBLE_FINAL_BUFFER_SECONDS = 10 * 60
ENSEMBLE_OPENCODE_MIN_START_SECONDS = 70 * 60
ENSEMBLE_CLOCK_PATH = "/kaggle/working/nvarc_opencode_clock.json"
__OPENCODE_SETTINGS__
for name, value in list(locals().items()):
    if name.startswith("ENSEMBLE_"):
        setattr(CFG, name, value)

if CFG.is_rerun():
    clock_path = Path(ENSEMBLE_CLOCK_PATH)
    clock = json.loads(clock_path.read_text())
    now = time.time()
    primary_process_path = Path("/kaggle/working/nvarc_primary_process_receipt.json")
    if not primary_process_path.is_file():
        raise RuntimeError(
            "NVARC primary process receipt is missing; refusing OpenCode fallback"
        )
    primary_process = json.loads(primary_process_path.read_text())
    if (
        not isinstance(primary_process, dict)
        or primary_process.get("status") != "success"
        or int(primary_process.get("process_returncode", -1)) != 0
        or int(primary_process.get("starter_returncode", -1)) != 0
        or int(primary_process.get("usable_nonzero_grid_count", 0)) < 1
        or not isinstance(primary_process.get("submission_sha256"), str)
    ):
        raise RuntimeError(
            "NVARC primary did not complete successfully with usable nonzero content; "
            "refusing OpenCode fallback"
        )
    primary_submission_path = Path(CFG.SUBMISSION_PATH)
    if not primary_submission_path.is_file():
        raise RuntimeError("successful NVARC receipt has no matching submission.json")
    primary_submission_sha256 = hashlib.sha256(
        primary_submission_path.read_bytes()
    ).hexdigest()
    if primary_submission_sha256 != primary_process["submission_sha256"]:
        raise RuntimeError(
            "NVARC primary submission changed after its successful process receipt"
        )
    primary_receipt = {
        "format_version": 2,
        "historical_scored_source_notebook_sha256": __CANONICAL_SHA__,
        "primary_start": float(clock["start"]),
        "primary_end": now,
        "primary_elapsed_seconds": now - float(clock["start"]),
        "remaining_seconds": max(0.0, float(clock["hard_stop"]) - now),
        "submission_exists": True,
        "process_returncode": int(primary_process["process_returncode"]),
        "starter_returncode": int(primary_process["starter_returncode"]),
        "task_count": len(challenges),
        "query_count": sum(len(task.get("test", [])) for task in challenges.values()),
        "usable_nonzero_grid_count": int(primary_process["usable_nonzero_grid_count"]),
        "submission_sha256": primary_submission_sha256,
    }
    output = Path("/kaggle/working/canonical_nvarc_primary_receipt.json")
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(primary_receipt, sort_keys=True) + "\\n")
    temporary.replace(output)
    print("Canonical NVARC primary completed:", json.dumps(primary_receipt, sort_keys=True))
"""
    source = source.replace(
        "__OPENCODE_SETTINGS__",
        fallback_builder.OPENCODE_SETTINGS_BLOCK.strip(),
    )
    source = source.replace("__CANONICAL_SHA__", repr(CANONICAL_SOURCE_SHA256))
    return _code(source)


def _primary_execution_cell() -> dict:
    """Run NVARC and publish an explicit, content-checked success receipt.

    ``run_all.py`` historically catches failures and ``make_submission.py``
    writes an all-zero output in its exception path.  The wrapper therefore
    snapshots any previous usable primary, binds the child return code, and
    restores the snapshot (or fails closed) whenever the new output is not a
    usable nonzero submission.
    """
    return _code(r'''import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import settings as CFG


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)


def _atomic_write_json(path: Path, payload: dict) -> None:
    _atomic_write_bytes(
        path,
        (json.dumps(payload, sort_keys=True) + "\n").encode(),
    )


def _patch_run_all_for_starter_receipt(run_all_path: Path, receipt_path: Path):
    """Make the historical wrapper expose its swallowed starter return code."""
    original = run_all_path.read_text()
    marker = (
        '        result = subprocess.run([sys.executable, "starter.py", '
        '"--end-time", str(end_time)], check=False)\n'
    )
    if original.count(marker) != 1:
        raise RuntimeError("run_all.py starter invocation changed; refusing to patch it")
    patched = original.replace(
        "import traceback\n",
        "import json\nfrom pathlib import Path\nimport traceback\n",
        1,
    )
    receipt_write = (
        marker
        + "        Path(" + repr(str(receipt_path)) + ").write_text(\n"
        + "            json.dumps({\"format_version\": 1, \"starter_returncode\": int(result.returncode)})\n"
        + "            + \"\\n\"\n"
        + "        )\n"
    )
    patched = patched.replace(marker, receipt_write, 1)
    run_all_path.write_text(patched)
    return original


def _grid_info(value):
    if not isinstance(value, list) or not value or len(value) > 30:
        return None
    if not all(isinstance(row, list) and 0 < len(row) <= 30 for row in value):
        return None
    width = len(value[0])
    if any(len(row) != width for row in value):
        return None
    cells = [cell for row in value for cell in row]
    if any(isinstance(cell, bool) or not isinstance(cell, int) or not 0 <= cell <= 9 for cell in cells):
        return None
    return {
        "rows": len(value),
        "cols": width,
        "nonzero_cells": sum(cell != 0 for cell in cells),
    }


def _inspect_submission(path: Path, challenges: dict):
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        return None, {"valid": False, "error": f"unreadable:{type(exc).__name__}:{exc}"}
    if not isinstance(payload, dict) or set(payload) != set(challenges):
        return None, {"valid": False, "error": "challenge-task-set-mismatch"}
    nonzero_grid_count = 0
    nonzero_cell_count = 0
    grid_count = 0
    for task_id, task in challenges.items():
        rows = payload.get(task_id)
        if not isinstance(rows, list) or len(rows) != len(task.get("test", [])):
            return None, {"valid": False, "error": f"row-count:{task_id}"}
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"attempt_1", "attempt_2"}:
                return None, {"valid": False, "error": f"attempt-keys:{task_id}"}
            for attempt in ("attempt_1", "attempt_2"):
                info = _grid_info(row[attempt])
                if info is None:
                    return None, {"valid": False, "error": f"invalid-grid:{task_id}"}
                grid_count += 1
                nonzero_cell_count += int(info["nonzero_cells"])
                nonzero_grid_count += int(info["nonzero_cells"] > 0)
    return payload, {
        "valid": True,
        "grid_count": grid_count,
        "usable_nonzero_grid_count": nonzero_grid_count,
        "usable_nonzero_cell_count": nonzero_cell_count,
    }


working = Path("/kaggle/working")
submission_path = Path(CFG.SUBMISSION_PATH)
if not submission_path.is_absolute():
    submission_path = working / submission_path
primary_receipt_path = working / "nvarc_primary_process_receipt.json"
starter_receipt_path = working / "nvarc_starter_process_receipt.json"
last_valid_path = working / "nvarc_last_valid_primary_submission.json"
challenges = json.loads(Path(CFG.challenges_path()).read_text())

if not CFG.is_rerun():
    result = subprocess.run([sys.executable, "run_all.py"], check=False)
    print("run_all.py return code:", result.returncode)
else:
    # In a rerun, replace any stale process receipt before starting the child.
    _atomic_write_json(
        primary_receipt_path,
        {
            "format_version": 2,
            "status": "running",
            "process_returncode": None,
            "started_unix": time.time(),
        },
    )
    starter_receipt_path.unlink(missing_ok=True)
    run_all_path = Path("run_all.py")
    original_run_all = _patch_run_all_for_starter_receipt(
        run_all_path,
        starter_receipt_path,
    )
    previous_report = {"valid": False, "error": "no-preexisting-submission"}
    if submission_path.is_file():
        _, previous_report = _inspect_submission(submission_path, challenges)
        if (
            previous_report.get("valid") is True
            and int(previous_report.get("usable_nonzero_grid_count", 0)) > 0
        ):
            _atomic_write_bytes(last_valid_path, submission_path.read_bytes())
    try:
        try:
            result = subprocess.run([sys.executable, "run_all.py"], check=False)
            process_returncode = int(result.returncode)
            process_error = None
        except Exception as exc:
            result = None
            process_returncode = None
            process_error = f"{type(exc).__name__}: {exc}"
    finally:
        # The hash-gated canonical runtime remains the recorded source; the
        # patch exists only around this invocation to expose its child status.
        run_all_path.write_text(original_run_all)

    try:
        starter_receipt = json.loads(starter_receipt_path.read_text())
    except (OSError, json.JSONDecodeError):
        starter_receipt = {}
    starter_returncode = starter_receipt.get("starter_returncode")

    _, candidate_report = _inspect_submission(submission_path, challenges)
    candidate_sha256 = (
        hashlib.sha256(submission_path.read_bytes()).hexdigest()
        if submission_path.is_file()
        else None
    )
    success = bool(
        process_returncode == 0
        and starter_returncode == 0
        and process_error is None
        and candidate_report.get("valid") is True
        and int(candidate_report.get("usable_nonzero_grid_count", 0)) > 0
        and candidate_sha256 is not None
    )
    restored_last_valid = False
    if success:
        _atomic_write_bytes(last_valid_path, submission_path.read_bytes())
    elif last_valid_path.is_file():
        _atomic_write_bytes(submission_path, last_valid_path.read_bytes())
        restored_last_valid = True
    elif submission_path.is_file():
        # Do not leave make_submission.py's all-zero exception output looking
        # like a successful primary.  The following handoff will fail closed.
        failed_path = working / "nvarc_failed_submission.json"
        try:
            submission_path.replace(failed_path)
        except OSError:
            submission_path.unlink(missing_ok=True)

    _, final_report = _inspect_submission(submission_path, challenges)
    final_sha256 = (
        hashlib.sha256(submission_path.read_bytes()).hexdigest()
        if submission_path.is_file()
        else None
    )
    receipt = {
        "format_version": 2,
        "status": "success" if success else "failed",
        "process_returncode": process_returncode,
        "starter_returncode": starter_returncode,
        "starter_receipt": starter_receipt,
        "process_error": process_error,
        "started_unix": json.loads(primary_receipt_path.read_text())["started_unix"],
        "finished_unix": time.time(),
        "candidate_sha256": candidate_sha256,
        "candidate_report": candidate_report,
        "task_count": len(challenges),
        "query_count": sum(len(task.get("test", [])) for task in challenges.values()),
        "usable_nonzero_grid_count": int(final_report.get("usable_nonzero_grid_count", 0)),
        "usable_nonzero_cell_count": int(final_report.get("usable_nonzero_cell_count", 0)),
        "submission_sha256": final_sha256,
        "final_report": final_report,
        "preexisting_report": previous_report,
        "restored_last_valid_primary": restored_last_valid,
        "last_valid_primary_available": last_valid_path.is_file(),
    }
    _atomic_write_json(primary_receipt_path, receipt)
    if not success:
        print(
            "NVARC primary failed content/return-code gate; OpenCode will not run:",
            json.dumps(receipt, sort_keys=True),
        )
    else:
        print("NVARC primary success receipt:", json.dumps(receipt, sort_keys=True))
''')


def _cleanup_and_validate_source() -> str:
    return r"""import hashlib
import json
import os
from pathlib import Path
import signal
import time

from src.modules.nvarc_opencode_ensemble import verify_retained_nvarc_slots

# Clean up and reap every owned server handle, including startup failures that
# happened before state publication.
owned_pids = set()
graceful_pids = set()
forced_pids = set()
verified_state_pids = set()
unverified_state_processes = []
for handle in list(globals().get("process_handles", [])):
    try:
        pid = int(handle.pid)
        if pid > 1:
            owned_pids.add(pid)
        if handle.poll() is None:
            handle.terminate()
            try:
                handle.wait(timeout=10)
                graceful_pids.add(pid)
            except Exception:
                handle.kill()
                handle.wait(timeout=10)
                forced_pids.add(pid)
        else:
            handle.wait(timeout=1)
            graceful_pids.add(pid)
    except Exception as exc:
        print("OpenCode handle cleanup warning:", type(exc).__name__, exc)
state_path = Path("/kaggle/working/opencode_server_state.json")
if state_path.is_file():
    try:
        state = json.loads(state_path.read_text())
    except Exception:
        state = {}
    def _proc_argv(pid):
        try:
            raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        except (OSError, ValueError):
            return []
        return [part.decode(errors="replace") for part in raw.split(b"\\0") if part]

    def _state_process_identity_matches(process):
        try:
            pid = int(process["pid"])
            port = str(int(process["port"]))
        except (TypeError, ValueError, KeyError):
            return False, None
        argv = _proc_argv(pid)
        try:
            port_index = argv.index("--port")
        except ValueError:
            return False, pid
        server_identity = any(Path(arg).name == "llama-server" for arg in argv)
        return (
            pid > 1
            and server_identity
            and port_index + 1 < len(argv)
            and argv[port_index + 1] == port
            and "--model" in argv
        ), pid

    for process in state.get("processes", []) if isinstance(state, dict) else []:
        try:
            matches, pid = _state_process_identity_matches(process)
            if matches:
                owned_pids.add(pid)
                verified_state_pids.add(pid)
            else:
                unverified_state_processes.append(
                    {"pid": process.get("pid"), "port": process.get("port")}
                )
        except (ProcessLookupError, PermissionError, TypeError, ValueError, KeyError):
            unverified_state_processes.append(
                {"pid": process.get("pid"), "port": process.get("port")}
                if isinstance(process, dict)
                else {"record": repr(process)}
            )


def pid_alive(pid):
    try:
        waited, _status = os.waitpid(pid, os.WNOHANG)
        if waited == pid:
            return False
    except ChildProcessError:
        pass
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


remaining_pids = {pid for pid in owned_pids if pid_alive(pid)}
for pid in remaining_pids:
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
deadline = time.monotonic() + 10
while remaining_pids and time.monotonic() < deadline:
    time.sleep(0.1)
    remaining_pids = {pid for pid in remaining_pids if pid_alive(pid)}
for pid in remaining_pids:
    try:
        os.kill(pid, signal.SIGKILL)
        forced_pids.add(pid)
    except ProcessLookupError:
        pass
deadline = time.monotonic() + 5
while remaining_pids and time.monotonic() < deadline:
    time.sleep(0.1)
    remaining_pids = {pid for pid in remaining_pids if pid_alive(pid)}
cleanup_receipt = {
    "owned_pids": sorted(owned_pids),
    "verified_state_pids": sorted(verified_state_pids),
    "unverified_state_processes": unverified_state_processes,
    "graceful_pids": sorted(graceful_pids),
    "forced_pids": sorted(forced_pids),
    "still_alive_pids": sorted(remaining_pids),
    "verified_all_exited": not remaining_pids,
}
if remaining_pids:
    cleanup_message = f"owned OpenCode processes still alive: {sorted(remaining_pids)}"
    fallback_error = (
        f"{fallback_error}; {cleanup_message}" if fallback_error else cleanup_message
    )
print("OpenCode cleanup:", json.dumps(cleanup_receipt, sort_keys=True))

working = Path("/kaggle/working")
submission_path = working / "submission.json"
submission = json.loads(submission_path.read_text())
challenges = json.loads(Path(CFG.challenges_path()).read_text())
if set(submission) != set(challenges):
    raise RuntimeError("final submission task IDs do not match active challenges")
query_count = 0
for task_id, task in challenges.items():
    rows = submission.get(task_id)
    expected_rows = len(task.get("test", []))
    if not isinstance(rows, list) or len(rows) != expected_rows:
        raise RuntimeError(f"submission row count invalid for {task_id}")
    for row in rows:
        query_count += 1
        if not isinstance(row, dict) or set(row) != {"attempt_1", "attempt_2"}:
            raise RuntimeError(f"attempt keys invalid for {task_id}")

retained_audit = None
nvarc_path = working / "nvarc_submission.json"
slot_path = working / "nvarc_slot_report.json"
if CFG.is_rerun() and nvarc_path.is_file() and slot_path.is_file():
    nvarc = json.loads(nvarc_path.read_text())
    slot_payload = json.loads(slot_path.read_text())
    slots = slot_payload.get("slots") if isinstance(slot_payload, dict) else None
    if not isinstance(slots, dict):
        raise RuntimeError("NVARC slot report is missing its slots mapping")
    retained_audit = verify_retained_nvarc_slots(
        nvarc,
        submission,
        challenges,
        slots,
    )
    if retained_audit.get("retained_nvarc_preserved") is not True:
        raise RuntimeError("retained NVARC outputs were not preserved")

receipt = {
    "format_version": 1,
    "historical_scored_source_notebook_sha256": __CANONICAL_SHA__,
    "policy": "scored-equivalent-primary-then-residual-time-holes-only",
    "task_count": len(submission),
    "query_count": query_count,
    "fallback_requested": fallback_requested,
    "fallback_started": fallback_started,
    "fallback_error": fallback_error,
    "fallback_skip_reason": fallback_skip_reason,
    "remaining_after_server_ready": remaining_after_server_ready,
    "cleanup": cleanup_receipt,
    "nvarc_input_copy_policy": "retain-as-primary-answer",
    "nvarc_zero_grid_policy": "placeholder-only-with-zero-decoded-occurrences",
    "retained_nvarc_audit": retained_audit,
    "submission_sha256": hashlib.sha256(submission_path.read_bytes()).hexdigest(),
}
receipt_path = working / "canonical_nvarc_residual_final_receipt.json"
temporary = receipt_path.with_name(receipt_path.name + ".tmp")
temporary.write_text(json.dumps(receipt, sort_keys=True) + "\n")
temporary.replace(receipt_path)
print("Final canonical-primary submission:", json.dumps(receipt, sort_keys=True))
""".replace("__CANONICAL_SHA__", repr(CANONICAL_SOURCE_SHA256))


def _strict_handoff_validation_cell() -> dict:
    return _code(r"""import hashlib
import json
from pathlib import Path

import settings as CFG

if CFG.is_rerun():
    working = Path("/kaggle/working")
    primary_receipt_path = working / "nvarc_primary_process_receipt.json"
    if not primary_receipt_path.is_file():
        raise RuntimeError("NVARC primary process receipt is missing")
    primary_receipt = json.loads(primary_receipt_path.read_text())
    if (
        not isinstance(primary_receipt, dict)
        or primary_receipt.get("status") != "success"
        or int(primary_receipt.get("process_returncode", -1)) != 0
        or int(primary_receipt.get("starter_returncode", -1)) != 0
        or int(primary_receipt.get("usable_nonzero_grid_count", 0)) < 1
        or not isinstance(primary_receipt.get("submission_sha256"), str)
    ):
        raise RuntimeError("NVARC primary receipt is not a successful usable run")
    current_submission_sha256 = hashlib.sha256(
        (working / "submission.json").read_bytes()
    ).hexdigest()
    if current_submission_sha256 != primary_receipt["submission_sha256"]:
        raise RuntimeError("submission does not match successful NVARC primary receipt")
    challenges = json.loads(Path(CFG.challenges_path()).read_text())
    nvarc = json.loads((working / "nvarc_submission.json").read_text())
    final = json.loads((working / "submission.json").read_text())
    slot_payload = json.loads((working / "nvarc_slot_report.json").read_text())
    plan = json.loads((working / "opencode_fallback_plan.json").read_text())
    slots = slot_payload.get("slots") if isinstance(slot_payload, dict) else None
    jobs = plan.get("jobs") if isinstance(plan, dict) else None
    if not isinstance(slots, dict) or set(slots) != set(challenges):
        raise RuntimeError("NVARC slot report does not cover the exact challenge task set")
    if not isinstance(jobs, list):
        raise RuntimeError("OpenCode task plan is missing its jobs list")
    expected_job_ids = set()
    for task_id, task in challenges.items():
        rows = slots.get(task_id)
        expected_count = len(task.get("test", []))
        if not isinstance(rows, list) or len(rows) != expected_count:
            raise RuntimeError(f"NVARC slot report row count invalid for {task_id}")
        task_has_hole = False
        for test_index, row in enumerate(rows):
            if not isinstance(row, dict):
                raise RuntimeError(f"NVARC slot report row invalid for {task_id}:{test_index}")
            kept = set(row.get("kept") or [])
            empty = set(row.get("empty") or [])
            attempts = {"attempt_1", "attempt_2"}
            if kept & empty or kept | empty != attempts:
                raise RuntimeError(
                    f"NVARC slot partition invalid for {task_id}:{test_index}"
                )
            task_has_hole = task_has_hole or bool(empty)
        if task_has_hole:
            expected_job_ids.add(task_id)
    observed_job_ids = [
        str(job.get("task_id"))
        for job in jobs
        if isinstance(job, dict) and job.get("task_id") is not None
    ]
    if (
        len(observed_job_ids) != len(jobs)
        or len(set(observed_job_ids)) != len(observed_job_ids)
        or set(observed_job_ids) != expected_job_ids
    ):
        raise RuntimeError("OpenCode jobs do not exactly match tasks with NVARC holes")
    for job in jobs:
        task_id = str(job["task_id"])
        expected_indices = list(range(len(challenges[task_id].get("test", []))))
        if job.get("all_test_indices") != expected_indices:
            raise RuntimeError(f"OpenCode job is not task-atomic for {task_id}")
    if final != nvarc:
        raise RuntimeError("handoff changed the raw canonical NVARC submission")
    print(
        "Strict NVARC handoff validated:",
        {"tasks": len(challenges), "fallback_jobs": len(jobs)},
    )
""")


def _residual_runtime_cell() -> dict:
    server_source = _text(fallback_builder._server_cell()["source"]).rstrip()
    runtime_identity_marker = (
        "runtime_manifest_path, runtime_manifest, verified_runtime_assets = load_verified_runtime_bundle()\n"
    )
    if server_source.count(runtime_identity_marker) != 1:
        raise RuntimeError("fallback server runtime identity marker changed")
    server_source = server_source.replace(
        runtime_identity_marker,
        runtime_identity_marker
        + "if sha256(runtime_manifest_path) != __RUNTIME_MANIFEST_SHA__:\n"
        + '    raise RuntimeError("OpenCode runtime manifest hash mismatch")\n',
    )
    gguf_marker = 'gguf = find_asset("QWEN38_GGUF", ["Qwen3.8-27B-UD-Q4_K_XL.gguf"], suffix="UD-Q4_K_XL.gguf")\n'
    if server_source.count(gguf_marker) != 1:
        raise RuntimeError("fallback server GGUF marker changed")
    server_source = server_source.replace(
        gguf_marker,
        gguf_marker
        + "if (\n"
        + "    gguf.stat().st_size != __GGUF_BYTES__\n"
        + "    or sha256(gguf) != __GGUF_SHA__\n"
        + "):\n"
        + '    raise RuntimeError("OpenCode GGUF size/hash mismatch")\n',
    )
    server_source = server_source.replace(
        "__RUNTIME_MANIFEST_SHA__",
        repr(OPENCODE_RUNTIME_MANIFEST_SHA256),
    )
    server_source = server_source.replace("__GGUF_BYTES__", repr(OPENCODE_GGUF_BYTES))
    server_source = server_source.replace("__GGUF_SHA__", repr(OPENCODE_GGUF_SHA256))
    fallback_source = _text(fallback_builder._fallback_cell()["source"]).rstrip()
    fallback_network_marker = """network_modes = (
    ["isolated", "host", "landlock", "proot"]
    if requested_network_mode == "auto"
    else [requested_network_mode]
)
"""
    if fallback_source.count(fallback_network_marker) != 1:
        raise RuntimeError("fallback network-mode block changed")
    network_guard = """_kaggle_rerun_asserted = str(
    os.getenv("KAGGLE_IS_COMPETITION_RERUN", "")
).lower() in {"1", "true", "yes", "on"}
_offline_env = {
    name: os.getenv(name)
    for name in ("KAGGLE_INTERNET_ENABLED", "KAGGLE_KERNEL_INTERNET", "KAGGLE_OFFLINE")
}
_offline_false_values = {"0", "false", "no", "off", "disabled"}
_offline_true_values = {"1", "true", "yes", "on"}
_offline_assertion_sources = [
    name
    for name, value in _offline_env.items()
    if (
        name == "KAGGLE_OFFLINE"
        and str(value or "").lower() in _offline_true_values
    )
    or (
        name in {"KAGGLE_INTERNET_ENABLED", "KAGGLE_KERNEL_INTERNET"}
        and str(value or "").lower() in _offline_false_values
    )
]
_online_assertion_sources = [
    name
    for name, value in _offline_env.items()
    if (
        name in {"KAGGLE_INTERNET_ENABLED", "KAGGLE_KERNEL_INTERNET"}
        and str(value or "").lower() in _offline_true_values
    )
]
_host_offline_asserted = bool(
    _kaggle_rerun_asserted
    and bool(_offline_assertion_sources)
    and not _online_assertion_sources
)
host_network_offline_receipt = {
    "requested_network_mode": requested_network_mode,
    "kaggle_is_competition_rerun": _kaggle_rerun_asserted,
    "environment": _offline_env,
    "offline_assertion_sources": _offline_assertion_sources,
    "online_assertion_sources": _online_assertion_sources,
    "asserted": _host_offline_asserted,
}
if requested_network_mode == "host" and not _host_offline_asserted:
    raise RuntimeError(
        "host network fallback requires an explicit Kaggle offline assertion"
    )
"""
    auto_network_modes = """network_modes = (
    ["isolated", "landlock", "proot"]
    if requested_network_mode == "auto"
    else [requested_network_mode]
)
"""
    fallback_source = fallback_source.replace(
        fallback_network_marker,
        network_guard + auto_network_modes,
        1,
    )
    server_state_marker = 'server_state["sandbox_network_mode"] = sandbox_network_mode\n'
    if fallback_source.count(server_state_marker) != 1:
        raise RuntimeError("fallback server state marker changed")
    fallback_source = fallback_source.replace(
        server_state_marker,
        server_state_marker + 'server_state["host_network_offline_receipt"] = host_network_offline_receipt\n',
        1,
    )
    fallback_state_marker = 'server_state = json.loads((working / "opencode_server_state.json").read_text())\n'
    if fallback_source.count(fallback_state_marker) != 1:
        raise RuntimeError("fallback state-loading marker changed")
    fallback_source = fallback_source.replace(
        fallback_state_marker,
        fallback_state_marker
        + """if server_state.get("sandbox_network_mode") == "host":
    host_receipt = server_state.get("host_network_offline_receipt")
    if not isinstance(host_receipt, dict) or host_receipt.get("asserted") is not True:
        raise RuntimeError("host network fallback has no explicit offline receipt")
""",
        1,
    )
    fallback_metadata_marker = '    metadata["sandbox_probe_evidence"] = server_state.get("sandbox_probe_evidence")\n'
    if fallback_source.count(fallback_metadata_marker) != 1:
        raise RuntimeError("fallback hardening metadata marker changed")
    fallback_source = fallback_source.replace(
        fallback_metadata_marker,
        fallback_metadata_marker + '    metadata["host_network_offline_receipt"] = '
        'server_state.get("host_network_offline_receipt")\n',
        1,
    )
    source = """import json
import time
import traceback
from pathlib import Path

import settings as CFG

fallback_requested = False
fallback_started = False
fallback_error = None
fallback_skip_reason = None
remaining_after_server_ready = None
process_handles = []

if CFG.is_rerun():
    plan_path = Path("/kaggle/working/opencode_fallback_plan.json")
    clock_path = Path(CFG.ENSEMBLE_CLOCK_PATH)
    if not plan_path.is_file() or not clock_path.is_file():
        raise RuntimeError("residual fallback plan or shared clock is missing")
    plan = json.loads(plan_path.read_text())
    clock = json.loads(clock_path.read_text())
    jobs = plan.get("jobs") if isinstance(plan, dict) else None
    if not isinstance(jobs, list):
        raise RuntimeError("residual fallback plan has no jobs list")
    remaining_before_start = max(0, int(float(clock["hard_stop"]) - time.time()))
    fallback_requested = bool(jobs)
    if not jobs:
        fallback_skip_reason = "no-explicit-nvarc-holes"
    elif remaining_before_start < int(CFG.ENSEMBLE_OPENCODE_MIN_START_SECONDS):
        fallback_skip_reason = (
            "insufficient-residual-time:"
            f"{remaining_before_start}<"
            f"{int(CFG.ENSEMBLE_OPENCODE_MIN_START_SECONDS)}"
        )
    else:
        try:
__SERVER__
            remaining_after_server_ready = max(
                0, int(float(clock["hard_stop"]) - time.time())
            )
            if remaining_after_server_ready < int(
                CFG.ENSEMBLE_OPENCODE_MIN_START_SECONDS
            ):
                fallback_skip_reason = (
                    "insufficient-residual-time-after-server-ready:"
                    f"{remaining_after_server_ready}<"
                    f"{int(CFG.ENSEMBLE_OPENCODE_MIN_START_SECONDS)}"
                )
                print(
                    "OpenCode server became ready too late; skipping generation:",
                    fallback_skip_reason,
                )
            else:
                fallback_started = True
                # The fallback cell uses this value for its own final buffer
                # check; rebind it after server startup so setup time is charged.
                remaining_seconds = remaining_after_server_ready
__FALLBACK__
        except Exception as exc:
            fallback_error = f"{type(exc).__name__}: {exc}"
            print(
                "OpenCode residual fallback failed closed; retaining the last "
                "atomic NVARC-preserving submission:",
                fallback_error,
            )
            traceback.print_exc()
else:
    fallback_skip_reason = "visible-run"

__CLEANUP_AND_VALIDATE__
"""
    source = source.replace("__SERVER__", textwrap.indent(server_source, " " * 12))
    # The fallback is nested under the post-server-readiness time check, so
    # indent it one additional level.  This ensures the whole historical
    # fallback cell is skipped when setup consumed the minimum budget.
    source = source.replace("__FALLBACK__", textwrap.indent(fallback_source, " " * 16))
    source = source.replace("__CLEANUP_AND_VALIDATE__", _cleanup_and_validate_source())
    return _code(source)


def _validate_pinned_sources() -> None:
    fallback_builder_path = ROOT / "scripts/create_nvarc_opencode_ensemble_notebook.py"
    if _sha256(fallback_builder_path) != FALLBACK_BUILDER_SHA256:
        raise RuntimeError("pinned fallback notebook builder hash mismatch")
    for target, expected in FALLBACK_SOURCE_SHA256.items():
        path = fallback_builder.EMBEDDED_FILES.get(target)
        if path is None or _sha256(path) != expected:
            raise RuntimeError(f"pinned fallback source hash mismatch: {target}")


def build_notebook() -> dict:
    if _sha256(CANONICAL_SOURCE_NOTEBOOK) != CANONICAL_SOURCE_SHA256:
        raise RuntimeError("canonical scored NVARC93K notebook hash mismatch")
    if _sha256(USER_CLONE_NOTEBOOK) != USER_CLONE_SHA256:
        raise RuntimeError("user-provided Kaggle clone hash mismatch")
    _validate_pinned_sources()
    source = json.loads(CANONICAL_SOURCE_NOTEBOOK.read_text(encoding="utf-8"))
    normalized_source = copy.deepcopy(source)
    normalized_settings = _normalized_settings_cell(source)
    normalized_source["cells"][2] = normalized_settings
    runtime_hashes = _runtime_file_hashes(normalized_source)
    normalized_settings_sha256 = hashlib.sha256(_text(normalized_settings["source"]).encode()).hexdigest()

    # The first executable cell starts the hidden competition clock before any
    # setup work.  Cells 0..8 then create the historical NVARC runtime with one
    # intentional normalization: cell 2 contains the same effective values
    # once each.  The primary execution cell wraps historical run_all.py with a
    # return-code/content receipt; all scored NVARC knobs remain unchanged.
    cells = copy.deepcopy(normalized_source["cells"][:2])
    cells.append(_early_deadline_cell())
    cells.extend(copy.deepcopy(normalized_source["cells"][2:9]))
    cells.extend(
        [
            _markdown(APPENDIX),
            _clock_and_visible_guard_cell(
                runtime_hashes,
                normalized_settings_sha256,
            ),
            _primary_execution_cell(),
            _fallback_configuration_cell(),
            _verified_embedded_files_cell(),
            fallback_builder._handoff_cell(),
            _strict_handoff_validation_cell(),
            _residual_runtime_cell(),
        ]
    )
    return {
        "cells": cells,
        "metadata": copy.deepcopy(source["metadata"]),
        "nbformat": source["nbformat"],
        "nbformat_minor": source["nbformat_minor"],
    }


def main() -> int:
    for path in (
        CANONICAL_SOURCE_NOTEBOOK,
        USER_CLONE_NOTEBOOK,
        *fallback_builder.EMBEDDED_FILES.values(),
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    notebook = build_notebook()
    OUTPUT_NOTEBOOK.write_text(
        json.dumps(notebook, indent=1) + "\n",
        encoding="utf-8",
    )
    print("Wrote", OUTPUT_NOTEBOOK)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
