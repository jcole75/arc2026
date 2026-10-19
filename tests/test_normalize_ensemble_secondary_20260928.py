from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from scripts.normalize_ensemble_secondary_20260928 import normalize


def _grid(value: int) -> list[list[int]]:
    return [[value]]


def _fixture() -> tuple[dict, dict, dict]:
    challenges = {
        "task_a": {"train": [], "test": [{"input": _grid(0)}]},
        "task_b": {"train": [], "test": [{"input": _grid(0)}]},
    }
    raw = {
        "task_a": [{"attempt_1": _grid(0), "attempt_2": _grid(1)}],
        "task_b": [{"attempt_1": _grid(2), "attempt_2": _grid(0)}],
    }
    slots = {
        "slots": {
            "task_a": [
                {
                    "kept": ["attempt_1"],
                    "empty": ["attempt_2"],
                    "attempt_1": {"grid": _grid(0), "occurrences": 2, "copy_input": False, "keep": True},
                    "attempt_2": {"grid": _grid(1), "occurrences": 0, "copy_input": False, "keep": False},
                }
            ],
            "task_b": [
                {
                    "kept": ["attempt_1", "attempt_2"],
                    "empty": [],
                    "attempt_1": {"grid": _grid(2), "occurrences": 1, "copy_input": False, "keep": True},
                    "attempt_2": {"grid": _grid(0), "occurrences": 1, "copy_input": False, "keep": True},
                }
            ],
        }
    }
    return challenges, raw, slots


def test_normalizer_zeroes_only_occurrence_zero_and_preserves_real_zero(tmp_path: Path) -> None:
    challenges, raw, slots = _fixture()
    challenge_path = tmp_path / "challenges.json"
    raw_path = tmp_path / "raw.json"
    report_path = tmp_path / "slots.json"
    output_path = tmp_path / "sealed.json"
    sidecar_path = tmp_path / "sealed.sidecar.json"
    for path, payload in ((challenge_path, challenges), (raw_path, raw), (report_path, slots)):
        path.write_text(json.dumps(payload), encoding="utf-8")

    sidecar = normalize(challenge_path, raw_path, report_path, output_path, sidecar_path)
    sealed = json.loads(output_path.read_text(encoding="utf-8"))
    assert sealed["task_a"][0]["attempt_1"] == _grid(0)
    assert sealed["task_a"][0]["attempt_2"] == []
    assert sealed["task_b"][0]["attempt_2"] == _grid(0)
    assert sidecar["zeroed_slot_keys"] == ["task_a::0::attempt_2"]
    assert sidecar["raw_submission_sha256"] == hashlib.sha256(raw_path.read_bytes()).hexdigest()
    assert sidecar["slot_report_sha256"] == hashlib.sha256(report_path.read_bytes()).hexdigest()
    assert json.loads(sidecar_path.read_text(encoding="utf-8"))["output_path"] == str(output_path)


def test_normalizer_fails_closed_on_report_grid_mismatch(tmp_path: Path) -> None:
    challenges, raw, slots = _fixture()
    slots["slots"]["task_b"][0]["attempt_2"]["grid"] = _grid(9)
    paths = [tmp_path / name for name in ("challenges.json", "raw.json", "slots.json")]
    for path, payload in zip(paths, (challenges, raw, slots), strict=True):
        path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match primary"):
        normalize(paths[0], paths[1], paths[2], tmp_path / "sealed.json", tmp_path / "sidecar.json")


def test_cli_seals_new_files_and_rejects_overwrite(tmp_path: Path) -> None:
    import subprocess
    import sys

    paths = [tmp_path / name for name in ('challenges.json', 'raw.json', 'slots.json')]
    for path, payload in zip(paths, _fixture(), strict=True):
        path.write_text(json.dumps(payload))
    output, sidecar = tmp_path / 'out.json', tmp_path / 'sidecar.json'
    script = Path(__file__).resolve().parents[1] / 'scripts/normalize_ensemble_secondary_20260928.py'
    cmd = [sys.executable, str(script), '--challenges', str(paths[0]),
           '--raw-submission', str(paths[1]), '--slot-report', str(paths[2]),
           '--output', str(output), '--sidecar', str(sidecar)]
    first = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert first.returncode == 0, first.stderr
    saved = output.read_bytes()
    assert json.loads(saved)['task_a'][0]['attempt_2'] == []
    second = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert second.returncode != 0 and output.read_bytes() == saved


def test_normalizer_honors_status_for_positive_and_missing_occurrences(tmp_path: Path) -> None:
    challenges, raw, report = _fixture()
    report['slots']['task_a'][0]['attempt_2']['occurrences'] = 3  # still explicitly empty
    report['slots']['task_b'][0]['attempt_1']['occurrences'] = 0  # nonzero grid still kept
    paths = [tmp_path / name for name in ('challenges.json', 'raw.json', 'slots.json')]
    for path, payload in zip(paths, (challenges, raw, report), strict=True):
        path.write_text(json.dumps(payload))
    output = tmp_path / 'out.json'
    normalize(*paths, output, tmp_path / 'sidecar.json')
    saved = json.loads(output.read_text())
    assert saved['task_a'][0]['attempt_2'] == []
    assert saved['task_b'][0]['attempt_1'] == [[2]]
