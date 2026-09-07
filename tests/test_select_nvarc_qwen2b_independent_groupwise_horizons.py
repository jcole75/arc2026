import json
import subprocess
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from select_nvarc_qwen2b_independent_groupwise_horizons import key  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/select_nvarc_qwen2b_independent_groupwise_horizons.py"


def dump(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def score(exact: int, cell: float) -> dict:
    return {"exact_task_count": exact, "macro_best_attempt_cell_accuracy": cell}


def test_zero_valid_view_fallback_cannot_win_on_partial_score() -> None:
    valid = {"score": score(0, 0.2), "valid_decode_views": 1, "requested_decode_views": 8, "ttt_seconds": 20, "steps": 64}
    fallback = {"score": score(0, 0.8), "valid_decode_views": 0, "requested_decode_views": 8, "ttt_seconds": 10, "steps": 128}
    assert min((valid, fallback), key=key) is valid


def test_selects_independent_bracketed_horizons(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.json"
    noid, fresh = tmp_path / "noid", tmp_path / "fresh"
    dump(baseline, {
        "status": "verified_complete", "task_ids": ["task_1"], "solutions_sha256": "labels",
        "best_no_id": {"arm": "no_id_s128", "global_optimizer_updates": 128, "score": score(3, .5), "ttt_seconds": 10},
        "factorized_control": {"arm": "factorized_s64", "global_optimizer_updates": 64, "prompt_steps": 8, "score": score(3, .5), "ttt_seconds": 5},
    })
    noid_scores = {"no_id_s256": score(4, .6), "no_id_s512": score(4, .55), "no_id_s1024": score(2, .4)}
    dump(noid / "verification.json", {"status": "verified", "solutions_sha256": "labels", "scores": noid_scores, "endpoint_extension_required": False})
    (noid / "VERIFY_COMPLETE").touch()
    for index, arm in enumerate(noid_scores):
        dump(noid / arm / "result.json", {"group_reports": [{
            "ttt_seconds": 20 + index,
            "tasks": [{"valid_views": 0 if arm.endswith("1024") else 7, "requested_views": 8}],
        }]})
    dump(fresh / "verification.json", {
        "status": "verified", "task_ids": ["task_1"], "solutions_sha256": "labels",
        "scores": {"factorized_s64": score(3, .5), "factorized_s80": score(4, .61), "factorized_s96": score(4, .6), "factorized_s128": score(3, .4)},
        "ttt_seconds": {"factorized_s64": 5, "factorized_s80": 7, "factorized_s96": 8, "factorized_s128": 9},
    })
    (fresh / "VERIFY_COMPLETE").touch()
    output = tmp_path / "selection.json"
    result = subprocess.run(
        [str(SCRIPT), "--baseline-verification", str(baseline), "--noid-upper-root", str(noid), "--id-refined-root", str(fresh), "--output", str(output)],
        check=False, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    selected = json.loads(output.read_text())
    assert selected["status"] == "verified"
    assert selected["source_hashes"]["selector_sha256"]
    assert selected["no_id"]["steps"] == 256
    assert selected["fresh_id"]["steps"] == 80
    endpoint = next(row for row in selected["no_id"]["records"] if row["steps"] == 1024)
    assert endpoint["valid_decode_views"] == 0
    assert endpoint["requested_decode_views"] == 8


def test_requires_extension_when_an_endpoint_wins(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.json"
    noid, fresh = tmp_path / "noid", tmp_path / "fresh"
    dump(baseline, {
        "status": "verified", "task_ids": ["task_1"], "solutions_sha256": "labels",
        "best_no_id": {"arm": "no_id_s128", "global_optimizer_updates": 128, "score": score(1, .5), "ttt_seconds": 10},
        "factorized_control": {"arm": "factorized_s64", "global_optimizer_updates": 64, "prompt_steps": 8, "score": score(1, .5), "ttt_seconds": 5},
    })
    noid_scores = {"no_id_s256": score(1, .5), "no_id_s512": score(2, .6), "no_id_s1024": score(3, .7)}
    dump(noid / "verification.json", {"status": "verified", "solutions_sha256": "labels", "scores": noid_scores, "endpoint_extension_required": True})
    (noid / "VERIFY_COMPLETE").touch()
    for arm in noid_scores:
        dump(noid / arm / "result.json", {"group_reports": [{"ttt_seconds": 20}]})
    dump(fresh / "verification.json", {
        "status": "verified", "task_ids": ["task_1"], "solutions_sha256": "labels",
        "scores": {"factorized_s64": score(1, .5), "factorized_s80": score(1, .55), "factorized_s96": score(2, .6), "factorized_s128": score(3, .7)},
        "ttt_seconds": {"factorized_s64": 5, "factorized_s80": 6, "factorized_s96": 7, "factorized_s128": 8},
    })
    (fresh / "VERIFY_COMPLETE").touch()
    output = tmp_path / "selection.json"
    result = subprocess.run(
        [str(SCRIPT), "--baseline-verification", str(baseline), "--noid-upper-root", str(noid), "--id-refined-root", str(fresh), "--output", str(output)],
        check=False,
    )
    assert result.returncode == 3
    selected = json.loads(output.read_text())
    assert selected["status"] == "extension_required"
    assert selected["no_id"]["endpoint_bracketed"] is False
    assert selected["fresh_id"]["endpoint_bracketed"] is False


def test_accepts_verified_noid_adaptive_extension(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.json"
    noid, adaptive, fresh = tmp_path / "noid", tmp_path / "adaptive", tmp_path / "fresh"
    dump(baseline, {
        "status": "verified", "task_ids": ["task_1"], "solutions_sha256": "labels",
        "best_no_id": {"arm": "no_id_s128", "global_optimizer_updates": 128, "score": score(1, .5), "ttt_seconds": 10},
        "factorized_control": {"arm": "factorized_s64", "global_optimizer_updates": 64, "prompt_steps": 8, "score": score(3, .7), "ttt_seconds": 5},
    })
    upper_scores = {"no_id_s256": score(2, .6), "no_id_s512": score(3, .65), "no_id_s1024": score(4, .7)}
    dump(noid / "verification.json", {"status": "verified", "solutions_sha256": "labels", "scores": upper_scores, "endpoint_extension_required": True})
    (noid / "VERIFY_COMPLETE").touch()
    for arm in upper_scores:
        dump(noid / arm / "result.json", {"group_reports": [{"ttt_seconds": 20}]})
    adaptive_scores = {"no_id_s2048": score(4, .69)}
    dump(adaptive / "verification.json", {
        "status": "verified", "task_ids": ["task_1"], "solutions_sha256": "labels",
        "scores": adaptive_scores, "endpoint_bracketed": True,
    })
    (adaptive / "VERIFY_COMPLETE").touch()
    dump(adaptive / "no_id_s2048/result.json", {"group_reports": [{"ttt_seconds": 30}]})
    dump(fresh / "verification.json", {
        "status": "verified", "task_ids": ["task_1"], "solutions_sha256": "labels",
        "scores": {"factorized_s64": score(3, .7), "factorized_s80": score(3, .69), "factorized_s96": score(2, .6), "factorized_s128": score(1, .5)},
        "ttt_seconds": {"factorized_s64": 5, "factorized_s80": 6, "factorized_s96": 7, "factorized_s128": 8},
    })
    (fresh / "VERIFY_COMPLETE").touch()
    output = tmp_path / "selection.json"
    result = subprocess.run(
        [str(SCRIPT), "--baseline-verification", str(baseline), "--noid-upper-root", str(noid), "--noid-adaptive-root", str(adaptive), "--id-refined-root", str(fresh), "--output", str(output)],
        check=False, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    selected = json.loads(output.read_text())
    assert selected["status"] == "verified"
    assert selected["no_id"]["steps"] == 1024
    assert selected["no_id"]["endpoint_bracketed"] is True
    assert selected["source_hashes"]["noid_adaptive_verification_sha256"]


def test_accepts_verified_fresh_id_adaptive_extension(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.json"
    noid, fresh, adaptive = tmp_path / "noid", tmp_path / "fresh", tmp_path / "id_adaptive"
    dump(baseline, {
        "status": "verified", "task_ids": ["task_1"], "solutions_sha256": "labels",
        "best_no_id": {"arm": "no_id_s128", "global_optimizer_updates": 128, "score": score(4, .7), "ttt_seconds": 10},
        "factorized_control": {"arm": "factorized_s64", "global_optimizer_updates": 64, "prompt_steps": 8, "score": score(2, .5), "ttt_seconds": 5},
    })
    upper_scores = {"no_id_s256": score(4, .69), "no_id_s512": score(3, .6), "no_id_s1024": score(2, .5)}
    dump(noid / "verification.json", {"status": "verified", "solutions_sha256": "labels", "scores": upper_scores, "endpoint_extension_required": False})
    (noid / "VERIFY_COMPLETE").touch()
    for arm in upper_scores:
        dump(noid / arm / "result.json", {"group_reports": [{"ttt_seconds": 20}]})
    dump(fresh / "verification.json", {
        "status": "verified", "task_ids": ["task_1"], "solutions_sha256": "labels",
        "scores": {"factorized_s64": score(2, .5), "factorized_s80": score(2, .55), "factorized_s96": score(3, .6), "factorized_s128": score(4, .7)},
        "ttt_seconds": {"factorized_s64": 5, "factorized_s80": 6, "factorized_s96": 7, "factorized_s128": 8},
    })
    (fresh / "VERIFY_COMPLETE").touch()
    dump(adaptive / "verification.json", {
        "status": "verified", "task_ids": ["task_1"], "solutions_sha256": "labels",
        "scores": {"factorized_s160": score(5, .75), "factorized_s192": score(5, .74), "factorized_s256": score(4, .65)},
        "ttt_seconds": {"factorized_s160": 9, "factorized_s192": 10, "factorized_s256": 12},
        "endpoint_bracketed": True,
    })
    (adaptive / "VERIFY_COMPLETE").touch()
    output = tmp_path / "selection.json"
    result = subprocess.run(
        [str(SCRIPT), "--baseline-verification", str(baseline), "--noid-upper-root", str(noid), "--id-refined-root", str(fresh), "--id-adaptive-root", str(adaptive), "--output", str(output)],
        check=False, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    selected = json.loads(output.read_text())
    assert selected["no_id"]["steps"] == 128
    assert selected["fresh_id"]["steps"] == 160
    assert selected["fresh_id"]["prompt_steps"] == 8
    assert selected["source_hashes"]["id_adaptive_verification_sha256"]
