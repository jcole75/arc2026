"""Read-only Kaggle snapshot plus CPU reproductions of submitted merge behavior."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import sys
import types

from kaggle.api.kaggle_api_extended import ApiGetKernelRequest, KaggleApi


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "eval_out/kaggle_pair_review_20260904"


def source(cell):
    value = cell["source"]
    return "".join(value) if isinstance(value, list) else value


def module(name, text):
    result = types.ModuleType(name)
    sys.modules[name] = result
    exec(compile(text, f"<submitted:{name}>", "exec"), result.__dict__)
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    submissions = [s.to_dict() for s in api.competition_submissions("arc-prize-2026-arc-agi-2")]
    selected = [s for s in submissions if s["ref"] in (55997973, 55970979)]
    assert len(selected) == 2
    notebooks = {}
    snapshots = {}
    for label, slug, version in (
        ("cascade", "arc-2026-qwen93k-drm-g3-giotto-cascade", 3),
        ("residual", "fork-of-93k-qwen-4b-final-l-64-128-noemb-lm-64e64c", 2),
    ):
        with api.build_kaggle_client() as client:
            request = ApiGetKernelRequest()
            request.user_name = "jcole75"
            request.kernel_slug = slug
            response = client.kernels.kernels_api_client.get_kernel(request)
        metadata = response.metadata.to_dict()
        assert metadata["currentVersionNumber"] == version, "Latest version changed; select scored source explicitly"
        raw = response.blob.source
        path = OUT / f"{label}_v{version}.ipynb"
        path.write_text(raw)
        (OUT / f"{label}_metadata.json").write_text(json.dumps(metadata, indent=2))
        notebooks[label] = json.loads(raw)
        snapshots[label] = {"version": version, "sha256": hashlib.sha256(raw.encode()).hexdigest()}

    cells = [source(c) for c in notebooks["cascade"]["cells"]]
    legacy = module("qwen_drm_ensemble", next(s.split("\n", 1)[1] for s in cells if s.startswith("%%writefile qwen_drm_ensemble.py")))
    cascade = module("qwen_drm_giotto_cascade", next(s.split("\n", 1)[1] for s in cells if s.startswith("%%writefile qwen_drm_giotto_cascade.py")))
    challenge = {"x": {"train": [{"input": [[1]], "output": [[2]]}], "test": [{"input": [[3]]}]}}
    qwen = {"x": [{"attempt_1": [[6]], "attempt_2": [[7]]}]}
    counts = {"x_0": {legacy.grid_key([[6]]): 3, legacy.grid_key([[7]]): 1}}
    slots = legacy.classify_qwen_slots(qwen, challenge, occurrence_counts=counts)
    candidates = {"x_0": [[[7]], [[8]]]}
    during, _ = legacy.merge_qwen_with_fallback_candidates(qwen, candidates, challenge, slots)
    after, _ = cascade.merge_qwen_drm_giotto(qwen, candidates, {}, challenge, slots)
    assert during["x"][0]["attempt_2"] == [[7]]
    assert after["x"][0]["attempt_2"] == [[8]]

    embedded = None
    for cell in notebooks["residual"]["cells"]:
        text = source(cell)
        if "embedded = {" in text:
            for node in ast.parse(text).body:
                if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "embedded" for t in node.targets):
                    embedded = ast.literal_eval(node.value)
    assert embedded is not None
    residual = module("submitted_nvarc_opencode_ensemble", embedded["src/modules/nvarc_opencode_ensemble.py"])
    second_hole = {"x": [{"attempt_1": [[6]], "attempt_2": [[0]]}]}
    hole_report = residual.classify_nvarc_slots(second_hole, challenge, preserve_all_valid_candidates=True)
    assert hole_report["x"][0]["empty"] == ["attempt_2"]
    duplicate = {"x": [{"attempt_1": [[6]], "attempt_2": [[6]]}]}
    duplicate_report = residual.classify_nvarc_slots(duplicate, challenge, preserve_all_valid_candidates=True)
    assert duplicate_report["x"][0]["empty"] == []
    retained = residual.classify_nvarc_slots(qwen, challenge, occurrence_counts=counts, preserve_all_valid_candidates=True)
    assert retained["x"][0]["empty"] == []

    local = json.loads((ROOT / "notebooks/arc2026-qwen93k-drm-g3-giotto-cascade-kaggle.ipynb").read_text())
    report = {
        "submissions": selected,
        "snapshots": snapshots,
        "cascade_v3_cell_sources_equal_local_v2": cells == [source(c) for c in local["cells"]],
        "runtime_evidence": {"cascade_seconds_approx_user_reported": 38400, "residual_seconds_approx_user_confirmed": 26400},
        "reproductions": {
            "handoff_without_giotto_changes_second": {"during_drm": during, "after_handoff": after},
            "residual_second_slot_hole_recognized": True,
            "residual_duplicate_answers_not_queued": True,
            "residual_retains_singleton_second": True,
        },
        "limitations": "CPU synthetic inputs only; no hidden labels, hidden predictions, or hidden stage logs available. Runtime reports are approximate, not API measurements.",
    }
    (OUT / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
