import hashlib
import json

import pytest
from scripts.prepare_opencode_owned_tail_bundle import LIFECYCLE_MODULES, prepare


def setup(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    files = {
        "PLAN.json": b'{"old":"plan"}',
        "COMMANDS.json": b'{"old":"commands"}',
        "scripts/run_nvarc_opencode_fallback.py": b"# frozen solver\n",
        "scripts/arc_rlm_support.py": b"# frozen prompt\n",
        "challenges.json": b'{"a":{"test":[{"input":[[1]]}]}}',
    }
    for name, raw in files.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    (source / "SHA256SUMS").write_text(
        "".join(f"{hashlib.sha256(raw).hexdigest()}  {name}\n" for name, raw in files.items())
    )
    code = tmp_path / "code"
    (code / "scripts").mkdir(parents=True)
    for name in LIFECYCLE_MODULES:
        (code / "scripts" / name).write_text("# lifecycle\n")
    # A newer working-tree prompt/solver must not enter this bundle.
    (code / "scripts/run_nvarc_opencode_fallback.py").write_text("# NEW solver\n")
    (code / "scripts/arc_rlm_support.py").write_text("# NEW prompt\n")
    return dict(
        source=source,
        destination=tmp_path / "frozen",
        code_root=code,
        metadata={"run_id": "new"},
        tail_plan={},
        generation_plans={},
        server_spec={},
    )


def test_freeze_preserves_solver_prompt_and_original_provenance(tmp_path):
    args = setup(tmp_path)
    receipt = prepare(**args)
    result = args["destination"]
    assert (result / "scripts/run_nvarc_opencode_fallback.py").read_bytes() == b"# frozen solver\n"
    assert (result / "scripts/arc_rlm_support.py").read_bytes() == b"# frozen prompt\n"
    assert json.loads((result / "source_provenance/PLAN.json").read_text()) == {"old": "plan"}
    assert json.loads((result / "PLAN.json").read_text()) == {"run_id": "new"}
    assert receipt["solver_source_modified"] is False
    assert receipt["gpu_action"] is False
    with pytest.raises(ValueError, match="overwrite"):
        prepare(**args)


@pytest.mark.parametrize("failure", ["source_drift", "missing_module"])
def test_invalid_input_leaves_no_prepared_bundle(tmp_path, failure):
    args = setup(tmp_path)
    if failure == "source_drift":
        (args["source"] / "scripts/arc_rlm_support.py").write_text("changed")
    else:
        (args["code_root"] / "scripts" / LIFECYCLE_MODULES[-1]).unlink()
    with pytest.raises(ValueError):
        prepare(**args)
    assert not args["destination"].exists()


def test_canary_spec_is_frozen_with_separate_container_ownership(tmp_path):
    args = setup(tmp_path)
    args["server_spec"] = {"container_name": "arc-main"}
    args["canary_server_spec"] = {"container_name": "arc-main"}
    with pytest.raises(ValueError, match="separate owned container"):
        prepare(**args)
    assert not args["destination"].exists()
    args["canary_server_spec"] = {"container_name": "arc-canary"}
    prepare(**args)
    path = args["destination"] / "CANARY_SERVER_SPEC.json"
    assert json.loads(path.read_text()) == args["canary_server_spec"]
    assert f"{hashlib.sha256(path.read_bytes()).hexdigest()}  CANARY_SERVER_SPEC.json" in (
        args["destination"] / "SHA256SUMS"
    ).read_text()
