import argparse
import json

import pytest

from scripts import prepare_rlm_pseudocode_recovery_cohort as recovery
from scripts.opencode_rlm_pseudocode_handoff import HandoffError, load_handoff, sha256_bytes
from scripts.validate_rlm_recovered_handoff import validate_recovery


@pytest.fixture
def cohort(tmp_path):
    panel = {key: {"train": [{"input": [[0]], "output": [[1]]}],
                   "test": [{"input": [[2]]}]} for key in ("good", "bad", "dirty")}
    source = tmp_path / "teacher"
    source.mkdir()
    panel_path = tmp_path / "panel.json"
    panel_path.write_text(json.dumps(panel))
    digest = sha256_bytes(panel_path.read_bytes())
    records = {}
    for key in panel:
        workspace = source / key / "workspace"
        workspace.mkdir(parents=True)
        pseudo = workspace / "pseudocode.txt"
        pseudo.write_text("Reverse each row of the input while preserving its dimensions and colors.\n")
        (source / key / "settings.json").write_text(json.dumps({
            "prompt_sha256": "a" * 64, "model_id": "teacher", "base_url": "http://localhost:8007", "seed": 1}))
        result = {
            "task_id": key, "status": "failed" if key == "bad" else "complete",
            "finished_unix": 20, "partial_teacher_artifact": None,
            "stage": {"model_result": {"returncode": 0, "timed_out": False}},
            "protocol_audit": {"protocol_clean": key != "dirty"},
            "protected_fixture_mutations": [],
            "teacher_artifact": {"validated": True, "path": str(pseudo), "sha256": sha256_bytes(pseudo.read_bytes())},
            "query_labels_deployed": False, "query_outputs_available": False,
            "runtime_hashes": {"rlm_config_sha256": "b" * 64},
        }
        records[key] = {"result": result}
    meta = {"panel_sha256": digest, "task_count": 3, "teacher_tasks_finished_unix": 30,
            "panel_started_unix": 10, "query_labels_deployed": False, "query_outputs_available": False}
    (source / "records.json").write_text(json.dumps({**meta, "tasks": records}))
    (source / "panel_result.json").write_text(json.dumps({**meta, "status": "failed"}))
    return argparse.Namespace(challenges=panel_path, teacher_output=source, panel_sha256=digest,
                              output=tmp_path / "recovery", teacher_model_id="teacher",
                              teacher_model_family="Synthetic teacher", teacher_endpoint="http://localhost:8007", seed=1)


def test_recovery_is_separate_and_preserves_original_denominator(cohort):
    before = {str(p): p.read_bytes() for p in cohort.teacher_output.rglob("*") if p.is_file()}
    receipt = recovery.prepare(cohort)
    assert receipt["original_task_denominator"] == 3
    assert receipt["included_task_ids"] == ["good"]
    assert set(receipt["excluded_task_reasons"]) == {"bad", "dirty"}
    assert receipt["status"] == "prepared_not_run"
    handoff = load_handoff(cohort.output / "handoff.json", cohort.output / "challenges.json")
    assert handoff["coverage"] == 1
    assert (cohort.output / "original_challenges.json").read_bytes() == cohort.challenges.read_bytes()
    assert before == {str(p): p.read_bytes() for p in cohort.teacher_output.rglob("*") if p.is_file()}
    with pytest.raises(FileExistsError):
        recovery.prepare(cohort)


def _queue_recovery_plan(cohort):
    recovery.prepare(cohort)
    root = cohort.output
    (root/'teacher_clock.json').write_text(json.dumps({'stage':'teacher27','container_create_invoked':1,'terminal_unix':31}))
    spec = {}
    for name,file in {'manifest':'RECOVERY_COHORT.json','handoff':'handoff.json',
                      'original_panel':'original_challenges.json','teacher_clock':'teacher_clock.json'}.items():
        spec[name] = file
        spec[name+'_sha256'] = sha256_bytes((root/file).read_bytes())
    return {'_bundle':str(root),'challenges':'challenges.json','recovery_cohort':spec}


def test_queue_recovery_retains_teacher_cost_and_original_denominator(cohort):
    receipt = validate_recovery(_queue_recovery_plan(cohort))
    assert receipt['original_task_denominator'] == 3
    assert receipt['coder_cohort_tasks'] == 1
    assert receipt['teacher_startup_inclusive_seconds'] == 30
    assert receipt['excluded_task_ids'] == ['bad','dirty']


@pytest.mark.parametrize('mutation',['denominator','clock','labels','changed_subset','handoff_hash'])
def test_queue_recovery_rejects_weakened_provenance(cohort,mutation):
    plan = _queue_recovery_plan(cohort)
    spec = plan['recovery_cohort'];root=cohort.output
    if mutation == 'handoff_hash':
        spec['handoff_sha256']='0'*64
    elif mutation == 'changed_subset':
        path=root/'challenges.json';data=json.loads(path.read_text());data['good']['train'][0]['output']=[[3]];path.write_text(json.dumps(data))
    else:
        name = 'teacher_clock' if mutation=='clock' else 'manifest'
        path=root/spec[name];data=json.loads(path.read_text())
        if mutation=='clock':data['container_create_invoked']=20
        elif mutation=='denominator':data['original_task_denominator']=1
        else:data['query_outputs_available']=True
        path.write_text(json.dumps(data));spec[name+'_sha256']=sha256_bytes(path.read_bytes())
    with pytest.raises(ValueError):
        validate_recovery(plan)


@pytest.mark.parametrize("mutation", ["running", "missing_task", "future_task", "labels", "identity", "panel_digest"])
def test_rejects_incomplete_or_mismatched_provenance(cohort, mutation):
    path = cohort.teacher_output / "records.json"
    data = json.loads(path.read_text())
    if mutation == "running":
        data["teacher_tasks_finished_unix"] = None
    elif mutation == "missing_task":
        del data["tasks"]["bad"]
    elif mutation == "future_task":
        data["tasks"]["good"]["result"]["finished_unix"] = 31
    elif mutation == "labels":
        data["tasks"]["bad"]["result"]["query_outputs_available"] = True
    elif mutation == "identity":
        cohort.seed = 2
    else:
        cohort.panel_sha256 = "f" * 64
    path.write_text(json.dumps(data))
    with pytest.raises(HandoffError):
        recovery.prepare(cohort)
    assert not cohort.output.exists()


def test_rejects_query_answers_in_panel(cohort):
    data = json.loads(cohort.challenges.read_text())
    data["good"]["test"][0]["output"] = [[1]]
    cohort.challenges.write_text(json.dumps(data))
    cohort.panel_sha256 = sha256_bytes(cohort.challenges.read_bytes())
    with pytest.raises(HandoffError, match="query label"):
        recovery.prepare(cohort)


def test_modified_pseudocode_is_excluded_instead_of_salvaged(cohort):
    (cohort.teacher_output / "good/workspace/pseudocode.txt").write_text("Changed hypothesis after completion.")
    with pytest.raises(HandoffError, match="no protocol-clean"):
        recovery.prepare(cohort)
