import hashlib
import json
from pathlib import Path

import pytest
from scripts import run_rlm_pseudocode_coder_arm as coder_arm
from scripts import run_rlm_pseudocode_crossmodel_queue as queue_module
from scripts.run_rlm_pseudocode_crossmodel_queue import (
    CAPTURE_PORT,
    CONCURRENCY,
    KV_CACHE_BYTES,
    MAX_BATCHED_TOKENS,
    MAX_NUM_SEQS,
    MODEL_PORT,
    QueuePlanError,
    _stop_owned_container,
    _wait_predecessor,
    coder_command,
    derive_server_argv,
    derive_stage_identity,
    load_plan,
    owned_create_command,
    run_queue,
    sha256_json,
    teacher_command,
    validate_bundle,
    validate_plan,
    wait_for_empty_gpu,
)
from scripts.run_rlm_vision_pair import predecessor_succeeded as successor_predecessor_succeeded


IMAGE = "sha256:" + "1" * 64
MOUNT = {
    "Type": "bind",
    "Source": "/models/qwen",
    "Destination": "/models/Qwen",
    "RW": False,
}


def source(model_path="/models/Qwen", *, speculative_tokens=2):
    return {
        "Image": IMAGE,
        "Config": {
            "Entrypoint": ["vllm", "serve"],
            "Cmd": [
                "--model",
                model_path,
                "--host",
                "0.0.0.0",
                "--port",
                "8000",
                "--enable-auto-tool-choice",
                "--tool-call-parser",
                "qwen3_coder",
                "--reasoning-parser",
                "qwen3",
                "--max-model-len",
                "65536",
                "--served-model-name",
                "fixture-model",
                "--kv-cache-memory-bytes",
                str(51 * 1024**3),
                "--enable-prefix-caching",
                "--language-model-only",
                "--max-num-batched-tokens",
                "131072",
                "--max-num-seqs",
                "144",
                "--speculative-config",
                json.dumps({"method": "mtp", "num_speculative_tokens": speculative_tokens}),
            ],
            "Env": ["VLLM_USE_V1=1", "HF_HUB_OFFLINE=1", "SHOULD_NOT_FORWARD=secret"],
        },
        "Mounts": [MOUNT],
    }


def stage(name, *, max_model_len=131072, speculative_tokens=1):
    value = {
        "source_container": f"fixture-source-{name}",
        "expected_image_id": IMAGE,
        "model_id": f"fixture-{name}",
        "model_port": MODEL_PORT,
        "capture_port": CAPTURE_PORT,
        "container_name": f"owned-crossmodel-{name}",
        "max_model_len": max_model_len,
        "max_num_seqs": MAX_NUM_SEQS,
        "max_num_batched_tokens": MAX_BATCHED_TOKENS,
        "kv_cache_memory_bytes": KV_CACHE_BYTES,
        "language_model_only": True,
        "speculative_method": "mtp",
        "speculative_tokens": speculative_tokens,
    }
    value["expected_server_argv"] = [
        "vllm",
        "serve",
        *derive_server_argv(source(speculative_tokens=speculative_tokens), value),
    ]
    value["expected_server_argv_sha256"] = sha256_json(value["expected_server_argv"])
    return value


def plan(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    for path in (
        "runtime",
        "challenges.json",
        "python",
        "opencode",
        "bwrap",
        "teacher.py",
        "coder.py",
        "capture.py",
        "admission.py",
    ):
        (bundle / path).write_text("fixture\n")
    predecessor = tmp_path / "predecessor"
    predecessor.mkdir()
    (predecessor / "TERMINAL").write_text("1")
    (predecessor / "COMPLETED").write_text("1")
    summary = predecessor / "pair_result.json"
    summary.write_text(json.dumps({"status": "complete", "official_score_claimed": False}))
    payload = {
        "schema": "opencode-rlm-pseudocode-crossmodel-queue-v1",
        "run_id": "fixture-crossmodel",
        "output": str(tmp_path / "output"),
        "concurrency": CONCURRENCY,
        "predecessor": {
            "path": str(predecessor),
            "summary_path": str(summary),
            "terminal_marker": "TERMINAL",
            "success_marker": "COMPLETED",
        },
        "scripts": {
            "teacher_panel": "teacher.py",
            "coder_arm": "coder.py",
            "capture_proxy": "capture.py",
            "admission_smoke": "admission.py",
        },
        "python": "python",
        "opencode": "opencode",
        "bwrap": "bwrap",
        "runtime": "runtime",
        "challenges": "challenges.json",
        "stages": {
            "teacher27": stage("teacher27", max_model_len=262144, speculative_tokens=2),
            "coder27": stage("coder27", max_model_len=262144, speculative_tokens=2),
            "coder9": stage("coder9", max_model_len=131072, speculative_tokens=1),
        },
    }
    (bundle / "PLAN.json").write_text(json.dumps(payload, indent=2))
    manifest_lines = []
    for path in sorted(bundle.iterdir()):
        if path.name in {"PLAN.json", "SHA256SUMS"}:
            continue
        manifest_lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}")
    (bundle / "SHA256SUMS").write_text("\n".join(manifest_lines) + "\n")
    return bundle, payload


def test_plan_and_server_identity_bind_immutable_source_fields(tmp_path):
    bundle, payload = plan(tmp_path)
    loaded = load_plan(bundle)
    assert loaded["schema"] == "opencode-rlm-pseudocode-crossmodel-queue-v1"
    identity = derive_stage_identity(source(speculative_tokens=2), payload["stages"]["teacher27"])
    assert identity["image_id"] == IMAGE
    assert identity["server_argv_sha256"] == payload["stages"]["teacher27"]["expected_server_argv_sha256"]
    assert identity["mounts"][0]["read_only"] is True


def test_validate_only_checks_sources_without_lifecycle_actions(tmp_path):
    bundle, payload = plan(tmp_path)
    sources = {
        payload["stages"][name]["source_container"]: source(
            speculative_tokens=payload["stages"][name]["speculative_tokens"]
        )
        for name in ("teacher27", "coder27", "coder9")
    }
    receipt = validate_bundle(bundle, inspect=lambda name: sources[name])
    assert receipt["run_id"] == "fixture-crossmodel"
    assert receipt["lifecycle_actions"] == []
    assert set(receipt["source_identities"]) == {"teacher27", "coder27", "coder9"}


def test_validate_only_rejects_any_sha256sums_entry_drift(tmp_path):
    bundle, payload = plan(tmp_path)
    sources = {
        payload["stages"][name]["source_container"]: source(
            speculative_tokens=payload["stages"][name]["speculative_tokens"]
        )
        for name in ("teacher27", "coder27", "coder9")
    }
    (bundle / "capture.py").write_text("changed\n")
    with pytest.raises(QueuePlanError, match=r"SHA256SUMS hash mismatch: capture.py"):
        validate_bundle(bundle, inspect=lambda name: sources[name])


def test_server_derivation_rejects_drift_and_writable_or_multimodal_source(tmp_path):
    _, payload = plan(tmp_path)
    teacher = payload["stages"]["teacher27"]
    with pytest.raises(QueuePlanError, match="image ID"):
        derive_stage_identity({**source(speculative_tokens=2), "Image": "sha256:" + "2" * 64}, teacher)
    writable = source(speculative_tokens=2)
    writable["Mounts"] = [{**MOUNT, "RW": True}]
    with pytest.raises(QueuePlanError, match="writable"):
        derive_stage_identity(writable, teacher)
    multimodal = source(speculative_tokens=2)
    multimodal["Config"]["Cmd"].extend(["--limit-mm-per-prompt", "{}"])
    with pytest.raises(QueuePlanError, match="multimodal"):
        derive_server_argv(multimodal, teacher)


def test_stage_commands_are_label_free_and_bind_same_handoff(tmp_path):
    bundle, _payload = plan(tmp_path)
    loaded = load_plan(bundle)
    handoff = tmp_path / "handoff.json"
    handoff.write_text("{}")
    teacher = teacher_command(loaded, "http://127.0.0.1:8007", tmp_path / "teacher-output")
    coder = coder_command(loaded, "coder9", "http://127.0.0.1:8007", tmp_path / "coder-output", handoff)
    assert "run_opencode_rlm_pseudocode_teacher_panel.py" not in str(teacher)
    assert teacher[teacher.index("--model-id") + 1] == "fixture-teacher27"
    assert "--pseudocode-handoff" in coder and str(handoff.resolve()) in coder
    assert "--panel-sha256" in coder and "--handoff-sha256" in coder
    assert "--arm-name" in coder and "coder9" in coder
    assert "--nvarc-submission" in coder and any("empty_baseline.json" in arg for arg in coder)
    assert "--scratch-root" in coder and any("scratch" in arg for arg in coder)
    parsed = coder_arm._parser().parse_args(coder[3:])
    assert parsed.arm_name == "coder9"
    assert parsed.model_id == "fixture-coder9"
    assert parsed.concurrency == 15
    assert "--runtime" not in coder and "--variant" not in coder and "--coder-arm" not in coder
    joined = " ".join(coder)
    assert "solutions.json" not in joined
    assert "official_score" not in joined and "--score" not in joined


def test_owned_create_pins_entrypoint_without_duplicate_vllm(tmp_path):
    _bundle, payload = plan(tmp_path)
    stage = payload["stages"]["teacher27"]
    identity = derive_stage_identity(source(speculative_tokens=2), stage)
    command = owned_create_command(payload, "teacher27", source(speculative_tokens=2), identity)
    image_index = command.index(IMAGE)
    assert command[command.index("--entrypoint") + 1] == "vllm"
    assert command[image_index + 1 : image_index + 3] == ["serve", "--model"]
    assert command[image_index + 1 : image_index + 4] != ["vllm", "serve", "--model"]


def test_predecessor_requires_success_and_summary(tmp_path):
    _bundle, payload = plan(tmp_path)
    output = tmp_path / "wait-output"
    predecessor = Path(payload["predecessor"]["path"])
    (predecessor / "COMPLETED").unlink()
    (predecessor / "FAILED").write_text("failure")
    with pytest.raises(RuntimeError, match="without COMPLETED"):
        _wait_predecessor(payload, output, sleep=lambda _: None)
    (predecessor / "FAILED").unlink()
    (predecessor / "COMPLETED").write_text("done")
    assert _wait_predecessor(payload, output, sleep=lambda _: None) == predecessor
    (Path(payload["predecessor"]["summary_path"])).unlink()
    with pytest.raises(QueuePlanError, match="predecessor summary"):
        _wait_predecessor(payload, output, sleep=lambda _: None)


def _validated_sources(payload):
    return {
        payload["stages"][name]["source_container"]: source(
            speculative_tokens=payload["stages"][name]["speculative_tokens"]
        )
        for name in ("teacher27", "coder27", "coder9")
    }


def test_prestart_predecessor_failure_publishes_terminal_failure(tmp_path):
    bundle, payload = plan(tmp_path)
    predecessor = Path(payload["predecessor"]["path"])
    (predecessor / "COMPLETED").unlink()
    (predecessor / "FAILED").write_text("predecessor failed\n")

    with pytest.raises(RuntimeError, match="without COMPLETED"):
        run_queue(
            bundle,
            inspect=lambda name: _validated_sources(payload)[name],
            gpu_query=lambda: "",
            sleep=lambda _seconds: None,
        )

    output = Path(payload["output"])
    assert not (output / "STARTED").exists()
    assert (output / "FAILED").is_file()
    assert (output / "TERMINAL").is_file()
    result = json.loads((output / "RESULT.json").read_text())
    assert result["status"] == "failed"
    assert result["pre_start_failure"] is True
    assert result["failure_phase"] == "predecessor"
    queue_status = json.loads((output / "queue_status.json").read_text())
    assert queue_status["state"] == "terminal"
    assert queue_status["outcome"] == "failed"


def test_validated_recovery_runs_only_two_coders_and_retains_teacher_cost(tmp_path,monkeypatch):
    bundle,payload = plan(tmp_path)
    handoff=bundle/'recovered.json';handoff.write_text('{}')
    recovery={'handoff':str(handoff),'handoff_sha256':hashlib.sha256(handoff.read_bytes()).hexdigest(),
              'original_task_denominator':15,'coder_cohort_tasks':14,'teacher_startup_inclusive_seconds':3964.9}
    monkeypatch.setattr(queue_module,'validate_bundle',lambda *a,**kw:{'recovery_cohort':recovery})
    monkeypatch.setattr(queue_module,'wait_for_model',lambda *a,**kw:None)
    monkeypatch.setattr(queue_module,'_wait_proxy_ready',lambda *a,**kw:None)
    monkeypatch.setattr(queue_module,'_terminate_process',lambda *a,**kw:None)
    monkeypatch.setattr(queue_module,'_stop_owned_container',lambda *a,**kw:None)
    monkeypatch.setattr(queue_module.subprocess,'Popen',lambda *a,**kw:object())
    def forbidden(*a,**kw):
        raise AssertionError('recovery must not rerun the teacher')
    monkeypatch.setattr(queue_module,'teacher_command',forbidden)
    commands=[]
    def process(command,**kwargs):
        commands.append(command)
        return 0
    monkeypatch.setattr(queue_module,'_run_process',process)
    starts=[]
    result=run_queue(bundle,inspect=lambda name:_validated_sources(payload)[name],
                     create=lambda command:None,start=starts.append,stop=lambda name:None,
                     gpu_query=lambda:'',sleep=lambda seconds:None)
    assert result['status']=='complete'
    assert set(result['stages'])=={'coder27','coder9'}
    assert len(starts)==2
    assert result['recovery_cohort']['original_task_denominator']==15
    assert result['recovery_cohort']['teacher_startup_inclusive_seconds']==3964.9
    assert sum('--pseudocode-handoff' in command for command in commands)==2


def test_live_predecessor_observation_error_does_not_terminalize(tmp_path):
    bundle, payload = plan(tmp_path)
    predecessor = Path(payload["predecessor"]["path"])
    (predecessor / "TERMINAL").unlink()
    (predecessor / "COMPLETED").unlink()

    def interrupted_sleep(_seconds):
        raise RuntimeError("transient predecessor observation interruption")

    with pytest.raises(RuntimeError, match="observation interruption"):
        run_queue(
            bundle,
            inspect=lambda name: _validated_sources(payload)[name],
            gpu_query=lambda: "",
            sleep=interrupted_sleep,
        )

    output = Path(payload["output"])
    assert not (output / "STARTED").exists()
    assert not (output / "FAILED").exists()
    assert not (output / "RESULT.json").exists()
    assert not (output / "TERMINAL").exists()


def test_initial_gpu_observation_error_publishes_terminal_failure(tmp_path):
    bundle, payload = plan(tmp_path)

    def interrupted_sleep(_seconds):
        raise RuntimeError("GPU observation interruption")

    with pytest.raises(RuntimeError, match="GPU observation interruption"):
        run_queue(
            bundle,
            inspect=lambda name: _validated_sources(payload)[name],
            gpu_query=lambda: "123\n",
            sleep=interrupted_sleep,
        )

    output = Path(payload["output"])
    assert not (output / "STARTED").exists()
    assert (output / "FAILED").is_file()
    assert (output / "RESULT.json").is_file()
    assert (output / "TERMINAL").is_file()
    result = json.loads((output / "RESULT.json").read_text())
    assert result["failure_phase"] == "initial_gpu_wait"
    assert result["pre_start_failure"] is True


def test_terminal_only_successor_admits_actual_prestart_failure(tmp_path):
    predecessor = tmp_path / "failed-queue"
    predecessor.mkdir()
    (predecessor / "FAILED").write_text("pre-start failure\n")
    (predecessor / "TERMINAL").write_text("123\n")

    assert successor_predecessor_succeeded(predecessor, "TERMINAL", independent=True) is True


def test_gpu_wait_preserves_observed_other_owner(tmp_path):
    seen = iter(["123\n", ""])
    sleeps = []
    assert wait_for_empty_gpu(tmp_path, "fixture-crossmodel", query=lambda: next(seen), sleep=sleeps.append) == []
    assert sleeps == [5]
    status = json.loads((tmp_path / "queue_status.json").read_text())
    assert status["state"] == "gpu_empty"


def test_stop_refuses_unowned_container_and_stops_owned_one():
    calls = []
    owned = {
        "Config": {
            "Labels": {
                "arc.queue.schema": "opencode-rlm-pseudocode-crossmodel-queue-v1",
                "arc.queue.run_id": "fixture-crossmodel",
                "arc.queue.stage": "teacher27",
            }
        }
    }
    _stop_owned_container("owned", "fixture-crossmodel", "teacher27", inspect=lambda _: owned, stop=calls.append)
    assert calls == ["owned"]
    with pytest.raises(RuntimeError, match="ownership"):
        _stop_owned_container(
            "other", "fixture-crossmodel", "teacher27", inspect=lambda _: {"Config": {"Labels": {}}}, stop=calls.append
        )


def test_plan_rejects_label_or_score_claims(tmp_path):
    _bundle, payload = plan(tmp_path)
    payload["official_score_claimed"] = True
    with pytest.raises(QueuePlanError, match="official scores"):
        validate_plan(payload)


def test_single_call_teacher_cli_keeps_coder_and_reasoning_policy(tmp_path):
    bundle, value = plan(tmp_path)
    value.update(teacher_mode="single_call", context_size=65536, output_limit=32768)
    value["_bundle"] = str(bundle)
    validate_plan(value)
    command = teacher_command(value, "http://127.0.0.1:8007", tmp_path / "teacher")
    from scripts.run_opencode_single_call_pseudocode_teacher import _parser
    args = _parser().parse_args(command[3:])
    assert args.output_limit == 32768
    assert args.thinking_token_budget is None
    assert args.request_timeout is None
    assert args.concurrency == 15
    (tmp_path / "handoff").write_text("{}")
    before = coder_command(value, "coder9", "http://127.0.0.1:8007", tmp_path / "coder", tmp_path / "handoff")
    value["teacher_mode"] = "rlm"
    after = coder_command(value, "coder9", "http://127.0.0.1:8007", tmp_path / "coder", tmp_path / "handoff")
    assert before == after


def test_single_call_teacher_rejects_recovered_handoff(tmp_path):
    _, value = plan(tmp_path)
    value.update(teacher_mode="single_call", context_size=65536, output_limit=32768, recovery_cohort={})
    with pytest.raises(QueuePlanError, match="recovered handoff"):
        validate_plan(value)
