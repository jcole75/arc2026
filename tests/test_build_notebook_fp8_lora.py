"""Execute the generated C28 serving, early fallback and speed gate on CPU."""
import ast
from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_notebook as builder
import notebook_fp8_lora as fp8

OPTIONS = builder.Options(llm="fp8-lora", streams=16, tier=32, nvarc_seconds_per_key=1800,
                          nvarc_inference_permute=2, nvarc_rescore_permute=2, nvarc_dfs_timeout=1080)


@pytest.fixture(scope="module", params=[False, True], ids=["candidate", "canary"])
def notebook(request):
    return builder.build_notebook(replace(OPTIONS, no_nvarc=request.param, speed_canary=request.param))[0]


def functions(notebook, names, cell=35):
    text = builder.source(notebook["cells"][cell])
    return "\n\n".join(ast.get_source_segment(text, node) for node in ast.parse(text).body
                        if isinstance(node, ast.FunctionDef) and node.name in names)


def scope_for(notebook, tmp_path):
    return {"SETTINGS": builder.literal(notebook, "SETTINGS"), "json": json, "os": os, "Path": Path,
            "hashlib": hashlib, "STATE": {}, "WORK": tmp_path, "now": time.time, "time": time,
            "write_json": lambda *args: None, "digest": lambda p: hashlib.sha256(p.read_bytes()).hexdigest()}


def test_profile_keeps_frozen_solver_and_eight_acceptance_checks(notebook):
    settings = builder.literal(notebook, "SETTINGS")
    report = builder.check_notebook(notebook)
    assert len(report["code_cells_checked"]) == 31
    assert settings["served_model_name"] == "arc" and settings["mtp_tokens"] == 2
    assert settings["kv_cache_dtype"] == "auto" and settings["max_num_seqs"] == 16
    assert settings["server_extra_args"] == ["--kv-offloading-size", "32", "--kv-offloading-backend", "native"]
    assert set(settings["fp8_weight_bytes"]) == {f"layers-{i}.safetensors" for i in range(64)} | {"mtp.safetensors", "outside.safetensors"}
    legacy, _ = builder.build_notebook(replace(OPTIONS, llm="27b", no_nvarc=settings.get("no_nvarc", False)))
    assert builder.inline_files(notebook)[1] == builder.inline_files(legacy)[1]
    assert functions(notebook, {"finish_inline_acceptance"}, cell=1 if not settings["speed_canary"] else 35) == functions(
        legacy, {"finish_inline_acceptance"}, cell=1 if not settings["speed_canary"] else 35)
    if not settings["speed_canary"]:
        primary = builder.resolved_primary_settings(notebook)
        assert primary["MAX_SECONDS_PER_KEY"] == 1800
        assert primary["TRAIN_AUG_PERMUTE_N"] == 4
        assert primary["INFERENCE_AUG_PERMUTE_N"] == primary["RESCORE_AUG_PERMUTE_N"] == 2
        assert "DFS_HARD_TIMEOUT_SECONDS = 1080" in builder.source(notebook["cells"][12])
    else:
        guarded = builder.literal(notebook, "expected_direct_settings")
        assert all(guarded[key] == settings[key] for key in ("adapter_rank", "adapter_dataset", "fp8_weight_bytes", "speed_canary"))


def test_actual_server_command_and_adapter_registration(notebook, tmp_path):
    scope = scope_for(notebook, tmp_path)
    settings = scope["SETTINGS"]
    receipts, launches = {}, []
    scope["STATE"]["adapter"] = {"root": "/kaggle/input/adapter", "rank": 16}
    scope.update(sys=sys, SERVER_PORT=8042, MODEL_ID="arc", ARCHIVE_RESERVE=120,
                 now=lambda: 100, remaining=lambda: 10000, prepare_cuda_linker=lambda env: env,
                 write_json=lambda name, value: receipts.update({name: value}),
                 emit_runtime_progress=lambda *args: None, _fp8_log_receipts=lambda: {})
    models = {"data": [{"id": settings["base_served_model_name"]},
                       {"id": "arc", "root": "/kaggle/input/adapter", "parent": settings["base_served_model_name"]}]}
    class Response(io.BytesIO):
        status = 200
    scope["urllib"] = SimpleNamespace(request=SimpleNamespace(urlopen=lambda *args, **kwargs: Response(json.dumps(models).encode())))
    scope["subprocess"] = SimpleNamespace(STDOUT=-2,
        run=lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="", stderr=""),
        Popen=lambda argv, **kwargs: launches.append((argv, kwargs)) or SimpleNamespace(pid=42, poll=lambda: None))
    exec(functions(notebook, {"start_server", "_fp8_verify_models"}), scope)
    scope["start_server"](Path("/model"), tmp_path / "site", {}, 1000)
    argv, kwargs = launches[0]
    assert "--quantization" not in argv and "--enable-lora" in argv
    for flag, value in (("--served-model-name", settings["base_served_model_name"]), ("--lora-modules", "arc=/kaggle/input/adapter"),
                        ("--max-lora-rank", "16"), ("--max-num-seqs", "16"), ("--kv-cache-dtype", "auto"),
                        ("--tensor-parallel-size", "4"), ("--max-model-len", "262144")):
        assert argv[argv.index(flag) + 1] == value
    assert json.loads(argv[argv.index("--speculative-config") + 1]) == {"method": "mtp", "num_speculative_tokens": 2}
    assert receipts["LORA_LOADED.json"]["registered"] is True
    assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
    for rows in ([models["data"][0]], [models["data"][0], {**models["data"][1], "parent": "wrong"}]):
        with pytest.raises(RuntimeError): scope["_fp8_verify_models"]({"data": rows})


@pytest.mark.parametrize("hidden", [False, True])
def test_first_cell_writes_fallback_before_models_and_rejects_hidden_canary(notebook, hidden, tmp_path, monkeypatch):
    canary = builder.literal(notebook, "SETTINGS")["speed_canary"]
    inputs, working = tmp_path / "input" / "arc-prize-2026-arc-agi-2", tmp_path / "working"
    inputs.mkdir(parents=True); working.mkdir()
    ids = ["0934a4d8", "36a08778", "981571dc", "aa4ec2a5"] + [f"placeholder{i}" for i in range(16)]
    tasks = {key: {"train": [{"input": [[0]], "output": [[1]]}],
                   "test": [{"input": [[2]], **({"output": [[9]]} if not hidden else {})}]} for key in ids}
    filename = "arc-agi_test_challenges.json" if hidden or canary else "arc-agi_evaluation_challenges.json"
    (inputs / filename).write_text(json.dumps(tasks))
    monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "1" if hidden else "0")
    text = builder.source(notebook["cells"][1]).replace("/kaggle/working", str(working)).replace("/kaggle/input", str(tmp_path / "input"))
    scope = {}
    if canary and hidden:
        with pytest.raises(RuntimeError, match="visible-only"): exec(text, scope)
        assert not (working / "submission.json").exists()
        return
    exec(text, scope)
    result = json.loads((working / "submission.json").read_text())
    assert len(result) == (len(ids) if hidden or canary else 4)
    assert all(row == {"attempt_1": [[0]], "attempt_2": [[0]]} for rows in result.values() for row in rows)
    assert not any(name in scope for name in ("torch", "unsloth", "subprocess"))
    if canary:
        assert scope["EARLY_FALLBACK_RECEIPT"]["query_labels_read"] is False
        panel = json.loads(Path(scope["INLINE_VALIDATION_INFO"]["challenge_path"]).read_text())
        assert all(set(row) == {"input"} for task in panel.values() for row in task["test"])
    else:
        assert scope["FP8_EARLY_FALLBACK_RECEIPT"]["before_any_model"] is True


@pytest.mark.parametrize("damage", [None, "rank", "dora", "missing_shard", "index", "weight_size"])
def test_loader_verifies_fp8_and_ignores_bf16_training_path(notebook, damage, tmp_path):
    scope = scope_for(notebook, tmp_path)
    settings = scope["SETTINGS"]
    directories = {key: tmp_path / key for key in ("model", "adapter", "wheel")}
    for path in directories.values(): path.mkdir()
    model, adapter, wheel = directories.values()
    quant = {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128], "activation_scheme": "dynamic"}
    (model / "config.json").write_text(json.dumps({"quantization_config": quant}))
    names = sorted(fp8.WEIGHT_BYTES)
    for name in names: (model / name).write_bytes(b"x")
    (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict(zip(names, names))}))
    config = {"peft_type": "LORA", "r": 32 if damage == "rank" else 16, "use_dora": damage == "dora",
              "base_model_name_or_path": "/nonexistent/bf16/training/path"}
    (adapter / "adapter_config.json").write_text(json.dumps(config))
    (adapter / "adapter_model.safetensors").write_bytes(b"a" * 16)
    (wheel / "requirements.lock").write_text("fake CPU-only fixture")
    settings.update(model_config_sha256=scope["digest"](model / "config.json"),
                    fp8_index_sha256=scope["digest"](model / "model.safetensors.index.json"),
                    fp8_weight_bytes={name: 1 for name in names}, adapter_config_sha256=None, adapter_weight_bytes=None,
                    wheel_lock_sha256=scope["digest"](wheel / "requirements.lock"))
    if damage == "missing_shard": (model / names[0]).unlink()
    if damage == "index": (model / "model.safetensors.index.json").write_text('{}')
    if damage == "weight_size": (model / names[0]).write_bytes(b"wrong")
    calls = []
    scope.update(META=settings, RUN_ID="c28-test-" + tmp_path.name, remaining=lambda: 10000,
                 shutil=__import__("shutil"), tarfile=__import__("tarfile"), sys=sys,
                 find_input=lambda slug: model if slug == settings["model_dataset"] else adapter if slug == settings["adapter_dataset"] else wheel,
                 first_named=lambda root, filename: root / filename,
                 subprocess=SimpleNamespace(STDOUT=-2, run=lambda *args, **kwargs: calls.append(args) or SimpleNamespace(returncode=0)))
    scope["STATE"]["runtime"] = {"binaries": {}}
    exec(functions(notebook, {"prepare_assets"}), scope)
    if damage:
        with pytest.raises((RuntimeError, FileNotFoundError)): scope["prepare_assets"]()
        assert not calls
    else:
        root, site, runtime = scope["prepare_assets"]()
        assert root == model and len(calls) == 1
        assert scope["STATE"]["adapter"]["training_base_path_ignored"] == config["base_model_name_or_path"]
        assert scope["STATE"]["adapter"]["weights_sha256"] == hashlib.sha256(b"a" * 16).hexdigest()


def test_metrics_parser_and_sustained_speed_gate(notebook, tmp_path):
    scope = scope_for(notebook, tmp_path)
    exec(functions(notebook, {"_fp8_metric_values", "_fp8_speed_summary"}), scope)
    parsed = scope["_fp8_metric_values"]('# HELP ignored\nvllm:generation_tokens_total{model_name="base"} 1.2e5\nvllm:generation_tokens_total{model_name="arc"} 2\nvllm:num_requests_running 16\nvllm:kv_cache_usage_perc 0.8\n')
    assert parsed == {"vllm:generation_tokens_total": 120002, "vllm:num_requests_running": 16, "vllm:kv_cache_usage_perc": 0.8}
    scope["STATE"].update(lora_loaded={"registered": True}, server={"model_admission": {"response_model": "arc"}})
    observations = [{"phase": "direct", "observed_unix": t, "metrics": {
        "vllm:generation_tokens_total": t * 340, "vllm:num_requests_running": 16,
        "vllm:spec_decode_num_accepted_tokens_total": 100, "vllm:num_preemptions_total": 2}}
        for t in range(0, 3601, 10)]
    phase = {"started_unix": 0, "finished_unix": 3600, "returncode": 0}
    logs = {"error_lines": [], "lora_load_logged": True, "fp8_kernel_logged": True, "kv_pool_logged": True}
    result = scope["_fp8_speed_summary"](observations, phase, logs, [])
    assert result["status"] == "GO" and result["sustained_tok_s"] == 340
    assert len(result["checks"]) == 8 and result["preemptions"] == 0 and result["automatic_submission"] is False
    for bad_phase, bad_logs, records in (({**phase, "finished_unix": 1200}, logs, []),
        (phase, {**logs, "lora_load_logged": False}, []), (phase, logs, [{"error": "HTTP 500"}])):
        assert scope["_fp8_speed_summary"](observations, bad_phase, bad_logs, records)["status"] == "NO_GO"
    for row in observations:
        row["metrics"]["vllm:generation_tokens_total"] = row["observed_unix"] * 329
    assert scope["_fp8_speed_summary"](observations, phase, logs, [])["status"] == "NO_GO"
    for row in observations: row["metrics"]["vllm:num_requests_running"] = 4
    assert scope["_fp8_speed_summary"](observations, phase, logs, [])["sustained_seconds"] == 0


def test_canary_uses_exact_hidden_generation_policy_on_visible_inputs(tmp_path):
    notebook, _ = builder.build_notebook(replace(OPTIONS, no_nvarc=True, speed_canary=True))
    scope = scope_for(notebook, tmp_path)
    (tmp_path / "bundle" / "scripts").mkdir(parents=True)
    scope["STATE"].update(bundle={"path": str(tmp_path / "bundle")}, phases={})
    launches = []
    scope.update(sys=sys, MODEL_ID="arc", SERVER_PORT=8042, HIDDEN_RERUN=False,
                 STARTED=100, MAX_SECONDS=6000, ARCHIVE_RESERVE=120, now=lambda: 100,
                 _direct_targets=lambda *args: [{"task_id": "placeholder", "test_index": 0, "empty_slots": ["attempt_1"], "replaceable_slots": []}],
                 _bank_direct_checkpoint=lambda *args: (0, 0), _fp8_observe=lambda *args: None,
                 subprocess=SimpleNamespace(STDOUT=-2, Popen=lambda argv, **kwargs:
                    launches.append(argv) or SimpleNamespace(pid=42, returncode=0, poll=lambda: 0)))
    exec(functions(notebook, {"run_direct_phase"}), scope)
    phase, directory = scope["run_direct_phase"](tmp_path / "panel.json", {}, [], [], 3600, {})
    argv = launches[0]
    for flag, value in (("--model", "arc"), ("--effort", "xhigh"), ("--max-tokens", "102400"),
                        ("--concurrency", "16"), ("--min-useful-tokens", "49152"),
                        ("--deadline-seconds", "2100"), ("--hard-deadline-seconds", "3540")):
        assert argv[argv.index(flag) + 1] == value
    assert "--no-think" not in argv and "--chain-tests" in argv and "--second-guess" in argv
    assert phase["budget_seconds"] == 3600


@pytest.mark.parametrize("changes", [{"adapter_rank": 32}, {"adapter_dataset": "bad slug"}, {"speed_canary": True},
                                     {"no_nvarc": True, "speed_canary": True, "streams": 32}])
def test_invalid_profiles_fail_before_build(changes):
    with pytest.raises(ValueError): builder.build_notebook(replace(OPTIONS, **changes))


def test_custom_rank32_adapter_does_not_follow_c1f_pin():
    notebook, _ = builder.build_notebook(replace(OPTIONS, adapter_dataset="owner/adapter-r32", adapter_rank=32))
    settings = builder.literal(notebook, "SETTINGS")
    assert settings["adapter_rank"] == 32 and "adapter_config_sha256" not in settings


def test_plain_no_nvarc_fp8_integration_build():
    notebook, _ = builder.build_notebook(replace(OPTIONS, no_nvarc=True))
    assert builder.literal(notebook, "SETTINGS")["speed_canary"] is False
    assert "EARLY_FALLBACK_RECEIPT = _write_early_fallback(" in builder.source(notebook["cells"][1])
    assert builder.check_notebook(notebook)["runtime_files_verified"] == 0


@pytest.mark.parametrize("failure", ["direct_inference_completed", "runner_succeeded"])
def test_budget_incompleteness_is_reported_and_real_acceptance_errors_reject(tmp_path, failure):
    notebook, _ = builder.build_notebook(replace(OPTIONS, no_nvarc=True, speed_canary=True))
    text = builder.source(notebook["cells"][35])
    footer = ast.parse(text).body[-1]
    assert isinstance(footer, ast.If)
    report = {"checks": {"direct_inference_completed": False, "runner_succeeded": failure != "runner_succeeded",
                         **{f"passing_check_{i}": True for i in range(6)}}}
    (tmp_path / "INLINE_ACCEPTANCE.json").write_text(json.dumps(report))
    finished = []
    def fail(*args):
        (tmp_path / "INLINE_ACCEPTANCE.json").write_text(json.dumps(report))
        raise RuntimeError("Public evaluation acceptance failed")
    scope = {"INLINE_VALIDATION_INFO": {"enabled": True}, "STATE": {}, "WORK": tmp_path,
             "ROOT_SUBMISSION": tmp_path / "submission.json", "json": json,
             "finish_inline_acceptance": fail, "_finish_fp8_speed_canary": lambda: finished.append(True)}
    if failure == "runner_succeeded":
        with pytest.raises(RuntimeError): exec(ast.get_source_segment(text, footer), scope)
        assert scope["STATE"]["canary_acceptance_error"]
    else:
        exec(ast.get_source_segment(text, footer), scope)
        assert "canary_acceptance_error" not in scope["STATE"]
    assert scope["STATE"]["canary_acceptance"] == report and finished == [True]


def test_offline_bundle_metadata_and_artifact_consistency(tmp_path):
    import build_c28_notebooks
    reports = build_c28_notebooks.build_all(tmp_path)
    assert len(reports) == 2
    for report in reports:
        source, bundle = Path(report["output"]), Path(report["bundle"])
        metadata = json.loads((bundle / "kernel-metadata.json").read_text())
        assert metadata["title"] == metadata["id"].split("/", 1)[1] == source.stem
        assert metadata["machine_shape"] == "NvidiaL4" and metadata["docker_image"] == fp8.DOCKER_IMAGE
        assert metadata["is_private"] is True and metadata["enable_internet"] is False
        assert fp8.MODEL_DATASET in metadata["dataset_sources"] and fp8.C1F_DATASET in metadata["dataset_sources"]
        original = json.loads(source.read_text())
        exported = json.loads((bundle / source.name).read_text())
        assert original["cells"] == exported["cells"]
        assert exported["metadata"]["kaggle"]["accelerator"] == "nvidiaL4"
        builder.check_notebook(exported)
        canary = source.stem == fp8.CANARY_SLUG
        assert bool(metadata["model_sources"]) is not canary
        assert bool(metadata["kernel_sources"]) is not canary
        assert all(cell.get("outputs", []) == [] for cell in exported["cells"])
        cli_output = tmp_path / (source.stem + "-cli.ipynb")
        args = ["--llm", "fp8-lora", "--streams", "16", "--tier", "32", "--nvarc-seconds-per-key", "1800",
                "--nvarc-inference-permute", "2", "--nvarc-rescore-permute", "2", "--nvarc-dfs-timeout", "1080",
                "--output", str(cli_output), *(["--no-nvarc", "--speed-canary"] if canary else [])]
        import contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            assert builder.main(args) == 0
        assert cli_output.read_bytes() == source.read_bytes()
