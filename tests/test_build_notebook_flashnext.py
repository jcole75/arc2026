"""C25 CPU contracts: frozen primary, offline launch, recovery and publication."""
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import signal
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_notebook as builder
import notebook_flashnext_sglang as flash
import c25_flashnext_runtime as runtime


@pytest.fixture(autouse=True)
def isolate_shared_c24_globals(monkeypatch):
    for name in ("WORK", "PORT", "SETUP_SECONDS"):
        monkeypatch.setattr(runtime.c24, name, getattr(runtime.c24, name))


@pytest.fixture(scope="module")
def built():
    return builder.build_notebook(builder.Options(llm="flashnext-sglang"))


@pytest.fixture
def cfg(built):
    return builder.literal(built[0], "SETTINGS")


def test_exact_primary_sources_caps_and_original_eight_acceptance_checks(built, cfg):
    nb, report = built
    for path in (flash.REFERENCE, flash.TONIGHT):
        ref = json.loads(path.read_text())
        for index in flash.NVARC_CELLS:
            assert nb["cells"].count(ref["cells"][index]) == 1
    assert report["primary_settings_verified"]["MAX_SECONDS_PER_KEY"] == 1200
    assert report["primary_settings_verified"]["TRAIN_AUG_COUNT"] == 32
    assert report["primary_settings_verified"]["TOTAL_RUN_SECONDS"] == 43200
    acceptance = builder.source(nb["cells"][1])
    direct_checks = acceptance.split("        checks = {\n", 1)[1].split("\n        }", 1)[0]
    assert direct_checks.count("':") == 8
    assert cfg["hidden_max_seconds"] == 42300 and cfg["hidden_archive_reserve_seconds"] == 600
    assert cfg["visible_max_seconds"] == 4200
    assert cfg["direct_launch_reserve_seconds"] == 1500
    assert cfg["direct_max_tokens"] == 102400 and cfg["llm_streams"] == 4
    assert cfg["direct_stream_tokens_per_second"] == 0
    assert set(x["index"] for x in report["changed_cells"]) == {0, 6, 7, 8, 25, 33, 35}
    assert len(report["added_cells"]) == 6


def test_every_source_is_inline_and_guarded(built):
    nb, _ = built
    runtime_files, inline = builder.inline_files(nb)
    assert len(runtime_files) == 8 and len(inline) == 15
    for name in flash.MODULES + ("direct_arm.py",):
        assert inline["scripts/" + name] == (ROOT / "scripts" / name).read_bytes()
    assert "--resume" in inline["scripts/direct_arm.py"].decode()
    assert builder.literal(nb, "expected_runtime_hashes") == builder.literal(json.loads(flash.REFERENCE.read_text()), "expected_runtime_hashes")
    bad = json.loads(json.dumps(nb))
    cell = next(c for c in bad["cells"] if builder.source(c).startswith("%%writefile settings.py\n"))
    builder.set_source(cell, builder.source(cell).replace("MAX_SECONDS_PER_KEY = 1200", "MAX_SECONDS_PER_KEY = 180"))
    with pytest.raises(ValueError):
        builder.check_notebook(bad)


@pytest.mark.parametrize("hidden", [True, False])
def test_fallback_written_for_all_outputs_before_runtime_or_model_imports(tmp_path, built, hidden):
    nb, _ = built
    fixture = tmp_path / "input"
    fixture.mkdir()
    working = tmp_path / "working"
    tasks = {"unseen_hidden" if hidden else "public": {"train": [], "test": [{"input": [[1]]}, {"input": [[2]]}]},
             "sibling": {"train": [], "test": [{"input": [[3]]}]}}
    challenge = fixture / "arc-agi_test_challenges.json"
    challenge.write_text(json.dumps(tasks))
    source = flash.EARLY_FALLBACK.replace("/kaggle/working", str(working)).replace(
        "/kaggle/input/competitions/arc-prize-2026-arc-agi-2", str(fixture))
    scope = dict(Path=Path, json=json, INLINE_VALIDATION_INFO=dict(enabled=not hidden, challenge_path=str(challenge)))
    exec(compile(source, "early-fallback", "exec"), scope)
    saved = json.loads((working / "submission.json").read_text())
    assert runtime.valid_submission(saved, tasks)
    assert sum(len(rows) for rows in saved.values()) == 3
    assert (working / "submission.json").read_bytes() == (working / "c25_initial_fallback.json").read_bytes()
    assert builder.source(nb["cells"][2]) == flash.EARLY_FALLBACK
    assert builder.source(nb["cells"][3]).startswith("%%writefile runtime_compat.py")


def test_pinned_private_offline_l4_metadata_preserves_nvarc_dependencies(built):
    meta = built[1]["kernel_metadata"]
    assert meta == flash.kernel_metadata()
    assert meta["title"] == meta["id"].split("/", 1)[1] == flash.SLUG
    assert meta["docker_image"] == flash.DOCKER
    assert meta["is_private"] and not meta["enable_internet"]
    assert meta["machine_shape"] == "NvidiaL4"
    assert meta["dataset_sources"] == [flash.WHEELHOUSE]
    assert meta["model_sources"] == ["sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1", flash.MODEL]
    assert meta["kernel_sources"] == ["sorokin/pip-install-unsloth-flash-patch"]
    assert meta["competition_sources"] == ["arc-prize-2026-arc-agi-2"]


def test_exact_c24_launch_with_retunable_settings(cfg):
    for streams, context, batched, dtype in ((4, 139264, 2048, "fp8_e4m3"), (2, 131072, 4096, "bf16")):
        cfg.update(llm_streams=streams, max_context=context, batched_tokens=batched, kv_dtype=dtype)
        argv = runtime.server_command("/isolated/bin/python", "/checkpoint-view", cfg)
        def value(key): return argv[argv.index(key) + 1]
        assert value("--context-length") == str(context)
        assert value("--max-prefill-tokens") == value("--chunked-prefill-size") == str(batched)
        assert value("--max-running-requests") == value("--max-mamba-cache-size") == value("--cuda-graph-max-bs-decode") == str(streams)
        assert value("--kv-cache-dtype") == dtype
        assert value("--reasoning-parser") == "qwen3" and value("--sampling-defaults") == "model"
        assert value("--tensor-parallel-size") == value("--expert-parallel-size") == "4"
        assert value("--mamba-ssm-dtype") == "bfloat16"
        assert value("--ple-offload-backend") == "pinned" and "--ple-offload-embedding" in argv
        assert not any("speculative" in arg for arg in argv)
        assert value("--cpu-offload-gb") == "0"
    cfg["prune_mask"] += " "
    with pytest.raises(ValueError, match="prune_mask"):
        runtime.validate_settings(cfg)


@pytest.mark.parametrize("field,value", [("no_nvarc", True), ("nvarc_seconds_per_key", 180),
    ("follow_up", "low"), ("task_order", "prompt_tokens"), ("slot2", "follow_up_first"),
    ("streams", 8), ("tier", 32), ("direct_max_tokens", 81920)])
def test_flashnext_rejects_accidental_primary_or_protocol_changes(field, value):
    with pytest.raises(ValueError):
        builder.build_notebook(replace(builder.Options(llm="flashnext-sglang"), **{field: value}))


def test_retuning_builder_preserves_every_primary_cell(built):
    nb, _ = builder.build_notebook(builder.Options(llm="flashnext-sglang", llm_streams=2,
        max_context=131072, sglang_batched_tokens=4096, kv_dtype="bf16"))
    cfg = builder.literal(nb, "SETTINGS")
    assert (cfg["llm_streams"], cfg["max_context"], cfg["batched_tokens"], cfg["kv_dtype"]) == (2, 131072, 4096, "bf16")
    flash.check_contract(nb, builder)
    compared = builder.check_notebook(nb, built[0])
    assert set(compared["settings_diff"]) == {"llm_streams", "max_context", "batched_tokens", "kv_dtype"}
    assert len(compared["changed_cells"]) == 1


def test_hidden_and_public_client_flags_and_sampling(cfg, tmp_path):
    for hidden in (True, False):
        argv = runtime.client_command("python", tmp_path, tmp_path / "challenges", tmp_path, cfg, hidden, 1000, 5000)
        def value(key): return argv[argv.index(key) + 1]
        assert value("--max-tokens") == ("102400" if hidden else "24576")
        assert value("--effort") == ("xhigh" if hidden else "low")
        assert value("--deadline-seconds") == ("2500" if hidden else "3700")
        assert value("--hard-deadline-seconds") == "3940"
        assert value("--attempts") == "1" and value("--seed-base") == "20261013"
        assert value("--context-tokens") == "139264" and value("--second-guess-max-tokens") == "16384"
        assert "--chain-tests" in argv and "--second-guess" in argv and "--resume" in argv
        assert ("--no-think" in argv) is (not hidden)
        assert not any(x in argv for x in ("--temperature", "--top-p", "--top-k"))


def test_slot_order_duplicate_and_sparse_answer_identity():
    ch = {"t": {"test": [{"input": [[1]]}]}}
    primary = {"t": [{"attempt_1": [[2]], "attempt_2": [[3]]}]}
    direct = {"t": [{"attempt_1": [[4]], "attempt_2": [[5]]}]}
    assert runtime.merge_bank(primary, direct, ch)["t"][0] == {"attempt_1": [[4]], "attempt_2": [[2]]}
    direct["t"][0]["attempt_1"] = [[2]]
    assert runtime.merge_bank(primary, direct, ch)["t"][0] == {"attempt_1": [[2]], "attempt_2": [[5]]}
    direct["t"][0]["attempt_1"] = [[0]]
    assert runtime.merge_bank(primary, direct, ch)["t"][0] == {"attempt_1": [[2]], "attempt_2": [[5]]}
    assert runtime.merge_bank(primary, {}, ch) == primary
    assert not runtime.valid_grid([[True]])


def test_watchdog_native_tokens_one_restart_and_stall():
    watch = runtime.TokenWatchdog(1000, 2)
    assert watch.reason(1001, True, 10) is None
    assert watch.reason(1100, True, 11) is None
    assert watch.reason(1219, True, None) is None
    assert watch.reason(1220, True, 11) == "no_generated_tokens"
    watch.restart(1220)
    assert watch.reason(1221, False, None) == "server_died"
    with pytest.raises(RuntimeError, match="exhausted"):
        watch.restart(1222)


def test_all_four_gpu_memory_gate_without_touching_devices(cfg, tmp_path, monkeypatch):
    raw = "\n".join(f"{i}, NVIDIA L4, 23034, 100, 22934" for i in range(4))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: False)))
    monkeypatch.setattr(runtime.subprocess, "run", lambda argv, **kw: SimpleNamespace(stdout="" if "--query-compute-apps=gpu_uuid,pid" in argv else raw))
    assert len(runtime.require_free_gpus(tmp_path, cfg, time.time() + 1)) == 4
    assert json.loads((tmp_path / "GPU_HANDOFF.json").read_text())["passed"]
    with pytest.raises(ValueError, match="four"):
        runtime.gpu_rows(raw.splitlines()[0])
    cfg["gpu_release_timeout_seconds"] = .01
    raw = raw.replace("3, NVIDIA L4, 23034, 100, 22934", "3, NVIDIA L4, 23034, 9000, 14034")
    with pytest.raises(RuntimeError, match="release all four"):
        runtime.require_free_gpus(tmp_path, cfg, time.time() + 1)
    assert not json.loads((tmp_path / "GPU_HANDOFF.json").read_text())["passed"]
    raw = "\n".join(f"{i}, NVIDIA L4, 23034, 100, 22934" for i in range(4))
    monkeypatch.setattr(runtime.subprocess, "run", lambda argv, **kw: SimpleNamespace(stdout="GPU-fixture, 4242" if "--query-compute-apps=gpu_uuid,pid" in argv else raw))
    with pytest.raises(RuntimeError, match="release all four"):
        runtime.require_free_gpus(tmp_path, cfg, time.time() + 1)
    assert json.loads((tmp_path / "GPU_HANDOFF.json").read_text())["no_compute_processes"] is False


def test_worker_prepares_real_stock_sources_and_checkpoint_without_gpu(cfg, tmp_path, monkeypatch):
    stock = Path('/tmp/c24-source-audit-20261016/sglang')
    base_config = Path('/media/jcole75/8T/arc2026-data/kaggle-kernel-sources/c15_20261013/models/flash-next-base/config.json')
    if not stock.exists() or not base_config.exists():
        pytest.skip('optional audited source/config fixtures are absent')
    envsite = tmp_path / 'isolated/site-packages'
    relatives = ('srt/models/qwen4_exp.py', 'srt/layers/attention/qwen_sparse_attn_backend.py',
                 'srt/layers/quantization/modelopt_quant.py')
    for name in relatives:
        target = envsite / 'sglang' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((stock / name).read_bytes())
    nvcc = envsite / 'nvidia/cu13/bin/nvcc'
    nvcc.parent.mkdir(parents=True)
    nvcc.touch()
    source = tmp_path / 'input/radixark'
    source.mkdir(parents=True)
    (source / 'config.json').write_bytes(base_config.read_bytes())
    (source / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'fixture': 'tiny.safetensors'}}))
    (source / 'tiny.safetensors').write_text('CPU fixture only; no tensors')
    generation = {'temperature': .6, 'top_p': .95, 'top_k': 20}
    (source / 'generation_config.json').write_text(json.dumps(generation))
    work = tmp_path / 'runtime'
    work.mkdir()
    (work / 'prune-mask.json').write_text(cfg['prune_mask'])
    config = tmp_path / 'SETTINGS.json'
    config.write_text(json.dumps(cfg))
    actual_path = Path
    monkeypatch.setattr(runtime, 'Path', lambda p: actual_path(tmp_path / 'input') if str(p) == '/kaggle/input' else actual_path(p))
    monkeypatch.setattr(runtime.site, 'getsitepackages', lambda: [str(envsite)])
    original_version = runtime.importlib.metadata.version
    monkeypatch.setattr(runtime.importlib.metadata, 'version', lambda n: '0.5.21' if n == 'sglang' else original_version(n))
    calls = []
    monkeypatch.setattr(runtime.c24, 'run_cmd', lambda *args: calls.append(args))
    # Environment mutation is confined to this test by monkeypatch restoration.
    monkeypatch.setenv('C24_WORK', str(work))
    original_env = dict(os.environ)
    try:
        runtime.worker_prepare(config, str(work), time.time()+10)
    finally:
        os.environ.clear()
        os.environ.update(original_env)
    assert len(calls) == 1 and calls[0][0][-1] == '--probe'
    assert json.loads((work / 'checkpoint-view/config.json').read_text())['text_config']['num_experts'] == 448
    assert (work / 'checkpoint-view/tiny.safetensors').is_symlink()
    assert json.loads((work / 'checkpoint-receipt.json').read_text())['generation_config'] == generation
    assert (source / 'config.json').read_bytes() == base_config.read_bytes()
    for name in relatives:
        assert (stock / name).read_bytes() != (envsite / 'sglang' / name).read_bytes()
    saved_env = json.loads((work / 'server-env.json').read_text())
    assert not any('TOKEN' in k and k != 'TOKENIZERS_PARALLELISM' for k in saved_env)


def fixture_controller(cfg, tmp_path):
    challenges = {"t": {"train": [{"input": [[1]], "output": [[2]]}], "test": [{"input": [[3]]}]}}
    panel = tmp_path / "challenges.json"
    panel.write_text(json.dumps(challenges))
    (tmp_path / "nvarc_opencode_clock.json").write_text(json.dumps(dict(start=time.time(), hard_stop=time.time()+4200)))
    primary = {"t": [{"attempt_1": [[2]], "attempt_2": [[3]]}]}
    for name in ("nvarc_submission.json", "submission.json"):
        (tmp_path / name).write_text(json.dumps(primary))
    (tmp_path / "nvarc_primary_process_receipt.json").write_text(json.dumps(dict(status="success", process_returncode=0, starter_returncode=0)))
    return runtime.Controller(cfg, dict(enabled=True, max_seconds=4200, challenge_path=str(panel)), tmp_path, tmp_path)


def test_installer_is_after_primary_and_cannot_inherit_unsloth_path(cfg, tmp_path, monkeypatch):
    c = fixture_controller(cfg, tmp_path)
    monkeypatch.setenv("PYTHONPATH", "/kaggle/input/pip_install_unsloth_flash_patch")
    before = dict(os.environ)
    monkeypatch.setattr(runtime, "require_free_gpus", lambda *a: [])
    monkeypatch.setattr(runtime, "stack_identity", lambda: {"torch": "unchanged", "unsloth": "unchanged"})
    def install(started):
        assert os.environ["PYTHONNOUSERSITE"] == "1"
        assert "pip_install_unsloth" not in os.environ["PYTHONPATH"]
        return str(c.sg / "env/bin/python")
    monkeypatch.setattr(runtime.c24, "prepare_environment", install)
    monkeypatch.setattr(runtime.c24, "run_cmd", lambda *a: (c.sg / "server-env.json").write_text("{}"))
    c.prepare()
    assert dict(os.environ) == before
    assert json.loads((c.work / "NVARC_STACK_AFTER.json").read_text())["unchanged"]
    (tmp_path / "nvarc_primary_process_receipt.json").write_text('{"status":"running"}')
    monkeypatch.setattr(runtime.c24, "prepare_environment", lambda *a: pytest.fail("install before primary completion"))
    with pytest.raises(RuntimeError, match="not finished"):
        c.prepare()


def test_owned_worker_cleanup_survives_leader_exit(cfg, tmp_path):
    c = fixture_controller(cfg, tmp_path)
    pidfile = tmp_path / 'cpu-child.pid'
    program = ("import pathlib,subprocess,sys,time\n"
               "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],start_new_session=True)\n"
               "pathlib.Path(sys.argv[1]).write_text(str(p.pid))\n"
               "time.sleep(60)\n")
    parent = c.spawn([sys.executable, '-u', '-c', program, str(pidfile)], tmp_path / 'cpu-parent.log', dict(os.environ))
    child = start = None
    try:
        end = time.time()+3
        while not pidfile.exists() and time.time() < end:
            time.sleep(.01)
        child = int(pidfile.read_text())
        start = runtime.c24.identity(child)
        c.server = parent
        c.capture_children()
        owned = json.loads((c.sg / 'owned.json').read_text())
        assert any(row['pid'] == child and row['start'] == start for row in owned)
        parent.terminate()
        parent.wait(timeout=3)
        assert runtime.c24.identity(child) == start
        runtime.c24.cleanup_owned()
        stat = Path(f'/proc/{child}/stat')
        assert not stat.exists() or stat.read_text().rsplit(')', 1)[1].split()[0] == 'Z'
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait()
        if child is not None and runtime.c24.identity(child) == start:
            try:
                os.kill(child, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_setup_failure_keeps_eight_check_direct_mode_and_repairs_tail(cfg, tmp_path, monkeypatch):
    c = fixture_controller(cfg, tmp_path)
    def fail_setup():
        journal = c.direct / 'records.jsonl'
        assert journal.is_file()
        journal.write_text('{"parsed":true}\n{"interrupted":')
        raise RuntimeError('synthetic setup failure; no device operation')
    monkeypatch.setattr(c, 'prepare', fail_setup)
    monkeypatch.setattr(runtime.c24, 'cleanup_owned', lambda: None)
    state = c.run()
    assert state['status'] == 'error'
    assert state['requests'] == state['parsed'] == 1
    assert (c.direct / 'records.jsonl').read_text() == '{"parsed": true}\n'
    assert json.loads((tmp_path / 'submission.json').read_text()) == json.loads((tmp_path / 'nvarc_submission.json').read_text())


@pytest.mark.parametrize("failure", ["death", "stall", "twice"])
def test_controller_restarts_once_resumes_bank_and_keeps_fallback(cfg, tmp_path, monkeypatch, failure):
    c = fixture_controller(cfg, tmp_path)
    calls = []
    class Process:
        pid = 123456789
        returncode = 0
        def __init__(self, server=False): self.server = server
        def poll(self):
            if self.server:
                return 1 if failure in {"death", "twice"} and (c.watch.restarts == 0 or failure == "twice") else None
            return 0 if c.watch.restarts else None
    def prepare():
        c.py, c.env = "isolated-python", {}
        return time.time()+100
    def start(deadline):
        c.server = Process(server=True)
        c.watch.tokens = 0
        c.watch.last_progress = time.time() - (601 if failure == "stall" and c.watch.restarts == 0 else 0)
    def spawn(argv, log, env):
        calls.append(argv)
        runtime.atomic_json(c.direct / "resume-state.json", dict(submission={"t": [{"attempt_1": [[4]], "attempt_2": [[5]] if c.watch.restarts else [[0]]}]}))
        (c.direct / "records.jsonl").write_text('{"parsed":true}\n')
        return Process()
    monkeypatch.setattr(c, "prepare", prepare)
    monkeypatch.setattr(c, "start_server", start)
    monkeypatch.setattr(c, "spawn", spawn)
    monkeypatch.setattr(c, "halt", lambda *a: None)
    monkeypatch.setattr(c, "capture_children", lambda: None)
    monkeypatch.setattr(runtime.c24, "cleanup_owned", lambda: None)
    monkeypatch.setattr(runtime.c24, "metrics", lambda: (dict(tokens=0), ""))
    state = c.run()
    assert state["server_restarts"] == 1
    assert len(calls) == 2 and all("--resume" in call for call in calls)
    assert json.loads((tmp_path / "submission.json").read_text()) == {"t": [{"attempt_1": [[4]], "attempt_2": [[2]]}]}
    events = [json.loads(s) for s in (c.work / "WATCHDOG.jsonl").read_text().splitlines()]
    assert sum(e["kind"] == "restart_complete" for e in events) == 1
    if failure == "twice":
        assert state["status"] == "error" and "one permitted restart" in state["error"]
    else:
        assert state["phases"]["competition"]["returncode"] == 0


def test_cli_build_sidecar_and_dry_run(tmp_path):
    output = tmp_path / (flash.SLUG + ".ipynb")
    cmd = [sys.executable, str(ROOT / "scripts/build_notebook.py"), "--llm", "flashnext-sglang", "--output", str(output)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    dry = subprocess.run(cmd + ["--dry-run"], capture_output=True, text=True, check=True, env=env)
    assert json.loads(dry.stdout)["dry_run"] and not output.exists()
    result = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env)
    assert hashlib.sha256(output.read_bytes()).hexdigest() == json.loads(result.stdout)["sha256"]
    assert json.loads(output.with_suffix(".kernel-metadata.json").read_text()) == flash.kernel_metadata(output.name)
