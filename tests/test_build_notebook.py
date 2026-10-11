"""CPU-only regression and launch-contract checks for the parameterized builder."""

import ast
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_notebook as builder


GOLDEN = ROOT / "notebooks/arc2026-nvarc-orig4b-direct-chain-sg-long27b-offload-n16-v030-20261010.ipynb"
GOLDEN_SHA256 = "d5d2599c39b2af2e38588bcfee43ee75bb3107e059a7dbccc29ee80263244335"


@pytest.fixture
def base():
    return builder.load_base()


def changed(report):
    return [cell["index"] for cell in report["changed_cells"]]


def runtime_source(notebook):
    return builder.source(notebook["cells"][35])


def functions(text, names):
    tree = ast.parse(text)
    return "\n\n".join(ast.get_source_segment(text, node) for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name in names)


@pytest.mark.parametrize("options,filename", [
    (builder.Options(), builder.BASE.name),
    (builder.Options(nvarc_seconds_per_key=180),
     "arc2026-nvarc-orig4b-direct-chain-sg-long27b-v030-20261010.ipynb"),
    (builder.Options(nvarc_seconds_per_key=180, tier=32),
     "arc2026-nvarc-orig4b-direct-chain-sg-long27b-offload-v030-20261010.ipynb"),
    (builder.Options(nvarc_seconds_per_key=180, tier=32, streams=16), GOLDEN.name),
])
def test_historical_notebooks_reproduced_byte_for_byte(options, filename):
    notebook, report = builder.build_notebook(options)
    expected = (ROOT / "notebooks" / filename).read_bytes()
    assert builder.notebook_bytes(notebook) == expected
    assert report["sha256"] == hashlib.sha256(expected).hexdigest()
    assert len(report["code_cells_checked"]) == 31
    assert len(report["python_cells_parsed"]) == 29
    assert [row["index"] for row in report["non_python_payloads"]] == [26, 34]
    assert report["runtime_files_verified"] == 8
    assert report["inline_files_verified"] == 11


def test_n16_golden_hash_and_exact_settings_diff():
    notebook, report = builder.build_notebook(builder.Options(streams=16, tier=32, nvarc_seconds_per_key=180))
    assert len(builder.notebook_bytes(notebook)) == 503471
    assert report["sha256"] == GOLDEN_SHA256
    assert changed(report) == [5, 7, 16]
    assert set(report["settings_diff"]) == {"run_id", "max_num_seqs", "direct_concurrency", "server_extra_args"}
    assert report["primary_settings_verified"]["MAX_SECONDS_PER_KEY"] == 180
    assert report["primary_settings_verified"]["TRAIN_AUG_PERMUTE_N"] == 1
    assert report["primary_settings_verified"]["TRAIN_AUG_COUNT"] == 8
    assert "--- base/SETTINGS" in report["settings_unified_diff"]
    assert "+++ built/SETTINGS" in report["settings_unified_diff"]


@pytest.mark.parametrize("options,indices", [
    (builder.Options(), []),
    (builder.Options(streams=16), [7]),
    (builder.Options(tier=32), [7]),
    (builder.Options(fp8_kv=True), [7, 35]),
    (builder.Options(follow_up="verify_alt"), [7, 8, 25, 35]),
    (builder.Options(follow_up="low"), [7, 8, 25, 35]),
    (builder.Options(nvarc_seconds_per_key=180), [5, 7, 16]),
    (builder.Options(preload_weights=True), [7, 35]),
    (builder.Options(batched_tokens=2048), [7]),
    (builder.Options(batched_tokens=4096), [7]),
])
def test_exact_cells_changed_per_option(options, indices, base):
    notebook, report = builder.build_notebook(options)
    assert changed(report) == indices
    assert len(notebook["cells"]) == len(base["cells"]) == 36
    assert notebook["metadata"] == base["metadata"]
    for index in indices:
        assert set(notebook["cells"][index]) == set(base["cells"][index])
        assert {k: v for k, v in notebook["cells"][index].items() if k != "source"} == {
            k: v for k, v in base["cells"][index].items() if k != "source"
        }


@pytest.mark.parametrize("seconds,permutations,count", [(60, 1, 8), (600, 1, 8), (1200, 4, 32), (1800, 4, 32)])
def test_custom_nvarc_caps_and_augmentation_guard(seconds, permutations, count):
    _, report = builder.build_notebook(builder.Options(nvarc_seconds_per_key=seconds))
    resolved = report["primary_settings_verified"]
    assert resolved["MAX_SECONDS_PER_KEY"] == seconds
    assert resolved["TRAIN_AUG_PERMUTE_N"] == permutations
    assert resolved["TRAIN_AUG_COUNT"] == count


def test_regenerate_all_guards_after_inline_source_edits(base):
    notebook = copy.deepcopy(base)
    for index in (2, 5, 10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25, 27, 28):
        cell = notebook["cells"][index]
        builder.set_source(cell, builder.source(cell) + "\n# edited inline source\n")
    cell = notebook["cells"][5]
    builder.set_source(cell, builder.source(cell).replace("MAX_SEQ_LENGTH = 8192", "MAX_SEQ_LENGTH = 4096"))
    with pytest.raises(ValueError, match="hashes"):
        builder.check_notebook(notebook)
    builder.regenerate_guards(notebook)
    report = builder.check_notebook(notebook, base)
    assert report["primary_settings_verified"]["MAX_SEQ_LENGTH"] == 4096
    runtime, inline = builder.inline_files(notebook)
    assert builder.literal(notebook, "INLINE_SOURCE_SHA256") == {
        name: hashlib.sha256(payload).hexdigest() for name, payload in inline.items()
    }
    accepted = builder.literal(notebook, "expected_runtime_hashes")
    assert all(accepted[name] == [hashlib.sha256(payload).hexdigest()] for name, payload in runtime.items())


def test_ipython_final_newline_hashes_are_both_checked(base):
    runtime, _ = builder.inline_files(base)
    accepted = builder.literal(base, "expected_runtime_hashes")
    for name in ("starter.py", "make_submission.py", "run_all.py"):
        assert not runtime[name].endswith(b"\n")
        assert set(accepted[name]) == {
            hashlib.sha256(runtime[name]).hexdigest(), hashlib.sha256(runtime[name] + b"\n").hexdigest()
        }
    accepted["starter.py"].remove(hashlib.sha256(runtime["starter.py"] + b"\n").hexdigest())
    builder._set_literal(base, "expected_runtime_hashes", accepted)
    with pytest.raises(ValueError, match="runtime source hash mismatch: starter.py"):
        builder.check_notebook(base)


@pytest.mark.parametrize("damage", ["inline_hash", "runtime_hash", "primary", "missing_touch", "duplicate", "extra_manifest"])
def test_dry_run_rejects_corrupt_guards_and_incomplete_inline_sources(base, damage):
    if damage == "inline_hash":
        manifest = builder.literal(base, "INLINE_SOURCE_SHA256")
        manifest["scripts/direct_arm.py"] = "0" * 64
        builder._set_literal(base, "INLINE_SOURCE_SHA256", manifest)
    elif damage == "runtime_hash":
        hashes = builder.literal(base, "expected_runtime_hashes")
        hashes["settings.py"] = ["0" * 64]
        builder._set_literal(base, "expected_runtime_hashes", hashes)
    elif damage == "primary":
        settings = builder.literal(base, "expected_primary_settings")
        settings["MAX_SECONDS_PER_KEY"] += 1
        builder._set_literal(base, "expected_primary_settings", settings)
    elif damage == "missing_touch":
        builder.set_source(base["cells"][29], "from pathlib import Path\n")
    elif damage == "duplicate":
        base["cells"].append(copy.deepcopy(base["cells"][25]))
    else:
        manifest = builder.literal(base, "INLINE_SOURCE_SHA256")
        manifest["scripts/unwritten.py"] = hashlib.sha256(b"").hexdigest()
        builder._set_literal(base, "INLINE_SOURCE_SHA256", manifest)
    with pytest.raises(ValueError):
        builder.check_notebook(base)


@pytest.mark.parametrize("index,bad_source", [(7, "invalid python !\n"), (25, "%%writefile /bundle/broken.py\nreturn\n"),
                                              (34, "%%writefile -a /bundle/file.c\nC payload\n")])
def test_dry_run_checks_regular_cells_python_payloads_and_magic_headers(base, index, bad_source):
    builder.set_source(base["cells"][index], bad_source)
    with pytest.raises((ValueError, SyntaxError)):
        builder.check_notebook(base)


@pytest.mark.parametrize("mode", ["second_guess", "verify_alt", "low"])
def test_actual_inline_client_follow_up_requests_without_network(mode, tmp_path, monkeypatch):
    notebook, _ = builder.build_notebook(builder.Options(follow_up=mode))
    _, files = builder.inline_files(notebook)
    module = ModuleType("c4_inline_client")
    exec(compile(files["scripts/direct_arm.py"], "inline/direct_arm.py", "exec"), module.__dict__)
    challenge_path = tmp_path / "challenges.json"
    challenge_path.write_text(json.dumps({"synthetic": {
        "train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[3]]}, {"input": [[4]]}]
    }}))
    requests = []

    def fake_urlopen(request, **kwargs):
        body = json.loads(request.data)
        requests.append(body)
        grid = [[1]] if len(requests) % 2 else [[2]]
        return io.BytesIO(json.dumps({"choices": [{"message": {
            "content": json.dumps(grid), "reasoning_content": "synthetic rule"
        }, "finish_reason": "stop"}], "usage": {"prompt_tokens": 100, "completion_tokens": 5}}).encode())

    monkeypatch.setattr(module.urllib.request, "urlopen", fake_urlopen)
    argv = ["direct_arm.py", "--challenges", str(challenge_path), "--out", str(tmp_path / "answers"),
            "--model", "synthetic-model", "--attempts", "1", "--concurrency", "1", "--chain-tests",
            "--second-guess", "--effort", "xhigh", "--max-tokens", "4096"]
    if mode != "second_guess":
        argv += ["--follow-up", mode]
    monkeypatch.setattr(sys, "argv", argv)
    module.main()
    assert len(requests) == 4
    for first, follow in zip(requests[::2], requests[1::2]):
        assert first["chat_template_kwargs"] == {"reasoning_effort": "xhigh"}
        assert follow["chat_template_kwargs"] == {"reasoning_effort": "low" if mode == "low" else "xhigh"}
        assert follow["max_tokens"] == 16384
        assert follow["messages"][-2]["reasoning_content"] == "synthetic rule"
        assert follow["messages"][-1]["content"] == (
            builder.VERIFY_ALT_PROMPT if mode == "verify_alt" else module.SECOND_GUESS
        )
    assert requests[2]["messages"][1]["reasoning_content"] == "synthetic rule"
    submission = json.loads((tmp_path / "answers/submission.json").read_text())
    assert submission["synthetic"] == [{"attempt_1": [[1]], "attempt_2": [[2]]}] * 2


def server_scope(notebook, tmp_path, monkeypatch):
    events, receipts, launches = [], {}, []
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"a" * 11)
    (model / "model_mtp.safetensors").write_bytes(b"b" * 7)
    (model / "unused.bin").write_bytes(b"unused")
    path_open = Path.open

    def tracked_open(path, mode="r", *args, **kwargs):
        if path.parent == model and mode == "rb":
            events.append(("read", path.name))
        return path_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", tracked_open)
    monkeypatch.delenv("VLLM_FORCE_ATTN_BACKEND", raising=False)

    def popen(argv, **kwargs):
        events.append(("engine", "start"))
        launches.append((argv, kwargs))
        return SimpleNamespace(pid=1234, poll=lambda: None)

    class Response(io.BytesIO):
        status = 200

    scope = {
        "os": os, "sys": sys, "json": json, "WORK": tmp_path,
        "STATE": {"model": {"weights": {"model.safetensors": {}, "model_mtp.safetensors": {}}}},
        "SETTINGS": builder.literal(notebook, "SETTINGS"), "SERVER_PORT": 8042, "MODEL_ID": "synthetic-model",
        "now": lambda: 100, "remaining": lambda: 10000, "ARCHIVE_RESERVE": 120,
        "prepare_cuda_linker": lambda env: env,
        "write_json": lambda name, value: receipts.update({name: value}),
        "emit_runtime_progress": lambda *args: None,
        "subprocess": SimpleNamespace(Popen=popen, STDOUT=-2, run=lambda *args, **kwargs:
                                      SimpleNamespace(returncode=0, stdout="", stderr="")),
        "urllib": SimpleNamespace(request=SimpleNamespace(urlopen=lambda *args, **kwargs:
                                    Response(json.dumps({"data": [{"id": "synthetic-model"}]}).encode()))),
    }
    exec(functions(runtime_source(notebook), {"start_server", "preload_weight_files"}), scope)
    return scope, model, events, receipts, launches


@pytest.mark.parametrize("batched_tokens", [2048, 4096])
def test_actual_fp8_server_command_and_mtp_environment(batched_tokens, tmp_path, monkeypatch):
    notebook, _ = builder.build_notebook(builder.Options(streams=16, tier=32, fp8_kv=True, batched_tokens=batched_tokens))
    scope, model, _, _, launches = server_scope(notebook, tmp_path, monkeypatch)
    scope["start_server"](model, tmp_path / "site", {}, 1000)
    argv, kwargs = launches[0]
    for flag, value in (("--kv-cache-dtype", "fp8"), ("--attention-backend", "TRITON_ATTN"),
                        ("--kv-offloading-size", "32"), ("--kv-offloading-backend", "native"),
                        ("--max-num-seqs", "16"), ("--max-num-batched-tokens", str(batched_tokens))):
        assert argv.count(flag) == 1
        assert argv[argv.index(flag) + 1] == value
    assert kwargs["env"]["VLLM_FORCE_ATTN_BACKEND"] == "TRITON_ATTN"


def test_preload_reads_only_validated_shards_before_engine_start(tmp_path, monkeypatch):
    notebook, _ = builder.build_notebook(builder.Options(preload_weights=True))
    scope, model, events, receipts, launches = server_scope(notebook, tmp_path, monkeypatch)
    scope["start_server"](model, tmp_path / "site", {}, 1000)
    assert events == [("read", "model.safetensors"), ("read", "model_mtp.safetensors"), ("engine", "start")]
    assert receipts["WEIGHT_PRELOAD.json"] == {
        "bytes": 18, "completed_files": 2, "total_files": 2, "seconds": 0, "complete": True
    }
    assert len(launches) == 1


@pytest.mark.parametrize("budget", ["phase_deadline", "archive_reserve"])
def test_preload_stops_at_deadline_before_engine_launch(budget, tmp_path, monkeypatch):
    notebook, _ = builder.build_notebook(builder.Options(preload_weights=True))
    scope, model, _, receipts, launches = server_scope(notebook, tmp_path, monkeypatch)
    if budget == "archive_reserve":
        scope["remaining"] = lambda: 150
    with pytest.raises(TimeoutError, match="startup budget"):
        scope["start_server"](model, tmp_path / "site", {}, 100 if budget == "phase_deadline" else 1000)
    assert launches == []
    assert receipts["WEIGHT_PRELOAD.json"]["complete"] is False
    assert receipts["WEIGHT_PRELOAD.json"]["bytes"] == 0


def test_combined_options_are_deterministic_and_inline():
    options = builder.Options(streams=16, tier=24.5, fp8_kv=True, follow_up="verify_alt",
                              nvarc_seconds_per_key=180, preload_weights=True, batched_tokens=2048)
    notebook, report = builder.build_notebook(options)
    second, _ = builder.build_notebook(options)
    assert builder.notebook_bytes(notebook) == builder.notebook_bytes(second)
    assert changed(report) == [5, 7, 8, 16, 25, 35]
    _, files = builder.inline_files(notebook)
    assert "VERIFY_ALT =" in files["scripts/direct_arm.py"].decode()
    assert builder.literal(notebook, "SETTINGS")["server_extra_args"] == [
        "--kv-offloading-size", "24.5", "--kv-offloading-backend", "native", "--attention-backend", "TRITON_ATTN"
    ]


@pytest.mark.parametrize("options", [builder.Options(streams=0), builder.Options(streams=-1),
                                     builder.Options(tier=-1), builder.Options(tier=float("inf")),
                                     builder.Options(tier=float("nan")), builder.Options(batched_tokens=0),
                                     builder.Options(nvarc_seconds_per_key=0), builder.Options(follow_up="invalid")])
def test_invalid_options_fail_before_building(options):
    with pytest.raises(ValueError):
        builder.build_notebook(options)


def test_changed_frozen_base_is_rejected(base, tmp_path, monkeypatch):
    path = tmp_path / "base.ipynb"
    path.write_bytes(builder.notebook_bytes(base) + b"\n")
    monkeypatch.setattr(builder, "BASE", path)
    with pytest.raises(ValueError, match="frozen base notebook SHA-256 changed"):
        builder.build_notebook()


def test_builder_reads_only_the_frozen_notebook(monkeypatch):
    read_bytes = Path.read_bytes
    reads = []

    def frozen_only(path):
        reads.append(path)
        assert path == builder.BASE, f"builder tried to read a live source: {path}"
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", frozen_only)
    builder.build_notebook(builder.Options(fp8_kv=True, follow_up="verify_alt", preload_weights=True))
    assert reads == [builder.BASE]


def test_tier_decimal_is_preserved_without_rounding():
    notebook, _ = builder.build_notebook(builder.Options(tier=24.123456789))
    args = builder.literal(notebook, "SETTINGS")["server_extra_args"]
    assert args[args.index("--kv-offloading-size") + 1] == "24.123456789"


@pytest.mark.parametrize("dry_run", [True, False])
def test_cli_reproduces_n16_and_dry_run_writes_nothing(dry_run, tmp_path):
    output = tmp_path / "new_directory/n16.ipynb"
    command = [sys.executable, str(ROOT / "scripts/build_notebook.py"), "--streams", "16", "--tier", "32",
               "--follow-up", "second_guess", "--nvarc-seconds-per-key", "180", "--output", str(output)]
    if dry_run:
        command.append("--dry-run")
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    report = json.loads(result.stdout)
    assert report["sha256"] == GOLDEN_SHA256
    assert report["dry_run"] is dry_run
    if dry_run:
        assert not output.parent.exists()
    else:
        assert output.read_bytes() == GOLDEN.read_bytes()


def test_cli_invalid_options_do_not_write_output(tmp_path):
    output = tmp_path / "invalid.ipynb"
    result = subprocess.run([sys.executable, str(ROOT / "scripts/build_notebook.py"), "--streams", "0",
                             "--output", str(output)], capture_output=True, text=True)
    assert result.returncode == 1
    assert "streams must be a positive integer" in result.stderr
    assert not output.exists()


def test_cli_cannot_overwrite_the_frozen_base():
    result = subprocess.run([sys.executable, str(ROOT / "scripts/build_notebook.py"), "--output", str(builder.BASE)],
                            capture_output=True, text=True)
    assert result.returncode == 1
    assert "output cannot overwrite the frozen base notebook" in result.stderr
    assert hashlib.sha256(builder.BASE.read_bytes()).hexdigest() == builder.BASE_SHA256
