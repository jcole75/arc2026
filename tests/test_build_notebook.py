"""CPU-only regression and launch-contract checks for the parameterized builder."""

import ast
import copy
from dataclasses import replace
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
NVSLOT2_GOLDEN = ROOT / "notebooks/arc2026-nvarc-orig4b-direct-chain-sg-long27b-offload-n16-nvslot2-v030-20261011.ipynb"
NVSLOT2_SHA256 = "2b6873d9715fa02a10c2e257dcc3f327b1a1e0fe90dea3325485d8d143fca3bd"
FP8_GOLDEN = ROOT / "notebooks/arc2026-nvarc-orig4b-direct-chain-sg-long27b-offload-n24-fp8kv-nvslot2-v030-20261011.ipynb"
DIRECT_GOLDEN = ROOT / "notebooks/arc2026-27b-only-direct-chain-sg-n24-fp8kv-tier-v030-20261012.ipynb"
PROMPT_ORDER_GOLDEN = ROOT / "notebooks/arc2026-27b-only-promptorder-n24-fp8kv-tier-v030-20261013.ipynb"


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
    (builder.Options(slot2="follow_up_first"), builder.BASE.name),
    (builder.Options(nvarc_seconds_per_key=180, slot2="follow_up_first"),
     "arc2026-nvarc-orig4b-direct-chain-sg-long27b-v030-20261010.ipynb"),
    (builder.Options(nvarc_seconds_per_key=180, tier=32, slot2="follow_up_first"),
     "arc2026-nvarc-orig4b-direct-chain-sg-long27b-offload-v030-20261010.ipynb"),
    (builder.Options(nvarc_seconds_per_key=180, tier=32, streams=16, slot2="follow_up_first"), GOLDEN.name),
    (builder.Options(nvarc_seconds_per_key=180, tier=32, streams=16, slot2="nvarc_first"), NVSLOT2_GOLDEN.name),
    (builder.Options(nvarc_seconds_per_key=180, tier=32, streams=24, fp8_kv=True, slot2="nvarc_first"),
     FP8_GOLDEN.name),
])
def test_historical_notebooks_reproduced_byte_for_byte(options, filename):
    notebook, report = builder.build_notebook(options)
    expected = (ROOT / "notebooks" / filename).read_bytes()
    assert builder.notebook_bytes(notebook) == expected
    explicit_triton, _ = builder.build_notebook(replace(options, attention="triton"))
    assert builder.notebook_bytes(explicit_triton) == expected
    assert report["sha256"] == hashlib.sha256(expected).hexdigest()
    assert len(report["code_cells_checked"]) == 31
    assert len(report["python_cells_parsed"]) == 29
    assert [row["index"] for row in report["non_python_payloads"]] == [26, 34]
    assert report["runtime_files_verified"] == 8
    assert report["inline_files_verified"] == 11


@pytest.mark.parametrize("task_order,golden", [("smallest", DIRECT_GOLDEN), ("prompt_tokens", PROMPT_ORDER_GOLDEN)])
def test_default_and_explicit_triton_reproduce_tracked_direct_notebooks(task_order, golden):
    options = builder.Options(no_nvarc=True, streams=24, tier=32, fp8_kv=True, task_order=task_order)
    assert options.attention == "triton"
    for candidate in (options, replace(options, attention="triton")):
        notebook, report = builder.build_notebook(candidate)
        assert builder.notebook_bytes(notebook) == golden.read_bytes()
        assert report["options"]["attention"] == "triton"


@pytest.mark.parametrize("no_nvarc", [False, True])
def test_flashinfer_changes_only_attention_and_run_id(no_nvarc):
    options = builder.Options(no_nvarc=no_nvarc, streams=24, tier=32, fp8_kv=True,
                              task_order="prompt_tokens" if no_nvarc else "smallest")
    historical, _ = builder.build_notebook(options)
    notebook, _ = builder.build_notebook(replace(options, attention="flashinfer"))
    report = builder.check_notebook(notebook, historical)
    assert set(report["settings_diff"]) == {"run_id", "server_extra_args", "server_env"}
    assert changed(report) == ([7, 16, 35] if no_nvarc else [7, 35])
    expected = builder.literal(historical, "SETTINGS")
    expected["run_id"] = expected["run_id"].replace("_fp8kv", "_fp8kv_flashinfer", 1)
    expected["server_extra_args"] = ["FLASHINFER" if value == "TRITON_ATTN" else value
                                     for value in expected["server_extra_args"]]
    expected["server_env"] = {}
    assert builder.literal(notebook, "SETTINGS") == expected
    expected_runtime = runtime_source(historical).replace('"attention_backend": "TRITON_ATTN"',
                                                         '"attention_backend": "FLASHINFER"')
    expected_runtime = expected_runtime.replace('    env.update(SETTINGS.get("server_env", {}))\n',
        '    env.update(SETTINGS.get("server_env", {}))\n    env.pop("VLLM_FORCE_ATTN_BACKEND", None)\n')
    assert runtime_source(notebook) == expected_runtime
    for name in ("INLINE_SOURCE_SHA256", "expected_runtime_hashes"):
        assert builder.literal(notebook, name) == builder.literal(historical, name)
    assert builder.inline_files(notebook) == builder.inline_files(historical)
    assert notebook["metadata"] == historical["metadata"]
    if no_nvarc:
        verified = builder.literal(notebook, "expected_direct_settings")
        assert verified["server_env"] == {}
        assert verified["server_extra_args"] == expected["server_extra_args"]


def test_n16_golden_hash_and_exact_settings_diff():
    notebook, report = builder.build_notebook(builder.Options(streams=16, tier=32, nvarc_seconds_per_key=180,
                                                              slot2="follow_up_first"))
    assert len(builder.notebook_bytes(notebook)) == 503471
    assert report["sha256"] == GOLDEN_SHA256
    assert changed(report) == [5, 7, 16]
    assert set(report["settings_diff"]) == {"run_id", "max_num_seqs", "direct_concurrency", "server_extra_args"}
    assert report["primary_settings_verified"]["MAX_SECONDS_PER_KEY"] == 180
    assert report["primary_settings_verified"]["TRAIN_AUG_PERMUTE_N"] == 1
    assert report["primary_settings_verified"]["TRAIN_AUG_COUNT"] == 8
    assert "--- base/SETTINGS" in report["settings_unified_diff"]
    assert "+++ built/SETTINGS" in report["settings_unified_diff"]


def test_n16_nvslot2_changes_only_merge_order_and_run_id_from_historical():
    notebook, report = builder.build_notebook(builder.Options(streams=16, tier=32, nvarc_seconds_per_key=180,
                                                              slot2="nvarc_first"))
    historical = json.loads(GOLDEN.read_bytes())
    assert report["bytes"] == 503869
    assert report["sha256"] == NVSLOT2_SHA256
    assert changed(report) == [5, 7, 16, 35]
    assert [i for i, cell in enumerate(notebook["cells"]) if cell != historical["cells"][i]] == [7, 35]
    before, after = builder.literal(historical, "SETTINGS"), builder.literal(notebook, "SETTINGS")
    assert after == {**before, "run_id": before["run_id"] + "_nvslot2"}
    for name in ("INLINE_SOURCE_SHA256", "expected_runtime_hashes", "expected_primary_settings"):
        assert builder.literal(notebook, name) == builder.literal(historical, name)


def test_nvarc_first_is_the_default():
    notebook, report = builder.build_notebook()
    explicit, _ = builder.build_notebook(builder.Options(slot2="nvarc_first"))
    assert builder.Options().slot2 == report["options"]["slot2"] == "nvarc_first"
    assert builder.notebook_bytes(notebook) == builder.notebook_bytes(explicit)
    assert changed(report) == [7, 35]
    assert builder.literal(notebook, "SETTINGS")["run_id"] == (
        builder.literal(builder.load_base(), "SETTINGS")["run_id"] + "_nvslot2"
    )


@pytest.mark.parametrize("slot2", ["nvarc_first", "follow_up_first"])
@pytest.mark.parametrize("primary_colors,direct_colors,nvarc_first_colors,historical_colors,counts", [
    ((0, 0), (1, 2), (1, 2), (1, 2), (2, 0)),
    ((1, 4), (1, 2), (1, 2), (1, 2), (0, 1)),
    ((3, 4), (1, 2), (1, 3), (1, 2), (0, 2)),
    ((3, 0), (1, 2), (1, 3), (1, 2), (1, 1)),
    ((3, 4), (1, 0), (1, 3), (1, 3), (0, 2)),
    ((1, 4), (1, 0), (1, 4), (1, 4), (0, 0)),
    ((3, 4), (0, 0), (3, 4), (3, 4), (0, 0)),
], ids=["hole", "duplicate", "both_present", "partial_hole", "no_follow_up", "nvarc_second_fallback", "no_direct"])
def test_actual_notebook_slot2_merge_order(slot2, primary_colors, direct_colors, nvarc_first_colors,
                                           historical_colors, counts):
    notebook, _ = builder.build_notebook(builder.Options(slot2=slot2))
    scope = {"json": json, "SETTINGS": builder.literal(notebook, "SETTINGS")}
    exec(functions(runtime_source(notebook), {"_valid_grid", "_valid_submission", "_direct_answers", "_merge_direct"}), scope)

    def row(colors):
        return {"attempt_1": [[colors[0]]], "attempt_2": [[colors[1]]]}

    primary, direct = {"synthetic": [row(primary_colors)]}, {"synthetic": [row(direct_colors)]}
    challenges = {"synthetic": {"test": [{"input": [[5]]}]}}
    targets = [{"task_id": "synthetic", "test_index": 0, "empty_slots": [], "replaceable_slots": []}]
    merged, filled, replaced = scope["_merge_direct"](primary, direct, targets, challenges)
    expected = nvarc_first_colors if slot2 == "nvarc_first" else historical_colors
    assert merged == {"synthetic": [row(expected)]}
    assert (filled, replaced) == counts
    assert primary == {"synthetic": [row(primary_colors)]}
    assert direct == {"synthetic": [row(direct_colors)]}
    assert scope["_valid_submission"](merged, challenges)
    assert all(color in primary_colors + direct_colors for color in expected)


@pytest.mark.parametrize("options,indices", [
    (builder.Options(slot2="follow_up_first"), []),
    (builder.Options(streams=16, slot2="follow_up_first"), [7]),
    (builder.Options(tier=32, slot2="follow_up_first"), [7]),
    (builder.Options(fp8_kv=True, slot2="follow_up_first"), [7, 35]),
    (builder.Options(follow_up="verify_alt", slot2="follow_up_first"), [7, 8, 25, 35]),
    (builder.Options(follow_up="low", slot2="follow_up_first"), [7, 8, 25, 35]),
    (builder.Options(nvarc_seconds_per_key=180, slot2="follow_up_first"), [5, 7, 16]),
    (builder.Options(preload_weights=True, slot2="follow_up_first"), [7, 35]),
    (builder.Options(batched_tokens=2048, slot2="follow_up_first"), [7]),
    (builder.Options(batched_tokens=4096, slot2="follow_up_first"), [7]),
    (builder.Options(slot2="nvarc_first"), [7, 35]),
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
@pytest.mark.parametrize("no_nvarc", [False, True])
def test_actual_fp8_server_command_and_mtp_environment(batched_tokens, no_nvarc, tmp_path, monkeypatch):
    notebook, _ = builder.build_notebook(builder.Options(streams=16, tier=32, fp8_kv=True, batched_tokens=batched_tokens, no_nvarc=no_nvarc))
    scope, model, _, _, launches = server_scope(notebook, tmp_path, monkeypatch)
    scope["start_server"](model, tmp_path / "site", {}, 1000)
    argv, kwargs = launches[0]
    for flag, value in (("--kv-cache-dtype", "fp8"), ("--attention-backend", "TRITON_ATTN"),
                        ("--kv-offloading-size", "32"), ("--kv-offloading-backend", "native"),
                        ("--max-num-seqs", "16"), ("--max-num-batched-tokens", str(batched_tokens))):
        assert argv.count(flag) == 1
        assert argv[argv.index(flag) + 1] == value
    assert kwargs["env"]["VLLM_FORCE_ATTN_BACKEND"] == "TRITON_ATTN"
    assert argv.count("--speculative-config") == 1
    assert json.loads(argv[argv.index("--speculative-config") + 1]) == {
        "method": "mtp", "num_speculative_tokens": scope["SETTINGS"]["mtp_tokens"],
        "attention_backend": "TRITON_ATTN",
    }


@pytest.mark.parametrize("fp8_kv", [True, False])
@pytest.mark.parametrize("no_nvarc", [False, True])
@pytest.mark.parametrize("inherited_backend", [None, "TRITON_ATTN"])
def test_actual_flashinfer_server_command_and_mtp_environment(fp8_kv, no_nvarc, inherited_backend,
                                                             tmp_path, monkeypatch):
    notebook, _ = builder.build_notebook(builder.Options(streams=24, tier=32, fp8_kv=fp8_kv,
        attention="flashinfer", no_nvarc=no_nvarc, task_order="prompt_tokens" if no_nvarc else "smallest"))
    scope, model, _, _, launches = server_scope(notebook, tmp_path, monkeypatch)
    if inherited_backend is not None:
        monkeypatch.setenv("VLLM_FORCE_ATTN_BACKEND", inherited_backend)
    scope["start_server"](model, tmp_path / "site", {}, 1000)
    argv, kwargs = launches[0]
    for flag, value in (("--kv-cache-dtype", "fp8" if fp8_kv else "auto"),
                        ("--attention-backend", "FLASHINFER"), ("--tensor-parallel-size", "4"),
                        ("--max-model-len", "262144"), ("--max-num-seqs", "24"),
                        ("--max-num-batched-tokens", "8192"), ("--kv-cache-memory-bytes", "11811160064"),
                        ("--kv-offloading-size", "32"), ("--kv-offloading-backend", "native")):
        assert argv.count(flag) == 1
        assert argv[argv.index(flag) + 1] == value
    assert "VLLM_FORCE_ATTN_BACKEND" not in kwargs["env"]
    assert scope["SETTINGS"]["server_env"] == {}
    assert argv.count("--speculative-config") == 1
    assert json.loads(argv[argv.index("--speculative-config") + 1]) == {
        "method": "mtp", "num_speculative_tokens": 2, "attention_backend": "FLASHINFER",
    }
    assert json.loads(argv[argv.index("--attention-config") + 1]) == {"use_trtllm_attention": False}
    assert "--disable-custom-all-reduce" in argv
    assert "--enable-prefix-caching" in argv


def test_flashinfer_direct_settings_guard_rejects_changed_backend():
    notebook, _ = builder.build_notebook(builder.Options(no_nvarc=True, fp8_kv=True, attention="flashinfer"))
    scope = {"SETTINGS": builder.literal(notebook, "SETTINGS")}
    exec(builder.source(notebook["cells"][16]), scope)
    args = scope["SETTINGS"]["server_extra_args"]
    args[args.index("--attention-backend") + 1] = "TRITON_ATTN"
    with pytest.raises(RuntimeError, match="settings differ"):
        exec(builder.source(notebook["cells"][16]), scope)


@pytest.mark.parametrize("fp8_kv", [True, False])
@pytest.mark.parametrize("slot2", ["nvarc_first", "follow_up_first"])
def test_mtp_drafter_backend_does_not_depend_on_legacy_environment(fp8_kv, slot2, tmp_path, monkeypatch):
    notebook, _ = builder.build_notebook(builder.Options(fp8_kv=fp8_kv, slot2=slot2))
    scope, model, _, _, launches = server_scope(notebook, tmp_path, monkeypatch)
    scope["SETTINGS"].pop("server_env", None)
    scope["SETTINGS"]["mtp_tokens"] = 6
    scope["start_server"](model, tmp_path / "site", {}, 1000)
    argv, kwargs = launches[0]
    assert "VLLM_FORCE_ATTN_BACKEND" not in kwargs["env"]
    assert argv.count("--speculative-config") == 1
    expected = {"method": "mtp", "num_speculative_tokens": 6}
    if fp8_kv:
        expected["attention_backend"] = "TRITON_ATTN"
    assert json.loads(argv[argv.index("--speculative-config") + 1]) == expected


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


@pytest.mark.parametrize("slot2,suffix", [("nvarc_first", "_nvslot2"), ("follow_up_first", "")])
def test_combined_options_are_deterministic_and_inline(slot2, suffix):
    options = builder.Options(streams=16, tier=24.5, fp8_kv=True, follow_up="verify_alt",
                              nvarc_seconds_per_key=180, preload_weights=True, batched_tokens=2048, slot2=slot2)
    notebook, report = builder.build_notebook(options)
    second, _ = builder.build_notebook(options)
    assert builder.notebook_bytes(notebook) == builder.notebook_bytes(second)
    assert changed(report) == [5, 7, 8, 16, 25, 35]
    _, files = builder.inline_files(notebook)
    assert "VERIFY_ALT =" in files["scripts/direct_arm.py"].decode()
    assert builder.literal(notebook, "SETTINGS")["server_extra_args"] == [
        "--kv-offloading-size", "24.5", "--kv-offloading-backend", "native", "--attention-backend", "TRITON_ATTN"
    ]
    assert builder.literal(notebook, "SETTINGS")["run_id"] == (
        "nvarc_opencode_l4_readable_20260922_orig4b_direct_chain_sg_long27b_offload_tier24p5_n16"
        "_fp8kv_verify_alt_preload_bt2048" + suffix
    )


@pytest.mark.parametrize("options", [builder.Options(streams=0), builder.Options(streams=-1),
                                     builder.Options(tier=-1), builder.Options(tier=float("inf")),
                                     builder.Options(tier=float("nan")), builder.Options(batched_tokens=0),
                                     builder.Options(nvarc_seconds_per_key=0), builder.Options(follow_up="invalid"),
                                     builder.Options(slot2="invalid"), builder.Options(attention="invalid")])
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
@pytest.mark.parametrize("slot2", ["follow_up_first", "nvarc_first", None])
def test_cli_reproduces_n16_and_dry_run_writes_nothing(dry_run, slot2, tmp_path):
    output = tmp_path / "new_directory/n16.ipynb"
    command = [sys.executable, str(ROOT / "scripts/build_notebook.py"), "--streams", "16", "--tier", "32",
               "--follow-up", "second_guess", "--nvarc-seconds-per-key", "180", "--output", str(output)]
    if slot2 is not None:
        command += ["--slot2", slot2]
    if dry_run:
        command.append("--dry-run")
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    report = json.loads(result.stdout)
    expected = GOLDEN if slot2 == "follow_up_first" else NVSLOT2_GOLDEN
    assert report["sha256"] == (GOLDEN_SHA256 if slot2 == "follow_up_first" else NVSLOT2_SHA256)
    assert report["options"]["slot2"] == (slot2 or "nvarc_first")
    assert report["dry_run"] is dry_run
    if dry_run:
        assert not output.parent.exists()
    else:
        assert output.read_bytes() == expected.read_bytes()


@pytest.mark.parametrize("dry_run", [True, False])
def test_cli_flashinfer_build_and_comparison(dry_run, tmp_path):
    output = tmp_path / "new_directory/flashinfer.ipynb"
    command = [sys.executable, str(ROOT / "scripts/build_notebook.py"), "--no-nvarc", "--streams", "24",
               "--tier", "32", "--fp8-kv", "--task-order", "prompt_tokens", "--attention", "flashinfer",
               "--compare", str(PROMPT_ORDER_GOLDEN), "--output", str(output)]
    if dry_run:
        command.append("--dry-run")
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    report = json.loads(result.stdout)
    assert report["dry_run"] is dry_run
    assert report["options"]["attention"] == "flashinfer"
    assert set(report["settings_diff"]) == {"run_id", "server_extra_args", "server_env"}
    assert changed(report) == [7, 16, 35]
    assert report["comparison_sha256"] == hashlib.sha256(PROMPT_ORDER_GOLDEN.read_bytes()).hexdigest()
    if dry_run:
        assert not output.parent.exists()
    else:
        expected, _ = builder.build_notebook(builder.Options(no_nvarc=True, streams=24, tier=32, fp8_kv=True,
                                                            task_order="prompt_tokens", attention="flashinfer"))
        assert output.read_bytes() == builder.notebook_bytes(expected)


@pytest.mark.parametrize("args,error,code", [
    (["--streams", "0"], "streams must be a positive integer", 1),
    (["--slot2", "invalid"], "invalid choice", 2),
    (["--attention", "invalid"], "invalid choice", 2),
])
def test_cli_invalid_options_do_not_write_output(tmp_path, args, error, code):
    output = tmp_path / "invalid.ipynb"
    result = subprocess.run([sys.executable, str(ROOT / "scripts/build_notebook.py"), *args,
                             "--output", str(output)], capture_output=True, text=True)
    assert result.returncode == code
    assert error in result.stderr
    assert not output.exists()


def test_cli_cannot_overwrite_the_frozen_base():
    result = subprocess.run([sys.executable, str(ROOT / "scripts/build_notebook.py"), "--output", str(builder.BASE)],
                            capture_output=True, text=True)
    assert result.returncode == 1
    assert "output cannot overwrite the frozen base notebook" in result.stderr
    assert hashlib.sha256(builder.BASE.read_bytes()).hexdigest() == builder.BASE_SHA256
