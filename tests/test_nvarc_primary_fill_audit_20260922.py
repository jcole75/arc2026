from __future__ import annotations

import ast
import bz2
from collections import defaultdict
from contextlib import nullcontext, redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace
import traceback
from unittest.mock import MagicMock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import create_nvarc93k_primary_fill_hardened_20260922 as builder


@pytest.fixture(scope="module")
def modules():
    return embedded_modules(builder.build_notebook())


@pytest.fixture(scope="module")
def original_modules():
    previous = builder.base.PRIMARY_THEN_FILL
    try:
        builder.base.PRIMARY_THEN_FILL = True
        return embedded_modules(builder.base.build_notebook())
    finally:
        builder.base.PRIMARY_THEN_FILL = previous


def embedded_modules(notebook):
    result = {}
    for cell in notebook["cells"]:
        text = "".join(cell["source"])
        if text.startswith("%%writefile "):
            head, source = text.split("\n", 1)
            result[head.split()[1]] = source
    return result


def load(source, names=None, **bindings):
    # Execute the actual embedded functions without initializing model libraries.
    tree = ast.parse(source)
    nodes = []
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and (names is None or n.name in names):
            nodes.append(n)
        elif names is None and isinstance(n, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in {"selection_algorithms", "selection_algorithms_by_name"}
            for target in n.targets
        ):
            nodes.append(n)
    for node in nodes:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            node.decorator_list = []
    ns = dict(np=np, os=os, bz2=bz2, pickle=pickle, Path=Path, json=json,
              traceback=traceback, **bindings)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "embedded.py", "exec"), ns)
    return ns


def artifact(root, name, samples):
    root.mkdir(parents=True, exist_ok=True)
    with bz2.open(root / name, "wb") as handle:
        pickle.dump(samples, handle)


def sample(value):
    return {"solution": np.array([[value]]), "beam_score": .1, "score_aug": [.2]}


def test_temporary_empty_corrupt_and_invalid_files_are_not_coverage(modules, tmp_path):
    artifact(tmp_path, "empty_0.identity", [])
    artifact(tmp_path, "temporary_0.identity.tmp.42", [sample(7)])
    artifact(tmp_path, "invalid_0.identity", [{"solution": np.array([[15]])}])
    (tmp_path / "broken_0.identity").write_bytes(b"interrupted write")
    artifact(tmp_path, "valid_0.identity", [sample(4)])
    ns = load(modules["arc_decoder.py"])
    decoder = ns["ArcDecoder"](None, 2)
    decoder.load_decoded_results(str(tmp_path))
    assert set(decoder.run_selection_algo("score_kgmon")) == {"valid_0"}


def test_merge_keeps_both_primary_answers_and_fills_only_missing(modules):
    ns = load(modules["make_submission.py"], {"valid_grid", "grid_key", "merge_row"})
    high = {"attempt_1": [[1]], "attempt_2": [[2]]}
    low = {"attempt_1": [[7]], "attempt_2": [[8]]}
    empty = {"attempt_1": [[0]], "attempt_2": [[0]]}
    assert ns["merge_row"](low, high, empty, True) == high
    assert ns["merge_row"](low, empty, empty, False) == low


def merged_artifacts(modules, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    artifact(tmp_path / "lr5e5", "task_0.identity", [sample(1), sample(2)])
    artifact(tmp_path / "lr5e5", "task_1.identity", [])
    artifact(tmp_path / "lr5e5", "task_1.identity.tmp.42", [sample(3)])
    artifact(tmp_path / "lr5e5", "stale_0.identity", [sample(4)])
    artifact(tmp_path / "lr2e5", "task_0.identity", [sample(5), sample(6)])
    artifact(tmp_path / "lr2e5", "task_1.identity", [sample(7), sample(8)])
    challenges = tmp_path / "challenges.json"
    challenges.write_text(json.dumps({"task": {"train": [], "test": [{"input": [[1]]}] * 3}}))
    loader = load(modules["arc_loader.py"], {"ArcDataset"})
    decoder = load(modules["arc_decoder.py"])
    cfg = SimpleNamespace(apply_runtime_environment=lambda: None,
                          challenges_path=lambda: str(challenges), OUTPUT_DIR=str(tmp_path),
                          SUBMISSION_PATH=str(tmp_path / "submission.json"),
                          N_GUESSES=2, SELECTION_ALGORITHM="score_kgmon")
    ns = load(modules["make_submission.py"], CFG=cfg, ARM_DIRS=("lr2e5", "lr5e5"),
              ArcDataset=loader["ArcDataset"], ArcDecoder=decoder["ArcDecoder"])
    ns["main"]()
    return json.loads((tmp_path / "submission.json").read_text()), json.loads((tmp_path / "dual_lr_merge_receipt.json").read_text())


def test_end_to_end_committed_coverage_and_fallback_receipt(modules, tmp_path, monkeypatch):
    submission, receipt = merged_artifacts(modules, tmp_path, monkeypatch)
    assert submission["task"] == [
        {"attempt_1": [[1]], "attempt_2": [[2]]},
        {"attempt_1": [[7]], "attempt_2": [[8]]},
        {"attempt_1": [[0]], "attempt_2": [[0]]},
    ]
    assert receipt["candidate_output_count"] == 2
    assert receipt["primary_output_count"] == receipt["fallback_output_count"] == 1
    assert receipt["placeholder_output_count"] == 1


def test_original_temporary_artifact_replaces_valid_fallback(original_modules, tmp_path, monkeypatch):
    submission, _ = merged_artifacts(original_modules, tmp_path, monkeypatch)
    assert submission["task"][1] == {"attempt_1": [[3]], "attempt_2": [[0]]}


def test_merge_failure_does_not_destroy_last_submission(modules, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    published = tmp_path / "submission.json"
    published.write_text('{"task":[{"attempt_1":[[7]],"attempt_2":[[8]]}]}')
    before = published.read_bytes()
    ns = load(modules["make_submission.py"], {"main"},
              CFG=SimpleNamespace(apply_runtime_environment=lambda: None,
                                  challenges_path=lambda: "missing.json",
                                  SUBMISSION_PATH=str(published)),
              ArcDataset=SimpleNamespace(from_file=MagicMock(side_effect=OSError("transient read failure"))))
    with pytest.raises(OSError):
        ns["main"]()
    assert published.read_bytes() == before


def test_scheduler_uses_valid_rows_and_skips_fill_after_global_deadline(modules, tmp_path, monkeypatch):
    decoder_ns = load(modules["arc_decoder.py"])
    monkeypatch.setitem(sys.modules, "arc_decoder", SimpleNamespace(ArcDecoder=decoder_ns["ArcDecoder"]))
    primary = tmp_path / "lr5e5"
    artifact(primary, "complete_0.identity", [sample(1)])
    artifact(primary, "empty_0.identity", [])
    artifact(primary, "temporary_0.identity.tmp.42", [sample(2)])
    tasks = {key: {"test": [{"input": [[1]]}]} for key in ("complete", "empty", "temporary", "absent")}
    challenges = tmp_path / "challenges.json"
    challenges.write_text(json.dumps(tasks))
    clock = SimpleNamespace(now=0)
    calls = []
    class Queue:
        def __init__(self): self.items = []
        def put(self, item): self.items.append(item)
    def spawn(_worker, args, **kwargs):
        calls.append((args[2], args[0].items))
    cfg = SimpleNamespace(apply_runtime_environment=lambda: None, OUTPUT_DIR=str(tmp_path),
                          TTT_GROUP_SIZE=1, INFERENCE_GROUP_SIZE=1, NUM_GPUS=4,
                          MIN_SECONDS_TO_START_GROUP=120, augmentation_summary=lambda: "",
                          challenges_path=lambda: str(challenges))
    ns = load(modules["starter.py"], {"main", "chunked"}, CFG=cfg,
              mp=SimpleNamespace(Manager=lambda: SimpleNamespace(Queue=Queue), spawn=spawn),
              time=SimpleNamespace(time=lambda: clock.now))
    ns.update(keys_to_run=lambda: list(tasks), clear_worker_flags=lambda _: None, local_worker=object())
    ns["main"](1000)
    assert calls[1][0] == "lr2e5"
    assert [x for x in calls[1][1] if x] == [("empty",), ("temporary",), ("absent",)]
    calls.clear()
    def consuming_spawn(_worker, args, **kwargs):
        spawn(_worker, args, **kwargs)
        clock.now = 900  # Explicitly demonstrate the unchanged budget limitation.
    ns["mp"].spawn = consuming_spawn
    ns["main"](1000)
    assert [c[0] for c in calls] == ["lr5e5"]


def test_rescoring_stops_at_the_next_batch_boundary(modules):
    clock = SimpleNamespace(now=0)
    batches = []
    def calc(q, a, tokenizer, model):
        batches.append(q)
        clock.now += 4
        return [1.] * len(q)
    ns = load(modules["arc_solver.py"], {"calc_scores_batched"},
              time=SimpleNamespace(time=lambda: clock.now), calc_scores=calc)
    values = ns["calc_scores_batched"](list(range(8)), list(range(8)), None, None, 2, end_time=5)
    assert len(batches) == 2 and len(values) == 4


def run_group(source, output_dir):
    dataset = MagicMock()
    dataset.change_keys.return_value = dataset
    dataset.augment_count.return_value = dataset
    dataset.cut_to_len.return_value = dataset
    dataset.split_multi_replies.return_value = dataset
    dataset.keys = ["task"]
    dataset.as_list.return_value = []
    dataset.get.return_value = {"input": "prompt"}
    dataset.invert_mod.side_effect = lambda array, *_a, **_kw: array
    model = MagicMock()
    model.return_value = {"loss": MagicMock()}
    trainer = MagicMock()
    labels = MagicMock()
    labels.__ne__.return_value = MagicMock()
    trainer.get_train_dataloader.return_value = [{"labels": labels}]
    trainer.accelerator.unwrap_model.return_value = model
    torch = SimpleNamespace(no_grad=nullcontext, inference_mode=nullcontext,
                            cuda=SimpleNamespace(reset_peak_memory_stats=lambda: None,
                                                 max_memory_allocated=lambda: 0, empty_cache=lambda: None))
    cfg = SimpleNamespace(group_timeout_seconds=lambda _: 1320, MIN_SECONDS_TO_START_GROUP=120,
                          TRAIN_AUG_EXACT_COUNT=None, TRAIN_AUG_PERMUTE_N=4, TRAIN_AUG_SHUFFLE_KEYS=True,
                          TRAIN_AUG_SEED=1, MAX_SEQ_LENGTH=8192, INFERENCE_AUG_EXACT_COUNT=None,
                          INFERENCE_AUG_PERMUTE_N=2, INFERENCE_AUG_SEED=2, KGMON_RESCORING_MODE="both",
                          OUTPUT_DIR=str(output_dir))
    deadlines = []
    ns = load(source, {"process_group", "inference_rows", "flush_decoded", "materialize_decoded_entries", "score_aug_for_grid", "safe_write_pickle_bz2"},
              defaultdict=defaultdict, time=SimpleNamespace(time=lambda: 100), CFG=cfg, torch=torch,
              gc=SimpleNamespace(collect=lambda: None), io=io, redirect_stdout=redirect_stdout,
              redirect_stderr=redirect_stderr, clone_state_dict=lambda x: x,
              set_peft_model_state_dict=lambda *a, **kw: None,
              FastLanguageModel=SimpleNamespace(for_training=lambda x: x, for_inference=lambda x: x),
              Dataset=SimpleNamespace(from_list=lambda x: x), UnslothFixedTrainer=lambda **kw: trainer,
              UnslothTrainingArguments=lambda **kw: kw, make_train_args=lambda: {},
              TimeoutCallback=lambda deadline: deadlines.append(("training", deadline)))
    ns["build_inference_batches"] = lambda ds: [["task_0.identity"]]
    def dfs(*args):
        deadlines.append(("decoding", args[-1]))
        return [(0, [(0.1, [7]), (0.2, [8])])]
    ns["inference_turbo_dfs"] = dfs
    def rescore(**kwargs):
        deadlines.append(("rescoring", kwargs.get("end_time")))
        path = output_dir / "task_0.identity"
        # Both candidates must already survive the very first rescore failure.
        if path.exists():
            with bz2.open(path, "rb") as handle:
                assert len(pickle.load(handle)) == 2
        raise RuntimeError("injected rescore OOM")
    ns["compute_model_aug_scores"] = rescore
    ns["process_group"](0, ["task"], dataset, model,
                         SimpleNamespace(encode=lambda _: [1]), {}, None,
                         SimpleNamespace(convert_tokens_to_array=lambda x: np.array([x])), 10, 1., 9999)
    return deadlines


def test_all_decoded_candidates_survive_rescore_errors_and_task_deadline_is_propagated(modules, tmp_path):
    deadlines = run_group(modules["arc_solver.py"], tmp_path)
    with bz2.open(tmp_path / "task_0.identity", "rb") as handle:
        outputs = pickle.load(handle)
    assert [g["solution"].tolist() for g in outputs] == [[[7]], [[8]]]
    assert deadlines and all(value == 1420 for _, value in deadlines)


def test_original_loses_new_candidates_on_rescore_failure(original_modules, tmp_path):
    with pytest.raises(RuntimeError, match="injected rescore OOM"):
        run_group(original_modules["arc_solver.py"], tmp_path)
    assert not (tmp_path / "task_0.identity").exists()


def test_settings_and_hidden_dataset_branch_are_unchanged(modules, monkeypatch):
    ns = {}
    exec(modules["settings.py"].replace("import runtime_compat", ""), ns)
    assert (ns["TRAIN_AUG_PERMUTE_N"], ns["INFERENCE_AUG_PERMUTE_N"], ns["RESCORE_AUG_PERMUTE_N"]) == (4, 2, 1)
    assert ns["MAX_SECONDS_PER_KEY"] == 1320
    monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "1")
    assert ns["challenges_path"]() == ns["TEST_CHALLENGES_PATH"]
    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN")
    assert ns["challenges_path"]() == ns["EVALUATION_CHALLENGES_PATH"]


def test_public_budget_includes_setup_and_does_not_shorten_hidden_run(modules, monkeypatch):
    ns = {}
    exec(modules["settings.py"].replace("import runtime_compat", ""), ns)
    ns["time"] = SimpleNamespace(time=lambda: 1100)
    monkeypatch.setenv("NVARC_PUBLIC_START_UNIX", "1000")
    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    assert ns["compute_end_time"]() == 1000 + 1800 - 120
    monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "1")
    assert ns["compute_end_time"]() == 1100 + 12 * 3600 - 600


def test_attention_original_bug_and_actual_default_decode_path(modules, original_modules):
    import torch
    torch.set_num_threads(1)
    old = load(original_modules["arc_solver.py"], {"_fallback_flash_attn_func"},
               torch=torch, _F=torch.nn.functional)["_fallback_flash_attn_func"]
    fixed = load(modules["arc_solver.py"], {"_fallback_flash_attn_func"},
                 torch=torch, _F=torch.nn.functional)["_fallback_flash_attn_func"]
    q = torch.ones(1, 1, 2, 2)
    k = torch.ones(1, 4, 1, 2)
    v = torch.tensor([0., 2., 4., 6.]).reshape(1, 4, 1, 1).expand_as(k)
    assert torch.equal(old(q, k, v, causal=True), torch.zeros_like(q))
    assert torch.equal(fixed(q, k, v, causal=True), torch.full_like(q, 3.))
    # The checked Qwen3 cached caller omits causal. That path was already correct.
    assert torch.equal(old(q, k, v), torch.full_like(q, 3.))
    assert torch.equal(fixed(q, k, v), old(q, k, v))
    assert torch.equal(fixed(q, k, v, causal=True, window_size=(1, 0)), torch.full_like(q, 5.))


def test_attention_chunked_decode_and_square_future_isolation(modules):
    import torch
    torch.set_num_threads(1)
    fixed = load(modules["arc_solver.py"], {"_fallback_flash_attn_func"},
                 torch=torch, _F=torch.nn.functional)["_fallback_flash_attn_func"]
    q = torch.ones(1, 2, 1, 2)
    k = torch.ones(1, 5, 1, 2)
    v = torch.tensor([0., 2., 4., 6., 8.]).reshape(1, 5, 1, 1).expand_as(k)
    expected = torch.tensor([3., 4.]).reshape(1, 2, 1, 1).expand_as(q)
    assert torch.allclose(fixed(q, k, v, causal=True), expected)
    # Changing a future value must not change earlier square-prefill outputs,
    # including the no-flag convention used by the old dual-LR helper.
    q = k = torch.ones(1, 4, 1, 2)
    v = torch.tensor([0., 2., 4., 6.]).reshape(1, 4, 1, 1).expand_as(k).clone()
    baseline = fixed(q, k, v)
    v[:, -1] = 1000.
    altered = fixed(q, k, v)
    assert torch.equal(baseline[:, :-1], altered[:, :-1])
    assert not torch.equal(baseline[:, -1], altered[:, -1])
