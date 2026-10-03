from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import run_nvarc_opencode_fallback as runner  # noqa: E402


def test_passive_candidate_is_published_while_task_is_still_running(monkeypatch, tmp_path):
    source = b'def transform(grid): return grid\n'
    source_sha = hashlib.sha256(source).hexdigest()
    challenges = {
        'aaaaaaaa': {'train': [{'input': [[1]], 'output': [[1]]}],
                     'test': [{'input': [[2]]}]},
        'bbbbbbbb': {'train': [{'input': [[1]], 'output': [[1]]}],
                     'test': [{'input': [[3]]}]},
    }
    baseline = {task_id: [{'attempt_1': [[0]], 'attempt_2': [[0]]}]
                for task_id in challenges}
    challenges_path, baseline_path = tmp_path/'challenges.json', tmp_path/'baseline.json'
    output_path, records_path = tmp_path/'submission.json', tmp_path/'records.json'
    challenges_path.write_text(json.dumps(challenges))
    baseline_path.write_text(json.dumps(baseline))
    seen_while_running = []

    def fake_evaluate(task_id, _task, query_specs, *, args):
        if task_id == 'aaaaaaaa':
            now = time.time()
            args._completed_candidate_sink(source, {
                'source_sha256': source_sha, 'message_id': 'msg-a',
                'session_id': 'ses-a', 'part_id': 'part-a', 'fence_index': 0,
                'boundary_kind': 'completed_message',
                'lifecycle_evidence': 'completed_message_in_live_stage',
                'message_completed_unix': now-0.01, 'observed_unix': now,
            })
            time.sleep(0.7)
            seen_while_running.append(
                output_path.is_file() and
                json.loads(output_path.read_text())['aaaaaaaa'][0]['attempt_1'] == [[2]]
            )
        return [{'task_id': task_id, 'test_index': int(spec['test_index']),
                 'attempt_1': None, 'attempt_2': None, 'seconds': 0.01,
                 'error': None,
                 'audit': {'protocol_clean': True, 'task_grouped': True,
                           'shared_solver_across_test_inputs': True}}
                for spec in query_specs]

    monkeypatch.setattr(runner.protocol, 'evaluate_code_only_task', fake_evaluate)
    monkeypatch.setattr(sys, 'argv', [
        'run_nvarc_opencode_fallback.py', '--challenges', str(challenges_path),
        '--nvarc-submission', str(baseline_path), '--output', str(output_path),
        '--records-output', str(records_path), '--scratch-root', str(tmp_path/'scratch'),
        '--base-url', 'http://unused', '--concurrency', '1', '--single-code-only',
        '--airv-mode', 'single', '--prompt-only-test-inputs', '--opencode-sandbox',
        '--sandbox-network-mode', 'isolated', '--passive-candidate-prompt',
        '--passive-candidate-cutoff-unix', str(time.time()+10),
        '--passive-candidate-workers', '1', '--passive-candidate-max-events', '10',
        '--passive-candidate-verifier-timeout', '5',
    ])
    assert runner.main() == 0
    assert seen_while_running == [True]
    assert json.loads(output_path.read_text())['aaaaaaaa'][0]['attempt_1'] == [[2]]
    checkpoint = json.loads(records_path.read_text())
    assert len(checkpoint['passive_candidates']) == 1
    assert checkpoint['merge_stats']['passive_candidates']['eligible_events'] == 1
    assert {row['task_id'] for row in checkpoint['records']} == {'aaaaaaaa', 'bbbbbbbb'}


def test_publish_progress_journals_submission_before_records_checkpoint(monkeypatch, tmp_path):
    writes = []

    def capture(path, payload):
        writes.append((Path(path), json.loads(json.dumps(payload))))
        return Path(path)

    monkeypatch.setattr(runner, "atomic_write_json", capture)
    challenges = {"t": {"train": [], "test": [{"input": [[1]]}]}}
    nvarc = {"t": [{"attempt_1": [[2]], "attempt_2": [[0]]}]}
    slots = runner.classify_nvarc_slots(
        nvarc,
        challenges,
        preserve_all_valid_candidates=True,
    )
    metadata = {}
    output_path = tmp_path / "submission.json"
    records_path = tmp_path / "records.json"

    runner.publish_progress(
        records=[],
        nvarc_submission=nvarc,
        challenges=challenges,
        slot_report=slots,
        output_path=output_path,
        records_path=records_path,
        metadata=metadata,
        require_clean_protocol=True,
    )

    pending_path = runner._checkpoint_journal_path(records_path)
    assert [path for path, _payload in writes] == [
        pending_path,
        output_path,
        records_path,
    ]
    assert writes[0][1]["submission_sha256"] == runner._canonical_sha256(nvarc)
    assert writes[1][1] == nvarc
    checkpoint = writes[2][1]["metadata"]
    assert checkpoint["checkpoint_sequence"] == 1
    assert checkpoint["last_checkpoint_record_count"] == 0
    assert checkpoint["last_checkpoint_submission_sha256"] == runner._canonical_sha256(nvarc)


def test_recover_pending_checkpoint_promotes_records_after_output_first_crash(
    monkeypatch, tmp_path
):
    challenges = {"t": {"train": [], "test": [{"input": [[1]]}]}}
    nvarc = {"t": [{"attempt_1": [[0]], "attempt_2": [[0]]}]}
    slots = runner.classify_nvarc_slots(
        nvarc,
        challenges,
        preserve_all_valid_candidates=True,
    )
    records = [
        {
            "task_id": "t",
            "test_index": 0,
            "attempt_1": [[2]],
            "attempt_2": [[3]],
            "ranked_candidates": [
                {"grid": [[2]], "source": "final_code"},
                {"grid": [[3]], "source": "frozen_precommit"},
            ],
            "audit": {
                "protocol_clean": True,
                "task_grouped": True,
                "shared_solver_across_test_inputs": True,
            },
        }
    ]
    output_path = tmp_path / "submission.json"
    records_path = tmp_path / "records.json"
    real_atomic_write = runner.atomic_write_json

    def crash_before_records(path, payload):
        if Path(path) == records_path:
            raise RuntimeError("simulated crash after submission replace")
        return real_atomic_write(path, payload)

    monkeypatch.setattr(runner, "atomic_write_json", crash_before_records)
    with pytest.raises(RuntimeError, match="simulated crash"):
        runner.publish_progress(
            records=records,
            nvarc_submission=nvarc,
            challenges=challenges,
            slot_report=slots,
            output_path=output_path,
            records_path=records_path,
            metadata={"resume_manifest": {"test": True}},
            require_clean_protocol=True,
        )

    pending_path = runner._checkpoint_journal_path(records_path)
    assert pending_path.is_file()
    assert not records_path.exists()
    output_before_resume = output_path.read_bytes()

    monkeypatch.setattr(runner, "atomic_write_json", real_atomic_write)
    assert runner.recover_pending_checkpoint(
        output_path=output_path,
        records_path=records_path,
    )
    assert output_path.read_bytes() == output_before_resume
    assert json.loads(records_path.read_text())["records"] == records
    assert not pending_path.exists()


def test_recover_pending_checkpoint_discards_journal_before_output_replace(tmp_path):
    output_path = tmp_path / "submission.json"
    records_path = tmp_path / "records.json"
    old_records = {"records": [{"task_id": "old"}]}
    runner.atomic_write_json(output_path, {"t": [{"attempt_1": [[1]]}]})
    runner.atomic_write_json(records_path, old_records)
    runner.atomic_write_json(
        runner._checkpoint_journal_path(records_path),
        {
            "format_version": 1,
            "protocol": "nvarc-opencode-checkpoint-journal-v1",
            "submission_sha256": runner._canonical_sha256(
                {"t": [{"attempt_1": [[2]]}]}
            ),
            "records_payload": {"records": [{"task_id": "new"}]},
        },
    )

    assert not runner.recover_pending_checkpoint(
        output_path=output_path,
        records_path=records_path,
    )
    assert json.loads(records_path.read_text()) == old_records
    assert not runner._checkpoint_journal_path(records_path).exists()


def test_fallback_cli_defaults_opencode_variant_to_xhigh(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_nvarc_opencode_fallback.py",
            "--challenges",
            str(tmp_path / "challenges.json"),
            "--nvarc-submission",
            str(tmp_path / "nvarc.json"),
            "--output",
            str(tmp_path / "submission.json"),
            "--scratch-root",
            str(tmp_path / "scratch"),
        ],
    )

    args = runner.parse_args()
    assert args.opencode_variant == "xhigh"
    assert args.precommit_unrestricted_reasoning is False
    assert args.precommit_format_repair is True
    assert args.job_order == "challenge"
    assert args.task_panel_manifest is None
    assert args.task_panel is None
    assert args.wikiskill_process_addendum_file is None
    assert args.post_code_second_candidate is False
    assert args.native_compaction_continue is False


def test_fallback_resume_manifest_records_native_compaction_identity(tmp_path):
    args = SimpleNamespace(
        model_id="model-a",
        opencode_variant="xhigh",
        progressive_repair_opencode_variant=None,
        airv_mode="single",
        context_size=65536,
        output_limit=32768,
        stage_timeout=1800,
        max_agent_steps=0,
        max_unmodified_solver_steps=0,
        recovery_timeout=600,
        final_candidate_timeout=600,
        direct_output_limit=16384,
        direct_candidate_output_limit=12288,
        final_candidate_reasoning_budget=2048,
        precommit_unrestricted_reasoning=False,
        precommit_format_repair=True,
        solver_tool_first=False,
        stop_on_training_pass=False,
        single_code_only=True,
        code_only_phase2_prompt=False,
        post_code_second_candidate=False,
        prompt_only_test_inputs=True,
        solver_use_precommit_reasoning=False,
        opencode_sandbox=True,
        sandbox_network_mode="isolated",
        native_compaction_continue=True,
        proot_allow_bash=False,
        opencode_bin=tmp_path / "opencode",
        bwrap_bin=tmp_path / "bwrap",
        proot_bin=tmp_path / "proot",
        proot_lib_dir=tmp_path / "lib",
        sandbox_python_bin=tmp_path / "python",
        sandbox_python_prefix=tmp_path / "prefix",
    )
    manifest = runner._resume_manifest(
        args,
        challenges={"t": {"train": [], "test": [{"input": [[1]], "output": [[2]]}]}},
        nvarc_submission={"t": [{"attempt_1": [[0]], "attempt_2": [[0]]}]},
        slot_report={"t": [{"empty": ["attempt_1", "attempt_2"]}]},
        selected_jobs=[],
    )

    settings = manifest["settings"]
    assert settings["native_compaction_continue"] is True
    assert len(settings["native_compaction_continue_plugin_sha256"]) == 64


def test_fallback_cli_accepts_terminal_artifact_recovery_only_for_unbounded_single_code(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_nvarc_opencode_fallback.py",
            "--challenges",
            str(tmp_path / "challenges.json"),
            "--nvarc-submission",
            str(tmp_path / "nvarc.json"),
            "--output",
            str(tmp_path / "submission.json"),
            "--scratch-root",
            str(tmp_path / "scratch"),
            "--single-code-only",
            "--no-task-timeout",
            "--terminal-artifact-recovery",
        ],
    )

    args = runner.parse_args()
    assert args.single_code_only is True
    assert args.no_task_timeout is True
    assert args.terminal_artifact_recovery is True
    args.stage_timeout = float("inf")
    args.deadline_seconds = 0
    settings = runner.protocol._terminal_artifact_recovery_settings(args)
    assert settings["terminal_artifact_recovery_timeout"] == "unbounded"
    assert settings["terminal_artifact_recovery_max_agent_steps"] == 0


def test_visible_sjf_orders_within_priority_without_test_labels():
    challenges = {
        "large": {
            "train": [{"input": [[1, 1]], "output": [[2, 2]]}],
            "test": [{"input": [[3, 3]], "output": [[9, 9]]}],
        },
        "small": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[3]], "output": [[8]]}],
        },
        "one_slot": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[3]], "output": [[7]]}],
        },
    }
    jobs = [
        {"task_id": "large", "priority": 0, "task_order": 0},
        {"task_id": "one_slot", "priority": 1, "task_order": 1},
        {"task_id": "small", "priority": 0, "task_order": 2},
    ]

    ordered = runner.order_jobs(jobs, challenges, policy="visible-sjf")
    assert [job["task_id"] for job in ordered] == ["small", "large", "one_slot"]

    changed_hidden = {
        task_id: {
            **task,
            "test": [
                {
                    **task["test"][0],
                    "output": [[0] * 100 for _ in range(100)],
                }
            ],
        }
        for task_id, task in challenges.items()
    }
    assert runner.order_jobs(jobs, changed_hidden, policy="visible-sjf") == ordered


def test_multi_test_first_orders_by_visible_test_count_without_test_labels():
    challenges = {
        "one": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[3]], "output": [[9] * 30]}],
        },
        "three": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[3]]}, {"input": [[4]]}, {"input": [[5]]}],
        },
        "two": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[3]]}, {"input": [[4]], "output": [[8] * 40]}],
        },
        "also_two": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[3]]}, {"input": [[4]]}],
        },
    }
    jobs = [
        {"task_id": "one", "priority": 1, "task_order": 0},
        {"task_id": "two", "priority": 1, "task_order": 1},
        {"task_id": "three", "priority": 1, "task_order": 2},
        {"task_id": "also_two", "priority": 0, "task_order": 3},
    ]
    ordered = runner.order_jobs(jobs, challenges, policy="multi-test-first")
    assert [job["task_id"] for job in ordered] == ["also_two", "three", "two", "one"]
    bloated = {
        task_id: {
            **task,
            "test": [
                {**pair, "output": [[0] * 80 for _ in range(80)]}
                for pair in task["test"]
            ],
        }
        for task_id, task in challenges.items()
    }
    assert runner.order_jobs(jobs, bloated, policy="multi-test-first") == ordered


def test_explicit_order_uses_frozen_permutation_and_filters_ineligible_jobs():
    jobs = [{"task_id": "a"}, {"task_id": "c"}]
    ordered = runner.order_jobs(
        jobs,
        {},
        policy="explicit",
        explicit_task_ids=["c", "b", "a"],
    )
    assert [job["task_id"] for job in ordered] == ["c", "a"]
    with pytest.raises(ValueError, match="omits eligible"):
        runner.order_jobs(jobs, {}, policy="explicit", explicit_task_ids=["a"])
    with pytest.raises(ValueError, match="duplicate"):
        runner.order_jobs(jobs, {}, policy="explicit", explicit_task_ids=["a", "a", "c"])


def test_explicit_order_manifest_is_hash_bound_and_label_free(tmp_path):
    challenges = tmp_path / "challenges.json"
    challenges.write_text(json.dumps({"a": {"test": [{"input": [[0]]}]}}))
    digest = hashlib.sha256(challenges.read_bytes()).hexdigest()
    manifest = tmp_path / "order.json"
    payload = {
        "schema": "opencode-label-free-explicit-job-order-v1",
        "challenges_sha256": digest,
        "task_ids": ["a"],
        "order_seed": 7,
        "order_role": "random",
        "query_outputs_read": False,
        "scores_read": False,
        "outcomes_read": False,
    }
    manifest.write_text(json.dumps(payload))
    task_ids, receipt = runner.load_explicit_job_order(manifest, challenges)
    assert task_ids == ["a"]
    assert receipt["order_seed"] == 7
    assert receipt["query_outputs_read"] is False
    payload["scores_read"] = True
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="scores_read"):
        runner.load_explicit_job_order(manifest, challenges)

    payload["scores_read"] = False
    payload["task_ids"] = ["unknown"]
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="unknown task IDs"):
        runner.load_explicit_job_order(manifest, challenges)


def test_task_panel_manifest_pins_challenges_and_selected_ids(tmp_path):
    challenges = {
        "a": {"train": [], "test": [{"input": [[1]]}]},
        "b": {"train": [], "test": [{"input": [[2]]}]},
    }
    challenges_path = tmp_path / "challenges.json"
    challenges_path.write_text(json.dumps(challenges))
    manifest_path = tmp_path / "panel.json"
    manifest = {
        "format_version": 1,
        "protocol": "arc2-label-free-paired-panels-v1",
        "source": {
            "sha256": hashlib.sha256(challenges_path.read_bytes()).hexdigest(),
            "task_count": 2,
        },
        "dev_task_ids": ["a"],
        "confirm_task_ids": ["b"],
    }
    manifest_path.write_text(json.dumps(manifest))

    task_ids, provenance = runner.load_task_panel(
        manifest_path,
        panel="dev",
        challenges_path=challenges_path,
        challenges=challenges,
    )

    assert task_ids == ["a"]
    assert provenance["panel"] == "dev"
    assert provenance["task_ids"] == ["a"]
    assert provenance["challenge_sha256"] == manifest["source"]["sha256"]
    assert len(provenance["manifest_sha256"]) == 64

    challenges_path.write_text(json.dumps({**challenges, "c": challenges["a"]}))
    with pytest.raises(SystemExit, match="challenge SHA-256 mismatch"):
        runner.load_task_panel(
            manifest_path,
            panel="dev",
            challenges_path=challenges_path,
            challenges={**challenges, "c": challenges["a"]},
        )


def test_vast_sjf_smoke2_panel_is_accepted_and_pins_smallest_tasks():
    challenges_path = (
        ROOT
        / "dist/kaggle-datasets/arc2-holdout30-drm-test"
        / "arc-agi-2_evaluation_holdout30_challenges.json"
    )
    manifest_path = (
        ROOT
        / "docs/experiments"
        / "qwen38_q4_sjf_codeonly_smoke2_vast_panel_20260903.json"
    )
    challenges = json.loads(challenges_path.read_text())

    task_ids, provenance = runner.load_task_panel(
        manifest_path,
        panel="dev",
        challenges_path=challenges_path,
        challenges=challenges,
    )

    assert task_ids == ["78332cb0", "d35bdbdc"]
    assert provenance["protocol"] == "arc-label-free-fixed-panels-v1"
    assert provenance["task_ids"] == task_ids


def test_worker_budget_is_clamped_to_remaining_scheduler_window(monkeypatch):
    args = SimpleNamespace(
        stage_timeout=1200.0,
        no_write_rescue_timeout=600.0,
        stop_at_unix=2000.0,
    )
    monkeypatch.setattr(runner.time, "time", lambda: 1000.0)

    bounded = runner._bounded_worker_args(args, "http://model")

    assert bounded.base_url == "http://model"
    assert bounded.stage_timeout == 742.5
    assert bounded.no_write_rescue_timeout == 247.5
    assert bounded.scheduler_deadline_clamped is True
    assert args.stage_timeout == 1200.0
    assert args.no_write_rescue_timeout == 600.0


def test_worker_budget_preserves_full_stage_and_rescue_when_they_fit(monkeypatch):
    args = SimpleNamespace(
        stage_timeout=1200.0,
        no_write_rescue_timeout=600.0,
        stop_at_unix=4000.0,
    )
    monkeypatch.setattr(runner.time, "time", lambda: 1000.0)

    bounded = runner._bounded_worker_args(args, "http://model")

    assert bounded.stage_timeout == 1200.0
    assert bounded.no_write_rescue_timeout == 600.0
    assert bounded.scheduler_deadline_clamped is False


def test_adaptive_airv_runs_two_label_free_whole_task_views_and_inverts(
    tmp_path, monkeypatch
):
    task = {
        "train": [{"input": [[1, 2]], "output": [[2, 1]]}],
        "test": [{"input": [[3, 4]], "output": [[9, 9]]}],
    }
    job = {
        "task_id": "t",
        "queries": [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}],
        "priority": 0,
    }
    seen_tasks = []
    seen_scratch = []

    def fake_code_only(task_id, transformed, query_specs, *, args):
        assert task_id == "t"
        assert query_specs == job["queries"]
        assert "output" not in transformed["test"][0]
        seen_tasks.append(transformed)
        seen_scratch.append(args.scratch_root)
        prediction = [[7, 8]] if transformed["test"][0]["input"] == [[3, 4]] else [[7], [8]]
        return [{
            "task_id": "t",
            "test_index": 0,
            "attempt_1": prediction,
            "attempt_2": None,
            "attempt_1_source": "final_code",
            "training_ok_final": True,
            "seconds": 1,
            "solver_source_final": "def transform(grid): return grid",
            "stages": [],
            "tool_trace": [],
            "audit": {
                "protocol_clean": True,
                "task_grouped": True,
                "shared_solver_across_test_inputs": True,
            },
        }]

    monkeypatch.setattr(runner.protocol, "evaluate_code_only_task", fake_code_only)
    args = SimpleNamespace(
        airv_mode="adaptive2",
        scratch_root=tmp_path,
        stop_at_unix=float("inf"),
    )
    records = runner._evaluate_job(job, {"t": task}, args, "http://model")
    assert len(seen_tasks) == 2
    assert seen_scratch == [
        tmp_path / "airv_views" / "t" / "identity",
        tmp_path / "airv_views" / "t" / "rot90",
    ]
    assert records[0]["attempt_1"] == [[7, 8]]
    assert records[0]["attempt_2"] is None
    assert records[0]["airv_ranked_candidates"][0]["votes"] == 2
    assert records[0]["nvarc_empty_slots"] == ["attempt_1", "attempt_2"]


def test_adaptive_two_pass_worker_keeps_one_atomic_task_and_endpoint(
    tmp_path, monkeypatch
):
    task = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[3]]}],
    }
    job = {
        "task_id": "t",
        "queries": [{"test_index": 0, "empty_slots": ["attempt_1"]}],
        "priority": 1,
    }
    captured = {}

    def fake_adaptive(task_id, passed_task, query_specs, *, args):
        captured.update(
            {
                "task_id": task_id,
                "task": passed_task,
                "query_specs": query_specs,
                "base_url": args.base_url,
            }
        )
        return [
            {
                "task_id": task_id,
                "test_index": 0,
                "attempt_1": [[9]],
                "attempt_2": None,
                "audit": {
                    "protocol_clean": True,
                    "task_grouped": True,
                    "shared_solver_across_test_inputs": True,
                },
            }
        ]

    monkeypatch.setattr(
        runner.protocol,
        "evaluate_adaptive_two_pass_task",
        fake_adaptive,
    )
    args = SimpleNamespace(
        airv_mode="adaptive_two_pass",
        scratch_root=tmp_path,
        base_url="http://original",
    )
    records = runner._evaluate_job(job, {"t": task}, args, "http://worker")
    assert captured == {
        "task_id": "t",
        "task": task,
        "query_specs": job["queries"],
        "base_url": "http://worker",
    }
    assert records[0]["fallback_priority"] == 1
    assert records[0]["endpoint"] == "http://worker"
    assert records[0]["nvarc_empty_slots"] == ["attempt_1"]


def test_adaptive_two_pass_worker_clamps_both_passes_to_task_budget(
    tmp_path, monkeypatch
):
    task = {"train": [], "test": [{"input": [[3]]}]}
    job = {
        "task_id": "t",
        "queries": [{"test_index": 0, "empty_slots": ["attempt_1"]}],
        "priority": 1,
    }
    captured = {}

    def fake_adaptive(_task_id, _task, _query_specs, *, args):
        captured.update(
            {
                "first_timeout": args.adaptive_first_stage_timeout,
                "second_timeout": args.adaptive_second_stage_timeout,
                "stop_at_unix": args.stop_at_unix,
                "task_budget_seconds": args.task_budget_seconds,
            }
        )
        return [
            {
                "task_id": "t",
                "test_index": 0,
                "attempt_1": [[9]],
                "attempt_2": None,
                "audit": {
                    "protocol_clean": True,
                    "task_grouped": True,
                    "shared_solver_across_test_inputs": True,
                },
            }
        ]

    monkeypatch.setattr(
        runner.protocol,
        "evaluate_adaptive_two_pass_task",
        fake_adaptive,
    )
    monkeypatch.setattr(runner.time, "time", lambda: 1000.0)
    args = SimpleNamespace(
        airv_mode="adaptive_two_pass",
        scratch_root=tmp_path,
        base_url="http://original",
        stage_timeout=900.0,
        no_write_rescue_timeout=0.0,
        task_budget_seconds=1200.0,
        stop_at_unix=float("inf"),
        adaptive_first_stage_timeout=900.0,
        adaptive_second_stage_timeout=900.0,
    )

    runner._evaluate_job(job, {"t": task}, args, "http://worker")

    assert captured == {
        "first_timeout": 900.0,
        "second_timeout": 300.0,
        "stop_at_unix": 2200.0,
        "task_budget_seconds": 1200.0,
    }


def test_adaptive_two_pass_cli_defaults_are_explicit(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_nvarc_opencode_fallback.py",
            "--challenges",
            str(tmp_path / "challenges.json"),
            "--nvarc-submission",
            str(tmp_path / "nvarc.json"),
            "--output",
            str(tmp_path / "submission.json"),
            "--scratch-root",
            str(tmp_path / "scratch"),
            "--airv-mode",
            "adaptive_two_pass",
        ],
    )
    args = runner.parse_args()
    assert args.airv_mode == "adaptive_two_pass"
    assert args.adaptive_first_variant == "medium"
    assert args.adaptive_second_variant == "xhigh"
    assert args.adaptive_first_stage_timeout == 900
    assert args.adaptive_second_stage_timeout == 900
    assert args.adaptive_first_max_agent_steps == 12
    assert args.adaptive_second_min_remaining_seconds == 60


def test_resume_manifest_contains_only_label_free_inputs_and_settings(tmp_path):
    args = SimpleNamespace(
        model_id="model-a",
        opencode_variant="xhigh",
        progressive_repair_opencode_variant="xhigh",
        airv_mode="adaptive2",
        context_size=65536,
        output_limit=32768,
        stage_timeout=1800,
        max_agent_steps=0,
        recovery_timeout=600,
        final_candidate_timeout=600,
        direct_output_limit=16384,
        direct_candidate_output_limit=12288,
        final_candidate_reasoning_budget=2048,
        precommit_unrestricted_reasoning=False,
        precommit_format_repair=True,
        solver_tool_first=False,
        stop_on_training_pass=False,
        single_code_only=False,
        code_only_phase2_prompt=False,
        post_code_second_candidate=False,
        prompt_only_test_inputs=False,
        solver_use_precommit_reasoning=False,
        opencode_sandbox=True,
        sandbox_network_mode="proot",
        proot_allow_bash=False,
        opencode_bin=tmp_path / "opencode",
        bwrap_bin=tmp_path / "bwrap",
        proot_bin=tmp_path / "proot",
        proot_lib_dir=tmp_path / "lib",
        sandbox_python_bin=tmp_path / "python",
        sandbox_python_prefix=tmp_path / "prefix",
    )
    kwargs = {
        "nvarc_submission": {"t": [{"attempt_1": [[0]], "attempt_2": [[0]]}]},
        "slot_report": {"t": [{"empty": ["attempt_1", "attempt_2"]}]},
    }
    manifest = runner._resume_manifest(
        args,
        challenges={"t": {"train": [], "test": [{"input": [[1]], "output": [[2]]}]}},
        selected_jobs=[{
            "task_id": "t",
            "queries": [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}],
            "all_test_indices": [0],
            "priority": 0,
            "task_order": 0,
        }],
        **kwargs,
    )
    changed_hidden_label = runner._resume_manifest(
        args,
        challenges={"t": {"train": [], "test": [{"input": [[1]], "output": [[9]]}]}},
        selected_jobs=[{
            "task_id": "t",
            "queries": [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}],
            "all_test_indices": [0],
            "priority": 0,
            "task_order": 0,
        }],
        **kwargs,
    )
    serialized = json.dumps(manifest, sort_keys=True).lower()
    assert "solution" not in serialized
    assert "gold" not in serialized
    assert manifest["settings"]["airv_two_empty_views"] == ["identity", "rot90"]
    assert manifest["settings"]["model_id"] == "model-a"
    assert manifest["settings"]["opencode_variant"] == "xhigh"
    assert manifest["settings"]["progressive_repair_opencode_variant"] == "xhigh"
    assert manifest["settings"]["precommit_unrestricted_reasoning"] is False
    assert manifest["settings"]["precommit_format_repair"] is True
    assert manifest["settings"]["single_code_only"] is False
    assert manifest["settings"]["code_only_phase2_prompt"] is False
    assert manifest["settings"]["post_code_second_candidate"] is False
    assert manifest["settings"]["prompt_only_test_inputs"] is False
    assert manifest["settings"]["stop_on_training_pass"] is False
    assert manifest["settings"]["max_agent_steps"] == 0
    assert manifest["settings"]["opencode_sandbox"] is True
    assert manifest["selected_jobs"][0]["task_id"] == "t"
    assert manifest == changed_hidden_label

    budget_args = SimpleNamespace(**vars(args), task_budget_seconds=1200.0)
    budget_manifest = runner._resume_manifest(
        budget_args,
        challenges={"t": {"train": [], "test": [{"input": [[1]]}]}},
        selected_jobs=manifest["selected_jobs"],
        **kwargs,
    )
    assert budget_manifest["settings"]["task_budget_seconds"] == 1200.0
    assert budget_manifest != manifest

    inline_args = SimpleNamespace(
        **vars(args),
        rlm_training_context=True,
        rlm_inline_training_prompt=True,
    )
    inline_manifest = runner._resume_manifest(
        inline_args,
        challenges={"t": {"train": [], "test": [{"input": [[1]]}]}},
        selected_jobs=manifest["selected_jobs"],
        **kwargs,
    )
    assert inline_manifest["settings"]["rlm_inline_training_prompt"] is True
    assert inline_manifest != manifest

    changed_ledger = SimpleNamespace(**vars(args), rlm_state_ledger=True)
    ledger_manifest = runner._resume_manifest(
        changed_ledger,
        challenges={"t": {"train": [], "test": [{"input": [[1]]}]}},
        selected_jobs=manifest["selected_jobs"],
        **kwargs,
    )
    assert ledger_manifest != manifest
    assert ledger_manifest['settings']['rlm_state_ledger'] is True
    assert 'rlm_state_ledger' not in manifest['settings']

    handoff_args = SimpleNamespace(**vars(args), pseudocode_handoff_sha256='a' * 64)
    first_handoff = runner._resume_manifest(handoff_args,
        challenges={"t": {"train": [], "test": [{"input": [[1]]}]}},
        selected_jobs=manifest['selected_jobs'], **kwargs)
    handoff_args.pseudocode_handoff_sha256 = 'b' * 64
    second_handoff = runner._resume_manifest(handoff_args,
        challenges={"t": {"train": [], "test": [{"input": [[1]]}]}},
        selected_jobs=manifest['selected_jobs'], **kwargs)
    assert first_handoff != manifest
    assert first_handoff != second_handoff

    changed_model = SimpleNamespace(**vars(args))
    changed_model.model_id = "model-b"
    assert runner._resume_manifest(
        changed_model,
        challenges={"t": {"train": [], "test": [{"input": [[1]]}]}},
        selected_jobs=manifest["selected_jobs"],
        **kwargs,
    ) != manifest
    assert runner._resume_manifest(
        args,
        challenges={"t": {"train": [], "test": [{"input": [[1]]}]}},
        selected_jobs=[],
        **kwargs,
    ) != manifest

    changed_code_only = SimpleNamespace(**vars(args))
    changed_code_only.single_code_only = True
    assert runner._resume_manifest(
        changed_code_only,
        challenges={"t": {"train": [], "test": [{"input": [[1]]}]}},
        selected_jobs=manifest["selected_jobs"],
        **kwargs,
    ) != manifest

    changed_code_only_prompt = SimpleNamespace(**vars(args))
    changed_code_only_prompt.code_only_phase2_prompt = True
    assert runner._resume_manifest(
        changed_code_only_prompt,
        challenges={"t": {"train": [], "test": [{"input": [[1]]}]}},
        selected_jobs=manifest["selected_jobs"],
        **kwargs,
    ) != manifest

    changed_post_code_second = SimpleNamespace(**vars(args))
    changed_post_code_second.post_code_second_candidate = True
    assert runner._resume_manifest(
        changed_post_code_second,
        challenges={"t": {"train": [], "test": [{"input": [[1]]}]}},
        selected_jobs=manifest["selected_jobs"],
        **kwargs,
    ) != manifest

    changed_prompt_delivery = SimpleNamespace(**vars(args))
    changed_prompt_delivery.prompt_only_test_inputs = True
    assert runner._resume_manifest(
        changed_prompt_delivery,
        challenges={"t": {"train": [], "test": [{"input": [[1]]}]}},
        selected_jobs=manifest["selected_jobs"],
        **kwargs,
    ) != manifest

    changed_training_stop = SimpleNamespace(**vars(args))
    changed_training_stop.stop_on_training_pass = True
    assert runner._resume_manifest(
        changed_training_stop,
        challenges={"t": {"train": [], "test": [{"input": [[1]]}]}},
        selected_jobs=manifest["selected_jobs"],
        **kwargs,
    ) != manifest

    changed_step_cap = SimpleNamespace(**vars(args))
    changed_step_cap.max_agent_steps = 36
    assert runner._resume_manifest(
        changed_step_cap,
        challenges={"t": {"train": [], "test": [{"input": [[1]]}]}},
        selected_jobs=manifest["selected_jobs"],
        **kwargs,
    ) != manifest

    changed_unmodified_cap = SimpleNamespace(**vars(args))
    changed_unmodified_cap.max_unmodified_solver_steps = 34
    assert runner._resume_manifest(
        changed_unmodified_cap,
        challenges={"t": {"train": [], "test": [{"input": [[1]]}]}},
        selected_jobs=manifest["selected_jobs"],
        **kwargs,
    ) != manifest

    changed_variant = SimpleNamespace(**vars(args))
    changed_variant.opencode_variant = "high"
    assert runner._resume_manifest(
        changed_variant,
        challenges={"t": {"train": [], "test": [{"input": [[1]]}]}},
        selected_jobs=manifest["selected_jobs"],
        **kwargs,
    ) != manifest

    changed_repair_variant = SimpleNamespace(**vars(args))
    changed_repair_variant.progressive_repair_opencode_variant = "medium"
    assert runner._resume_manifest(
        changed_repair_variant,
        challenges={"t": {"train": [], "test": [{"input": [[1]]}]}},
        selected_jobs=manifest["selected_jobs"],
        **kwargs,
    ) != manifest

    changed_unrestricted = SimpleNamespace(**vars(args))
    changed_unrestricted.precommit_unrestricted_reasoning = True
    assert runner._resume_manifest(
        changed_unrestricted,
        challenges={"t": {"train": [], "test": [{"input": [[1]]}]}},
        selected_jobs=manifest["selected_jobs"],
        **kwargs,
    ) != manifest

    changed_format_repair = SimpleNamespace(**vars(args))
    changed_format_repair.precommit_format_repair = False
    assert runner._resume_manifest(
        changed_format_repair,
        challenges={"t": {"train": [], "test": [{"input": [[1]]}]}},
        selected_jobs=manifest["selected_jobs"],
        **kwargs,
    ) != manifest


def test_single_code_only_skips_precommit_evaluator_for_both_empty(
    tmp_path, monkeypatch
):
    task = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[3]]}],
    }
    job = {
        "task_id": "t",
        "queries": [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}],
        "priority": 0,
    }
    calls = []

    def fake_code_only(task_id, task_value, query_specs, *, args):
        calls.append((task_id, task_value, query_specs, args.base_url))
        return [{
            "task_id": "t",
            "test_index": 0,
            "attempt_1": [[4]],
            "attempt_2": None,
            "audit": {
                "protocol_clean": True,
                "task_grouped": True,
                "shared_solver_across_test_inputs": True,
            },
        }]

    monkeypatch.setattr(runner.protocol, "evaluate_code_only_task", fake_code_only)
    monkeypatch.setattr(
        runner.protocol,
        "evaluate_task",
        lambda *_args, **_kwargs: pytest.fail("precommit evaluator must be skipped"),
    )
    args = SimpleNamespace(
        airv_mode="single",
        single_code_only=True,
        scratch_root=tmp_path,
        base_url="",
    )
    records = runner._evaluate_job(job, {"t": task}, args, "http://model")
    assert calls == [("t", task, job["queries"], "http://model")]
    assert records[0]["attempt_1"] == [[4]]
    assert records[0]["attempt_2"] is None


def test_single_view_partial_result_is_checkpointed_as_whole_task_failure(
    tmp_path, monkeypatch
):
    task = {
        "train": [],
        "test": [{"input": [[1]]}, {"input": [[2]]}],
    }
    job = {
        "task_id": "t",
        "queries": [
            {"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]},
            {"test_index": 1, "empty_slots": ["attempt_1", "attempt_2"]},
        ],
        "priority": 0,
    }

    def partial(*_args, **_kwargs):
        return [{
            "task_id": "t",
            "test_index": 0,
            "attempt_1": [[3]],
            "attempt_2": [[4]],
            "audit": {
                "protocol_clean": True,
                "task_grouped": True,
                "shared_solver_across_test_inputs": True,
            },
        }]

    monkeypatch.setattr(runner.protocol, "evaluate_task", partial)
    args = SimpleNamespace(
        airv_mode="single",
        scratch_root=tmp_path,
        base_url="",
    )
    records = runner._evaluate_job(job, {"t": task}, args, "http://model")
    assert [row["test_index"] for row in records] == [0, 1]
    assert all(row["attempt_1"] is None and row["attempt_2"] is None for row in records)
    assert all(not row["audit"]["protocol_clean"] for row in records)
    assert all("missing_test_indices_1" in row["error"] for row in records)


def test_runner_routes_missing_queries_across_endpoints_and_publishes(tmp_path, monkeypatch):
    challenges = {
        "both": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[3]]}, {"input": [[5]]}],
        },
        "second": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[4]]}],
        },
    }
    nvarc = {
        "both": [
            {"attempt_1": [[0]], "attempt_2": [[0]]},
            {"attempt_1": [[0]], "attempt_2": [[0]]},
        ],
        "second": [{"attempt_1": [[6]], "attempt_2": [[0]]}],
    }
    challenges_path = tmp_path / "challenges.json"
    nvarc_path = tmp_path / "nvarc.json"
    output_path = tmp_path / "submission.json"
    records_path = tmp_path / "records.json"
    challenges_path.write_text(json.dumps(challenges))
    nvarc_path.write_text(json.dumps(nvarc))

    seen_endpoints = []
    seen_protocols = []
    seen_variants = []
    seen_precommit_controls = []

    def fake_evaluate(task_id, _task, query_specs, *, args):
        seen_endpoints.append(args.base_url)
        seen_protocols.append("full")
        seen_variants.append(args.opencode_variant)
        seen_precommit_controls.append(
            (args.precommit_unrestricted_reasoning, args.precommit_format_repair)
        )
        base = 1 if task_id == "both" else 8
        return [
            {
                "task_id": task_id,
                "test_index": int(spec["test_index"]),
                "attempt_1": [[base + 2 * int(spec["test_index"])]],
                "attempt_2": [[base + 2 * int(spec["test_index"]) + 1]],
                "seconds": 0.01,
                "error": None,
                "audit": {
                    "protocol_clean": True,
                    "task_grouped": True,
                    "shared_solver_across_test_inputs": True,
                },
            }
            for spec in query_specs
        ]

    def fake_code_only(task_id, task, query_specs, *, args):
        seen_protocols.append("code-only")
        records = fake_evaluate(task_id, task, query_specs, args=args)
        seen_protocols.pop()  # fake_evaluate's internal full marker is not this protocol.
        return records

    monkeypatch.setattr(runner.protocol, "evaluate_task", fake_evaluate)
    monkeypatch.setattr(runner.protocol, "evaluate_code_only_task", fake_code_only)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_nvarc_opencode_fallback.py",
            "--challenges", str(challenges_path),
            "--nvarc-submission", str(nvarc_path),
            "--output", str(output_path),
            "--records-output", str(records_path),
            "--scratch-root", str(tmp_path / "scratch"),
            "--base-urls", "http://server-a:8000,http://server-b:8000",
            "--opencode-variant", "high",
            "--precommit-unrestricted-reasoning",
            "--no-precommit-format-repair",
            "--concurrency", "2",
            "--sandbox-network-mode", "proot",
            "--proot-bin", str(tmp_path / "proot"),
            "--proot-lib-dir", str(tmp_path),
            "--sandbox-python-bin", sys.executable,
            "--precommit-timeout", "111",
            "--recovery-timeout", "222",
            "--final-candidate-timeout", "333",
            "--proot-allow-bash",
            "--solver-tool-first",
            "--solver-use-precommit-reasoning",
            "--reconcile-after-failed-runtime-recovery",
        ],
    )
    assert runner.main() == 0
    submission = json.loads(output_path.read_text())
    records = json.loads(records_path.read_text())
    assert submission["both"][0] == {"attempt_1": [[1]], "attempt_2": [[2]]}
    assert submission["both"][1] == {"attempt_1": [[3]], "attempt_2": [[4]]}
    assert submission["second"][0] == {"attempt_1": [[6]], "attempt_2": [[8]]}
    assert set(seen_endpoints) == {"http://server-a:8000", "http://server-b:8000"}
    assert seen_protocols.count("full") == 1
    assert seen_protocols.count("code-only") == 1
    assert seen_variants == ["high", "high"]
    assert seen_precommit_controls == [(True, False), (True, False)]
    assert records["merge_stats"]["remaining_empty_slots"] == 0
    assert records["metadata"]["concurrency"] == 2
    assert records["metadata"]["opencode_variant"] == "high"
    assert records["metadata"]["precommit_unrestricted_reasoning"] is True
    assert records["metadata"]["precommit_format_repair"] is False
    assert records["metadata"]["resume_manifest"]["settings"]["opencode_variant"] == "high"
    assert (
        records["metadata"]["resume_manifest"]["settings"][
            "precommit_unrestricted_reasoning"
        ]
        is True
    )
    assert (
        records["metadata"]["resume_manifest"]["settings"]["precommit_format_repair"]
        is False
    )
    assert records["metadata"]["planned_task_count"] == 2
    assert records["metadata"]["planned_query_count"] == 3
    assert records["metadata"]["sandbox_network_mode"] == "proot"
    assert records["metadata"]["sandbox_network_policy"] == "outer-offline-loopback-only"
    assert records["metadata"]["proot_allow_bash"] is True
    assert records["metadata"]["sandbox_python_bin"] == str(Path(sys.executable).resolve())
    assert records["metadata"]["sandbox_python_prefix"] is None
    assert records["metadata"]["precommit_timeout"] == 111
    assert records["metadata"]["recovery_timeout"] == 222
    assert records["metadata"]["final_candidate_timeout"] == 333
    assert records["metadata"]["reconcile_valid_code_discrepancy"] is False
    assert records["metadata"]["solver_tool_first"] is True
    assert records["metadata"]["solver_use_precommit_reasoning"] is True
    assert records["metadata"]["reconcile_after_failed_runtime_recovery"] is True


def test_progressive2_checkpoints_sjf_identity_then_upgrades_and_resumes(
    tmp_path, monkeypatch
):
    challenges = {
        "large": {
            "train": [{"input": [[1, 1]], "output": [[2, 2]]}],
            "test": [{"input": [[3, 3]]}],
        },
        "small": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[3]]}],
        },
        "one": {"train": [], "test": [{"input": [[4]]}]},
    }
    nvarc = {
        "large": [{"attempt_1": [[0]], "attempt_2": [[0]]}],
        "small": [{"attempt_1": [[0]], "attempt_2": [[0]]}],
        "one": [{"attempt_1": [[6]], "attempt_2": [[0]]}],
    }
    challenges_path = tmp_path / "challenges.json"
    nvarc_path = tmp_path / "nvarc.json"
    output_path = tmp_path / "submission.json"
    records_path = tmp_path / "records.json"
    challenges_path.write_text(json.dumps(challenges))
    nvarc_path.write_text(json.dumps(nvarc))
    calls = []

    def row(task_id, test_index, value):
        return {
            "task_id": task_id,
            "test_index": test_index,
            "attempt_1": [[value]],
            "attempt_2": [[value + 1]],
            "attempt_1_source": "post_code_direct_top_guess",
            "attempt_2_source": "post_code_direct_second_guess",
            "training_ok_final": False,
            "error": "training verification failed",
            "seconds": 1,
            "stages": [{"name": "solver"}],
            "tool_trace": [{"name": "read", "status": "completed"}],
            "audit": {
                "protocol_clean": True,
                "task_grouped": True,
                "shared_solver_across_test_inputs": True,
            },
        }

    fail_large_rotation = {"enabled": True}

    def fake_code_only(task_id, _task, query_specs, *, args):
        view = args.scratch_root.name
        calls.append((task_id, view, args.opencode_variant))
        if view == "rot90":
            saved = json.loads(records_path.read_text())
            saved_rows = [
                record
                for record in saved["records"]
                if record["task_id"] == task_id
            ]
            assert saved_rows
            assert saved_rows[0]["airv_views"] == ["identity"]
        if task_id == "large" and view == "rot90" and fail_large_rotation["enabled"]:
            raise RuntimeError("bounded rotation failure")
        base = {"small": 1, "large": 3, "one": 8}[task_id]
        return [row(task_id, int(spec["test_index"]), base) for spec in query_specs]

    monkeypatch.setattr(runner.protocol, "evaluate_code_only_task", fake_code_only)
    argv = [
        "run_nvarc_opencode_fallback.py",
        "--challenges", str(challenges_path),
        "--nvarc-submission", str(nvarc_path),
        "--output", str(output_path),
        "--records-output", str(records_path),
        "--scratch-root", str(tmp_path / "scratch"),
        "--base-url", "http://server-a:8000",
        "--concurrency", "1",
        "--airv-mode", "progressive2",
        "--opencode-variant", "medium",
        "--progressive-repair-opencode-variant", "xhigh",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    assert runner.main() == 0
    assert calls == [
        ("small", "identity", "medium"),
        ("large", "identity", "medium"),
        ("one", "identity", "medium"),
        ("small", "rot90", "xhigh"),
        ("large", "rot90", "xhigh"),
    ]
    payload = json.loads(records_path.read_text())
    by_task = {row["task_id"]: row for row in payload["records"]}
    assert by_task["small"]["airv_views"] == ["identity", "rot90"]
    assert by_task["large"]["airv_views"] == ["identity"]
    assert by_task["one"]["airv_views"] == ["identity"]
    assert by_task["large"]["airv_planned_views"] == ["identity", "rot90"]
    assert by_task["large"]["airv_completed_views"] == ["identity"]
    assert by_task["large"]["airv_upgrade_pending"] is True
    assert by_task["large"]["audit"]["airv_upgrade_pending"] is True
    assert by_task["small"]["airv_completed_views"] == ["identity", "rot90"]
    assert by_task["small"]["airv_upgrade_pending"] is False
    assert by_task["small"]["audit"]["airv_upgrade_pending"] is False
    assert by_task["large"]["error"] is None
    assert by_task["large"]["airv_view_errors"] == {
        "identity": "training verification failed"
    }
    published_attempt = payload["metadata"]["progressive_view_attempts"][0]
    assert "raw_records" not in published_attempt
    assert published_attempt["raw_record_count"] == 1
    assert len(published_attempt["raw_records_sha256"]) == 64
    assert len(published_attempt["generation_settings_sha256"]) == 64
    assert published_attempt["audit_summary"]["protocol_clean_count"] == 1
    failed = payload["metadata"]["progressive_view_attempts"][-1]
    assert failed["identity_preserved"] is True
    assert failed["published"] is False
    assert "raw_records" in failed
    assert "bounded rotation failure" in failed["worker_error"]
    assert payload["metadata"]["progressive_planned_identity_view_count"] == 3
    assert payload["metadata"]["progressive_planned_rot90_view_count"] == 2
    completion = payload["metadata"]["progressive_completion"]
    assert completion["identity_completed_task_count"] == 3
    assert completion["identity_useful_task_count"] == 3
    assert completion["identity_useful_query_count"] == 3
    assert completion["identity_useful_barrier_complete"] is True
    assert completion["rot90_completed_task_ids"] == ["small"]
    assert completion["failed_or_unclean_attempt_count"] == 1
    assert completion["last_event"] == {
        "task_id": "large",
        "phase": "C",
        "view": "rot90",
        "phase_order": 1,
        "clean": False,
        "published": False,
    }
    published_submission = json.loads(output_path.read_text())
    assert published_submission["small"][0] == {
        "attempt_1": [[1]],
        "attempt_2": [[2]],
    }
    assert published_submission["large"][0] == {
        "attempt_1": [[3]],
        "attempt_2": [[4]],
    }
    assert published_submission["one"][0]["attempt_1"] == [[6]]

    calls.clear()
    fail_large_rotation["enabled"] = False
    monkeypatch.setattr(sys, "argv", argv)
    assert runner.main() == 0
    assert calls == [("large", "rot90", "xhigh")]
    resumed = json.loads(records_path.read_text())
    by_task = {row["task_id"]: row for row in resumed["records"]}
    assert all(
        row["airv_views"] == ["identity", "rot90"]
        for task_id, row in by_task.items()
        if task_id in {"small", "large"}
    )
    assert "raw_records" not in resumed["metadata"]["progressive_view_attempts"][-1]

    calls.clear()
    monkeypatch.setattr(
        sys,
        "argv",
        [*argv, "--allowed-task-ids", "small"],
    )
    with pytest.raises(SystemExit, match="resume manifest mismatch"):
        runner.main()
    assert calls == []


def test_progressive_worker_endpoints_require_explicit_multiplex_opt_in():
    endpoints = ["http://127.0.0.1:8000"] * 30
    assert runner.progressive_worker_endpoints(
        endpoints, concurrency=30, multiplex=False
    ) == ["http://127.0.0.1:8000"]
    assert runner.progressive_worker_endpoints(
        endpoints, concurrency=30, multiplex=True
    ) == endpoints


def test_progressive2_uses_rotations_only_to_repair_unusable_identity_candidates(
    tmp_path, monkeypatch
):
    challenges = {
        "useful": {"train": [], "test": [{"input": [[1]]}]},
        "placeholder": {"train": [], "test": [{"input": [[2]]}]},
    }
    nvarc = {
        task_id: [{"attempt_1": [[0]], "attempt_2": [[0]]}]
        for task_id in challenges
    }
    challenges_path = tmp_path / "challenges.json"
    nvarc_path = tmp_path / "nvarc.json"
    output_path = tmp_path / "submission.json"
    records_path = tmp_path / "records.json"
    challenges_path.write_text(json.dumps(challenges))
    nvarc_path.write_text(json.dumps(nvarc))
    calls = []

    def fake_code_only(task_id, _task, query_specs, *, args):
        view = args.scratch_root.name
        calls.append((task_id, view))
        value = 3 if task_id == "useful" else 4 if view == "rot90" else 0
        return [
            {
                "task_id": task_id,
                "test_index": int(spec["test_index"]),
                "attempt_1": [[value]],
                "attempt_2": None,
                "attempt_1_source": (
                    "post_code_direct_top_guess"
                    if task_id == "useful" or view == "rot90"
                    else "fallback_input_copy"
                ),
                "audit": {
                    "protocol_clean": True,
                    "task_grouped": True,
                    "shared_solver_across_test_inputs": True,
                },
            }
            for spec in query_specs
        ]

    monkeypatch.setattr(runner.protocol, "evaluate_code_only_task", fake_code_only)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_nvarc_opencode_fallback.py",
            "--challenges",
            str(challenges_path),
            "--nvarc-submission",
            str(nvarc_path),
            "--output",
            str(output_path),
            "--records-output",
            str(records_path),
            "--scratch-root",
            str(tmp_path / "scratch"),
            "--airv-mode",
            "progressive2",
        ],
    )
    assert runner.main() == 0
    assert calls == [
        ("useful", "identity"),
        ("placeholder", "identity"),
        ("placeholder", "rot90"),
    ]
    payload = json.loads(records_path.read_text())
    completion = payload["metadata"]["progressive_completion"]
    assert completion["identity_completed_task_count"] == 2
    assert completion["identity_useful_task_count"] == 1
    assert completion["identity_useful_query_count"] == 1
    assert completion["identity_useful_barrier_complete"] is False
    assert completion["identity_unusable_queries"] == [
        {
            "task_id": "placeholder",
            "test_index": 0,
            "reason": "no_nonplaceholder_noncopy_candidate",
        }
    ]
    assert (
        payload["metadata"][
            "progressive_rotation_blocked_by_useful_identity_barrier"
        ]
        is True
    )
    assert payload["metadata"]["progressive_rotation_restricted_to_identity_gaps"] is True
    assert payload["metadata"]["progressive_identity_gap_repair_task_ids"] == [
        "placeholder"
    ]
    assert completion["coverage_useful_task_count"] == 2
    assert completion["coverage_useful_query_count"] == 2
    assert completion["coverage_barrier_complete"] is True
    by_task = {row["task_id"]: row for row in payload["records"]}
    assert by_task["useful"]["airv_views"] == ["identity"]
    assert by_task["placeholder"]["airv_views"] == ["identity", "rot90"]


def test_progressive2_cutoff_and_unclean_duplicate_fail_closed(tmp_path, monkeypatch):
    challenges = {"t": {"train": [], "test": [{"input": [[1]]}, {"input": [[2]]}]}}
    nvarc = {
        "t": [
            {"attempt_1": [[0]], "attempt_2": [[0]]},
            {"attempt_1": [[0]], "attempt_2": [[0]]},
        ]
    }
    challenges_path = tmp_path / "challenges.json"
    nvarc_path = tmp_path / "nvarc.json"
    output_path = tmp_path / "submission.json"
    records_path = tmp_path / "records.json"
    challenges_path.write_text(json.dumps(challenges))
    nvarc_path.write_text(json.dumps(nvarc))
    called = []

    def duplicate(task_id, _task, _query_specs, *, args):
        called.append((task_id, args.scratch_root.name))
        clean = {
            "task_id": task_id,
            "test_index": 0,
            "attempt_1": [[3]],
            "audit": {
                "protocol_clean": True,
                "task_grouped": True,
                "shared_solver_across_test_inputs": True,
            },
        }
        return [clean, dict(clean)]

    monkeypatch.setattr(runner.protocol, "evaluate_code_only_task", duplicate)
    base_argv = [
        "run_nvarc_opencode_fallback.py",
        "--challenges", str(challenges_path),
        "--nvarc-submission", str(nvarc_path),
        "--output", str(output_path),
        "--records-output", str(records_path),
        "--scratch-root", str(tmp_path / "scratch"),
        "--airv-mode", "progressive2",
    ]
    monkeypatch.setattr(sys, "argv", base_argv)
    assert runner.main() == 0
    assert called == [("t", "identity")]
    payload = json.loads(records_path.read_text())
    assert payload["records"] == []
    assert payload["metadata"]["progressive_view_attempts"][0]["raw_records"]
    assert json.loads(output_path.read_text()) == nvarc

    records_path.unlink()
    called.clear()
    monkeypatch.setattr(
        sys,
        "argv",
        [*base_argv, "--deadline-seconds", "1", "--final-buffer-seconds", "2"],
    )
    assert runner.main() == 0
    assert called == []


def test_task_budget_reserves_bounded_rescue_with_finite_scheduler(monkeypatch):
    args = SimpleNamespace(stage_timeout=1200.0, no_write_rescue_timeout=float("inf"),
                           task_budget_seconds=1200.0, stop_at_unix=2000.0)
    monkeypatch.setattr(runner.time, "time", lambda: 1000.0)
    bounded = runner._bounded_worker_args(args, "http://model")
    assert bounded.task_budget_seconds == 990.0
    assert bounded.no_write_rescue_timeout == 247.5
    assert bounded.stage_timeout == 742.5
    assert args.no_write_rescue_timeout == float("inf")


def test_task_budget_applies_without_global_deadline_and_splits_stage_rescue(monkeypatch):
    args = SimpleNamespace(
        stage_timeout=900.0,
        no_write_rescue_timeout=600.0,
        task_budget_seconds=1200.0,
        stop_at_unix=float("inf"),
    )
    bounded = runner._bounded_worker_args(args, "http://model")
    assert bounded.task_budget_seconds == 1200.0
    assert bounded.stage_timeout == 900.0
    assert bounded.no_write_rescue_timeout == 300.0
    assert bounded.stage_timeout + bounded.no_write_rescue_timeout <= 1200.0
    assert bounded.scheduler_remaining_seconds_at_dispatch == float("inf")
    assert args.stage_timeout == 900.0
    assert args.no_write_rescue_timeout == 600.0


def test_none_stage_timeout_for_no_task_timeout_is_normalized_before_clamping(monkeypatch):
    args = SimpleNamespace(
        stage_timeout=None,
        no_task_timeout=True,
        no_write_rescue_timeout=600.0,
        task_budget_seconds=1200.0,
        stop_at_unix=float("inf"),
    )

    bounded = runner._bounded_worker_args(args, "http://model")

    assert bounded.stage_timeout == 900.0
    assert bounded.no_write_rescue_timeout == 300.0
    assert bounded.task_budget_seconds == 1200.0
