from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "eval_opencode_airv_arc2", ROOT / "scripts" / "eval_opencode_airv_arc2.py"
)
assert SPEC is not None and SPEC.loader is not None
airv = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = airv
SPEC.loader.exec_module(airv)


def airv_args(tmp_path: Path, *, resume: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        run_root=tmp_path / "run",
        resume=resume,
        base_url="http://127.0.0.1:8085",
        model_id="test-model",
        opencode_variant="high",
        context_size=4096,
        output_limit=2048,
        stage_timeout=10,
        recovery_timeout=10,
        final_candidate_timeout=10,
        direct_output_limit=1024,
        direct_candidate_output_limit=1024,
        final_candidate_reasoning_budget=256,
        raw_tool_recovery_rounds=3,
        sandbox_network_mode="isolated",
        opencode_bin="opencode",
        bwrap_bin="bwrap",
        proot_bin="proot",
        proot_lib_dir="",
        sandbox_python_bin="",
        sandbox_python_prefix="",
        proot_allow_bash=False,
        solver_tool_first=False,
        stop_on_training_pass=True,
        prompt_only_test_inputs=True,
        job_timeout=20,
    )


def test_view_command_forwards_opencode_variant(tmp_path):
    args = airv_args(tmp_path)
    challenge = tmp_path / "challenges.json"
    solution = tmp_path / "solutions.json"
    challenge.write_text(json.dumps({"t": {"test": [{"input": [[0]]}]}}))
    solution.write_text(json.dumps({"t": [[[1]]]}))

    command = airv._view_command(
        args,
        task_id="t",
        view="identity",
        challenge_path=challenge,
        solution_path=solution,
        scratch_root=tmp_path / "scratch",
        result_path=tmp_path / "result.json",
    )

    assert command[command.index("--opencode-variant") + 1] == "high"
    assert command[command.index("--raw-tool-recovery-rounds") + 1] == "3"
    assert "--stop-on-training-pass" in command
    assert "--prompt-only-test-inputs" in command


def test_rotation_only_recovery_requires_explicit_opt_in():
    try:
        airv._views("rot90")
    except SystemExit as exc:
        assert "requires the identity view" in str(exc)
    else:
        raise AssertionError("rotation-only view was accepted without opt-in")

    assert airv._views("rot90", require_identity=False) == ["rot90"]


def test_dihedral_task_round_trip_preserves_rectangular_grids():
    task = {
        "train": [{"input": [[1, 2, 3], [4, 5, 6]], "output": [[7], [8], [9]]}],
        "test": [{"input": [[0, 1, 2], [3, 4, 5]]}],
    }
    transformed = airv.transform_task(task, "rot90")
    assert transformed["train"][0]["input"] == [[4, 1], [5, 2], [6, 3]]
    assert airv.inverse_grid(transformed["test"][0]["input"], "rot90") == task["test"][0]["input"]


def test_vote_counts_views_once_and_prefers_verified_identity_on_tie():
    grid_a = [[1, 1], [1, 1]]
    grid_b = [[2, 2], [2, 2]]
    ranked = airv.rank_voted_candidates(
        [
            airv.Candidate(grid_a, "identity", "final_code", True, 1),
            airv.Candidate(grid_a, "identity", "manual", False, 2),
            airv.Candidate(grid_b, "rot90", "final_code", True, 1),
            airv.Candidate(grid_b, "vmirror", "final_code", False, 1),
        ],
        view_order=["identity", "rot90", "vmirror"],
    )
    assert ranked[0]["grid"] == grid_b
    assert ranked[0]["votes"] == 2
    assert ranked[1]["grid"] == grid_a
    assert ranked[1]["votes"] == 1


def test_aggregate_inverse_transforms_and_scores_fractional_task_macro():
    task = {
        "train": [{"input": [[1, 0]], "output": [[0, 1]]}],
        "test": [{"input": [[2, 0]]}, {"input": [[3, 0]]}],
    }
    solutions = [[[0, 2]], [[0, 3]]]
    transformed_gold = airv.transform_solutions(solutions, "rot90")
    payloads = {
        "identity": {
            "records": [
                {
                    "task_id": "t",
                    "test_index": index,
                    "attempt_1": gold,
                    "attempt_2": [[9]],
                    "attempt_1_source": "final_code",
                    "attempt_2_source": "post_code_direct_second_guess",
                    "training_ok_final": True,
                    "solver_source_final": f"def transform_{index}(grid): return grid",
                    "audit": {
                        "protocol_clean": True,
                        "task_grouped": True,
                        "shared_solver_across_test_inputs": True,
                        "workspace_preflight": {
                            "passed": True,
                            "label_free_test_projection": True,
                        },
                    },
                    "stages": [],
                }
                for index, gold in enumerate(solutions)
            ]
        },
        "rot90": {
            "records": [
                {
                    "task_id": "t",
                    "test_index": index,
                    "attempt_1": gold,
                    "attempt_2": [[8]],
                    "attempt_1_source": "final_code",
                    "attempt_2_source": "post_code_direct_second_guess",
                    "training_ok_final": True,
                    "solver_source_final": f"def transform_{index}(grid): return grid",
                    "audit": {
                        "protocol_clean": True,
                        "task_grouped": True,
                        "shared_solver_across_test_inputs": True,
                        "workspace_preflight": {
                            "passed": True,
                            "label_free_test_projection": True,
                        },
                    },
                    "stages": [],
                }
                for index, gold in enumerate(transformed_gold)
            ]
        },
    }
    records = airv.aggregate_task(
        "t", task, solutions, ["identity", "rot90"], payloads
    )
    assert [record["attempt_1"] for record in records] == solutions
    assert all(record["airv_ranked_candidates"][0]["votes"] == 2 for record in records)
    assert "# AIRV view: identity" in records[0]["solver_source_final"]
    assert records[0]["audit"]["workspace_preflight"]["passed"] is True
    direct_rows = [
        row
        for row in records[0]["airv_ranked_candidates"]
        if row["representative_source"] == "post_code_direct_second_guess"
    ]
    assert all(not row["training_verified_views"] for row in direct_rows)
    assert airv.official_points(records) == (1.0, 1.0)


def test_aggregate_multi_query_vote_never_synthesizes_cross_query_mixture():
    task = {
        "train": [],
        "test": [{"input": [[0]]}, {"input": [[0]]}],
    }

    def row(test_index, attempt_1, attempt_2):
        return {
            "task_id": "t",
            "test_index": test_index,
            "attempt_1": [[attempt_1]],
            "attempt_2": [[attempt_2]],
            "attempt_1_source": "final_code",
            "attempt_2_source": "direct",
            "training_ok_final": True,
            "audit": {
                "protocol_clean": True,
                "task_grouped": True,
                "shared_solver_across_test_inputs": True,
            },
            "stages": [],
        }

    records = airv.aggregate_task(
        "t",
        task,
        [[[1]], [[2]]],
        ["identity", "rot90"],
        {
            "identity": {"records": [row(0, 1, 9), row(1, 2, 8)]},
            # Per-query voting would select q0=1 from attempt_1 and q1=8 from
            # attempt_2, even though no rollout emitted that task bundle.
            "rot90": {"records": [row(0, 1, 7), row(1, 4, 8)]},
        },
    )

    assert [record["attempt_1"] for record in records] == [[[1]], [[2]]]
    first_bundle = records[0]["airv_ranked_candidates"][0]["outputs"]
    assert first_bundle == [
        {"test_index": 0, "grid": [[1]]},
        {"test_index": 1, "grid": [[2]]},
    ]
    assert records[1]["airv_ranked_candidates"][0]["outputs"] == first_bundle
    assert all(
        candidate["task_atomic_bundle"]
        for record in records
        for candidate in record["airv_ranked_candidates"]
    )


def test_missing_or_unclean_view_fails_aggregate_audit_closed():
    records = airv.aggregate_task(
        "t",
        {"train": [], "test": [{"input": [[1]]}]},
        [[[2]]],
        ["identity", "vmirror"],
        {
            "identity": {
                "records": [
                    {
                        "task_id": "t",
                        "test_index": 0,
                        "attempt_1": [[2]],
                        "attempt_2": None,
                        "training_ok_final": True,
                        "audit": {
                            "protocol_clean": True,
                            "task_grouped": True,
                            "shared_solver_across_test_inputs": True,
                        },
                        "stages": [],
                    }
                ]
            },
            "vmirror": {"records": []},
        },
    )
    assert records[0]["attempt_1"] == [[2]]
    assert records[0]["audit"]["protocol_clean"] is False


def test_incomplete_view_is_rejected_atomically_for_every_query():
    task = {
        "train": [],
        "test": [{"input": [[1]]}, {"input": [[2]]}],
    }
    payload = {
        "records": [
            {
                "task_id": "t",
                "test_index": 0,
                "attempt_1": [[9]],
                "attempt_2": None,
                "attempt_1_source": "final_code",
                "training_ok_final": True,
                "audit": {
                    "protocol_clean": True,
                    "task_grouped": True,
                    "shared_solver_across_test_inputs": True,
                },
                "stages": [],
            }
        ]
    }
    records = airv.aggregate_task("t", task, [[[3]], [[4]]], ["identity"], {"identity": payload})
    assert [record["attempt_1"] for record in records] == [None, None]
    assert all(not record["audit"]["protocol_clean"] for record in records)
    assert all(
        record["audit"]["view_audits"]["identity"]["airv_validation_errors"]
        for record in records
    )


def test_protocol_unclean_view_cannot_contribute_candidates():
    task = {"train": [], "test": [{"input": [[1]]}]}
    payload = {
        "records": [
            {
                "task_id": "t",
                "test_index": 0,
                "attempt_1": [[2]],
                "attempt_2": [[3]],
                "attempt_1_source": "final_code",
                "training_ok_final": True,
                "audit": {
                    "protocol_clean": False,
                    "task_grouped": True,
                    "shared_solver_across_test_inputs": True,
                    "successful_forbidden_execution": [{"reasons": ["host_or_label_access"]}],
                },
                "stages": [{"name": "solver", "content": "diagnostic trace"}],
            }
        ]
    }
    record = airv.aggregate_task("t", task, [[[2]]], ["identity"], {"identity": payload})[0]
    assert record["attempt_1"] is None
    assert record["attempt_2"] is None
    assert record["audit"]["protocol_clean"] is False
    assert record["audit"]["successful_forbidden_execution"][0]["airv_view"] == "identity"
    assert record["stages"] == [
        {
            "name": "airv:identity:solver",
            "content": "diagnostic trace",
        }
    ]


def test_only_final_code_candidates_receive_training_verified_tiebreak():
    ranked = airv.rank_voted_candidates(
        [
            airv.Candidate([[1]], "rot90", "post_code_direct_top_guess", False, 1),
            airv.Candidate([[2]], "identity", "final_code", True, 1),
        ],
        view_order=["identity", "rot90"],
    )
    assert ranked[0]["grid"] == [[2]]
    assert ranked[0]["training_verified_views"] == ["identity"]


def test_official_points_fraction_each_query_within_its_task():
    records = [
        {"task_id": "a", "top1_correct": True, "top2_correct": True},
        {"task_id": "a", "top1_correct": False, "top2_correct": True},
        {"task_id": "b", "top1_correct": False, "top2_correct": False},
    ]
    assert airv.official_points(records) == (0.5, 1.0)


def test_resume_continues_matching_interrupted_nonempty_view(tmp_path, monkeypatch):
    args = airv_args(tmp_path)
    task = {"train": [], "test": [{"input": [[1]]}]}
    solutions = [[[2]]]
    job_root = args.run_root / "views" / "t" / "identity"
    job_root.mkdir(parents=True)
    manifest = airv._job_manifest(
        args, task_id="t", view="identity", task=task, solutions=solutions
    )
    airv._atomic_json(job_root / "airv_job_manifest.json", manifest)
    (job_root / "interrupted.marker").write_text("partial")

    class FakeProcess:
        pid = 999_999
        returncode = 0

        def __init__(self, command, **_kwargs):
            self.command = command

        def poll(self):
            return 0

        def communicate(self, timeout=None):
            del timeout
            output = Path(self.command[self.command.index("--output") + 1])
            output.write_text(
                json.dumps(
                    {
                        "summary": {"protocol_clean": True},
                        "records": [
                            {
                                "task_id": "t",
                                "test_index": 0,
                                "attempt_1": [[2]],
                                "attempt_2": None,
                                "audit": {
                                    "protocol_clean": True,
                                    "task_grouped": True,
                                    "shared_solver_across_test_inputs": True,
                                },
                            }
                        ],
                    }
                )
            )
            return "ok", ""

    monkeypatch.setattr(airv.subprocess, "Popen", FakeProcess)
    payload = airv._run_view_job(
        args, task_id="t", view="identity", task=task, solutions=solutions
    )
    assert payload["records"][0]["attempt_1"] == [[2]]
    assert payload["airv_driver"]["returncode"] == 0


def test_resume_rejects_changed_settings_before_reusing_results(tmp_path):
    args = airv_args(tmp_path)
    task = {"train": [], "test": [{"input": [[1]]}]}
    solutions = [[[2]]]
    job_root = args.run_root / "views" / "t" / "identity"
    job_root.mkdir(parents=True)
    manifest = airv._job_manifest(
        args, task_id="t", view="identity", task=task, solutions=solutions
    )
    manifest["settings"]["context_size"] = 123
    airv._atomic_json(job_root / "airv_job_manifest.json", manifest)
    (job_root / "result.json").write_text("{}")
    try:
        airv._run_view_job(
            args, task_id="t", view="identity", task=task, solutions=solutions
        )
    except RuntimeError as exc:
        assert "resume manifest mismatch" in str(exc)
    else:
        raise AssertionError("changed resume settings were accepted")
