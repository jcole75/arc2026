import base64
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_opencode_full_context_action_only_tokenization as action_audit  # noqa: E402
import build_qwen38_opencode_validation_context_bundle as context_builder  # noqa: E402
import run_qwen38_opencode_full_context_awbc_validation as validation_runner  # noqa: E402
import score_qwen38_opencode_full_context_awbc_validation as validation_scorer  # noqa: E402
import select_qwen38_opencode_full_context_awbc_v3_checkpoint as selector  # noqa: E402
from src.modules.opencode_arc_runner import SOLVER_STUB  # noqa: E402
import train_qwen38_opencode_full_context_awbc_checkpoint_arm as trainer  # noqa: E402


MASTER_CORPUS = ROOT / "eval_out/qwen38_opencode_full_context_awbc_v3_corpus_20260902"
MASTER_CORPUS_SHA256SUMS_SHA = "42c93cade2321a9a93d98453aa2bf848f1617f88e097da959b0e01b63ea0b04a"
CORPUS = ROOT / "eval_out/qwen38_opencode_full_context_action_bc_train18_v1_20260902"
CORPUS_SHA256SUMS_SHA = "d2359f7ea490d2fcff6784cf4803016d9fbeb79b2dd6aaf73842ada6da796d9b"
TOKENIZER = Path("/media/jcole75/8T/arc2026-runs/reference-qwen38-nvfp4-served-tokenizer-20260902")
TOKEN_AUDIT = CORPUS / "action_only_tokenization_audit.json"
TOKEN_AUDIT_SHA = "752b4fe2a2dedb03b6422e27512f0b9e81b58c02feb8bf98a6bfbc799662da44"
VALIDATION_CONTEXTS = ROOT / "eval_out/qwen38_opencode_target_free_validation_context5_v1_20260902"
VALIDATION_CONTEXTS_SHA256SUMS_SHA = "bcf4ba7cf440f5efbf0bd597cd63a9c0f2713dcb463446733f3a6e87a2760ca8"
PLAN = ROOT / "docs/experiments/qwen38_opencode_full_context_awbc_v3_sweep_plan_20260902.json"
PANEL = ROOT / "docs/experiments/qwen38_opencode_full_context_awbc_v3_fresh_gate16_panel_20260902.json"
CHALLENGES = ROOT / "data/arc-agi-2_evaluation_challenges.json"
LAUNCHER = ROOT / "scripts/launch_gh200b_qwen38_full_context_awbc_v3_20260902.sh"
BUNDLE = ROOT / "eval_out/qwen38_opencode_full_context_awbc_v3_remote_bundle_20260902"
COLLECTOR = ROOT / "scripts/collect_audit_qwen38_full_context_awbc_v3_20260902.sh"
REMOTE_SERVICE = ROOT / "scripts/arc-gh200b-qwen38-full-context-awbc-v3-20260902.service"
COLLECTOR_SERVICE = ROOT / "scripts/arc-collect-qwen38-full-context-awbc-v3-20260902.service"


def served_model_identity(plan: dict, plan_sha256: str) -> dict:
    config_sha = hashlib.sha256(b"{}").hexdigest()
    return {
        "schema_version": validation_runner.MODEL_IDENTITY_SCHEMA,
        "status": "PASS",
        "plan_sha256": plan_sha256,
        "base_model": {
            "revision": plan["model"]["revision"],
            "snapshot_marker_sha256": plan["model"]["snapshot_marker_sha256"],
        },
        "server": {
            "command_sha256": "1" * 64,
            "container_inspect_sha256": "2" * 64,
            "models_response_sha256": "3" * 64,
        },
        "models": {
            "qwen38-awbc-base": {"kind": "base"},
            **{
                f"fullctx_lr1e6_s{update}": {
                    "kind": "adapter",
                    "arm_id": "fullctx_lr1e6",
                    "update": update,
                    "adapter_config_sha256": config_sha,
                    "adapter_model_sha256": hashlib.sha256(f"adapter-{update}".encode()).hexdigest(),
                }
                for update in (2, 4, 9)
            },
        },
    }


def test_real_corpus_is_immutable_task_disjoint_and_exact_context():
    manifest = context_builder.verify_source(MASTER_CORPUS, MASTER_CORPUS_SHA256SUMS_SHA)
    training = [json.loads(line) for line in (MASTER_CORPUS / "train.jsonl").read_text().splitlines()]
    validation = [json.loads(line) for line in (MASTER_CORPUS / "validation.jsonl").read_text().splitlines()]

    assert len(training) == 18
    assert len(validation) == 5
    assert len({row["metadata"]["task_id"] for row in training}) == 15
    assert len({row["metadata"]["task_id"] for row in validation}) == 5
    assert {row["metadata"]["task_id"] for row in training}.isdisjoint(
        {row["metadata"]["task_id"] for row in validation}
    )
    assert manifest["action_alignment"]["full_production_context_alignment"] is True
    assert all(len(row["tools"]) == 9 and len(row["messages"]) >= 3 for row in training + validation)


def test_train_bundle_is_immutable_and_contains_no_validation_targets():
    trainer.verify_sha256s(CORPUS, CORPUS_SHA256SUMS_SHA)
    rows, manifest = trainer.read_rows(CORPUS)

    assert len(rows) == 18
    assert len({row["metadata"]["task_id"] for row in rows}) == 15
    assert all(row["split"] == "train" for row in rows)
    assert manifest["label_safety"] == {
        "query_labels_present": False,
        "test_outputs_present": False,
        "validation_actions_present": False,
        "validation_response_hashes_present": False,
        "validation_rows_present": False,
    }
    assert all(len(row["tools"]) == 9 and len(row["messages"]) >= 3 for row in rows)


def test_exact_weight_formula_supports_verifier_gain_and_shorter_full_pass():
    verifier_gain = {
        "before_verifier": {"passed": False, "pair_passes": 1, "mean_pair_cell_accuracy": 0.5},
        "after_verifier": {"passed": True, "pair_passes": 2, "mean_pair_cell_accuracy": 1.0},
        "before_solver_bytes": 500,
        "after_solver_bytes": 800,
    }
    shorter = {
        "before_verifier": {"passed": True, "pair_passes": 3, "mean_pair_cell_accuracy": 1.0},
        "after_verifier": {"passed": True, "pair_passes": 3, "mean_pair_cell_accuracy": 1.0},
        "before_solver_bytes": 1000,
        "after_solver_bytes": 500,
    }

    assert trainer.expected_selection_and_weight(verifier_gain) == ("verifier_improvement", 8.5)
    assert trainer.expected_selection_and_weight(shorter) == ("shorter_full_pass", 3.0)


def test_tool_argument_normalization_is_deep_copy_and_action_stable():
    row = json.loads((CORPUS / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    original = copy.deepcopy(row["messages"])
    normalized = trainer.normalized_messages(row["messages"])

    assert normalized is not row["messages"]
    assert row["messages"] == original
    calls = [call for message in normalized for call in message.get("tool_calls") or []]
    assert calls
    assert all(isinstance(call["function"]["arguments"], dict) for call in calls)
    assert sorted(trainer.action_hashes(normalized[-1])) == sorted(row["metadata"]["action_sha256s"])

    action_only = action_audit.action_only_message(row["messages"][-1])
    assert action_only["content"] == ""
    assert "reasoning" not in action_only and "reasoning_content" not in action_only
    assert trainer.action_hashes(action_only) == trainer.action_hashes(row["messages"][-1])
    assert row["messages"] == original


def test_corpus_validator_rejects_advantage_tamper(tmp_path: Path):
    copied = tmp_path / "corpus"
    copied.mkdir()
    for name in ("manifest.json", "train.jsonl", "action_only_tokenization_audit.json"):
        (copied / name).write_bytes((CORPUS / name).read_bytes())
    lines = (copied / "train.jsonl").read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[0])
    row["advantage_weight"] += 0.5
    lines[0] = json.dumps(row, ensure_ascii=False, sort_keys=True)
    (copied / "train.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = json.loads((copied / "manifest.json").read_text(encoding="utf-8"))
    manifest["files"]["train.jsonl"] = hashlib.sha256((copied / "train.jsonl").read_bytes()).hexdigest()
    (copied / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="selection or advantage weight mismatch"):
        trainer.read_rows(copied)


def test_plan_binds_single_action_only_recipe_and_exact_token_accounting():
    plan, _ = trainer.check_plan(
        PLAN,
        arm_id="fullctx_lr1e6",
        learning_rate=1e-6,
        corpus_manifest_sha256=CORPUS_SHA256SUMS_SHA,
        tokenization_audit_sha256=TOKEN_AUDIT_SHA,
    )
    assert plan["checkpointed_arms"] == [{"id": "fullctx_lr1e6", "learning_rate": 1e-6}]
    assert plan["token_accounting"]["maximum_tokens"] == 35_957
    assert plan["token_accounting"]["action_maximum_tokens"] == 1_234
    assert plan["training"]["checkpoints"] == [2, 4, 9]
    assert plan["training"]["final_reasoning_supervised"] is False
    assert plan["corpus"]["validation_rows_present"] is False
    assert plan["validation_generation"]["mounted_by_training_process"] is False
    assert plan["validation_generation"]["sampling"] == {
        "seeds": [20260902, 20260903],
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 20,
        "max_completion_tokens": 8192,
        "reasoning_effort": "xhigh",
        "enable_thinking": True,
        "tool_choice": "auto",
        "concurrency": 8,
        "request_attempts": 1,
        "request_timeout_seconds": 1200,
    }
    assert plan["resource_policy"]["gpu_launch_authorized"] is False


def test_plan_freezes_exact_validation_context_and_real_c8_admission():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    admission = plan["validation_generation"]["context_admission"]

    assert admission["schema_version"] == "qwen38-opencode-full-context-awbc-context-admission-v1"
    assert admission["context_size"] == 65_536
    assert admission["output_limit"] == 8_192
    assert admission["maximum_prompt_tokens"] == 22_364
    assert admission["longest_prompt_task_id"] == "31f7f899"
    assert admission["margin_tokens"] == 65_536 - 22_364 - 8_192
    assert admission["real_server_mixed_model_concurrency"] == 8
    assert admission["real_server_admission_required_before_validation_generation"] is True
    assert set(admission["rows"]) == {
        "16de56c4",
        "31f7f899",
        "3dc255db",
        "4c3d4a41",
        "d35bdbdc",
    }


def test_validation_context_admission_replays_exact_tokenizer_render():
    from transformers import AutoTokenizer

    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    expected = plan["validation_generation"]["context_admission"]
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    contexts = [
        json.loads(line)
        for line in (VALIDATION_CONTEXTS / "contexts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    observed = {}
    for context in contexts:
        task_id = context["metadata"]["task_id"]
        rendered = tokenizer.apply_chat_template(
            trainer.normalized_messages(context["messages"]),
            tools=context["tools"],
            add_generation_prompt=True,
            enable_thinking=True,
            tokenize=False,
        )
        token_ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        observed[task_id] = {
            "prompt_tokens": len(token_ids),
            "rendered_chars": len(rendered),
            "rendered_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
            "token_ids_sha256": hashlib.sha256(json.dumps(token_ids, separators=(",", ":")).encode()).hexdigest(),
        }

    assert observed == expected["rows"]
    assert max(observed, key=lambda task_id: observed[task_id]["prompt_tokens"]) == "31f7f899"
    assert max(row["prompt_tokens"] for row in observed.values()) + 8_192 < 65_536


def test_remote_launcher_is_fail_closed_and_gpu_inert_until_ownership_release():
    source = LAUNCHER.read_text(encoding="utf-8")

    for variable in (
        "AWBC_PRODUCTION_CONTAINER",
        "AWBC_PRODUCTION_CONTAINER_ID",
        "AWBC_PRODUCTION_MODEL_ID",
        "AWBC_PRODUCTION_IMAGE_ID",
        "AWBC_OWNERSHIP_RECEIPT_SHA256",
    ):
        assert f': "${{{variable}:?set from a fresh ownership audit}}"' in source
    assert "gpu_launch_authorized=false" not in source
    assert "GH200 is user-reserved" in source
    assert "*solutions*" in source
    assert "validation context with the pinned tokenizer" in source
    assert "real eight-way mixed base and LoRA server admission" in source
    assert "server_max_running >= 8" in source
    assert '"qwen38-awbc-base"' in source
    for update in (2, 4, 9):
        assert f'"fullctx_lr1e6_s{update}"' in source
    assert 'generated_action_executed": False' in source
    assert 'solutions_file_accepted": False' in source
    assert "trap cleanup EXIT INT TERM HUP" in source
    assert "restore_production" in source
    assert source.index("--preflight-only") < source.index("say 'stopping only the exact zero-request")
    assert source.index("c8_admission.json") < source.index("run_generation base")


def test_prepared_remote_bundle_is_exact_label_safe_and_inert():
    manifest_path = BUNDLE / "STAGE_SHA256SUMS"
    seen = set()
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        digest, relative = line.split(maxsplit=1)
        relative = relative.removeprefix("*")
        path = BUNDLE / relative
        assert path.is_file(), relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        seen.add(relative)

    assert "scripts/launch_gh200b_qwen38_full_context_awbc_v3_20260902.sh" in seen
    assert "reference-tokenizer/tokenizer.json" in seen
    assert "eval_out/qwen38_opencode_target_free_validation_context5_v1_20260902/contexts.jsonl" in seen
    assert not any("solution" in relative.lower() for relative in seen)
    assert not (BUNDLE / "ownership.env").exists()
    assert not (BUNDLE / "POST_RELEASE_OWNERSHIP.json").exists()
    receipt = (BUNDLE / "BUNDLE_COMPLETE").read_text(encoding="utf-8")
    assert "ownership_release_included=false" in receipt


def test_services_and_collector_require_post_release_ownership_receipt():
    remote_service = REMOTE_SERVICE.read_text(encoding="utf-8")
    collector_service = COLLECTOR_SERVICE.read_text(encoding="utf-8")
    collector = COLLECTOR.read_text(encoding="utf-8")

    assert (
        "EnvironmentFile=/home/ubuntu/arc2026-staged/qwen38-full-context-awbc-v3-20260902/ownership.env"
        in remote_service
    )
    assert "User=ubuntu" in remote_service
    assert (
        "EnvironmentFile=/home/jcole75/arc2026/eval_out/qwen38_opencode_full_context_awbc_v3_postrelease_ownership.env"
        in collector_service
    )
    assert "User=jcole75" in collector_service
    assert "set from a fresh ownership audit" in collector
    assert "AWBC_OWNERSHIP_RECEIPT_SHA256" in collector
    assert "REMOTE_COMPLETE" in collector and "SERVER_RESTORED" in collector
    assert "num_requests_running" in collector and "num_requests_waiting" in collector
    assert "training_demonstrations_only" in collector
    assert "solutions_file_accepted" in collector
    assert "arc-agi-2_evaluation_solutions" not in collector


def test_validation_runner_replays_sealed_context_contract(tmp_path: Path):
    plan, plan_sha256, sampling = validation_runner.check_plan(PLAN, VALIDATION_CONTEXTS)
    manifest, rows = validation_runner.verify_context_bundle(
        VALIDATION_CONTEXTS,
        VALIDATION_CONTEXTS_SHA256SUMS_SHA,
    )

    assert plan_sha256 == hashlib.sha256(PLAN.read_bytes()).hexdigest()
    assert sampling["seeds"] == [20260902, 20260903]
    assert manifest["task_ids"] == [row["metadata"]["task_id"] for row in rows]
    assert all(row["metadata"]["context_sha256"] for row in rows)
    assert plan["validation_generation"]["response_contract"]["generated_test_execution"] is False
    identity = served_model_identity(plan, plan_sha256)
    identity_path = tmp_path / "served-model-identity.json"
    identity_path.write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n")
    checked, identity_sha256, raw = validation_runner.check_model_identity(
        identity_path,
        model_id="fullctx_lr1e6_s4",
        plan=plan,
        plan_sha256=plan_sha256,
    )
    assert checked == identity
    assert identity_sha256 == hashlib.sha256(raw).hexdigest()


def test_frozen_request_must_exactly_match_context_and_sampling():
    _, _, sampling = validation_runner.check_plan(PLAN, VALIDATION_CONTEXTS)
    _, rows = validation_runner.verify_context_bundle(
        VALIDATION_CONTEXTS,
        VALIDATION_CONTEXTS_SHA256SUMS_SHA,
    )
    context = rows[0]
    payload = validation_runner.build_request_payload(
        context,
        seed=sampling["seeds"][0],
        model_id="qwen38-awbc-base",
        sampling=sampling,
    )
    body = validation_runner.encode_request_payload(payload)
    row = {
        "seed": sampling["seeds"][0],
        "request_body_b64": base64.b64encode(body).decode("ascii"),
        "request_body_sha256": hashlib.sha256(body).hexdigest(),
    }

    validation_scorer.verify_frozen_request(
        row,
        context=context,
        model_id="qwen38-awbc-base",
        sampling=sampling,
    )
    tampered = copy.deepcopy(row)
    altered = body.replace(b'"max_tokens":8192', b'"max_tokens":8191')
    tampered["request_body_b64"] = base64.b64encode(altered).decode("ascii")
    tampered["request_body_sha256"] = hashlib.sha256(altered).hexdigest()
    with pytest.raises(ValueError, match="differ from sealed context"):
        validation_scorer.verify_frozen_request(
            tampered,
            context=context,
            model_id="qwen38-awbc-base",
            sampling=sampling,
        )


def test_native_action_reconstruction_accepts_write_then_edit_and_keeps_text():
    payload = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": "done",
                    "reasoning_content": "verified against demonstrations",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "write",
                                "arguments": json.dumps(
                                    {
                                        "filePath": "/workspace/solver.py",
                                        "content": "def transform(grid):\n    return []\n",
                                    }
                                ),
                            }
                        },
                        {
                            "function": {
                                "name": "edit",
                                "arguments": {
                                    "filePath": "/workspace/solver.py",
                                    "oldString": "return []",
                                    "newString": "return grid",
                                    "replaceAll": False,
                                },
                            }
                        },
                    ],
                },
            }
        ]
    }

    result = validation_scorer.reconstruct_native_actions(payload)

    assert result["valid"] is True
    assert result["source"] == "def transform(grid):\n    return grid\n"
    assert [row["tool"] for row in result["actions"]] == ["write", "edit"]
    assert result["assistant_content_nonempty"] is True
    assert result["reasoning_content_nonempty"] is True


def test_native_action_reconstruction_rejects_nonmutation_tool():
    payload = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "tool_calls": [
                        {
                            "function": {
                                "name": "bash",
                                "arguments": {"command": "python tests.py"},
                            }
                        }
                    ]
                },
            }
        ]
    }

    result = validation_scorer.reconstruct_native_actions(payload)

    assert result["valid"] is False
    assert "solver.py" in result["error"] or "non-mutation" in result["error"]


def test_generation_selector_uses_quality_or_token_path_not_cross_entropy():
    base = {
        "summary": {
            "native_action_valid_rate": 0.8,
            "verifier_improving_tasks": 3,
            "full_demonstration_pass_tasks": 2,
            "completion_tokens": 10_000,
        }
    }
    efficient = {
        "audit": {
            "summary": {
                "native_action_valid_rate": 0.8,
                "verifier_improving_tasks": 3,
                "full_demonstration_pass_tasks": 2,
                "verifier_regression_samples": 0,
                "completion_tokens": 8_500,
            }
        }
    }
    quality = copy.deepcopy(efficient)
    quality["audit"]["summary"].update({"full_demonstration_pass_tasks": 3, "completion_tokens": 10_500})
    regression = copy.deepcopy(quality)
    regression["audit"]["summary"]["verifier_regression_samples"] = 1

    assert selector.eligibility(efficient, base) == (True, [])
    assert selector.eligibility(quality, base) == (True, [])
    eligible, reasons = selector.eligibility(regression, base)
    assert eligible is False
    assert "verifier_regression_observed" in reasons


def test_host_scorer_smoke_uses_no_solutions_and_training_only_verifier(tmp_path: Path):
    if not Path("/usr/bin/bwrap").is_file():
        pytest.skip("bubblewrap is unavailable")
    plan, plan_sha256, sampling = validation_runner.check_plan(PLAN, VALIDATION_CONTEXTS)
    manifest, contexts = validation_runner.verify_context_bundle(
        VALIDATION_CONTEXTS,
        VALIDATION_CONTEXTS_SHA256SUMS_SHA,
    )
    model_id = "qwen38-awbc-base"
    identity = served_model_identity(plan, plan_sha256)
    identity_bytes = (json.dumps(identity, indent=2, sort_keys=True) + "\n").encode()
    response = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call-test",
                            "type": "function",
                            "function": {
                                "name": "write",
                                "arguments": json.dumps({"filePath": "/workspace/solver.py", "content": SOLVER_STUB}),
                            },
                        }
                    ],
                },
            }
        ],
        "usage": {"completion_tokens": 10},
    }
    response_body = json.dumps(response, separators=(",", ":")).encode()
    records = []
    for seed in sampling["seeds"]:
        for context in contexts:
            task_id = context["metadata"]["task_id"]
            request_payload = validation_runner.build_request_payload(
                context,
                seed=seed,
                model_id=model_id,
                sampling=sampling,
            )
            request_body = validation_runner.encode_request_payload(request_payload)
            records.append(
                {
                    "task_id": task_id,
                    "seed": seed,
                    "model_id": model_id,
                    "context_sha256": context["metadata"]["context_sha256"],
                    "before_solver_sha256": context["metadata"]["before_solver_sha256"],
                    "request_attempts": 1,
                    "request_error": None,
                    "request_body_b64": base64.b64encode(request_body).decode("ascii"),
                    "request_body_sha256": hashlib.sha256(request_body).hexdigest(),
                    "response_body_b64": base64.b64encode(response_body).decode("ascii"),
                    "response_body_sha256": hashlib.sha256(response_body).hexdigest(),
                    "response_frozen": True,
                    "usage": {"completion_tokens": 10},
                    "generated_action_executed": False,
                    "host_verifier_executed": False,
                }
            )
    generated = {
        "schema_version": validation_runner.OUTPUT_SCHEMA,
        "status": "complete",
        "plan_sha256": plan_sha256,
        "inputs": {
            "contexts_sha256s_sha256": plan["validation_generation"]["sha256sums_sha256"],
            "contexts_jsonl_sha256": plan["validation_generation"]["contexts_jsonl_sha256"],
            "task_ids": manifest["task_ids"],
            "model_id": model_id,
            "seeds": sampling["seeds"],
        },
        "sampling": sampling,
        "served_model_identity_sha256": hashlib.sha256(identity_bytes).hexdigest(),
        "served_model_identity_file_b64": base64.b64encode(identity_bytes).decode("ascii"),
        "served_model_identity": identity,
        "label_safety": {
            "solutions_file_accepted": False,
            "target_actions_available": False,
            "generated_action_executed": False,
            "host_verifier_executed": False,
            "verification_feedback_returned_to_model": False,
        },
        "records": records,
        "wall_seconds": 1.0,
        "counts": {
            "requests": 10,
            "request_errors": 0,
            "frozen_responses": 10,
            "completion_tokens": 100,
        },
    }
    generated_path = tmp_path / "generated.json"
    generated_path.write_text(json.dumps(generated), encoding="utf-8")
    output = tmp_path / "audit.json"

    assert (
        validation_scorer.main(
            [
                "--generated",
                str(generated_path),
                "--plan-path",
                str(PLAN),
                "--contexts-root",
                str(VALIDATION_CONTEXTS),
                "--challenges",
                str(CHALLENGES),
                "--scratch-root",
                str(tmp_path / "scratch"),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["summary"]["native_action_valid_samples"] == 10
    assert report["summary"]["verifier_improving_tasks"] == 0
    assert report["summary"]["full_demonstration_pass_tasks"] == 0
    assert report["summary"]["verifier_regression_samples"] == 0
    assert report["label_safety"]["solutions_file_accepted"] is False
    assert report["label_safety"]["test_inputs_executed"] is False


def test_selector_end_to_end_uses_2_4_9_generation_audits(tmp_path: Path):
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    plan_sha256 = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    validation = plan["validation_generation"]
    task_ids = json.loads((VALIDATION_CONTEXTS / "manifest.json").read_text())["task_ids"]
    safety = {
        "solutions_file_accepted": False,
        "query_labels_used": False,
        "test_inputs_executed": False,
        "training_demonstrations_only": True,
        "host_verification_after_all_model_responses_frozen": True,
        "verification_feedback_returned_to_model": False,
    }
    identity = served_model_identity(plan, plan_sha256)
    identity_bytes = (json.dumps(identity, indent=2, sort_keys=True) + "\n").encode()
    identity_sha256 = hashlib.sha256(identity_bytes).hexdigest()

    def audit(path: Path, model_id: str, summary: dict[str, float | int]) -> None:
        payload = {
            "schema_version": selector.AUDIT_SCHEMA,
            "status": "complete",
            "plan_sha256": plan_sha256,
            "inputs": {
                "contexts_sha256s_sha256": validation["sha256sums_sha256"],
                "contexts_jsonl_sha256": validation["contexts_jsonl_sha256"],
                "challenges_sha256": validation["challenges_sha256"],
                "task_ids": task_ids,
                "model_id": model_id,
                "seeds": validation["sampling"]["seeds"],
            },
            "sampling": validation["sampling"],
            "served_model_identity_sha256": identity_sha256,
            "served_model_identity": identity,
            "label_safety": safety,
            "summary": {"tasks": 5, "samples": 10, **summary},
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    common = {
        "native_action_valid_rate": 0.8,
        "verifier_improving_tasks": 3,
        "full_demonstration_pass_tasks": 2,
        "verifier_regression_samples": 0,
        "completion_tokens": 10_000,
        "generation_wall_seconds": 10.0,
    }
    base_audit = tmp_path / "base.json"
    audit(base_audit, "qwen38-awbc-base", common)
    summaries = {
        2: {**common, "completion_tokens": 8_500},
        4: {**common, "full_demonstration_pass_tasks": 1},
        9: {**common, "full_demonstration_pass_tasks": 3, "completion_tokens": 10_500},
    }
    checkpoint_audits = {}
    for update, summary in summaries.items():
        path = tmp_path / f"checkpoint-{update}.json"
        audit(path, f"fullctx_lr1e6_s{update}", summary)
        checkpoint_audits[update] = path

    arm = tmp_path / "arm"
    arm.mkdir()
    (arm / "COMPLETE").write_text("complete\n")
    (arm / "training_receipt.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "schema_version": selector.TRAINER_SCHEMA,
                "arm_id": "fullctx_lr1e6",
                "plan_sha256": plan_sha256,
                "corpus_manifest_sha256": plan["corpus"]["sha256sums_sha256"],
                "tokenization_audit_sha256": plan["tokenizer"]["tokenization_audit_sha256"],
                "trainer_sha256": "a" * 64,
                "hyperparameters": {
                    "learning_rate": 1e-6,
                    "checkpoints": [2, 4, 9],
                    "action_only_final_turn_loss": True,
                    "final_reasoning_supervised": False,
                    "selective_logits": True,
                },
                "label_safety": {"query_labels_used": False, "evaluation_labels_used": False},
            }
        )
    )
    (arm / "loss.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "trace": [
                    {
                        "update": update,
                        "gradient_norm": 1.0,
                        "microsteps": [
                            {"raw_loss": 1.0, "weighted_loss": 1.0},
                            {"raw_loss": 1.0, "weighted_loss": 1.0},
                        ],
                    }
                    for update in range(1, 10)
                ],
            }
        )
    )
    for update in (2, 4, 9):
        adapter = arm / f"checkpoint-{update}" / "adapter"
        adapter.mkdir(parents=True)
        (adapter / "adapter_config.json").write_text("{}")
        (adapter / "adapter_model.safetensors").write_bytes(f"adapter-{update}".encode())
    output = tmp_path / "selection.json"
    arguments = [
        "--plan-path",
        str(PLAN),
        "--base-audit",
        str(base_audit),
        "--arm-output",
        f"fullctx_lr1e6={arm}",
        "--output",
        str(output),
    ]
    for update in (2, 4, 9):
        arguments.extend(
            [
                "--checkpoint-audit",
                f"fullctx_lr1e6:{update}={checkpoint_audits[update]}",
            ]
        )

    assert selector.main(arguments) == 0
    selection = json.loads(output.read_text(encoding="utf-8"))
    assert selection["decision"] == "ADVANCE_TO_MATCHED_PRODUCTION_OPENCODE"
    assert selection["selected_checkpoint"]["update"] == 9
    assert selection["promotion"] is False
    assert selection["label_safety"]["cross_entropy_used_for_selection"] is False


def test_corpus_preflight_replays_exact_rendering_without_cuda(tmp_path: Path):
    command = [
        sys.executable,
        str(ROOT / "scripts/train_qwen38_opencode_full_context_awbc_checkpoint_arm.py"),
        "--model-path",
        str(tmp_path / "intentionally-unread-model"),
        "--tokenizer-path",
        str(TOKENIZER),
        "--corpus",
        str(CORPUS),
        "--expected-corpus-manifest-sha256",
        CORPUS_SHA256SUMS_SHA,
        "--tokenization-audit-path",
        str(TOKEN_AUDIT),
        "--expected-tokenization-audit-sha256",
        TOKEN_AUDIT_SHA,
        "--plan-path",
        str(PLAN),
        "--arm-id",
        "fullctx_lr1e6",
        "--learning-rate",
        "1e-6",
        "--output-dir",
        str(tmp_path / "not-created"),
        "--progress-path",
        str(tmp_path / "not-created-progress.json"),
        "--corpus-preflight-only",
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=60)
    receipt = json.loads(completed.stdout)

    assert receipt["status"] == "PASS"
    assert receipt["cuda_touched"] is False
    assert receipt["model_checked"] is False
    assert receipt["longest_tokens"] == 35_957
    assert receipt["longest_action_tokens"] == 881
    assert receipt["training_examples"] == 18
    assert receipt["validation_examples_mounted"] == 0
    assert receipt["validation_targets_mounted"] is False
    assert receipt["action_only_final_turn_loss"] is True
    assert receipt["final_reasoning_supervised"] is False
    assert receipt["task_balanced_weighting"] is True
    assert not (tmp_path / "not-created").exists()


def test_validation_context_bundle_removes_every_final_target_response():
    manifest = json.loads((VALIDATION_CONTEXTS / "manifest.json").read_text(encoding="utf-8"))
    sums = VALIDATION_CONTEXTS / "SHA256SUMS"
    assert hashlib.sha256(sums.read_bytes()).hexdigest() == VALIDATION_CONTEXTS_SHA256SUMS_SHA
    for line in sums.read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        assert hashlib.sha256((VALIDATION_CONTEXTS / name).read_bytes()).hexdigest() == digest
    stored = [json.loads(line) for line in (VALIDATION_CONTEXTS / "contexts.jsonl").read_text().splitlines()]
    source = [json.loads(line) for line in (MASTER_CORPUS / "validation.jsonl").read_text().splitlines()]

    assert stored == context_builder.build_rows(MASTER_CORPUS)
    assert len(stored) == len(source) == 5
    assert manifest["separation"]["final_assistant_response_present"] is False
    assert manifest["separation"]["target_action_hashes_present"] is False
    for context, original in zip(stored, source, strict=True):
        assert context["messages"] == original["messages"][:-1]
        assert context["messages"][-1] != original["messages"][-1]
        assert set(context["metadata"]).isdisjoint(context_builder.PROHIBITED_METADATA_KEYS)


def test_length_bucket_schedule_is_one_epoch_and_interleaves_extremes():
    examples = [
        trainer.Example(
            task_id=f"task-{index}",
            split="train",
            input_ids=[],
            labels=[],
            token_count=index,
            assistant_tokens=1,
            raw_advantage_weight=1.0,
            normalized_advantage_weight=1.0,
            example_sha256=str(index),
        )
        for index in range(18)
    ]
    order = trainer.interleaved_length_bucket_order(examples)
    assert sorted(order) == list(range(18))
    assert all(order[index] < 6 for index in range(0, 18, 3))
    assert all(6 <= order[index] < 12 for index in range(1, 18, 3))
    assert all(order[index] >= 12 for index in range(2, 18, 3))


def test_fresh_gate_panel_is_deterministic_and_excludes_documented_tasks():
    panel = json.loads(PANEL.read_text(encoding="utf-8"))
    challenges_path = ROOT / panel["source"]["path"]
    challenges = json.loads(challenges_path.read_text(encoding="utf-8"))
    exclusions_path = ROOT / panel["selection"]["exclusion_snapshot_path"]
    excluded = set(exclusions_path.read_text(encoding="utf-8").splitlines())
    salt = panel["selection"]["salt"]
    ordered = sorted(
        set(challenges) - excluded,
        key=lambda task_id: hashlib.sha256(f"{salt}:{task_id}".encode()).hexdigest(),
    )

    assert hashlib.sha256(challenges_path.read_bytes()).hexdigest() == panel["source"]["sha256"]
    assert hashlib.sha256(exclusions_path.read_bytes()).hexdigest() == panel["selection"]["exclusion_snapshot_sha256"]
    assert (
        hashlib.sha256(("\n".join(ordered) + "\n").encode()).hexdigest() == panel["selection"]["eligible_order_sha256"]
    )
    assert panel["development"]["task_ids"] == ordered[:8]
    assert panel["confirmation"]["task_ids"] == ordered[8:16]
    assert set(ordered[:16]).isdisjoint(excluded)
