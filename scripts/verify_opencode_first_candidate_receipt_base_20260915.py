#!/usr/bin/env python3
"""Run local integration gates for the prepared verifier-receipt base."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("/media/jcole75/8T/arc2026-runs")
SOURCE = RUNS / "opencode_rlm27_ctx65k_n30_c15_default_compaction_seed20260910_20260914_v1_prepared/bundle"
BUNDLE = RUNS / "opencode_rlm27_first_candidate_receipt_instrumented_base_20260915_prepared/bundle"
OUTPUT = ROOT / "docs/experiments/opencode_first_candidate_receipt_base_verification_20260915.json"


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def main() -> None:
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(BUNDLE), str(BUNDLE / "scripts")]
    protocol = load(BUNDLE / "scripts/eval_opencode_precommit_reconcile_arc2.py", "receipt_eval")
    builder = load(BUNDLE / "scripts/run_rlm_vision_pair.py", "receipt_builder")
    stub = b"def transform(grid):\n    raise NotImplementedError\n"
    candidate = b"def transform(grid):\n    return [list(row) for row in grid]\n"
    with tempfile.TemporaryDirectory() as raw:
        scratch = Path(raw) / "scratch"
        scratch.mkdir()
        config = {"agent": {"build": {"options": {"chat_template_kwargs": {"enable_thinking": True}}}}}
        for name, value in {
            "README.md": "training only\n",
            "opencode.json": json.dumps(config),
            "tests.py": "raise SystemExit(1)\n",
            "arc_data.json": json.dumps({"train": [{"input": [[0]], "output": [[1]]}]}),
            "solver.py": stub.decode(),
        }.items():
            (scratch / name).write_text(value)
        fixture = protocol.create_host_fixture(scratch)
        verifier_calls = []

        def verify(path, command, **kwargs):
            verifier_calls.append((Path(path), list(command), dict(kwargs)))
            return SimpleNamespace(
                returncode=1,
                stdout="training pair 0: MISMATCH matched=0/1\ntraining verification failed\n",
                stderr="",
            )

        def fake_agent(path, **kwargs):
            assert kwargs["stop_validator"](stub) is False
            assert kwargs["stop_validator"](candidate) is True
            (scratch / "solver.py").write_bytes(b"# mutation after callback\n")
            sandbox = scratch / ".sandbox"
            sandbox.mkdir(exist_ok=True)
            events = sandbox / "events.jsonl"
            errors = sandbox / "stderr.log"
            events.write_text("{}\n")
            errors.write_text("")
            return {
                "event_log": str(events),
                "stderr_log": str(errors),
                "usage": {"steps": 1},
                "stop_reason": "validated_watch",
            }, "", []

        protocol._run_solver_command = verify
        protocol.harness.run_opencode_agent = fake_agent
        args = SimpleNamespace(
            stage_timeout=float("inf"),
            atomic_commit_tool=False,
            raw_tool_recovery_rounds=0,
            max_agent_steps=0,
            max_unmodified_solver_steps=0,
            base_url="http://localhost:1",
            model_id="test",
            opencode_bin="/nonexistent",
            opencode_sandbox=False,
            sandbox_network_mode="isolated",
            sandbox_python_bin=None,
            sandbox_python_prefix=None,
            bwrap_bin="/usr/bin/bwrap",
            opencode_variant="xhigh",
            context_compaction_threshold_chars=0,
            context_compaction_tail_chars=0,
        )
        result = protocol.run_stage(
            scratch,
            name="no_write_rescue",
            prompt="synthetic",
            session_id="same-session",
            stop_path=None,
            args=args,
            host_fixture=fixture,
            stop_on_training_pass=True,
            stop_after_first_nonstub=True,
        )
        captured = result["model_result"]["first_candidate_stop"]
        receipt = captured["verifier_receipt"]
        assert len(verifier_calls) == 1
        assert captured["source_sha256"] == hashlib.sha256(candidate).hexdigest()
        assert receipt["candidate_source_sha256"] == captured["source_sha256"]
        assert receipt["diagnostics_complete"] is True
        assert "MISMATCH" in receipt["diagnostics"]["stdout"]["text"]
        assert (scratch / "solver.py").read_bytes() == candidate

        fixture_dir = Path(fixture["host_fixture_dir"])
        host_context = protocol.candidate_receipt.fixture_context_identity(
            {name: fixture_dir / name for name in ("arc_data.json", "tests.py")},
            python_bin="/usr/bin/python3",
            sandbox_mode="isolated",
        )
        scratch_context = protocol.candidate_receipt.fixture_context_identity(
            {name: scratch / name for name in ("arc_data.json", "tests.py")},
            python_bin="/usr/bin/python3",
            sandbox_mode="isolated",
        )
        assert host_context["identity_sha256"] == scratch_context["identity_sha256"]
        control_prompt, disabled = protocol.candidate_receipt.render_repair_prompt(
            enabled=False,
            receipt=receipt,
            solver_source=candidate,
            context_identity=scratch_context,
        )
        treatment_prompt, delivered = protocol.candidate_receipt.render_repair_prompt(
            enabled=True,
            receipt=receipt,
            solver_source=candidate,
            context_identity=scratch_context,
        )
        assert control_prompt == protocol.candidate_receipt.CONTROL_REPAIR_PROMPT
        assert disabled["reason"] == "disabled"
        assert delivered["delivered"] is True
        assert "MISMATCH" in treatment_prompt
        assert "Run the unchanged tests.py" not in treatment_prompt

    plan = json.loads((BUNDLE / "PLAN.json").read_text())
    arm = plan["arms"][0]
    plan["first_candidate_verifier_receipt"] = False
    control_argv = builder.generation_command(plan, arm, Path("/tmp/control"), BUNDLE)
    plan["first_candidate_verifier_receipt"] = True
    treatment_argv = builder.generation_command(plan, arm, Path("/tmp/treatment"), BUNDLE)
    normalized_control = [value.replace("/tmp/control", "<OUT>") for value in control_argv]
    normalized_treatment = [value.replace("/tmp/treatment", "<OUT>") for value in treatment_argv]
    assert normalized_treatment.count("--first-candidate-verifier-receipt") == 1
    normalized_treatment.remove("--first-candidate-verifier-receipt")
    assert normalized_control == normalized_treatment

    source_text = (SOURCE / "scripts/eval_opencode_precommit_reconcile_arc2.py").read_text()
    target_text = (BUNDLE / "scripts/eval_opencode_precommit_reconcile_arc2.py").read_text()
    assert source_text.count("_run_solver_command(") == target_text.count("_run_solver_command(")
    payload = {
        "schema": "opencode-first-candidate-receipt-base-verification-v1",
        "status": "passed_local_integration_gates",
        "bundle": str(BUNDLE),
        "query_labels_deployed": False,
        "checks": {
            "one_existing_host_verifier_invocation": True,
            "candidate_source_bound": True,
            "protected_fixture_context_bound": True,
            "bounded_verbatim_diagnostic_retained": True,
            "captured_candidate_restored_after_callback": True,
            "disabled_control_prompt_byte_identical": True,
            "enabled_command_differs_only_by_receipt_flag": True,
            "no_additional_verifier_invocation_site": True,
            "later_test_commands_not_blocked": True,
        },
        "limit": "Synthetic local integration; no model inference or score evidence.",
    }
    OUTPUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(OUTPUT)


if __name__ == "__main__":
    main()
