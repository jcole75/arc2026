#!/usr/bin/env python3
"""Finish user-authorized C1d, observing the existing retry before taking any GPU lock."""
import argparse
import fcntl
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.opsd.common import file_hash, now, read_json, write_json
from scripts.opsd.continue_c1c_h100_20261011 import C1B, PY, ROOT, Pipeline
from scripts.opsd.hinted_dataset import lengths
from scripts.rft.trace_rows import check_disjoint, no_eval_gain, read_rows

BUDGET_SECONDS = 32400
CLEANUP_MARGIN = 90


def verify_filtered(source, filtered, cap):
    """Compare entire row objects; filtering must never alter targets or masks."""
    original = read_rows(source, 49152, True)
    kept = read_rows(filtered, cap, True)
    expected = [r for r in original if len(r["input_ids"]) <= cap]
    if kept != expected:
        raise ValueError("Capped rows differ from the exact whole-row filter: " + str(filtered))
    return kept, {"source_sha256": file_hash(source), "sha256": file_hash(filtered),
                  "original_rows": len(original), "kept_rows": len(kept),
                  "dropped_rows": len(original) - len(kept),
                  "original_tasks": len({r["task"] for r in original}),
                  "kept_tasks": len({r["task"] for r in kept}),
                  "input_tokens": sum(len(r["input_ids"]) for r in kept),
                  "target_tokens": sum(sum(r["loss_mask"][1:]) for r in kept),
                  "lengths": lengths([len(r["input_ids"]) for r in kept])}


def training_outcome(guard, receipt, log, adapter_exists, output):
    """Separate measured gate failures from OOM/crash/deadline stops."""
    if receipt is not None and receipt.get("final") is True:
        baseline = receipt["baseline_eval_loss"]
        best = receipt["best_eval_loss"]
        minimum = receipt["min_eval_improvement"]
        initial = [r for r in log if r.get("step") == 0]
        if len(initial) != 1 or initial[0]["eval_loss"] != baseline:
            raise ValueError("Training receipt and step-0 baseline disagree")
        measured = [r["eval_loss"] for r in log if "eval_loss" in r]
        if best != min(measured):
            raise ValueError("Training receipt and measured best loss disagree")
        if no_eval_gain(baseline, best, minimum):
            return "experimental_failure", "Held-out improvement is below the configured minimum"
        if (receipt.get("passed_loss_gate") is not True or receipt.get("task_disjoint") is not True
                or receipt.get("seen_train_rows") != receipt.get("train_rows")):
            return "infrastructure", "Terminal training receipt lacks full task-disjoint coverage/pass"
        if guard.get("reason") != "completed" or guard.get("returncode") != 0:
            return "infrastructure", "Loss measured but trainer did not finish cleanly: " + guard["reason"]
        if not adapter_exists:
            return "infrastructure", "Loss passed but best adapter weights/config are missing"
        return "passed", "Held-out loss and complete row coverage passed"
    if "CUDA out of memory" in output or "torch.OutOfMemoryError" in output:
        return "oom", "CUDA OOM before terminal held-out gate"
    return "infrastructure", "Training has no terminal loss receipt: " + guard.get("reason", "unknown")


def paired_pass(comparison):
    p = comparison["paired"]
    b = comparison["base_completeness"]
    c = comparison["candidate_completeness"]
    # Arm (e)'s five recorded API failures are excluded symmetrically. Every
    # reference output with known usage must have a completed candidate pair.
    expected = b["records"] - len(b["errors_or_unknown_tokens"])
    complete = (not b["missing"] and not c["missing"] and p["shared_outputs"] == expected)
    passed = bool(complete and p["paired_new_solves"] > 0
                  and p["base_tokens_per_solve"] is not None
                  and p["candidate_tokens_per_solve"] is not None
                  and p["candidate_tokens_per_solve"] <= p["base_tokens_per_solve"])
    return complete, passed


class Continuation(Pipeline):
    def __init__(self):
        super().__init__()
        self.events = ROOT / "c1d_events.jsonl"
        self.active_training = None
        self.audit = ROOT / "c1d"
        self.audit.mkdir(exist_ok=True)

    def gpu_used(self):
        paths = [ROOT / "gate2_retry/guard.json", ROOT / "gate2_retry2/guard.json"]
        paths += list(ROOT.glob("gate[34]*/guard.json"))
        return sum(read_json(p)["elapsed_seconds"] for p in paths if p.exists())

    def finish(self, verdict, gate, reason, **extra):
        write_json(ROOT / "c1d_terminal.json", {"created_ct": now(), "verdict": verdict,
            "first_failed_experimental_gate": gate if verdict == "NO-GO" else None,
            "incomplete_gate": gate if verdict == "INFRASTRUCTURE STOP" else None,
            "reason": reason, "gpu_seconds": self.gpu_used(), "gpu_budget_seconds": BUDGET_SECONDS,
            "active_training": str(self.active_training) if self.active_training else None, **extra})
        self.event(state="terminal", verdict=verdict, gate=gate, reason=reason)

    def intake(self, stage, cap, suffix):
        frozen = read_json(self.data / "dataset_receipt.json")
        sets, rows = {}, {}
        for role in ("train", "validation"):
            original = self.data / (role + ".jsonl")
            if file_hash(original) != frozen["sets"][role]["sha256"]:
                raise ValueError("Original frozen " + role + " rows drifted")
            rows[role], sets[role] = verify_filtered(original, stage / (role + suffix + ".jsonl"), cap)
        check_disjoint(rows["train"], rows["validation"])
        proof = read_json(ROOT / "gate1_proof/run/adapter_check.json")
        if proof.get("passed") is not True or proof.get("purpose") != "overfit":
            raise ValueError("Inherited gate 1 serving proof did not pass")
        result = {"created_ct": now(), "cap": cap, "sets": sets, "task_disjoint": True,
                  "gate1_proof_sha256": file_hash(ROOT / "gate1_proof/run/adapter_check.json")}
        write_json(self.audit / (stage.name + "_intake.json"), result)
        self.event(stage=stage.name, state="intake_passed", audit=result)

    def await_retry(self, stage):
        self.active_training = stage / "lora"
        self.event(stage=stage.name, state="monitor_existing_guard")
        observed = None
        while not (stage / "guard.json").exists():
            log = stage / "lora/train_log.jsonl"
            if log.exists():
                records = [json.loads(l) for l in log.read_text().splitlines(keepends=True)
                           if l.endswith("\n") and l.strip()]
                if records and records[-1].get("step") != observed:
                    observed = records[-1]["step"]
                    self.event(stage=stage.name, state="progress", record=records[-1])
            time.sleep(5)
        guard = read_json(stage / "guard.json")
        # Receipt is emitted after FINISH; do not advance on an incomplete
        # receipt, stale guard, or a still-held previous GPU process.
        schedule = Path("/home/ubuntu/H100_SCHEDULE.md").read_text()
        job = "c1d_gate2_retry24k_h100_20261011" if stage.name == "gate2_retry" else "c1d_gate2_retry16k_h100_20261011"
        if ("ARC-2: FINISH " + job + " ") not in schedule:
            raise ValueError("Guard receipt lacks its matching H100 FINISH line")
        self.event(stage=stage.name, state="guard_finished", guard=guard)
        time.sleep(1)
        return guard

    def inspect_training(self, stage, guard):
        receipt = read_json(stage / "lora/training_receipt.json") if (stage / "lora/training_receipt.json").exists() else None
        log = [json.loads(l) for l in (stage / "lora/train_log.jsonl").read_text().splitlines()] if (stage / "lora/train_log.jsonl").exists() else []
        files = [stage / "lora/best" / name for name in ("adapter_model.safetensors", "adapter_config.json")]
        output = (stage / "launch.out").read_text(errors="replace")
        result = training_outcome(guard, receipt, log, all(p.is_file() and p.stat().st_size for p in files), output)
        self.event(stage=stage.name, state="training_checked", outcome=result, training_receipt=receipt)
        return result

    def guard(self, stage, command, seconds, container=None, cost_basis=None, check=True):
        remaining = int(BUDGET_SECONDS - self.gpu_used() - CLEANUP_MARGIN)
        if remaining < 120:
            raise RuntimeError("Remaining C1d GPU budget is below 120s plus cleanup margin")
        stage_root = ROOT / stage
        stage_root.mkdir()
        deadline = min(seconds, remaining, 30000)
        cmd = ["python3", self.code / "opsd/gpu_guard.py", "--host-policy", "h100",
               "--schedule", "/home/ubuntu/H100_SCHEDULE.md", "--lock", "/home/ubuntu/h100_gpu.lock",
               "--deadline-seconds", deadline, "--job", "c1d_" + stage + "_h100_20261011",
               "--receipt", stage_root / "guard.json"]
        if deadline > 3600:
            basis = "Arm (e) measured 21054s; 30000s ceiling limited by remaining C1d 9h budget" if stage == "gate4" else cost_basis
            cmd += ["--cost-basis", basis]
        if container:
            cmd += ["--owned-container", container]
        self.run(stage, cmd + ["--"] + list(command), check=False)
        value = read_json(stage_root / "guard.json")
        if self.gpu_used() > BUDGET_SECONDS:
            raise RuntimeError("C1d guard time exceeded the total GPU budget")
        return value["returncode"]

    def retry16k(self, previous_guard):
        stage = ROOT / "gate2_retry2"
        stage.mkdir()
        receipt = {"cap": 16384, "sets": {}}
        for role in ("train", "validation"):
            original = self.data / (role + ".jsonl")
            lines = [l for l in original.read_text().splitlines(keepends=True) if l.strip()]
            kept = [l for l in lines if len(json.loads(l)["input_ids"]) <= 16384]
            (stage / (role + "_16k.jsonl")).write_text("".join(kept))
            receipt["sets"][role] = {"rows": len(lines), "kept": len(kept), "dropped": len(lines) - len(kept)}
        write_json(stage / "row_filter.json", receipt)
        self.intake(stage, 16384, "_16k")
        command = list(previous_guard["command"])
        for flag, value in (("--rows", stage / "train_16k.jsonl"), ("--eval-data", stage / "validation_16k.jsonl"),
                            ("--out", stage / "lora"), ("--max-len", "16384")):
            command[command.index(flag) + 1] = str(value)
        remaining = int(BUDGET_SECONDS - self.gpu_used() - CLEANUP_MARGIN)
        deadline = min(previous_guard["deadline_seconds"], remaining - 3600)
        if deadline < 120:
            raise RuntimeError("16k fallback cannot fit C1d budget with an hour reserved for downstream gates")
        guard_cmd = ["python3", self.code / "opsd/gpu_guard.py", "--host-policy", "h100",
            "--schedule", "/home/ubuntu/H100_SCHEDULE.md", "--lock", "/home/ubuntu/h100_gpu.lock",
            "--deadline-seconds", deadline, "--job", "c1d_gate2_retry16k_h100_20261011",
            "--receipt", stage / "guard.json", "--cost-basis", "User-authorized once-only 16384 whole-row fallback after CUDA OOM; identical trainer recipe; remaining C1d 9h budget",
            "--"] + command
        self.active_training = stage / "lora"
        # Keep the fallback's exact argv and output separate from the inherited retry.
        self.event(stage=stage.name, state="launch", command=list(map(str, guard_cmd)))
        import subprocess
        with (stage / "launch.out").open("w") as out:
            subprocess.run(list(map(str, guard_cmd)), env=self.env, stdout=out, stderr=subprocess.STDOUT)
        return stage, self.await_retry(stage)

    def execute(self):
        stage = ROOT / "gate2_retry"
        self.intake(stage, 24576, "_24k")
        guard = self.await_retry(stage)
        outcome, reason = self.inspect_training(stage, guard)
        if outcome == "oom":
            stage, guard = self.retry16k(guard)
            outcome, reason = self.inspect_training(stage, guard)
        if outcome != "passed":
            self.finish("NO-GO" if outcome == "experimental_failure" else "INFRASTRUCTURE STOP", 2,
                        reason, training_guard=guard)
            return
        corpus = stage / "lora"
        self.rename(corpus, "best")
        self.server("proof", "gate3", corpus / "best_vllm", corpus, "deployment",
                    ROOT / "gate1/lora/raw_eval_logprobs_0.json")
        proof_path = ROOT / "gate3/run/adapter_check.json"
        proof = read_json(proof_path) if proof_path.exists() else None
        g3 = read_json(ROOT / "gate3/guard.json")
        if proof and proof.get("passed") is False:
            self.finish("NO-GO", 3, "Served target likelihood/application check failed", served_check=proof)
            return
        if not proof or proof.get("passed") is not True or g3["reason"] != "completed":
            self.finish("INFRASTRUCTURE STOP", 3, "Served check did not finish: " + g3["reason"], guard=g3)
            return
        rc = self.server("c1b-eval", "gate4", corpus / "best_vllm", corpus, precheck=True)
        g4 = read_json(ROOT / "gate4/guard.json")
        precheck_path = ROOT / "gate4/run/length_precheck.json"
        precheck = read_json(precheck_path) if precheck_path.exists() else None
        format_failure = precheck is not None and precheck["passed"] is False
        direct = ROOT / "gate4/run/direct"
        comparison_path = ROOT / "c1d_eval120_comparison.json"
        comparison = None
        if (direct / "submission.json").exists():
            self.run("c1d_paired_comparison", [PY, self.code / "opsd/compare.py", "--scope", "eval120",
                "--panel", self.data / "panel", "--base-run", C1B / "reference_arm_e", "--candidate-run", direct,
                "--deployment-proof", proof_path, "--eval-challenges", "/home/ubuntu/arc2026-staged/eval120_challenges.json",
                "--eval-solutions", "/home/ubuntu/arc2026-staged/arc-agi-2_evaluation_solutions.json",
                "--out", comparison_path], cpu=True, check=False)
            comparison = read_json(comparison_path) if comparison_path.exists() else None
        if format_failure:
            self.finish("NO-GO", 4, "First-24 completion-length format failure: " + precheck["reason"],
                        precheck=precheck, comparison=comparison)
            return
        if rc or g4["reason"] != "completed" or not comparison or not precheck:
            self.finish("INFRASTRUCTURE STOP", 4, "Eval120 did not finish with all receipts: " + g4["reason"],
                        guard=g4, precheck=precheck, comparison=comparison)
            return
        complete, passed = paired_pass(comparison)
        if not complete:
            self.finish("INFRASTRUCTURE STOP", 4, "Eval120 has missing completed reference pairs", comparison=comparison)
            return
        self.finish("GO" if passed else "NO-GO", None if passed else 4,
                    "Paired eval120 gain/token-efficiency screen " + ("passed" if passed else "failed"),
                    comparison=comparison, precheck=precheck)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    controller_lock = (ROOT / "c1d_controller.lock").open("a+")
    fcntl.flock(controller_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (ROOT / "c1d_terminal.json").exists():
        raise SystemExit("C1d is terminal already; refusing to repeat GPU stages")
    pipeline = Continuation()
    try:
        pipeline.execute()
    except Exception as exc:
        pipeline.event(state="controller_error", error=repr(exc))
        if not (ROOT / "c1d_terminal.json").exists():
            pipeline.finish("INFRASTRUCTURE STOP", None, repr(exc))
        raise


if __name__ == "__main__":
    main()
