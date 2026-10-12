#!/usr/bin/env python3
"""Finish inherited C1f training, prove application, then stop unconditionally at 86 outputs."""
import argparse
import fcntl
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.opsd.common import file_hash, now, read_json, write_json
from scripts.opsd.continue_c1c_h100_20261011 import C1B, NV, PY, ROOT, Pipeline

TRAIN_STAGE = "gate2_anchor"
TRAIN_JOB = "c1f_gate2_anchor_lr2e5_r16_h100_20261012"
GATE3, GATE4 = "c1f_gate3", "c1f_gate4"
RELEASE_CT = "2026-10-12T13:00:00-05:00"


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines(keepends=True)
            if line.endswith("\n") and line.strip()] if path.exists() else []


def choose_checkpoint(training):
    for name in ("best", "step_27", "final"):
        if all((training / name / f).is_file() and (training / name / f).stat().st_size
               for f in ("adapter_model.safetensors", "adapter_config.json")):
            return name
    raise ValueError("No nonempty trained best, step-27 or final adapter")


def validate_terminal_training(guard, receipt, curve):
    if (receipt.get("final") is not True or receipt.get("task_disjoint") is not True
            or receipt.get("kernel_profile") != "torch_segmented" or receipt.get("rank") != 16
            or receipt.get("alpha") != 32 or receipt.get("train_rows") != 122
            or receipt.get("seen_train_rows") != 122 or receipt.get("step") != 27
            or not all(math.isfinite(receipt[k]) for k in ("eval_loss", "baseline_eval_loss", "best_eval_loss"))):
        raise ValueError("Incomplete/nonfinite or wrong-recipe terminal anchor training")
    if guard["reason"] == "completed" and guard["returncode"] == 0:
        return
    expected_no_gain = (guard["reason"] == "child_failed" and guard["returncode"] == 2
                        and receipt.get("passed_loss_gate") is False
                        and any(r.get("stop_reason") == "no task-disjoint eval loss improvement by gate" for r in curve))
    if not expected_no_gain:
        raise ValueError("Trainer did not end normally or at the authorized no-gain stop")


def interpretation(net):
    return "hinted_data" if net > -5 else "train_serve_path"


class Continuation(Pipeline):
    def __init__(self):
        super().__init__()
        self.audit = ROOT / "c1f"
        self.events = ROOT / "c1f_events.jsonl"
        self.active_training = ROOT / TRAIN_STAGE / "lora"
        self.selection = None

    def gpu_used(self):
        return sum(read_json(ROOT / s / "guard.json")["elapsed_seconds"]
                   for s in (TRAIN_STAGE, GATE3, GATE4) if (ROOT / s / "guard.json").exists())

    def finish(self, verdict, reason, **extra):
        write_json(ROOT / "c1f_terminal.json", {"created_ct": now(), "verdict": verdict, "reason": reason,
                   "gpu_seconds": self.gpu_used(), "release_ct": RELEASE_CT, "checkpoint": self.selection,
                   "held_out_gain_required": False, "half_panel_rule": "First 86 terminal records; stop regardless of net",
                   "interpretation_rule": "Net > -5: hinted data; net <= -5: train/serve path likely",
                   **extra})
        self.event(state="terminal", verdict=verdict, reason=reason)

    def intake(self):
        intake = read_json(self.audit / "intake.json")
        if (intake["eval120_input_overlap_tasks"] or not intake["task_disjoint"]
                or not intake["original_targets_and_masks_verified"] or intake["evaluation_solutions_opened"]):
            raise ValueError("Anchor provenance intake did not pass")
        for role in ("train", "validation"):
            value = intake["sets"][role]
            if file_hash(value["path"]) != value["sha256"]:
                raise ValueError("Frozen anchor rows changed")
        if file_hash(self.audit / "proof_two.jsonl") != intake["proof_rows_sha256"]:
            raise ValueError("Frozen anchor proof rows changed")
        if file_hash(ROOT / TRAIN_STAGE / "launch.sh") != intake["launch_sha256"]:
            raise ValueError("Inherited trainer launch changed")
        self.event(state="intake_passed", intake_sha256=file_hash(self.audit / "intake.json"))

    def await_training(self):
        self.event(stage=TRAIN_STAGE, state="monitor_existing_guard")
        observed = None
        while not (ROOT / TRAIN_STAGE / "guard.json").exists():
            curve = records(self.active_training / "train_log.jsonl")
            if curve and curve[-1].get("step") != observed:
                observed = curve[-1]["step"]
                self.event(stage=TRAIN_STAGE, state="progress", record={k: v for k, v in curve[-1].items() if k != "eval_per_row"})
            time.sleep(5)
        guard = read_json(ROOT / TRAIN_STAGE / "guard.json")
        if ("ARC-2: FINISH " + TRAIN_JOB + " ") not in Path("/home/ubuntu/H100_SCHEDULE.md").read_text():
            raise ValueError("Inherited anchor guard lacks its own FINISH line")
        receipt = read_json(self.active_training / "training_receipt.json")
        curve = records(self.active_training / "train_log.jsonl")
        validate_terminal_training(guard, receipt, curve)
        intake = read_json(self.audit / "intake.json")
        if (receipt["rows_file_sha256"] != intake["sets"]["train"]["sha256"]
                or receipt["eval_data_file_sha256"] != intake["sets"]["validation"]["sha256"]):
            raise ValueError("Training receipt does not bind the frozen anchor rows")
        self.selection = choose_checkpoint(self.active_training)
        config = read_json(self.active_training / self.selection / "adapter_config.json")
        if config["r"] != 16 or config["lora_alpha"] != 32:
            raise ValueError("Chosen adapter rank/alpha differs from C1e")
        write_json(self.audit / "checkpoint_selection.json", {"created_ct": now(), "checkpoint": self.selection,
                   "selection_rule": "best if present, else step_27, else final; no held-out-gain pass rule",
                   "training_passed_loss_gate": receipt["passed_loss_gate"], "training_receipt_sha256": file_hash(
                       self.active_training / "training_receipt.json"), "guard": guard, "training_receipt": receipt,
                   "adapter_sha256": file_hash(self.active_training / self.selection / "adapter_model.safetensors")})
        self.event(stage=TRAIN_STAGE, state="training_finished_control_continues", checkpoint=self.selection,
                   training_passed_loss_gate=receipt["passed_loss_gate"], baseline=receipt["baseline_eval_loss"],
                   best=receipt["best_eval_loss"], final=receipt["eval_loss"], guard=guard)

    def serve(self, phase, stage):
        remaining = int((datetime.fromisoformat(RELEASE_CT) - datetime.now(ZoneInfo("America/Chicago"))).total_seconds()) - 90
        if remaining < 120:
            raise RuntimeError("Insufficient time for a bounded stage before the 13:00 CT review")
        container = "opsd-c1-" + stage.replace("_", "-") + "-h100-20261012"
        renamed = self.active_training / (self.selection + "_vllm")
        command = [PY, self.code / "opsd/server_worker.py", "--phase", phase,
                   "--panel", self.audit / "anchor_panel", "--adapter", renamed, "--max-lora-rank", "16",
                   "--template", self.code / "arcprize_system_prompt.txt", "--container", container,
                   "--out", ROOT / stage / "run", "--model-path", NV, "--patch-root", "/home/ubuntu/arc2026-staged"]
        if phase == "proof":
            command += ["--purpose", "deployment", "--source-adapter", self.active_training / self.selection,
                        "--rows", self.audit / "proof_two.jsonl", "--training-dir", self.active_training,
                        "--control-allow-no-loss-gain"]
        else:
            command += ["--deployment-proof", ROOT / GATE3 / "run/adapter_check.json",
                        "--eval-challenges", "/home/ubuntu/arc2026-staged/eval120_challenges.json",
                        "--length-precheck-reference", C1B / "reference_arm_e/records.jsonl",
                        "--half-panel-reference-run", C1B / "reference_arm_e",
                        "--half-panel-solutions", "/home/ubuntu/arc2026-staged/arc-agi-2_evaluation_solutions.json",
                        "--stop-at-half-panel", "--half-panel-label", "C1f"]
        (ROOT / stage).mkdir()
        deadline = min(3600 if phase == "proof" else 30000, remaining)
        guard_cmd = ["python3", self.code / "opsd/gpu_guard.py", "--host-policy", "h100",
                     "--schedule", "/home/ubuntu/H100_SCHEDULE.md", "--lock", "/home/ubuntu/h100_gpu.lock",
                     "--deadline-seconds", deadline, "--stop-at", RELEASE_CT, "--job", stage + "_h100_20261012",
                     "--receipt", ROOT / stage / "guard.json", "--owned-container", container]
        if deadline > 3600:
            guard_cmd += ["--cost-basis", "C1e half panel measured 6786.66s; same server/client; unconditional stop at 86; bounded by 13:00 CDT review"]
        return self.run(stage, guard_cmd + ["--"] + command, check=False)

    def compare(self, candidate, output):
        self.run("c1f_compare_" + candidate.name, [PY, self.code / "opsd/compare.py", "--scope", "eval120",
                 "--panel", self.audit / "anchor_panel", "--base-run", C1B / "reference_arm_e", "--candidate-run", candidate,
                 "--deployment-proof", ROOT / GATE3 / "run/adapter_check.json",
                 "--eval-challenges", "/home/ubuntu/arc2026-staged/eval120_challenges.json",
                 "--eval-solutions", "/home/ubuntu/arc2026-staged/arc-agi-2_evaluation_solutions.json", "--out", output], cpu=True)
        return read_json(output)

    def execute(self):
        self.intake()
        self.await_training()
        self.run("c1f_rename_selected", [PY, self.code / "rft/rename_adapter_for_vllm.py", "--adapter",
                 self.active_training / self.selection, "--out", self.active_training / (self.selection + "_vllm")], cpu=True)
        rc = self.serve("proof", GATE3)
        proof_path = ROOT / GATE3 / "run/adapter_check.json"
        proof = read_json(proof_path) if proof_path.exists() else None
        guard = read_json(ROOT / GATE3 / "guard.json")
        if rc or guard["reason"] != "completed" or not proof or proof.get("passed") is not True:
            self.finish("APPLICATION CHECK STOP" if proof else "INFRASTRUCTURE STOP", "Gate 3 did not pass", gate=3, guard=guard, served_check=proof)
            return
        rc = self.serve("c1b-eval", GATE4)
        run = ROOT / GATE4 / "run"
        guard = read_json(ROOT / GATE4 / "guard.json")
        half = read_json(run / "checkpoint_half_panel.json") if (run / "checkpoint_half_panel.json").exists() else None
        precheck = read_json(run / "length_precheck.json") if (run / "length_precheck.json").exists() else None
        observed = None
        if (run / "direct/submission.json").exists() and records(run / "direct/records.jsonl"):
            observed = self.compare(run / "direct", ROOT / "c1f_eval120_observed_comparison.json")
        if rc or guard["reason"] != "completed" or not half or not precheck or not precheck["passed"]:
            self.finish("INFRASTRUCTURE STOP" if not precheck or precheck["passed"] else "LENGTH CHECK STOP",
                        "Gate 4 did not reach the authorized half-panel stop", gate=4, guard=guard,
                        half_panel=half, precheck=precheck, observed_comparison=observed)
            return
        if half["records"] != 86 or not half["stop_requested"] or not half["stop_at_half"]:
            raise ValueError("The unconditional first-86 stop did not bind")
        comparison = self.compare(run / "half_panel", ROOT / "c1f_eval120_half_comparison.json")
        if comparison["paired"] != half["paired"]:
            raise ValueError("Frozen half checkpoint and terminal comparison disagree")
        net = comparison["paired"]["paired_new_solves"]
        self.finish("CONTROL COMPLETE", "Stopped at the first 86 terminal outputs regardless of paired result",
                    half_panel=half, precheck=precheck, comparison=comparison,
                    observed_comparison=observed, interpretation=interpretation(net), guard=guard)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    lock = (ROOT / "c1f_controller.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (ROOT / "c1f_terminal.json").exists():
        raise SystemExit("C1f is terminal already; refusing to repeat GPU stages")
    pipeline = Continuation()
    try:
        pipeline.execute()
    except Exception as exc:
        pipeline.event(state="controller_error", error=repr(exc))
        if not (ROOT / "c1f_terminal.json").exists():
            pipeline.finish("INFRASTRUCTURE STOP", repr(exc))
        raise


if __name__ == "__main__":
    main()
