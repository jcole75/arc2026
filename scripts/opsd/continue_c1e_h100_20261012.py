#!/usr/bin/env python3
"""Observe inherited C1e training to FINISH, then run the requested bounded gates 3–4."""
import argparse
import fcntl
import gzip
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.opsd.common import file_hash, now, read_json, write_json
from scripts.opsd.continue_c1c_h100_20261011 import C1B, NV, PY, ROOT, Pipeline
from scripts.opsd.continue_c1d_h100_20261011 import training_outcome, verify_filtered
from scripts.opsd.hinted_dataset import lengths
from scripts.rft.trace_rows import check_disjoint, read_rows

BUDGET_SECONDS = 32400
CLEANUP_MARGIN = 90
TRAIN_STAGE = "gate2_lowlr"
GATE3 = "c1e_gate3"
GATE4 = "c1e_gate4"
TRAIN_JOB = "c1e_gate2_lr2e5_r16_h100_20261012"


def verify_nohint(source_rows, kept_rows, trace_root, expected_hashes):
    """Check exact complete row equality and the inherited regex on original reasoning."""
    regex = re.compile(r"\b(hint|provided rule|given rule)\b", re.I)
    expected, removed = [], []
    for row in source_rows:
        name = f'{row["task"]}_{row["test_index"]}_a{row["attempt"]}.json.gz'
        trace_path = Path(trace_root) / name
        if file_hash(trace_path) != expected_hashes[name]:
            raise ValueError("Frozen generation trace drift: " + name)
        trace = json.loads(gzip.open(trace_path, "rt").read())
        if regex.search(trace.get("reasoning") or ""):
            removed.append([row["task"], row["test_index"], row["attempt"]])
        else:
            expected.append(row)
    if expected != kept_rows:
        raise ValueError("C1e rows differ from the exact inherited whole-row no-hint filter")
    return removed


def paired_pass(comparison):
    p, b, c = comparison["paired"], comparison["base_completeness"], comparison["candidate_completeness"]
    expected = b["records"] - len(b["errors_or_unknown_tokens"])
    complete = not b["missing"] and not c["missing"] and p["shared_outputs"] == expected
    ci = p["solve_delta_task_bootstrap_95ci"]
    # "Not mostly negative" is frozen before scoring as an interval midpoint >= 0.
    ci_ok = ci is not None and ci[0] + ci[1] >= 0
    bt, ct = p["base_tokens_per_solve"], p["candidate_tokens_per_solve"]
    passed = bool(complete and p["paired_new_solves"] > 0 and ci_ok
                  and bt is not None and ct is not None and ct <= 1.1 * bt)
    return complete, passed


class Continuation(Pipeline):
    def __init__(self):
        super().__init__()
        self.events = ROOT / "c1e_events.jsonl"
        self.audit = ROOT / "c1e"
        self.audit.mkdir(exist_ok=True)
        self.active_training = ROOT / TRAIN_STAGE / "lora"

    def gpu_used(self):
        return sum(read_json(ROOT / stage / "guard.json")["elapsed_seconds"]
                   for stage in (TRAIN_STAGE, GATE3, GATE4) if (ROOT / stage / "guard.json").exists())

    def finish(self, verdict, gate, reason, **extra):
        write_json(ROOT / "c1e_terminal.json", {"created_ct": now(), "verdict": verdict,
                   "first_failed_experimental_gate": gate if verdict == "NO-GO" else None,
                   "incomplete_gate": gate if verdict == "INFRASTRUCTURE STOP" else None,
                   "reason": reason, "gpu_seconds": self.gpu_used(), "gpu_budget_seconds": BUDGET_SECONDS,
                   "active_training": str(self.active_training),
                   "go_rule": "Complete shared panel; paired net gain > 0; solve CI midpoint >= 0; tokens/solve <= 1.1x arm (e)",
                   **extra})
        self.event(state="terminal", verdict=verdict, gate=gate, reason=reason)

    def intake(self):
        frozen = read_json(self.data / "dataset_receipt.json")
        sets, rows = {}, {}
        inherited = read_json(ROOT / TRAIN_STAGE / "row_filter.json")
        if inherited["regex"] != r"\b(hint|provided rule|given rule)\b":
            raise ValueError("Inherited no-hint regex drift")
        for role in ("train", "validation"):
            original = self.data / (role + ".jsonl")
            if file_hash(original) != frozen["sets"][role]["sha256"]:
                raise ValueError("Frozen " + role + " rows drifted")
            capped, cap_receipt = verify_filtered(original, ROOT / "gate2_retry" / (role + "_24k.jsonl"), 24576)
            path = ROOT / TRAIN_STAGE / (role + "_24k_nohint.jsonl")
            rows[role] = read_rows(path, 24576, True)
            removed = verify_nohint(capped, rows[role], ROOT / "generation/run/direct/traces", frozen["trace_files_sha256"])
            n_tasks = len({r["task"] for r in rows[role]})
            if inherited["sets"][role] != {"kept": len(rows[role]), "dropped_hint_mention": len(removed), "tasks": n_tasks}:
                raise ValueError("Inherited no-hint row counts disagree")
            sets[role] = {"original": cap_receipt, "kept_rows": len(rows[role]), "kept_tasks": n_tasks,
                          "dropped_hint_rows": len(removed), "removed_outputs_attempts": removed,
                          "sha256": file_hash(path), "input_tokens": sum(len(r["input_ids"]) for r in rows[role]),
                          "target_tokens": sum(sum(r["loss_mask"][1:]) for r in rows[role]),
                          "lengths": lengths([len(r["input_ids"]) for r in rows[role]])}
        check_disjoint(rows["train"], rows["validation"])
        proof = read_json(ROOT / "gate1_proof/run/adapter_check.json")
        if proof.get("passed") is not True or proof.get("purpose") != "overfit":
            raise ValueError("Inherited gate 1 serving proof did not pass")
        value = {"created_ct": now(), "cap": 24576, "regex": inherited["regex"], "sets": sets,
                 "task_disjoint": True, "targets_or_masks_modified": False,
                 "eval120_intersection": [], "evaluation_solutions_opened": False,
                 "dataset_receipt_sha256": file_hash(self.data / "dataset_receipt.json"),
                 "row_filter_sha256": file_hash(ROOT / TRAIN_STAGE / "row_filter.json"),
                 "gate1_proof_sha256": file_hash(ROOT / "gate1_proof/run/adapter_check.json")}
        write_json(self.audit / "gate2_lowlr_intake.json", value)
        self.event(stage=TRAIN_STAGE, state="intake_passed", audit=value)

    def await_training(self):
        stage = ROOT / TRAIN_STAGE
        self.event(stage=TRAIN_STAGE, state="monitor_existing_guard")
        observed = None
        while not (stage / "guard.json").exists():
            path = self.active_training / "train_log.jsonl"
            if path.exists():
                records = [json.loads(l) for l in path.read_text().splitlines(keepends=True)
                           if l.endswith("\n") and l.strip()]
                if records and records[-1].get("step") != observed:
                    observed = records[-1]["step"]
                    self.event(stage=TRAIN_STAGE, state="progress", record=records[-1])
            time.sleep(5)
        guard = read_json(stage / "guard.json")
        if ("ARC-2: FINISH " + TRAIN_JOB + " ") not in Path("/home/ubuntu/H100_SCHEDULE.md").read_text():
            raise ValueError("C1e guard receipt lacks its matching H100 FINISH line")
        self.event(stage=TRAIN_STAGE, state="guard_finished", guard=guard)
        time.sleep(1)
        receipt = read_json(self.active_training / "training_receipt.json") if (self.active_training / "training_receipt.json").exists() else None
        log = [json.loads(l) for l in (self.active_training / "train_log.jsonl").read_text().splitlines()]
        files = [self.active_training / "best" / n for n in ("adapter_model.safetensors", "adapter_config.json")]
        result = training_outcome(guard, receipt, log, all(p.is_file() and p.stat().st_size for p in files),
                                  (stage / "launch.out").read_text(errors="replace"))
        self.event(stage=TRAIN_STAGE, state="training_checked", outcome=result, training_receipt=receipt)
        return result

    def guard(self, stage, command, seconds, container=None):
        remaining = int(BUDGET_SECONDS - self.gpu_used() - CLEANUP_MARGIN)
        if remaining < 120:
            raise RuntimeError("Remaining C1e GPU budget is below 120s plus cleanup margin")
        stage_root = ROOT / stage
        stage_root.mkdir()
        deadline = min(seconds, remaining, 30000)
        cmd = ["python3", self.code / "opsd/gpu_guard.py", "--host-policy", "h100",
               "--schedule", "/home/ubuntu/H100_SCHEDULE.md", "--lock", "/home/ubuntu/h100_gpu.lock",
               "--deadline-seconds", deadline, "--job", stage + "_h100_20261012",
               "--receipt", stage_root / "guard.json", "--owned-container", container]
        if deadline > 3600:
            cmd += ["--cost-basis", "Arm (e) measured 21054s; same C1d server/client; 30000s ceiling reduced by remaining C1e 9h budget; early stop at 86 records if net <= -5"]
        self.run(stage, cmd + ["--"] + list(command), check=False)
        guard = read_json(stage_root / "guard.json")
        if self.gpu_used() > BUDGET_SECONDS:
            raise RuntimeError("C1e guard time exceeded its 9h GPU ceiling")
        return guard["returncode"]

    def serve(self, phase, stage):
        container = "opsd-c1-" + stage.replace("_", "-") + "-h100-20261012"
        cmd = [PY, self.code / "opsd/server_worker.py", "--phase", phase, "--panel", self.data / "panel",
               "--adapter", self.active_training / "best_vllm", "--max-lora-rank", "16",
               "--template", self.code / "arcprize_system_prompt.txt", "--container", container,
               "--out", ROOT / stage / "run", "--model-path", NV, "--patch-root", "/home/ubuntu/arc2026-staged"]
        if phase == "proof":
            cmd += ["--purpose", "deployment", "--source-adapter", self.active_training / "best",
                    "--rows", self.data / "overfit_two.jsonl", "--training-dir", self.active_training,
                    "--trainer-logprobs", ROOT / "gate1/lora/raw_eval_logprobs_0.json"]
        else:
            cmd += ["--deployment-proof", ROOT / GATE3 / "run/adapter_check.json",
                    "--eval-challenges", "/home/ubuntu/arc2026-staged/eval120_challenges.json",
                    "--length-precheck-reference", C1B / "reference_arm_e/records.jsonl",
                    "--half-panel-reference-run", C1B / "reference_arm_e",
                    "--half-panel-solutions", "/home/ubuntu/arc2026-staged/arc-agi-2_evaluation_solutions.json"]
        return self.guard(stage, cmd, 3600 if phase == "proof" else 30000, container)

    def execute(self):
        self.intake()
        outcome, reason = self.await_training()
        if outcome != "passed":
            self.finish("NO-GO" if outcome == "experimental_failure" else "INFRASTRUCTURE STOP", 2, reason)
            return
        config = read_json(self.active_training / "best/adapter_config.json")
        if config["r"] != 16 or config["lora_alpha"] != 32:
            raise ValueError("C1e adapter rank/alpha drift")
        self.run("c1e_rename_best", [PY, self.code / "rft/rename_adapter_for_vllm.py", "--adapter",
                 self.active_training / "best", "--out", self.active_training / "best_vllm"], cpu=True)
        self.serve("proof", GATE3)
        proof_path = ROOT / GATE3 / "run/adapter_check.json"
        proof = read_json(proof_path) if proof_path.exists() else None
        g3 = read_json(ROOT / GATE3 / "guard.json")
        if proof and proof.get("passed") is False:
            self.finish("NO-GO", 3, "Served target likelihood/application check failed", served_check=proof)
            return
        if not proof or proof.get("passed") is not True or g3["reason"] != "completed" or g3["returncode"]:
            self.finish("INFRASTRUCTURE STOP", 3, "Served check did not finish: " + g3["reason"], guard=g3)
            return
        rc = self.serve("c1b-eval", GATE4)
        g4 = read_json(ROOT / GATE4 / "guard.json")
        run = ROOT / GATE4 / "run"
        precheck = read_json(run / "length_precheck.json") if (run / "length_precheck.json").exists() else None
        half = read_json(run / "checkpoint_half_panel.json") if (run / "checkpoint_half_panel.json").exists() else None
        comparison_path = ROOT / "c1e_eval120_comparison.json"
        comparison = None
        if (run / "direct/submission.json").exists():
            self.run("c1e_paired_comparison", [PY, self.code / "opsd/compare.py", "--scope", "eval120",
                     "--panel", self.data / "panel", "--base-run", C1B / "reference_arm_e",
                     "--candidate-run", run / "direct", "--deployment-proof", proof_path,
                     "--eval-challenges", "/home/ubuntu/arc2026-staged/eval120_challenges.json",
                     "--eval-solutions", "/home/ubuntu/arc2026-staged/arc-agi-2_evaluation_solutions.json",
                     "--out", comparison_path], cpu=True, check=False)
            comparison = read_json(comparison_path) if comparison_path.exists() else None
        if precheck and not precheck["passed"]:
            self.finish("NO-GO", 4, "First-24 completion-length failure: " + precheck["reason"],
                        precheck=precheck, half_panel=half, comparison=comparison)
            return
        if half and half["stop_requested"]:
            self.finish("NO-GO", 4, "Authorized half-panel early stop: paired net solves <= -5",
                        partial=True, half_panel=half, precheck=precheck, comparison=comparison, guard=g4)
            return
        if rc or g4["reason"] != "completed" or not comparison or not precheck or not half:
            self.finish("INFRASTRUCTURE STOP", 4, "Eval120 lacks completed gate receipts: " + g4["reason"],
                        guard=g4, precheck=precheck, half_panel=half, comparison=comparison)
            return
        complete, passed = paired_pass(comparison)
        if not complete:
            self.finish("INFRASTRUCTURE STOP", 4, "Eval120 has missing completed reference pairs", comparison=comparison)
            return
        self.finish("GO" if passed else "NO-GO", None if passed else 4,
                    "Paired eval120 gain/CI/1.1x tokens-per-solve screen " + ("passed" if passed else "failed"),
                    comparison=comparison, precheck=precheck, half_panel=half)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    lock = (ROOT / "c1e_controller.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (ROOT / "c1e_terminal.json").exists():
        raise SystemExit("C1e is terminal already; refusing to repeat GPU stages")
    pipeline = Continuation()
    try:
        pipeline.execute()
    except Exception as exc:
        pipeline.event(state="controller_error", error=repr(exc))
        if not (ROOT / "c1e_terminal.json").exists():
            pipeline.finish("INFRASTRUCTURE STOP", None, repr(exc))
        raise


if __name__ == "__main__":
    main()
