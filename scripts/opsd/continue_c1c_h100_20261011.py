#!/usr/bin/env python3
"""User-authorized C1c continuation: sequential gates, terminal receipts, finite total GPU budget."""
import argparse
import json
import math
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.opsd.common import file_hash, now, output_path, read_json, write_json

ROOT = Path("/home/ubuntu/runs/opsd_c1c_hinted147_20261011")
C1B = Path("/home/ubuntu/runs/opsd_c1b_teacher147_20261011")
PY = "/home/ubuntu/arc2026-staged/c1b_20261011/train-venv/bin/python"
BF = "/home/ubuntu/models/Qwen3.8-27B-1d4bf0f2-20260829"
NV = "/home/ubuntu/models/unsloth-Qwen3.8-27B-NVFP4"
TOTAL_LIMIT = 43140  # 11.9833 hours, leaving a margin below the user's strict 12-hour maximum.


class Pipeline:
    def __init__(self):
        self.code = Path(__file__).resolve().parents[1]
        self.data = ROOT / "data"
        self.env = dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="8", TOKENIZERS_PARALLELISM="false",
                        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        for key in ("HF_HOME", "HF_HUB_CACHE", "HF_DATASETS_CACHE", "TRANSFORMERS_CACHE", "TORCH_HOME", "WANDB_DIR"):
            self.env[key] = str(ROOT / "cache" / key.lower())
        self.events = ROOT / "continuation_events.jsonl"

    def event(self, **kwargs):
        with self.events.open("a") as out:
            out.write(json.dumps({"created_ct": now(), **kwargs}) + "\n")
        print(json.dumps({"created_ct": now(), **kwargs}), flush=True)

    def run(self, stage, command, cpu=False, check=True):
        command = list(map(str, command))
        env = dict(self.env)
        if cpu:
            env["CUDA_VISIBLE_DEVICES"] = ""
        self.event(stage=stage, state="launch", command=command, shell_command=shlex.join(command))
        began = time.monotonic()
        with (ROOT / (stage + ".out")).open("w") as log:
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        self.event(stage=stage, state="finish", returncode=result.returncode, wall_seconds=round(time.monotonic() - began, 3))
        if check and result.returncode:
            raise RuntimeError(f"{stage} failed with return code {result.returncode}")
        return result.returncode

    def gpu_used(self):
        return sum(read_json(p)["elapsed_seconds"] for p in ROOT.glob("**/guard.json"))

    def guard(self, stage, command, seconds, container=None, cost_basis=None, check=True):
        stage_root = ROOT / stage
        stage_root.mkdir()
        remaining = int(TOTAL_LIMIT - self.gpu_used() - 90)
        if remaining < 120:
            raise RuntimeError("Insufficient remaining task GPU budget")
        deadline = min(seconds, remaining, 30000)
        guard = ["python3", self.code / "opsd/gpu_guard.py", "--host-policy", "h100",
                 "--schedule", "/home/ubuntu/H100_SCHEDULE.md", "--lock", "/home/ubuntu/h100_gpu.lock",
                 "--deadline-seconds", deadline, "--job", f"c1c_{stage}_h100_20261011",
                 "--receipt", stage_root / "guard.json"]
        if deadline > 3600:
            guard += ["--cost-basis", cost_basis]
        if container:
            guard += ["--owned-container", container]
        return self.run(stage, guard + ["--"] + list(command), check=check)

    def server(self, phase, stage, adapter, training, purpose=None, trainer_lp=None, precheck=False):
        container = "opsd-c1-c1c-" + stage.replace("_", "-") + "-h100-20261011"
        cmd = [PY, self.code / "opsd/server_worker.py", "--phase", phase, "--panel", self.data / "panel",
               "--adapter", adapter, "--template", self.code / "arcprize_system_prompt.txt", "--container", container,
               "--out", ROOT / stage / "run", "--model-path", NV, "--patch-root", "/home/ubuntu/arc2026-staged"]
        if purpose:
            cmd += ["--purpose", purpose, "--source-adapter", training / ("final" if purpose == "overfit" else "best"),
                    "--rows", self.data / "overfit_two.jsonl", "--training-dir", training]
        if trainer_lp:
            cmd += ["--trainer-logprobs", trainer_lp]
        if precheck:
            cmd += ["--deployment-proof", ROOT / "gate3/run/adapter_check.json",
                    "--eval-challenges", "/home/ubuntu/arc2026-staged/eval120_challenges.json",
                    "--length-precheck-reference", C1B / "reference_arm_e/records.jsonl"]
        seconds = 30000 if precheck else 3600
        return self.guard(stage, cmd, seconds, container=container,
                          cost_basis="Arm (e) measured 21054s; 30000s maximum reduced by actual remaining C1c 12h budget",
                          check=not precheck)

    def train(self, rows, stage, overfit=False, seconds=3600, cost_basis=None):
        cmd = [PY, self.code / "rft/train_trace_lora.py", "--model", BF, "--rows", rows,
               "--out", ROOT / stage / "lora", "--kernel-profile", "torch_segmented", "--offload-activations",
               "--ce-chunk", "1024", "--lr", "1e-4", "--r", "32", "--alpha", "64", "--max-len", "49152",
               "--reject-truncation", "--profile-rows"]
        if overfit:
            cmd += ["--overfit-two", "--max-steps", "10", "--grad-accum", "2", "--eval-every", "1", "--export-eval-logprobs"]
        else:
            n = read_json(self.data / "dataset_receipt.json")["sets"]["train"]["rows"]
            steps = math.ceil(n / 8)
            cmd += ["--eval-data", self.data / "validation.jsonl", "--task-disjoint", "--grad-accum", "8",
                    "--max-steps", "200", "--eval-every", steps, "--save-every", steps,
                    "--stop-if-no-eval-gain-by", steps, "--min-eval-improvement", ".0001", "--stop-on-eval-gain"]
        self.guard(stage, cmd, seconds, cost_basis=cost_basis)
        result = read_json(ROOT / stage / "lora/training_receipt.json")
        if not result["passed_loss_gate"] or (not overfit and result["seen_train_rows"] != result["train_rows"]):
            raise RuntimeError(stage + " failed its terminal loss/coverage gate")

    def rename(self, training, name):
        self.run("rename_" + name, [PY, self.code / "rft/rename_adapter_for_vllm.py",
                 "--adapter", training / name, "--out", training / (name + "_vllm")], cpu=True)

    def forecast(self):
        timings = [json.loads(l) for l in (ROOT / "gate1/lora/row_timing.jsonl").read_text().splitlines()]
        train = [r for r in timings if r["phase"] == "train"]
        evaluate = [r for r in timings if r["phase"] == "eval"]
        rate = max(sum(r["seconds"] for r in train) / sum(r["input_tokens"] for r in train), 3141 / 908640)
        eval_rate = sum(r["seconds"] for r in evaluate) / sum(r["input_tokens"] for r in evaluate)
        receipt = read_json(self.data / "dataset_receipt.json")
        replay = [json.loads(l) for l in (self.data / "train.jsonl").read_text().splitlines()]
        import random
        # The trainer first shuffles the row list, then resets its RNG before shuffling indices.
        random.Random(20261007).shuffle(replay)
        rng = random.Random(20261007)
        order = list(range(len(replay))); rng.shuffle(order)
        exposed = [replay[i] for i in reversed(order)]
        count = math.ceil(len(replay) / 8) * 8
        if len(exposed) < count:
            order = list(range(len(replay))); rng.shuffle(order)
            exposed += [replay[i] for i in reversed(order)][:count - len(exposed)]
        tokens = sum(len(r["input_ids"]) for r in exposed)
        estimate = tokens * rate + 2 * receipt["sets"]["validation"]["total_tokens"] * eval_rate
        # This is a measured-token extrapolation, not a claim of exact long-row throughput.
        deadline = math.ceil(estimate * 1.35 + 180)
        remaining = TOTAL_LIMIT - self.gpu_used() - 300
        value = {"created_ct": now(), "train_seconds_per_input_token": rate, "eval_seconds_per_input_token": eval_rate,
                 "replayed_exposures": len(exposed), "replayed_input_tokens": tokens,
                 "estimated_corpus_seconds": estimate, "proposed_guard_seconds": deadline,
                 "remaining_task_gpu_seconds": remaining, "safety_factor": 1.35,
                 "basis": "C1c two-row synchronized profile; floor from C1b 3141s / 908640 tokens; two held-out forwards",
                 "uncertainty": "Long-row attention and target density can change throughput; finite guard is mandatory"}
        write_json(ROOT / "corpus_cost_forecast.json", value)
        if deadline > min(30000, remaining - 3600):
            write_json(ROOT / "budget_question.json", {"created_ct": now(), "question":
                "Measured corpus forecast cannot fit the remaining 12h task budget while retaining one hour for eval. Which next-stage budget is authorized?",
                "forecast": value})
            raise RuntimeError("STOP: corpus cost/budget uncertainty recorded in budget_question.json")
        return deadline, json.dumps(value, separators=(",", ":"))

    def execute(self):
        self.event(stage="generation", state="await_terminal_receipt")
        while not (ROOT / "generation/guard.json").exists():
            time.sleep(5)
        gen = read_json(ROOT / "generation/guard.json")
        if not gen["started_gpu_job"] or gen["reason"] not in ("completed", "job_deadline"):
            raise RuntimeError("Generation infrastructure stop: " + gen["reason"])
        self.run("dataset_build", [PY, self.code / "opsd/hinted_dataset.py", "build", "--panel", C1B / "data/panel",
                 "--direct", ROOT / "generation/run/direct", "--hints", ROOT / "generation_inputs/hints.json",
                 "--tokenizer", BF, "--template", self.code / "arcprize_system_prompt.txt", "--max-len", "49152",
                 "--out", self.data], cpu=True)
        dataset = read_json(self.data / "dataset_receipt.json")
        if not dataset["passed_yield_gate"]:
            write_json(ROOT / "terminal.json", {"created_ct": now(), "verdict": "NO-GO", "first_failed_gate": "yield",
                "reason": "Fewer than 60 usable rows / 40 tasks, empty validation, or missing complete smoke rows",
                "gpu_seconds": self.gpu_used(), "dataset_receipt_sha256": file_hash(self.data / "dataset_receipt.json")})
            return
        self.run("mask_audit", [PY, self.code / "opsd/audit_c1c_20261011.py", "masks", "--rows", self.data / "overfit_two.jsonl",
                 "--panel", self.data / "panel", "--hints", ROOT / "generation_inputs/hints.json", "--tokenizer", BF,
                 "--template", self.code / "arcprize_system_prompt.txt", "--direct", ROOT / "generation/run/direct",
                 "--out", ROOT / "audits/final_masks.json"], cpu=True)
        self.train(self.data / "overfit_two.jsonl", "gate1", overfit=True)
        overfit = ROOT / "gate1/lora"
        self.rename(overfit, "final")
        self.server("proof", "gate1_proof", overfit / "final_vllm", overfit, "overfit", overfit / "raw_eval_logprobs_0.json")
        seconds, basis = self.forecast()
        self.train(self.data / "train.jsonl", "gate2", seconds=seconds, cost_basis=basis)
        corpus = ROOT / "gate2/lora"
        self.rename(corpus, "best")
        self.server("proof", "gate3", corpus / "best_vllm", corpus, "deployment", overfit / "raw_eval_logprobs_0.json")
        rc = self.server("c1b-eval", "gate4", corpus / "best_vllm", corpus, precheck=True)
        precheck = ROOT / "gate4/run/length_precheck.json"
        format_fail = precheck.exists() and not read_json(precheck)["passed"]
        self.run("paired_comparison", [PY, self.code / "opsd/compare.py", "--scope", "eval120", "--panel", self.data / "panel",
                 "--base-run", C1B / "reference_arm_e", "--candidate-run", ROOT / "gate4/run/direct",
                 "--deployment-proof", ROOT / "gate3/run/adapter_check.json",
                 "--eval-challenges", "/home/ubuntu/arc2026-staged/eval120_challenges.json",
                 "--eval-solutions", "/home/ubuntu/arc2026-staged/arc-agi-2_evaluation_solutions.json",
                 "--out", ROOT / "eval120_comparison.json"], cpu=True, check=False)
        comparison = read_json(ROOT / "eval120_comparison.json") if (ROOT / "eval120_comparison.json").exists() else None
        passed = False
        if comparison and not format_fail and rc == 0:
            pair = comparison["paired"]
            passed = bool(pair["shared_outputs"] == comparison["base_completeness"]["records"] - len(
                comparison["base_completeness"]["errors_or_unknown_tokens"]) and pair["paired_new_solves"] > 0
                and pair["candidate_tokens_per_solve"] is not None
                and pair["candidate_tokens_per_solve"] <= pair["base_tokens_per_solve"])
        write_json(ROOT / "terminal.json", {"created_ct": now(), "verdict": "GO" if passed else "NO-GO",
            "first_failed_gate": None if passed else 4, "format_failure": format_fail,
            "gpu_seconds": self.gpu_used(), "comparison": comparison, "eval_returncode": rc})


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    output_path(ROOT)
    pipeline = Pipeline()
    try:
        pipeline.execute()
    except Exception as exc:
        pipeline.event(state="stopped", error=repr(exc))
        if not (ROOT / "terminal.json").exists():
            write_json(ROOT / "terminal.json", {"created_ct": now(), "verdict": "NO-GO", "reason": repr(exc),
                "gpu_seconds": pipeline.gpu_used(), "status": "stopped; see gate receipts and continuation events"})
        raise


if __name__ == "__main__":
    main()
