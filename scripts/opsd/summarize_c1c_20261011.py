#!/usr/bin/env python3
"""CPU-only final C1c receipt summary; evaluation labels remain in the host scorer."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.opsd.common import file_hash, now, output_path, read_json, write_json
from scripts.opsd.compare import paired, score_run
from scripts.opsd.check_adapter import difference_stats
from scripts.opsd.hinted_dataset import lengths

ROOT = Path("/home/ubuntu/runs/opsd_c1c_hinted147_20261011")
C1B = Path("/home/ubuntu/runs/opsd_c1b_teacher147_20261011")


def lines(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not (ROOT / "terminal.json").exists():
        raise ValueError("Read the terminal task receipt before making a final summary")
    result = {"created_ct": now(), "terminal": read_json(ROOT / "terminal.json"),
              "guards": {str(p.relative_to(ROOT)): read_json(p) for p in sorted(ROOT.glob("**/guard.json"))},
              "commands": lines(ROOT / "continuation_events.jsonl"),
              "cpu_audits": {}, "training": {}, "served": {}, "readiness": {}, "adapter_files": {}}
    result["total_guard_seconds"] = sum(g["elapsed_seconds"] for g in result["guards"].values())
    result["gpu_hours"] = result["total_guard_seconds"] / 3600
    result["estimated_existing_h100_meter_cost_usd"] = result["gpu_hours"] * 4.29
    assert result["total_guard_seconds"] < 43200, "Task exceeded the user's total GPU budget"
    for name in ("c1b_diagnosis", "modules", "live_masks", "final_masks", "served_logprob_source_audit", "cpu_ce_export_check"):
        p = ROOT / "audits" / (name + ".json")
        if p.exists():
            audit = read_json(p)
            for key in ("row_details", "exact_trainable_parameters"):
                audit.pop(key, None)
            if name.endswith("masks"):
                for row in audit["rows"]:
                    row.pop("loss_mask", None)
            result["cpu_audits"][name] = audit
    for name in ("data/dataset_receipt.json", "corpus_cost_forecast.json", "budget_question.json", "generation_inputs/receipt.json"):
        path = ROOT / name
        if path.exists():
            value = read_json(path)
            value.pop("trace_files_sha256", None)
            result[name] = value
    for name in ("gate1", "gate2"):
        path = ROOT / name / "lora/training_receipt.json"
        log = path.with_name("train_log.jsonl")
        if path.exists() or log.exists():
            result["training"][name] = {"receipt": read_json(path) if path.exists() else None,
                "loss_curve": lines(log) if log.exists() else [], "partial_without_training_receipt": not path.exists()}
    for name in ("gate1_proof", "gate3", "gate4"):
        path = ROOT / name / "run/adapter_check.json"
        if path.exists():
            result["served"][name] = read_json(path)
        path = ROOT / name / "run/server_readiness.json"
        if path.exists():
            result["readiness"][name] = read_json(path)
    trainer_vectors = ROOT / "gate1/lora/raw_eval_logprobs_10.json"
    served_vectors = ROOT / "gate1_proof/run/raw_logprob_vectors.json"
    if trainer_vectors.exists() and served_vectors.exists():
        trained = {r["candidate_sha256"]: r for r in read_json(trainer_vectors)}
        parity = []
        for served in read_json(served_vectors):
            row = trained[served["candidate_sha256"]]
            assert served["positions"] == row["positions"], "Training/serving parity positions differ"
            assert len(served["adapter"]) == len(row["logprobs"]), "Training/serving parity targets differ"
            parity.append({"candidate_sha256": served["candidate_sha256"],
                           "nvfp4_adapter_minus_bf16_trained": difference_stats([
                               x - y for x, y in zip(served["adapter"], row["logprobs"])])})
        result["trained_policy_parity"] = {
            "distribution": "Raw normalized target logprobs; identical ten-step checkpoint and target positions",
            "trainer_vectors_sha256": file_hash(trainer_vectors),
            "served_vectors_sha256": file_hash(served_vectors), "rows": parity}
    for name in ("generation", "gate4"):
        path = ROOT / name / "run"
        receipt = path / "server_receipt.json"
        if receipt.exists():
            result.setdefault("server_receipts", {})[name] = read_json(receipt)
    for stage, checkpoints in (("gate1", ("final", "final_vllm")), ("gate2", ("best", "best_vllm", "final"))):
        for checkpoint in checkpoints:
            for path in sorted((ROOT / stage / "lora" / checkpoint).glob("*")):
                if path.name in ("adapter_model.safetensors", "adapter_config.json"):
                    result["adapter_files"][str(path.relative_to(ROOT))] = {"bytes": path.stat().st_size, "sha256": file_hash(path)}
    path = ROOT / "gate4/run/length_precheck.json"
    if path.exists():
        result["length_precheck"] = read_json(path)
    direct = ROOT / "gate4/run/direct"
    if (direct / "records.jsonl").exists() and (direct / "submission.json").exists():
        tasks = read_json("/home/ubuntu/arc2026-staged/eval120_challenges.json")
        label_path = Path("/home/ubuntu/arc2026-staged/arc-agi-2_evaluation_solutions.json")
        assert file_hash(label_path) == "84be4f4f39b79e82c36d565fc878830988b094917f052ee7069aef30b33ca8f1"
        solutions = read_json(label_path)
        for cap in (102400, 245760):
            base, b_status = score_run(C1B / "reference_arm_e", tasks, solutions, cap)
            candidate, c_status = score_run(direct, tasks, solutions, cap)
            result["eval120_cap_" + str(cap)] = {"base": b_status, "candidate": c_status,
                "paired": paired(base, candidate) if set(base) & set(candidate) else None}
        result["eval120_lengths"] = {}
        for name, path in (("arm_e", C1B / "reference_arm_e"), ("candidate", direct)):
            records = lines(path / "records.jsonl")
            known = [r for r in records if not r.get("error") and type((r.get("usage") or {}).get("completion_tokens")) is int]
            result["eval120_lengths"][name] = {"lengths": lengths([r["usage"]["completion_tokens"] for r in known]),
                "stop": sum(r.get("finish") == "stop" for r in known), "length": sum(r.get("finish") == "length" for r in known),
                "errors": sum(bool(r.get("error")) for r in records), "parsed": sum(r.get("parsed") is True for r in known)}
    write_json(output_path(a.out), result)
    print(json.dumps({"terminal": result["terminal"], "gpu_hours": result["gpu_hours"],
                      "summary_path": a.out}, indent=2))


if __name__ == "__main__":
    main()
