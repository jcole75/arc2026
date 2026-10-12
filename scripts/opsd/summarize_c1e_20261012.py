#!/usr/bin/env python3
"""CPU-only terminal C1e report: capped pairs, C1d damage/recovery and immutable receipts."""
import argparse
import json
import shlex
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.opsd.common import file_hash, now, read_json, write_json
from scripts.opsd.compare import paired, score_run
from scripts.opsd.continue_c1c_h100_20261011 import C1B, ROOT
from scripts.opsd.continue_c1e_h100_20261012 import GATE3, GATE4, TRAIN_STAGE
from scripts.opsd.half_panel import damage_again
from scripts.opsd.hinted_dataset import lengths


def optional(path):
    return read_json(path) if path.exists() else None


def records(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    terminal = read_json(ROOT / "c1e_terminal.json")
    training = ROOT / TRAIN_STAGE / "lora"
    curve = records(training / "train_log.jsonl")
    intake = optional(ROOT / "c1e/gate2_lowlr_intake.json")
    receipt = optional(training / "training_receipt.json")
    proof = optional(ROOT / GATE3 / "run/adapter_check.json")
    precheck = optional(ROOT / GATE4 / "run/length_precheck.json")
    half = optional(ROOT / GATE4 / "run/checkpoint_half_panel.json")
    comparison = optional(ROOT / "c1e_eval120_comparison.json")
    summary = {"created_ct": now(), "terminal": terminal, "training": {"curve": curve, "receipt": receipt, "intake": intake},
               "served_check": proof, "precheck": precheck, "half_panel": half, "comparison": comparison,
               "guards": {}, "adapters": {}, "damage": {}, "completion_lengths": {}}
    text = ["", "### C1e terminal results — " + summary["created_ct"], "",
            "**" + terminal["verdict"] + ":** " + terminal["reason"] + ".", "",
            f'Guarded GPU time: **{terminal["gpu_seconds"]}s / {terminal["gpu_seconds"] / 3600}h**, ceiling **32,400s / 9h**.',
            "", "#### Rows and complete loss curve", ""]
    if intake:
        text += ["| Set | Original rows/tasks | C1d capped rows/tasks | C1e kept rows/tasks | Cap / hint removals | Input / target tokens | Min / median / p90 / max total |",
                 "|---|---|---|---|---|---|---|"]
        for role, v in intake["sets"].items():
            o, l = v["original"], v["lengths"]
            text += [f'| {role} | {o["original_rows"]}/{o["original_tasks"]} | {o["kept_rows"]}/{o["kept_tasks"]} | {v["kept_rows"]}/{v["kept_tasks"]} | {o["dropped_rows"]} / {v["dropped_hint_rows"]} | {v["input_tokens"]} / {v["target_tokens"]} | {l["min"]} / {l["median"]} / {l["p90"]} / {l["max"]} |']
    baseline = next((r["eval_loss"] for r in curve if r.get("step") == 0), None)
    text += ["", "| Step | Train loss | Held-out loss | Base minus held-out | Post-step LR | Seen rows | Peak GiB | Loop seconds |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in curve:
        if r.get("final"):
            continue
        ev = r.get("eval_loss")
        values = (r["step"], r.get("loss"), ev, baseline - ev if ev is not None else None,
                  r.get("lr"), r.get("seen_train_rows", 0), r.get("mem_gb"), r.get("s"))
        text += ["| " + " | ".join(str(v) if v is not None else "—" for v in values) + " |"]
    if receipt:
        text += ["", f'Final step **{receipt["step"]}**, base **{receipt["baseline_eval_loss"]}**, best **{receipt["best_eval_loss"]}**, gain **{receipt["baseline_eval_loss"] - receipt["best_eval_loss"]}** versus minimum **{receipt["min_eval_improvement"]}**; coverage **{receipt["seen_train_rows"]}/{receipt["train_rows"]}**; passed **{receipt["passed_loss_gate"]}**.',
                 "", "Validation rows (duplicate task/index rows are independent generation attempts; token-weighted aggregate above):", "",
                 "| Task/index | Supervised tokens | Base loss | Final loss | Base minus final |", "|---|---:|---:|---:|---:|"]
        initial = next(r["eval_per_row"] for r in curve if r.get("step") == 0)
        final = [r for r in curve if "eval_per_row" in r][-1]["eval_per_row"]
        for b, c in zip(initial, final):
            text += [f'| {b["task"]}/{b["test_index"]} | {b["tokens"]} | {b["loss"]} | {c["loss"]} | {b["loss"] - c["loss"]} |']
    text += ["", "#### Served application and raw target logprob check", ""]
    if proof:
        text += [f'Check passed **{proof["passed"]}**; nonzero LoRA-B elements **{proof["nonzero_b_elements"]}**. `--enable-lora --max-lora-rank 16`; tensor/config equality to trained `best/` checked. Probabilities are raw normalized target likelihoods.', "",
                 "| Task | Target tokens | Signed mean gain | Mean absolute effect | Absolute p90 / p99 / max | Repeat-base noise | Pass |",
                 "|---|---:|---:|---:|---|---:|---|"]
        for r in proof["rows"]:
            d = r["adapter_minus_base"]
            text += [f'| {r["task"]} | {r["target_tokens"]} | {r["target_mean_logprob_gain"]} | {r["mean_abs_diff"]} | {d["absolute_p90"]} / {d["absolute_p99"]} / {d["absolute_max"]} | {r["base_repeat_mean_abs_diff"]} | {r["passed"]} |']
        text += ["", "Full signed/absolute tails and BF16-base parity diagnostics:", "", "```json",
                 json.dumps(proof["rows"], indent=2), "```"]
    else:
        text += ["UNRUN or incomplete; no terminal served check."]
    text += ["", "#### Eval120 paired results and completion lengths", ""]
    if half:
        p = half["paired"]
        text += [f'Half checkpoint **{half["created_ct"]}**: frozen **{half["records"]}** terminal records, observed **{half["observed_records_at_checkpoint"]}**; **{p["shared_outputs"]}/{p["shared_tasks"]}** shared outputs/tasks; arm (e) **{p["base_solves"]}**, C1e **{p["candidate_solves"]}**, net **{p["paired_new_solves"]}**, CI **{p["solve_delta_task_bootstrap_95ci"]}**, **{len(p["new_correct_outputs"])} new / {len(p["lost_correct_outputs"])} lost**. Early stop **{half["stop_requested"]}** at threshold **≤ −5**.', ""]
    if precheck:
        text += [f'First-24 screen **{precheck["passed"]}**, C1e median **{precheck["candidate_median_completion_tokens"]}**, paired arm (e) median **{precheck["arm_e_paired_median_completion_tokens"]}**; reference pairs **{precheck["paired_reference_outputs"]}**. Limits: median ≥ 8,000 and ≤ 3x paired reference.', ""]
    candidate_run = ROOT / GATE4 / "run/direct"
    ref_records, cand_records = records(C1B / "reference_arm_e/records.jsonl"), records(candidate_run / "records.jsonl")
    for name, rs in (("arm_e_all", ref_records), ("C1e_observed", cand_records)):
        summary["completion_lengths"][name] = lengths([r["usage"]["completion_tokens"] for r in rs
            if not r.get("error") and type((r.get("usage") or {}).get("completion_tokens")) is int])
    if comparison:
        tasks = read_json("/home/ubuntu/arc2026-staged/eval120_challenges.json")
        solutions = read_json("/home/ubuntu/arc2026-staged/arc-agi-2_evaluation_solutions.json")
        base, _ = score_run(C1B / "reference_arm_e", tasks, solutions, 102400)
        cand, _ = score_run(candidate_run, tasks, solutions, 102400)
        raw_base, _ = score_run(C1B / "reference_arm_e", tasks, solutions, 245760)
        raw_cand, _ = score_run(candidate_run, tasks, solutions, 245760)
        summary["raw_paired"] = paired(raw_base, raw_cand)
        shared = set(base) & set(cand)
        for name, scored in (("arm_e_shared", base), ("C1e_shared", cand)):
            summary["completion_lengths"][name] = lengths([scored[k]["raw_tokens"] for k in shared])
        text += ["Production-cap result uses exact stopped outputs at/before **102,400** generated tokens and tokens=min(observed,cap). Raw uses the **245,760** generation ceiling. CI: **3,000 task-cluster bootstrap draws**, seed **20261010**, percentile **95%**. A partial completion-selected panel cannot qualify for GO.", "",
                 "| Cohort | Shared outputs/tasks | Arm (e) solves | C1e solves | Net new (95% CI) | New / lost | Arm (e) / C1e tokens per solve | Tokens/solve ratio | Total token ratio (95% CI) |",
                 "|---|---|---:|---:|---|---|---|---:|---|"]
        cohorts = [("Half checkpoint, cap", half["paired"])] if half else []
        cohorts += [("Observed terminal records, cap", comparison["paired"]), ("Observed terminal records, raw", summary["raw_paired"])]
        for name, p in cohorts:
            ratio = p["candidate_tokens_per_solve"] / p["base_tokens_per_solve"] if p["candidate_tokens_per_solve"] is not None and p["base_tokens_per_solve"] else None
            text += [f'| {name} | {p["shared_outputs"]}/{p["shared_tasks"]} | {p["base_solves"]} | {p["candidate_solves"]} | {p["paired_new_solves"]} ({p["solve_delta_task_bootstrap_95ci"]}) | {len(p["new_correct_outputs"])} / {len(p["lost_correct_outputs"])} | {p["base_tokens_per_solve"]} / {p["candidate_tokens_per_solve"]} | {ratio} | {p["paired_token_ratio"]} ({p["token_ratio_task_bootstrap_95ci"]}) |']
        text += ["", "Observed comparison completeness:", "", "```json", json.dumps({"base": comparison["base_completeness"], "candidate": comparison["candidate_completeness"]}, indent=2), "```",
                 "", "New/lost capped correct output identities:", "", "```json", json.dumps({k: comparison["paired"][k] for k in ("new_correct_outputs", "lost_correct_outputs")}, indent=2), "```"]
        prior = read_json(ROOT / "c1d_eval120_comparison.json")["paired"]["lost_correct_outputs"]
        summary["damage"]["observed_terminal"] = damage_again(prior, cand)
        if half:
            half_cand, _ = score_run(ROOT / GATE4 / "run/half_panel", tasks, solutions, 102400)
            summary["damage"]["half_checkpoint"] = damage_again(prior, half_cand)
        text += ["", "C1d's 31 lost outputs, using the same cap:", "",
                 "| Cohort | Persistent lost | Recovered | Unobserved |", "|---|---:|---:|---:|"]
        for name, d in summary["damage"].items():
            text += [f'| {name} | {len(d["persistent_lost"])} | {len(d["recovered"])} | {len(d["unobserved"])} |']
        text += ["", "Every prior-loss identity (unobserved remains unknown):", "", "```json", json.dumps(summary["damage"], indent=2), "```"]
    else:
        text += ["Paired solves and C1d loss recovery unavailable because eval120 was not reached or not scoreable."]
    text += ["", "| Length cohort | Known completions | Min / median / p90 / max raw completion tokens | Raw sum |", "|---|---:|---|---:|"]
    for name, l in summary["completion_lengths"].items():
        text += [f'| {name} | {l["count"]} | {l["min"]} / {l["median"]} / {l["p90"]} / {l["max"]} | {l["sum"]} |']
    text += ["", "#### Adapter, startup, guards and every executed command", ""]
    for adapter in ("best", "final", "best_vllm"):
        for path in sorted((training / adapter).glob("adapter*")):
            summary["adapters"][str(path)] = {"bytes": path.stat().st_size, "sha256": file_hash(path)}
    text += ["| Adapter file | Bytes | SHA256 |", "|---|---:|---|"]
    text += [f'| `{p}` | {v["bytes"]} | `{v["sha256"]}` |' for p, v in summary["adapters"].items()]
    for stage in (TRAIN_STAGE, GATE3, GATE4):
        guard = optional(ROOT / stage / "guard.json")
        if guard:
            summary["guards"][stage] = guard
            text += ["", f'`{stage}`: **{guard["elapsed_seconds"]}s**, reason **{guard["reason"]}**, return **{guard["returncode"]}**, deadline **{guard["deadline_seconds"]}s**, FINISH **{guard["created_ct"]}**.', "", "```bash", shlex.join(guard["command"]), "```"]
        for name in ("server_readiness.json", "server_receipt.json", "client_command.json"):
            value = optional(ROOT / stage / "run" / name)
            if value is None:
                continue
            summary[stage + "_" + name] = value
            if name == "server_readiness.json":
                text += ["", f'Startup to readiness **{value["startup_seconds"]}s** on warm H100. Adapter-only overhead and cold Kaggle startup are not isolated.']
            else:
                text += ["", "```bash", shlex.join(value["server_argv"] if name == "server_receipt.json" else value), "```"]
    for ev in records(ROOT / "c1e_events.jsonl"):
        if ev.get("state") == "launch":
            text += ["", ev["stage"] + " at " + ev["created_ct"] + ":", "", "```bash", shlex.join(ev["command"]), "```"]
    summary["schedule_lines"] = [l for l in Path("/home/ubuntu/H100_SCHEDULE.md").read_text().splitlines() if "c1e_" in l]
    text += ["", "H100 START/FINISH entries (US Central):", "", "```text", *summary["schedule_lines"], "```"]
    paths = [ROOT / "c1e_terminal.json", ROOT / "c1e_events.jsonl", ROOT / "c1e_eval120_comparison.json",
             ROOT / "c1e/gate2_lowlr_intake.json", ROOT / "c1d_eval120_comparison.json", Path(__file__)]
    for stage in (TRAIN_STAGE, GATE3, GATE4):
        paths += [ROOT / stage / n for n in ("guard.json", "launch.sh", "row_filter.json", "lora/train_log.jsonl",
                  "lora/training_receipt.json", "run/adapter_check.json", "run/server_receipt.json",
                  "run/length_precheck.json", "run/checkpoint_half_panel.json", "run/direct/records.jsonl",
                  "run/direct/submission.json", "run/half_panel/records.jsonl", "run/half_panel/submission.json")]
    summary["artifact_sha256"] = {str(p): file_hash(p) for p in paths if p.is_file()}
    text += ["", "Artifact receipts:", "", "| Artifact | SHA256 |", "|---|---|"]
    text += [f'| `{p}` | `{h}` |' for p, h in summary["artifact_sha256"].items()]
    before_review = datetime.fromisoformat(terminal["created_ct"]) < datetime.fromisoformat("2026-10-12T13:00:00-05:00")
    recommendation = ("Next H100 work: independently replicate the frozen C1e recipe on a predeclared task-disjoint panel before promotion; protect arm (e) until it reproduces. Queue only under the ARC-2 owner's authorization."
                      if terminal["verdict"] == "GO" else
                      "Next H100 work: return it to the ARC-2 owner's existing queue. For the distillation line, prepare a training-only ablation that holds the no-hint row set fixed and isolates LR/rank from row filtering, with a fresh predeclared outcome panel. Question for the 13:00 review: authorize that ablation and its GPU allowance, or end this distillation line? No additional C1e GPU stage is launched.")
    summary["finished_before_1300_review"] = before_review
    summary["next_h100_recommendation"] = recommendation
    text += ["", "#### Decision and next H100 work", "", "**" + terminal["verdict"] + "** under the frozen C1e rules. " + ("The half-panel early stop is a measured partial paired failure; it is not a full eval120 score. " if terminal.get("partial") else ""),
             f'Finished before the **13:00 CDT 2026-10-12** budget review: **{before_review}**. ' + recommendation, "",
             "This is held-out training and host-scored eval120 evidence. No Kaggle candidate was uploaded or submitted. Weights, data and run outputs remain outside Git. C1e ends here.", ""]
    write_json(ROOT / "c1e/final_summary.json", summary)
    with (ROOT / "c1e/report_append.md").open("x") as out:
        out.write("\n".join(text))
    print(json.dumps({"verdict": terminal["verdict"], "gpu_seconds": terminal["gpu_seconds"],
                      "summary_sha256": file_hash(ROOT / "c1e/final_summary.json"),
                      "appendix_sha256": file_hash(ROOT / "c1e/report_append.md")}))


if __name__ == "__main__":
    main()
