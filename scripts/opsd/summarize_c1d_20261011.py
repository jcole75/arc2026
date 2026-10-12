#!/usr/bin/env python3
"""CPU-only C1d receipts and report appendix; host scoring never feeds training."""
import argparse
import json
import shlex
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.opsd.common import file_hash, now, read_json, write_json
from scripts.opsd.compare import paired, score_run
from scripts.opsd.continue_c1c_h100_20261011 import C1B, ROOT
from scripts.opsd.hinted_dataset import lengths


def optional(path):
    return read_json(path) if path.exists() else None


def records(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    terminal = read_json(ROOT / "c1d_terminal.json")
    summary = {"created_ct": now(), "terminal": terminal, "training": {}, "guards": {},
               "adapters": {}, "served_check": optional(ROOT / "gate3/run/adapter_check.json"),
               "precheck": optional(ROOT / "gate4/run/length_precheck.json"),
               "comparison": optional(ROOT / "c1d_eval120_comparison.json")}
    text = ["\n### C1d terminal results — " + summary["created_ct"], "",
            "**" + terminal["verdict"] + ":** " + terminal["reason"] + ".", "",
            "C1d guarded GPU time: **" + str(terminal["gpu_seconds"]) + "s = "
            + str(terminal["gpu_seconds"] / 3600) + "h**, ceiling **32,400s (9h)**.", "",
            "#### Whole-row caps and training loss curves", ""]
    for stage in ("gate2_retry", "gate2_retry2"):
        directory = ROOT / stage
        if not directory.exists():
            continue
        curve = records(directory / "lora/train_log.jsonl")
        receipt = optional(directory / "lora/training_receipt.json")
        intake = optional(ROOT / "c1d" / (stage + "_intake.json"))
        summary["training"][stage] = {"curve": curve, "receipt": receipt, "intake": intake,
                                       "row_filter": optional(directory / "row_filter.json")}
        text += ["`" + stage + "`: whole-row cap **" + str(intake["cap"]) + "**.", "",
                 "| Set | Original rows / tasks | Kept rows / tasks | Dropped rows | Input / target tokens | Min / median / p90 / max total |",
                 "|---|---|---|---:|---|---|"]
        for role, value in intake["sets"].items():
            l = value["lengths"]
            text += [f'| {role} | {value["original_rows"]} / {value["original_tasks"]} | {value["kept_rows"]} / {value["kept_tasks"]} | {value["dropped_rows"]} | {value["input_tokens"]} / {value["target_tokens"]} | {l["min"]} / {l["median"]} / {l["p90"]} / {l["max"]} |']
        baseline = curve[0]["eval_loss"] if curve else None
        text += ["", "| Step | Train loss | Held-out loss | Base minus held-out | Post-step LR | Seen rows | Peak GiB | Loop seconds |",
                 "|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for row in curve:
            if row.get("final"):
                continue
            v = row.get("eval_loss")
            text += ["| " + " | ".join(str(x) if x is not None else "—" for x in (
                row["step"], row.get("loss"), v, baseline - v if v is not None else None,
                row.get("lr"), row.get("seen_train_rows", 0), row.get("mem_gb"), row.get("s"))) + " |"]
        if receipt:
            text += ["", f'Terminal: step **{receipt["step"]}**, held-out **{receipt["eval_loss"]}**; best **{receipt["best_eval_loss"]}**, base **{receipt["baseline_eval_loss"]}**, improvement **{receipt["baseline_eval_loss"] - receipt["best_eval_loss"]}**, required **{receipt["min_eval_improvement"]}**. Coverage **{receipt["seen_train_rows"]}/{receipt["train_rows"]}**; loss gate **{receipt["passed_loss_gate"]}**.', ""]
        for adapter in ("best", "final", "best_vllm"):
            for path in sorted((directory / "lora" / adapter).glob("adapter*")):
                summary["adapters"][str(path)] = {"bytes": path.stat().st_size, "sha256": file_hash(path)}
    text += ["", "#### Served logprob check", ""]
    proof = summary["served_check"]
    if proof:
        text += ["Raw normalized prompt logprobs; unchanged NVFP4 + MTP2 stack, `--enable-lora --max-lora-rank 32`. Renamed weights/config checked against the trained `best/` checkpoint. Nonzero LoRA-B elements: **" + str(proof["nonzero_b_elements"]) + "**.", "",
                 "| Task | Target tokens | Signed mean gain | Mean absolute effect | Absolute p90 / p99 / max | Repeat-base noise | Pass |",
                 "|---|---:|---:|---:|---|---:|---|"]
        for r in proof["rows"]:
            d = r["adapter_minus_base"]
            text += [f'| {r["task"]} | {r["target_tokens"]} | {r["target_mean_logprob_gain"]} | {r["mean_abs_diff"]} | {d["absolute_p90"]} / {d["absolute_p99"]} / {d["absolute_max"]} | {r["base_repeat_mean_abs_diff"]} | {r["passed"]} |']
        text += ["", "Full signed/absolute tails and BF16-base parity vectors are in the hashed served-check receipt. This proves application and target gain; it does not establish exact BF16/NVFP4 numerical parity.", ""]
    else:
        text += ["UNRUN or incomplete: no terminal corpus served-check receipt. See the terminal gate/reason above.", ""]
    text += ["#### Eval120 versus frozen arm (e)", ""]
    candidate = ROOT / "gate4/run/direct"
    ref_records = records(C1B / "reference_arm_e/records.jsonl")
    candidate_records = records(candidate / "records.jsonl")
    summary["completion_lengths"] = {}
    for name, values in (("arm_e", ref_records), ("C1d", candidate_records)):
        known = [r["usage"]["completion_tokens"] for r in values
                 if not r.get("error") and type((r.get("usage") or {}).get("completion_tokens")) is int]
        summary["completion_lengths"][name] = lengths(known)
    text += ["| Arm | Known completions | Min / median / p90 / max | Total raw completion tokens |",
             "|---|---:|---|---:|"]
    for name, l in summary["completion_lengths"].items():
        text += [f'| {name} | {l["count"]} | {l["min"]} / {l["median"]} / {l["p90"]} / {l["max"]} | {l["sum"]} |']
    if summary["precheck"]:
        text += ["", "First-24 screen receipt:", "", "```json", json.dumps(summary["precheck"], indent=2), "```"]
    else:
        text += ["", "First-24 screen: unrun or incomplete."]
    comparison = summary["comparison"]
    if comparison:
        tasks = read_json("/home/ubuntu/arc2026-staged/eval120_challenges.json")
        solutions = read_json("/home/ubuntu/arc2026-staged/arc-agi-2_evaluation_solutions.json")
        base, bs = score_run(C1B / "reference_arm_e", tasks, solutions, 245760)
        cand, cs = score_run(candidate, tasks, solutions, 245760)
        summary["raw_paired"] = paired(base, cand)
        text += ["", "Production-cap counts use **102,400 tokens**; raw results below use the observed 245,760-token generation ceiling. Over-cap stopped answers do not count in the production-cap result. CI: **3,000 task-cluster bootstrap draws**, seed **20261010**, percentile **95%**. Solve counts are exact output solves; the paired delta is new minus lost outputs.", "",
                 "| Result | Shared outputs / tasks | Arm (e) solves | C1d solves | Net new solves (95% CI) | New / lost correct outputs | Arm (e) / C1d tokens per solve | Candidate/base token ratio (95% CI) |",
                 "|---|---|---:|---:|---|---|---|---|"]
        for name, p in (("102,400 cap", comparison["paired"]), ("Raw", summary["raw_paired"])):
            text += [f'| {name} | {p["shared_outputs"]} / {p["shared_tasks"]} | {p["base_solves"]} | {p["candidate_solves"]} | {p["paired_new_solves"]} ({p["solve_delta_task_bootstrap_95ci"]}) | {len(p["new_correct_outputs"])} / {len(p["lost_correct_outputs"])} | {p["base_tokens_per_solve"]} / {p["candidate_tokens_per_solve"]} | {p["paired_token_ratio"]} ({p["token_ratio_task_bootstrap_95ci"]}) |']
        text += ["", "Completeness (partial panels are descriptive only; they cannot qualify a candidate):", "", "```json", json.dumps({"base": comparison["base_completeness"], "candidate": comparison["candidate_completeness"]}, indent=2), "```"]
    else:
        text += ["", "Paired solves, CI and tokens per solve: **unrun / unavailable**. No eval120 effectiveness conclusion can be drawn from the training loss or the two-row proof."]
    text += ["", "#### Adapter, startup, guards and commands", "",
             "| Adapter file | Bytes | SHA256 |", "|---|---:|---|"]
    for path, value in summary["adapters"].items():
        text += [f'| `{path}` | {value["bytes"]} | `{value["sha256"]}` |']
    if not summary["adapters"]:
        text += ["| No corpus checkpoint saved | — | — |"]
    for stage in ("gate2_retry", "gate2_retry2", "gate3", "gate4"):
        guard = optional(ROOT / stage / "guard.json")
        if guard:
            summary["guards"][stage] = guard
            text += ["", f'`{stage}`: **{guard["elapsed_seconds"]}s**, reason **{guard["reason"]}**, return **{guard["returncode"]}**, deadline **{guard["deadline_seconds"]}s**, FINISH receipt **{guard["created_ct"]}**. Actual guard child command:', "", "```bash", shlex.join(guard["command"]), "```"]
        readiness = optional(ROOT / stage / "run/server_readiness.json")
        server = optional(ROOT / stage / "run/server_receipt.json")
        if readiness:
            summary[stage + "_readiness"] = readiness
            text += ["", f'Server startup to readiness: **{readiness["startup_seconds"]}s** (warm H100; adapter-specific overhead and cold Kaggle startup not isolated).']
        if server:
            text += ["", "Actual served argv:", "", "```bash", shlex.join(server["server_argv"]), "```"]
        client = optional(ROOT / stage / "run/client_command.json")
        if client:
            text += ["", "Actual client argv:", "", "```bash", shlex.join(client), "```"]
    events = records(ROOT / "c1d_events.jsonl")
    for event in events:
        if event.get("state") == "launch":
            text += ["", event["stage"] + " at " + event["created_ct"] + ":", "", "```bash", shlex.join(event["command"]), "```"]
    summary["schedule_lines"] = [l for l in Path("/home/ubuntu/H100_SCHEDULE.md").read_text().splitlines()
                                 if "c1d_" in l]
    text += ["", "C1d START/FINISH entries (US Central):", "", "```text", *summary["schedule_lines"], "```"]
    paths = [ROOT / "c1d_terminal.json", ROOT / "c1d_events.jsonl", Path(__file__),
             ROOT / "gate3/run/adapter_check.json", ROOT / "gate4/run/length_precheck.json",
             ROOT / "c1d_eval120_comparison.json"]
    paths += list((ROOT / "c1d").glob("*_intake.json"))
    for stage in ("gate2_retry", "gate2_retry2", "gate3", "gate4"):
        paths += [ROOT / stage / name for name in ("guard.json", "lora/train_log.jsonl", "lora/training_receipt.json",
                                                  "run/server_receipt.json", "run/direct/records.jsonl",
                                                  "run/direct/submission.json")]
    summary["artifact_sha256"] = {str(p): file_hash(p) for p in paths if p.is_file()}
    text += ["", "Artifact receipts:", "", "| Artifact | SHA256 |", "|---|---|"]
    text += [f'| `{p}` | `{h}` |' for p, h in summary["artifact_sha256"].items()]
    write_json(ROOT / "c1d/final_summary.json", summary)
    text += ["", "Evidence: `c1d_terminal.json`, `c1d/final_summary.json`, `c1d_events.jsonl`, capped-row intake receipts, stage guards and logs. Weights, datasets and run outputs remain outside Git. This is a local held-out/host-scored experiment; no Kaggle upload or submission was performed.", ""]
    (ROOT / "c1d/report_append.md").write_text("\n".join(text))
    print(json.dumps({"verdict": terminal["verdict"], "gpu_seconds": terminal["gpu_seconds"],
                      "summary_sha256": file_hash(ROOT / "c1d/final_summary.json"),
                      "appendix_sha256": file_hash(ROOT / "c1d/report_append.md")}))


if __name__ == "__main__":
    main()
