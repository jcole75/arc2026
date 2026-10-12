#!/usr/bin/env python3
"""CPU-only terminal report for C1f, including prior losses and the predeclared interpretation."""
import argparse
import json
import shlex
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.opsd.common import file_hash, now, read_json, write_json
from scripts.opsd.compare import paired, score_run
from scripts.opsd.continue_c1c_h100_20261011 import C1B, ROOT
from scripts.opsd.continue_c1f_h100_20261012 import GATE3, GATE4, TRAIN_STAGE
from scripts.opsd.half_panel import damage_again
from scripts.opsd.hinted_dataset import lengths


def optional(path):
    return read_json(path) if path.exists() else None


def records(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    terminal = read_json(ROOT / "c1f_terminal.json")
    training, audit, run = ROOT / TRAIN_STAGE / "lora", ROOT / "c1f", ROOT / GATE4 / "run"
    intake = read_json(audit / "intake.json")
    curve = records(training / "train_log.jsonl")
    receipt = optional(training / "training_receipt.json")
    selection = optional(audit / "checkpoint_selection.json")
    proof = optional(ROOT / GATE3 / "run/adapter_check.json")
    half = optional(run / "checkpoint_half_panel.json")
    precheck = optional(run / "length_precheck.json")
    observed = optional(ROOT / "c1f_eval120_observed_comparison.json")
    comparison = optional(ROOT / "c1f_eval120_half_comparison.json")
    summary = {"created_ct": now(), "terminal": terminal, "training": {"intake": intake, "curve": curve,
               "receipt": receipt, "selection": selection}, "served_check": proof, "half_panel": half,
               "precheck": precheck, "half_comparison": comparison, "observed_comparison": observed,
               "raw_half_paired": None, "damage": {}, "completion_lengths": {}, "guards": {},
               "adapters": {}, "receipts_sha256": {}, "commands": []}
    text = ["", "### C1f terminal results — " + summary["created_ct"], "",
            f'**{terminal["verdict"]}:** {terminal["reason"]}.', "",
            f'Guarded GPU time: **{terminal["gpu_seconds"]}s / {terminal["gpu_seconds"] / 3600}h**. '
            f'Serving release bound: **{terminal["release_ct"]}**. Selected checkpoint: **{terminal["checkpoint"]}**.', "",
            "#### Frozen anchor rows and loss curve", "",
            "Every prompt, complete target token ID and loss mask was reconstructed on CPU from the original "
            "unhinted first trace. Correctness uses the rebuilt pool's training solutions. No eval120 solution "
            "was opened during intake, training, proof-row selection or checkpoint selection. All **540** pool "
            "tasks have **0** exact train/test-input-grid overlaps with eval120.", "",
            "| Set | Rows / distinct tasks | Input / target tokens | Min / median / p90 / max total tokens | SHA256 |",
            "|---|---|---|---|---|"]
    for role, v in intake["sets"].items():
        l = v["lengths"]
        text += [f'| {role} | {v["rows"]} / {v["tasks"]} | {v["input_tokens"]} / {v["target_tokens"]} | '
                 f'{l["min"]} / {l["median"]} / {l["p90"]} / {l["max"]} | `{v["sha256"]}` |']
    text += ["", "Inherited build receipt (its even-sized length medians use the upper middle; the table uses the conventional median):",
             "", "```json", json.dumps(intake["row_build"], indent=2), "```", "",
             "Recipe: LR **2e-5**, rank **16**, alpha **32**, cap **24,576**, gradient accumulation **8**, "
             "torch-segmented gradients, activation offload, CE chunk **1024**, first evaluation/save/stop at "
             "step **27**, configured minimum held-out improvement **0.0001**. The original launch and trainer "
             "were not modified. C1f waives only the loss-gain pass criterion, not the inherited training stop rules.", "",
             "| Step | Train loss | Held-out loss | Base minus held-out | Post-step LR | Seen rows | Peak GiB | Loop seconds |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    baseline = next((r["eval_loss"] for r in curve if r.get("step") == 0), None)
    for r in curve:
        if r.get("final"):
            continue
        ev = r.get("eval_loss")
        values = (r["step"], r.get("loss"), ev, baseline - ev if ev is not None and baseline is not None else None,
                  r.get("lr"), r.get("seen_train_rows", 0), r.get("mem_gb"), r.get("s"))
        text += ["| " + " | ".join(str(v) if v is not None else "—" for v in values) + " |"]
    if receipt:
        text += ["", f'Final step **{receipt["step"]}**, held-out base **{receipt["baseline_eval_loss"]}**, '
                 f'best **{receipt["best_eval_loss"]}**, final **{receipt["eval_loss"]}**; '
                 f'base-minus-best **{receipt["baseline_eval_loss"] - receipt["best_eval_loss"]}**; '
                 f'loss gate **{receipt["passed_loss_gate"]}**, coverage **{receipt["seen_train_rows"]}/{receipt["train_rows"]}**. '
                 f'C1f deploys **{terminal["checkpoint"]}**, selected before eval120 host scoring.', "",
                 "| Validation task/index | Supervised tokens | Base loss | Final loss | Base minus final |",
                 "|---|---:|---:|---:|---:|"]
        initial = next(r["eval_per_row"] for r in curve if r.get("step") == 0)
        final = receipt["eval_per_row"]
        if len(initial) != len(final):
            raise ValueError("Validation curve coverage changed")
        for b, c in zip(initial, final):
            if (b["task"], b["test_index"], b["tokens"]) != (c["task"], c["test_index"], c["tokens"]):
                raise ValueError("Validation row identity changed")
            text += [f'| {b["task"]}/{b["test_index"]} | {b["tokens"]} | {b["loss"]} | {c["loss"]} | {b["loss"] - c["loss"]} |']
    text += ["", "#### Served application proof", ""]
    if proof:
        text += [f'Proof **{proof["passed"]}**; nonzero LoRA-B elements **{proof["nonzero_b_elements"]}**; '
                 f'loss-gain waiver **{proof["control_allow_no_loss_gain"]}**, original loss-gate outcome '
                 f'**{proof["training_passed_loss_gate"]}**. Source checkpoint **`{proof["source_adapter"]}`**.', "",
                 "The NVFP4/MTP2 rank-16 server uses `--enable-lora`; renamed tensors and config are "
                 "exactly equal to the chosen trained checkpoint. Two shortest complete anchor training "
                 "rows from distinct tasks were frozen before serving. All likelihoods are raw normalized "
                 "prompt logprobs. Each target must improve and have mean absolute effect above "
                 "`max(0.001, 5 * repeated-base noise)`; these thresholds are identical to C1e. Optional "
                 "same-token bf16 base vectors are unavailable because the inherited anchor trainer did "
                 "not export them; no extra GPU job was added.", "",
                 "| Task | Target tokens | Signed mean gain | Mean absolute effect | Absolute p90 / p99 / max | Repeat noise | Pass |",
                 "|---|---:|---:|---:|---|---:|---|"]
        for r in proof["rows"]:
            d = r["adapter_minus_base"]
            text += [f'| {r["task"]} | {r["target_tokens"]} | {r["target_mean_logprob_gain"]} | {r["mean_abs_diff"]} | '
                     f'{d["absolute_p90"]} / {d["absolute_p99"]} / {d["absolute_max"]} | '
                     f'{r["base_repeat_mean_abs_diff"]} | {r["passed"]} |']
        text += ["", "Complete proof distributions:", "", "```json", json.dumps(proof, indent=2), "```"]
    else:
        text += ["No terminal served proof; no deployment or accuracy claim."]
    text += ["", "#### First-86 paired eval120 comparison", ""]
    if precheck:
        text += [f'First-24 length screen **{precheck["passed"]}** at **{precheck["created_ct"]}**: candidate '
                 f'median **{precheck["candidate_median_completion_tokens"]}**, paired arm (e) '
                 f'**{precheck["arm_e_paired_median_completion_tokens"]}**, **{precheck["paired_reference_outputs"]}** '
                 'reference pairs. Fixed limits: median at least **8,000** and at most **3x** paired base.', ""]
    if comparison and half:
        tasks = read_json("/home/ubuntu/arc2026-staged/eval120_challenges.json")
        solutions = read_json("/home/ubuntu/arc2026-staged/arc-agi-2_evaluation_solutions.json")
        base, _ = score_run(C1B / "reference_arm_e", tasks, solutions, 102400)
        cand, _ = score_run(run / "half_panel", tasks, solutions, 102400)
        raw_base, _ = score_run(C1B / "reference_arm_e", tasks, solutions, 245760)
        raw_cand, _ = score_run(run / "half_panel", tasks, solutions, 245760)
        summary["raw_half_paired"] = paired(raw_base, raw_cand)
        p = comparison["paired"]
        text += [f'Unconditional half-panel stop at **{half["created_ct"]}**: exactly **{half["records"]}** frozen '
                 f'terminal records, **{half["observed_records_at_checkpoint"]}** seen when the check started. '
                 f'Eligible paired cohort **{p["shared_outputs"]} outputs / {p["shared_tasks"]} tasks**; '
                 f'arm (e) **{p["base_solves"]}**, C1f **{p["candidate_solves"]}**, paired net '
                 f'**{p["paired_new_solves"]}**, task-bootstrap 95% CI **{p["solve_delta_task_bootstrap_95ci"]}**, '
                 f'**{len(p["new_correct_outputs"])} new / {len(p["lost_correct_outputs"])} lost**.', "",
                 "C1f uses C1e's first-86 completion-order rule. The output IDs can differ because the adapters "
                 "change completion times. The intervals describe this partial completion-selected cohort; "
                 "they are not a full eval120 estimate or an independently sampled confirmation. Labels "
                 "only score frozen outputs; they never choose an adapter, prompt, continuation policy or checkpoint.", "",
                 "Solves count parsed stopped exact grids at or below **102,400** tokens. Capped token "
                 "cost is `min(observed, 102400)`. Raw scoring uses the **245,760** generation ceiling. "
                 "Bootstrap: **3,000 task-cluster draws**, seed **20261010**, percentile **95%**.", "",
                 "| Cohort | Shared outputs / tasks | Arm (e) / candidate solves | Net (95% CI) | New / lost | Base / candidate tokens per solve | Tokens/solve ratio | Total token ratio (95% CI) |",
                 "|---|---|---|---|---|---|---|---|"]
        cohorts = [("C1f frozen half, cap", comparison["paired"]), ("C1f frozen half, raw", summary["raw_half_paired"])]
        if observed:
            cohorts += [("C1f observed terminal records, cap", observed["paired"])]
        prior_e = read_json(ROOT / "c1e_eval120_comparison.json")
        cohorts += [("C1e frozen half, cap (different completion subset)", prior_e["paired"])]
        prior_e_scored, _ = score_run(ROOT / "c1e_gate4/run/half_panel", tasks, solutions, 102400)
        common = set(base) & set(cand) & set(prior_e_scored)
        if common:
            summary["common_c1e_c1f_outputs"] = [list(k) for k in sorted(common)]
            summary["common_c1e_paired"] = paired({k: base[k] for k in common}, {k: prior_e_scored[k] for k in common})
            summary["common_c1f_paired"] = paired({k: base[k] for k in common}, {k: cand[k] for k in common})
            cohorts += [("C1e on common C1e/C1f outputs", summary["common_c1e_paired"]),
                        ("C1f on common C1e/C1f outputs", summary["common_c1f_paired"])]
        for name, q in cohorts:
            bt, ct = q["base_tokens_per_solve"], q["candidate_tokens_per_solve"]
            ratio = ct / bt if ct is not None and bt else None
            text += [f'| {name} | {q["shared_outputs"]} / {q["shared_tasks"]} | {q["base_solves"]} / '
                     f'{q["candidate_solves"]} | {q["paired_new_solves"]} ({q["solve_delta_task_bootstrap_95ci"]}) | '
                     f'{len(q["new_correct_outputs"])} / {len(q["lost_correct_outputs"])} | {bt} / {ct} | {ratio} | '
                     f'{q["paired_token_ratio"]} ({q["token_ratio_task_bootstrap_95ci"]}) |']
        text += ["", "All frozen new/lost output identities:", "", "```json",
                 json.dumps({k: p[k] for k in ("new_correct_outputs", "lost_correct_outputs")}, indent=2), "```", "",
                 "Frozen half completeness (missing outputs are unobserved, never scored as damage):", "", "```json",
                 json.dumps({"base": comparison["base_completeness"], "candidate": comparison["candidate_completeness"]}, indent=2), "```"]
        prior_d = read_json(ROOT / "c1d_eval120_comparison.json")["paired"]["lost_correct_outputs"]
        prior_elost = prior_e["paired"]["lost_correct_outputs"]
        summary["damage"]["C1d_prior31"] = damage_again(prior_d, cand)
        summary["damage"]["C1e_prior20"] = damage_again(prior_elost, cand)
        current_lost = {tuple(k) for k in p["lost_correct_outputs"]}
        d_lost, e_lost = set(map(tuple, prior_d)), set(map(tuple, prior_elost))
        summary["lost_intersections"] = {"C1f_and_C1d": [list(k) for k in sorted(current_lost & d_lost)],
                                         "C1f_and_C1e": [list(k) for k in sorted(current_lost & e_lost)],
                                         "all_three": [list(k) for k in sorted(current_lost & d_lost & e_lost)],
                                         "C1f_only_vs_both_prior_lists": [list(k) for k in sorted(current_lost - d_lost - e_lost)]}
        text += ["", "| Prior lost cohort | Prior losses | Lost again | Recovered | Unobserved |",
                 "|---|---:|---:|---:|---:|"]
        for name, d in summary["damage"].items():
            text += [f'| {name} | {d["prior_lost_count"]} | {len(d["persistent_lost"])} | {len(d["recovered"])} | {len(d["unobserved"])} |']
        text += ["", "Every damage/recovery/unknown identity, plus lost-list intersections:", "", "```json",
                 json.dumps({"damage": summary["damage"], "lost_intersections": summary["lost_intersections"]}, indent=2), "```"]
        shared = set(base) & set(cand)
        for name, scored in (("arm_e_shared", base), ("C1f_shared", cand)):
            summary["completion_lengths"][name] = lengths([scored[k]["raw_tokens"] for k in shared])
        for name, path in (("arm_e_all", C1B / "reference_arm_e/records.jsonl"),
                           ("C1f_frozen_half", run / "half_panel/records.jsonl"), ("C1f_terminal_observed", run / "direct/records.jsonl")):
            rs = records(path)
            summary["completion_lengths"][name] = lengths([r["usage"]["completion_tokens"] for r in rs
                if not r.get("error") and type((r.get("usage") or {}).get("completion_tokens")) is int])
        text += ["", "| Completion cohort | Known outputs | Min / median / p90 / max raw completion tokens | Raw sum |",
                 "|---|---:|---|---:|"]
        for name, l in summary["completion_lengths"].items():
            text += [f'| {name} | {l["count"]} | {l["min"]} / {l["median"]} / {l["p90"]} / {l["max"]} | {l["sum"]} |']
    else:
        text += ["The first-86 paired endpoint was not obtained; the control cannot answer the causal question."]
    text += ["", "#### Checkpoints, serving startup, guards and commands", ""]
    for name in ("best", "step_27", "final", (terminal["checkpoint"] or "unavailable") + "_vllm"):
        for path in sorted((training / name).glob("adapter*")):
            summary["adapters"][str(path)] = {"bytes": path.stat().st_size, "sha256": file_hash(path)}
    text += ["| Adapter file | Bytes | SHA256 |", "|---|---:|---|"]
    for path, v in summary["adapters"].items():
        text += [f'| `{path}` | {v["bytes"]} | `{v["sha256"]}` |']
    text += ["", "Inherited gate-2 shell wrapper (observed, never re-executed):", "", "```bash",
             (ROOT / TRAIN_STAGE / "launch.sh").read_text().strip(), "```"]
    for stage in (TRAIN_STAGE, GATE3, GATE4):
        guard = optional(ROOT / stage / "guard.json")
        if guard:
            summary["guards"][stage] = guard
            text += ["", f'`{stage}` FINISH **{guard["created_ct"]}**, elapsed **{guard["elapsed_seconds"]}s**, '
                     f'reason **{guard["reason"]}**, return **{guard["returncode"]}**, deadline **{guard["deadline_seconds"]}s**.',
                     "", "```bash", shlex.join(guard["command"]), "```"]
        for name in ("server_readiness.json", "server_receipt.json", "client_command.json"):
            value = optional(ROOT / stage / "run" / name)
            if value is None:
                continue
            if name == "server_readiness.json":
                text += ["", f'Server startup **{value["startup_seconds"]}s**; ready **{value["created_ct"]}**. '
                         'Warm host startup; isolated LoRA overhead and cold startup are not measured.']
            elif name == "server_receipt.json":
                text += ["", "```bash", shlex.join(value["server_argv"]), "```"]
            else:
                text += ["", "```bash", shlex.join(value), "```"]
    events = records(ROOT / "c1f_events.jsonl")
    summary["commands"] = [e for e in events if e.get("state") == "launch"]
    for e in summary["commands"]:
        text += ["", f'{e["stage"]} at {e["created_ct"]}:', "", "```bash", e["shell_command"], "```"]
    schedule = [line for line in Path("/home/ubuntu/H100_SCHEDULE.md").read_text().splitlines()
                if "c1f_" in line and ("START" in line or "FINISH" in line)]
    summary["schedule_lines"] = schedule
    text += ["", "H100 START/FINISH lines (US Central):", "", "```text", "\n".join(schedule), "```"]
    receipt_paths = [ROOT / "c1f_terminal.json", ROOT / "c1f_events.jsonl", audit / "intake.json",
                     audit / "checkpoint_selection.json", audit / "proof_two.jsonl", training / "train_log.jsonl",
                     training / "training_receipt.json", ROOT / "c1f_eval120_half_comparison.json",
                     ROOT / "c1f_eval120_observed_comparison.json", ROOT / "c1d_eval120_comparison.json",
                     ROOT / "c1e_eval120_comparison.json"]
    receipt_paths += [ROOT / stage / "guard.json" for stage in (TRAIN_STAGE, GATE3, GATE4)]
    receipt_paths += [ROOT / GATE3 / "run" / name for name in ("adapter_check.json", "raw_logprob_vectors.json", "server_receipt.json")]
    receipt_paths += [run / name for name in ("server_receipt.json", "length_precheck.json", "checkpoint_half_panel.json",
                     "half_panel/records.jsonl", "half_panel/submission.json", "direct/records.jsonl", "direct/submission.json")]
    receipt_paths += [C1B / "reference_arm_e" / name for name in ("records.jsonl", "submission.json")]
    summary["receipts_sha256"] = {str(p): file_hash(p) for p in receipt_paths if p.is_file()}
    text += ["", "| Receipt | SHA256 |", "|---|---|"]
    for path, sha in summary["receipts_sha256"].items():
        text += [f'| `{path}` | `{sha}` |']
    text += ["", "#### Interpretation and next experiment (proposed only)", ""]
    if terminal["verdict"] == "CONTROL COMPLETE" and comparison:
        p = comparison["paired"]
        if p["paired_new_solves"] > -5:
            text += ["Under the predeclared **net > -5** rule, this anchor adapter is within the control's "
                     "tolerance of base: **the hinted data caused the C1d/C1e regressions under this decision "
                     "rule**, rather than a universal cost from any LoRA in the pipeline. The result favors "
                     "a data explanation; this single partial control does not prove all LoRAs are harmless. "
                     "Source tasks, difficulty and target distribution differ, even though the C1e recipe is fixed.", "",
                     "Next I would predeclare a training-only mixed anchor/hinted ablation with this recipe "
                     "and a fresh fixed evaluation cohort; changing one data factor at a time would separate "
                     "hint-conditioned reasoning from source/difficulty effects. No such experiment is started."]
        else:
            text += ["Under the predeclared **net <= -5** rule, the anchor adapter also regresses: "
                     "**the LoRA train/serve path is the likely cause**, rather than the hint-conditioned "
                     "data alone. The correct unhinted anchor control weakens a hint-only explanation; "
                     "generic SFT data/curriculum effects remain possible and the partial panel is not "
                     "a proof of a precision bug.", "",
                     "Next I would serve this same adapter on the **bf16 base with vLLM** for a frozen "
                     "**30-output paired base/adapter probe**, using input-only selection (first 30 sorted "
                     "eval120 output IDs), the same native prompt, xhigh, one attempt, seed 20260910, and "
                     "102,400 accounting. Both bf16 arms would use the same feasible memory/server settings. "
                     "Report both base-relative deltas and a difference-in-differences with the corresponding "
                     "NVFP4 cohort. Recovery on bf16 favors failed bf16-to-NVFP4 delta transfer; loss on both "
                     "favors a training/data generalization effect. This probe is proposed, not launched."]
        text += ["", "To isolate precision transfer further, measure same-token raw normalized target "
                 "logprobs for bf16 base/adapter and NVFP4 base/adapter on frozen training proof and "
                 "validation rows. Compare signed deltas and their correlation, not just absolute base "
                 "parity. Separately compare NVFP4 base with LoRA disabled, LoRA enabled but requesting "
                 "the base, and a zero-B adapter, with MTP held fixed; this isolates `--enable-lora` "
                 "and serving-kernel effects from the learned update. These checks distinguish numerical "
                 "delta transfer, serving changes, and data effects. None is run within C1f."]
    else:
        text += ["The control endpoint is incomplete; no attribution is justified. Record the terminal "
                 "blocker above for the 13:00 review. No replacement or additional GPU work is started."]
    finished_before_review = terminal["created_ct"] < "2026-10-12T13:00:00-05:00"
    text += ["", f'Finished before the **13:00 CDT** review: **{finished_before_review}**. '
             "C1f stops here. No further GPU stage, paid resource, Kaggle push or submission is started. "
             "This is host-scored eval120 evidence; checkpoints and raw outputs remain outside Git."]
    write_json(audit / "c1f_summary.json", summary)
    (audit / "report_section.md").write_text("\n".join(text).rstrip() + "\n")
    print(json.dumps({"verdict": terminal["verdict"], "checkpoint": terminal["checkpoint"], "paired":
                     comparison["paired"] if comparison else None, "summary": str(audit / "c1f_summary.json"),
                     "report": str(audit / "report_section.md")}))


if __name__ == "__main__":
    main()
