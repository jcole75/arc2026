#!/usr/bin/env python3
"""Prepare, but never submit, the terminal three-seed rescue packet for Pro."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import time


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / 'docs/experiments/opencode_c15_rescue_three_seed_result_20260915.json'
SOURCE_AUDIT = ROOT / 'docs/experiments/gpt6_pro_rescue_repair_source_first_audit_20260915.md'
PRIOR_DECISION = ROOT / 'docs/experiments/pro_reviews/20260915_rescue_pair_results_adjudication/decision.json'
TARGET = ROOT / 'docs/experiments/pro_reviews/20260915_rescue_three_seed_adjudication'
FEEDBACK_COST = ROOT / 'docs/experiments/opencode_rescue_feedback_request_cost_20260915.json'
FEEDBACK_DECISION = ROOT / 'docs/experiments/opencode_rescue_feedback_resource_decision_20260915.md'
CAPACITY = ROOT / 'docs/experiments/opencode_confirmation_capacity_recheck_20260915.json'
TRANSFER = ROOT / 'eval_out/opencode_exposed_transfer30_20260915_prepared/PANEL_RECEIPT.json'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_prompt(result: dict, feedback_cost: dict | None = None,
                 capacity: dict | None = None) -> str:
    aggregate = result['aggregate']
    feedback_note = ''
    capacity_note = (
        'Confirmation capacity has not been provided; verify exposure before '
        'recommending any panel as unexposed.'
    )
    if capacity is not None:
        capacity_note = (
            f"The label-free exposure audit leaves at most {capacity['strict_remaining_count']} "
            'public-evaluation tasks outside its recorded exclusions. '
            f"All-public120 prior evaluation recorded: {capacity['prior_direct_generated_and_scored_public120']}. "
            'A genuinely unexposed public confirmation30 is unavailable under this audit. '
            'The old confirmation15 overlaps the current tuning panel. Do not recommend '
            'relabeling reused tasks as unexposed. A prospective transfer30 outside the '
            'current panel would still be exposed evidence and cannot satisfy independent '
            'confirmation; state what new evidence would be needed.'
        )
    if feedback_cost is not None:
        matches = feedback_cost['matches']
        feedback_note = (
            '\nAdditional source-first follow-up: the verifier-feedback handoff was '
            'audited before this result adjudication. '
            f'{len(matches)} immediate test-only steps matched exact tool-call IDs '
            'to complete HTTP captures, totaling '
            f'{sum(row["duration_seconds"] for row in matches):.3f} request-seconds '
            'across two sealed runs. Concurrent request latencies are not additive '
            'run-time savings. Host/workspace execution equivalence remains unverified. '
            'The standalone feedback arm is parked because measured direct cost is small; '
            'the attached resource decision preserves the evidence limits. Do not treat '
            'the earlier 15/19 first-tool frequency as proof of a large saved-turn budget.\n'
        )
    return f"""Continue the source-first rescue/repair review in the existing GPT-6 Pro conversation.

The preregistered three-seed exposed-development replication is now terminal. The attached sealed evidence contains every paired seed and preserves startup-through-cleanup time, completed/censored coverage, official top-2 points, correct outputs, per-task contributions, and the largest-task sensitivity check. Query labels were retrospective host-only signals and were never deployed to generation.

Contrast: {result['treatment_name']} minus {result['control_name']}.
Seeds: {result['seeds']}.
Official point deltas by seed: {aggregate['official_point_deltas_by_seed']}.
Aggregate treatment/control official points: {aggregate['treatment_official_top2_points']} / {aggregate['control_official_top2_points']}.
Treatment/control correct outputs per charged hour: {aggregate['treatment_top2_outputs_per_charged_hour']:.6f} / {aggregate['control_top2_outputs_per_charged_hour']:.6f}.
Pooled output-rate gain: {aggregate.get('pooled_top2_outputs_per_charged_hour_gain')}.
Paired output-rate differences by seed: {aggregate.get('top2_output_rate_differences_by_seed')}.
Development rate gate: {aggregate.get('development_rate_gate')}.
Treatment/control completed tasks: {aggregate.get('treatment_complete_tasks')} / {aggregate.get('control_complete_tasks')}; censored tasks: {aggregate.get('treatment_censored_tasks')} / {aggregate.get('control_censored_tasks')}.
Treatment/control fully solved top-2 task counts: {aggregate.get('treatment_top2_fully_solved_tasks')} / {aggregate.get('control_top2_fully_solved_tasks')}.
Treatment/control rescue-task executions: {aggregate.get('treatment_rescue_task_executions')} / {aggregate.get('control_rescue_task_executions')}.
Treatment mechanism-path aggregate: {aggregate.get('treatment_mechanism_task_breakdown')}.
Control mechanism-path aggregate: {aggregate.get('control_mechanism_task_breakdown')}.
{feedback_note}
Treatment/control captured total tokens: {aggregate.get('treatment_total_tokens')} / {aggregate.get('control_total_tokens')}; runs with incomplete token usage: {aggregate.get('treatment_token_usage_incomplete_runs')} / {aggregate.get('control_token_usage_incomplete_runs')}.
Total point delta without the largest aggregate task contributor: {aggregate['total_point_delta_without_largest_task']:+.6f}.

Each run summary also contains a `mechanism_task_breakdown` separating primary
returns, immediate rescue training passes, rescue-plus-thinking-repair passes,
other rescue passes and failed rescues. Treat this as post-hoc realized-path
accounting, not a counterfactual causal estimate. Use it to decide whether the
score-time result is consistent with productive candidate recovery and to name
the smallest follow-up mechanism test if needed.

Each pair also includes `matched_elapsed_observations` at 10-minute intervals.
These select only a recorded change at or before the checkpoint and expose its
age. The observer polls every 15 seconds but appends only when submission hash
or completed-task count changes. Change age is therefore not polling delay.
The curve alone cannot rule out historical observation outages.
Do not interpret them as exact commit-time scores or use a favorable checkpoint
as a new promotion rule. Unequal natural completion times limit extrapolation
of panel-average rates to a longer continuously supplied workload.

Prior review correction: compactor-to-root decoding leakage was retracted after
native-cycle tests and a stage-aware session join. Intentional no-write rescue
overrides explained the apparent leakage. Do not revive the superseded root-role
isolation experiment without new contradictory evidence.

Confirmation feasibility: {capacity_note}

Adjudicate whether the treatment is a credible replicated score-time improvement, should be rejected, or remains inconclusive. Separate observed facts, causal limits from concurrent serving, seed uncertainty, task-contributor concentration, and the competition implication. Decide the single next action: freeze an unexposed confirmation30, retain the control and test another isolated mechanism, or collect specifically named additional evidence. Do not promote exposed-panel evidence by itself and do not propose query-label feedback, answer access, or post-hoc task selection.
"""


def main() -> None:
    if TARGET.exists():
        raise FileExistsError(TARGET)
    result = json.loads(RESULT.read_text())
    if (result.get('status') != 'terminal_host_scored_exposed_development_replication'
            or result.get('pro_review_required') is not True
            or result.get('query_labels_deployed') is not False
            or result.get('promotion_authorized') is not False):
        raise RuntimeError('terminal result is not eligible for the prepared Pro packet')
    TARGET.mkdir(parents=True)
    evidence = TARGET / 'sealed_three_seed_result.json'
    shutil.copyfile(RESULT, evidence)
    prompt = TARGET / 'submitted_prompt.md'
    feedback_cost = json.loads(FEEDBACK_COST.read_text()) if FEEDBACK_COST.is_file() else None
    capacity = json.loads(CAPACITY.read_text()) if CAPACITY.is_file() else None
    prompt.write_text(build_prompt(result, feedback_cost, capacity))
    supplemental = []
    for source in (FEEDBACK_COST, FEEDBACK_DECISION, CAPACITY, TRANSFER):
        if source.is_file():
            destination = TARGET / source.name
            shutil.copyfile(source, destination)
            supplemental.append({'path': str(destination.relative_to(ROOT)), 'sha256': sha(destination)})
    receipt = {
        'schema': 'opencode-rescue-three-seed-pro-packet-v1',
        'status': 'prepared_not_submitted',
        'prepared_unix': time.time(),
        'requested_model': 'GPT-6 Pro',
        'continue_conversation_url': 'https://chatgpt.com/c/6aa8f5c2-ab1c-83ea-8a97-828845679360',
        'prompt_path': str(prompt.relative_to(ROOT)),
        'prompt_sha256': sha(prompt),
        'evidence_path': str(evidence.relative_to(ROOT)),
        'evidence_sha256': sha(evidence),
        'source_audit_path': str(SOURCE_AUDIT.relative_to(ROOT)),
        'source_audit_sha256': sha(SOURCE_AUDIT),
        'prior_decision_path': str(PRIOR_DECISION.relative_to(ROOT)),
        'prior_decision_sha256': sha(PRIOR_DECISION),
        'query_labels_deployed': False,
        'submitted': False,
        'supplemental_evidence': supplemental,
        'limit': 'Packet preparation only. No website submission, Pro response, promotion, or confirmation claim.',
    }
    (TARGET / 'receipt.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(TARGET / 'receipt.json')


if __name__ == '__main__':
    main()
