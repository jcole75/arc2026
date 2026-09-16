# Earlier no-write rescue pilot

Status: remotely queued behind the live original seed09 repeat. Run: `opencode_original_early_rescue2_random15_20260909`.

The completed original-policy baseline entered no-write rescue on 12/15 tasks. Three of those reached an immediate training pass; nine still had no working solver after their 600-second rescue. Rescue consumed 6,240.9 aggregate task-seconds (overlapping at concurrency15). This motivates testing earlier redirection, not treating a missing early program as proof that a task is unsolvable.

The treatment changes only `--max-unmodified-solver-steps` from6 to2 in a separately frozen copy of the completed seed20260910 baseline bundle. The runtime counts completed model steps and triggers only while solver.py remains byte-identical to the seeded stub. It resumes the same session with the existing explicit code-delivery prompt. It preserves the 32,768-token model-output allowance, xhigh reasoning,1200-second initial-stage limit,600-second rescue and8 rescue steps. Initial file reads count as steps; this is an intentionally early intervention and may hurt induction. Candidate code, training verifier, model, task panel, seed, prompt templates and concurrency15 otherwise remain unchanged.

Evaluate all15 fixed public-evaluation tasks (23queries), including unfinished tasks in the denominator. Query outputs remain host-only and cannot influence the intervention or candidate selection. This is the exposed tuning panel, not confirmation. Root dispatches sequentially after the original seed09 repeat and verifies that the predecessor's owned GPU server has stopped.

Primary measurements: official top1/top2 by startup-inclusive time,6.0/15 threshold at1049.04685seconds (half the seed10 baseline's2098.09370seconds), completed query/task coverage, first executable delivery, rescue/training-pass rates, tokens and actual final elapsed time. The external budget is2100seconds from the runner's STARTED timestamp; shutdown/drain is counted in final elapsed time. Preserve predictions before stopping, label unfinished tasks budget-censored, and never interpret a censored task as inherently incorrect or unsolvable. A curve point before the threshold does not alone prove natural completion within the goal time.

A win requires a fresh matched repeat and a separate panel held out from tuning, followed by actual four-L4 validation. The already measured L4 diagnostic is feasibility evidence for that configuration, not proof that this treatment meets the goal.

Preparation script: `scripts/prepare_opencode_early_rescue2_20260909.py`. Frozen source: `/media/jcole75/8T/arc2026-runs/opencode_original_early_rescue2_random15_20260909/bundle`. Training-only rationale: `opencode_early_rescue2_rationale_20260909.json` alongside this document.

Dispatch verified at23:30UTC: budget wrapperPID1378281, frozen pair controllerPID1378283. PLAN SHA256 `c0e121294581c3b5fad2878a7646dd5e051d487eb89721c274b70bf038d3711f`; complete bundle manifest SHA256 `0a6f2d29ea5d0c451121d7ec0188a5d8dc919f3ea72fc9e3a49baaa2714f0e4c`. The local observer is `arc-early-rescue2-live-score-20260909.service`. Remote status confirms waiting for predecessor/controller start; queue time is not charged. Budget-wrapper tests:4passed. Existing frozen runner owns model admission, generation and cleanup.
