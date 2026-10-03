# R68: fresh matched evaluation after the recovered four-update pilot

**Failed closed at September 24 09:55:29 UTC**, service exit 1, before any GPU
or holdout request. R67 exhausted its four-group learning-signal bound without
an additional update. The original failed queue and frozen bundle remain
untouched; do not restart R68. New R69 explicitly evaluates the two accepted
updates, with separate admission and labels; it does not claim four updates.

R68 was queued behind R67 and performed no GPU work or optimizer updates while
waiting. The original R65 evaluation failed closed before any GPU or holdout
request when R64's subsequent group failed. R68 is a new immutable attempt.

Remote: `/lambda/nfs/east-3/arc2026-drm/runs/arc2_fresh_rl_eval_r68_20260924`.
Service: `arc2-fresh-rl-eval-r68-20260924.service`.
Queue: `work/QUEUE_STATUS.json`; dispatched evaluation: `work/compare`.
Prepared bundle: `/media/jcole75/8T/arc2026-runs/arc2_fresh_rl_eval_r68_20260924_prepared`.
Bundle SHA256:
`a0ac88d7a8b6688f6c12830506b3615f325504532fecc8b716b84de240dfe493`.

Only the new recovered-lineage evaluation controller and manifest differ from
frozen R67. It uses R65's evaluation implementation with admission bound to R67
and its two additional updates 3 and 4. The complete R63/R64-step-2/R66 recovery
chain is independently revalidated before R67's optimizer and subsequent-generation
chain. R67 must finish PASS/exit 0 with four cumulative updates, preserved optimizer,
complete replay and gradients, positive serving effect, native verified solver and
actual new four-sibling generation after every update, including update 4. It
then takes the common GPU lock and rejects any competing owner.

The 177-test focused suite passed, including both original and recovered evaluation
controllers, failed/partial parent rejection, preserved optimizer handoff, missing
effect/canary/group failures and fresh per-arm gates. Remote CPU preflight verified
the exact code/data, 1,090 actor tasks, 30 holdout tasks/50 outputs, complete R66
recovery, nonzero adapter namespace against the evaluation architecture and all
30 task-prompt references. It rejected incomplete R67 acceptance. These are CPU
checks, not evaluation acceptance. `QUEUE_VERIFIED.json` records zero captured
requests, no dispatch receipt and R67 as the sole GPU workload.

The frozen paired contract is unchanged from R65: trained first, then a **fresh
base**, each at most 3,600 fully charged seconds including separate export,
startup, effect/native gates, evaluation and cleanup. Both servers enable LoRA
with the same candidate export; only trained efficacy routes to `fresh-rl-four`.
Both arms use filtered NVFP4/MTP2 vLLM 0.29/qwen3_xml, top_p .95/top_k 20,
neutral penalties/xhigh, seed 2026092301/c15, external boards, one phase, default
compaction and fixed September 24 date. This explicitly differs from training's
unfiltered BF16/no-MTP backend. Each arm requires positive live adapter effect
on this evaluation backend and a fresh independently verified native solver
before holdout admission. The native gates are capped at 600 seconds and charged
but unscored. No previous base score or checkpoint74 adapter is reused.

Report full-denominator exact top1/top2, attempted/returned/written/verified
coverage, errors/skips, paired gains/losses, observed tokens and fully charged
exact solves/hour. Preserve failed pair annotations even if an individual arm
finishes. This remains one sequential seed on repeatedly used public development
evidence. No optimizer update or Kaggle launch is permitted. R68's native GPU
evaluation never began.
