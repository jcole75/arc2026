# R65: fresh matched evaluation after the four-update pilot

**Failed closed at September 24 09:07:09 UTC.** R64 failed its subsequent
four-sibling group, so R65 exited 1 without a dispatch receipt, GPU work or
holdout requests. The original queue failure is preserved. Do not restart
R65; R68 is the new conditional evaluation after R66 recovery and R67's
complete four-update acceptance.

R65 was queued September 24 **07:45:19 UTC** behind R64's complete acceptance
and successful service exit. The waiting controller makes no model requests,
performs no optimizer updates and takes no GPU lock. At 07:45:38 UTC it had
zero captures and no dispatch receipt; R64's trainer was the sole GPU process.
`PREQUEUE_OWNERSHIP.json` and `QUEUE_VERIFIED.json` preserve these checks.

Remote: `/lambda/nfs/east-3/arc2026-drm/runs/arc2_fresh_rl_eval_r65_20260924`.
Service: `arc2-fresh-rl-eval-r65-20260924.service`.
Queue: `work/QUEUE_STATUS.json`; actual evaluation: `work/compare`.
Local preparation: `/media/jcole75/8T/arc2026-runs/arc2_fresh_rl_eval_r65_20260924_prepared`.

## Candidate admission

The controller requires R64's final PASS with exactly four cumulative updates
and three new updates. It revalidates the entire accepted R63 ancestor, the
preserved optimizer handoff, and each of R64's updates 2, 3 and 4. Actual update
commands, input-group identities, complete-gradient and numerical-replay
receipts, adapter/optimizer hashes, positive live serving receipts, native
canaries and subsequent four-sibling groups must all agree. Even update 4
requires a finished subsequent generation group. A lone optimizer result does
not admit evaluation.

The candidate comes only from the accepted R64 `update_004` and its optimizer.
No old checkpoint74 path or earlier base score is substituted. If R64 fails,
stops early, changes policy, resets its optimizer or lacks any gate, R65 fails
closed without GPU dispatch. After complete admission it takes the common
exclusive GPU lock and checks that no other workload owns the device. The
queue wait is bounded to ten hours; service runtime is bounded to 45,000 seconds
including waiting, admission and evaluation.

## Fresh paired experiment

Both arms use the same base NVFP4 model and server configuration. The new adapter
is loaded with LoRA enabled in both servers; only the trained arm routes to it.
Each arm separately requires a namespace-checked, byte-identical export and a
positive live adapter effect with stable repeated-base controls before its
native solver gate. The unmodified base arm bypasses the adapter in every
captured efficacy request. The trained arm runs first, then a fresh base arm.

This deliberately evaluates the deployment policy: pinned vLLM 0.29, NVFP4,
MTP 2, qwen3_xml tools/qwen3 reasoning, 40 GiB KV, 262,144 server context,
65,536 client context and 32,768 output limit. Both arms use temperature 1,
top_p .95/top_k 20/min_p 0, neutral penalties and xhigh thinking, seed
2026092301 and the same multiple-test-first c15 queue. Training used BF16,
no speculative decoding and unfiltered top_p 1/top_k -1; equivalence with
that training backend/distribution is not claimed.

The accepted external-board prompt, default compaction, thinking-enabled rescue,
independent first-candidate capture and separate training-feedback repair stay
fixed. The optional second phase is disabled. The system date is pinned to
September 24 throughout both arms. Every initial task request must exactly
match the accepted presentation template, including all query inputs once.

Each arm has a maximum fully charged hour including export, server startup,
live-effect probes, native canary, holdout evaluation and cleanup. Both native
canaries have a **600-second maximum**, explicitly longer than the earlier
300-second evaluation gates and matching the accepted RL solver allowance.
They must write independently training-verified solvers before holdout
admission. Canary time remains charged and its score remains excluded from
efficacy. A live observer records `LAUNCH_VERIFIED.json` only after completed
captured requests, native tools, fresh activity and measured GPU computation.

The existing public holdout30 has 30 tasks and 50 outputs, all excluded from
RL. Missing outputs count wrong. Report exact top1/top2, actual attempted,
returned, written and verified coverage, errors/skips, paired gains/losses,
observed tokens and exact outputs per fully charged hour. Interrupted token
accounting remains incomplete. Both arms and the final exact system/tool/task
prompt comparison must pass; retain valid individual arm scores with caveats
if the pair check fails. This remains one sequential seed on repeatedly used
development evidence.

## Frozen preparation and CPU evidence

Bundle SHA256:
`b8904f00c2b6b4246716413490696f01bb254e48f7d2fc659c5c6b206f25058c`.
Only the new `run_arc2_fresh_rl_evaluation_20260924.py` and `SHA256SUMS` differ
from frozen R64. The harness, evaluator, serving/export helpers, sampling,
reward and updater modules remain byte-identical. Evaluator SHA256 remains
`00b8914da487699fcae1ba98b593997795457cd4d350cd95bd0da4509d338fcc`.

The frozen-controller CPU suite passed 103 tests across evaluation, pilot,
fresh acceptance and dashboard behavior. These exercise every update's
optimizer continuity and subsequent-generation admission; missing live effects,
canaries, groups, changed optimizer bytes, wrong paths and partial parent loops
are rejected. Both fresh evaluation arms run their own effect and solver gates
before the panel, and a process start alone cannot produce launch acceptance.

Remote `CPU_PREFLIGHT.json` checked the exact bundle/data identities, all 1,090
actor tasks, the 30-task/50-output holdout, accepted R63 ancestor, nonzero adapter
namespace against the evaluation model architecture, and all 30 generated task
prompts against completed actual R59 first-phase records. It rejected the still
incomplete R64 parent and deliberate failed/partial service states. These are
CPU checks only, with zero GPU requests and no evaluation acceptance claim.

The dashboard shows R64 as current and R65 as queued until actual evaluation
dispatch. It labels the new four-update lineage separately from checkpoint74,
preserves compact refresh and terminal catch-up, and retains all archived
traces. No additional training, GPU rental or Kaggle launch is authorized here.
