# Current user-directed objective

Pin down the standalone DRM score regression and work toward a submission with
the best verified settings. First reproduce the 5.69 notebook unchanged locally;
do not start by correcting its pool, epochs, seeds or inference settings.

1. Stage the published runtime and notebook settings with hashes.
2. Reproduce on frozen development30 with no query labels in generation.
3. Verify actual updates, outputs, score and timing. If it does not reproduce a
   low result, investigate runtime/hardware/partition and generalization gaps.
4. Only after reproduction, isolate causes with matched changes.
5. Prepare the best supported notebook with a minimal public smoke branch.
   Upload/submission requires explicit authorization.

Preserve external GPU owners and immutable artifacts. No GH200 or Vast access
is authorized by this objective. The oversized inference batch sweep was stopped
after four complete groups; its partial artifacts are preserved and unscored.
The NVARC waiter was resumed successfully. Published runtime staging is complete.

App goal creation initially failed because the older goal was unfinished; the
user requested a retry and the focused goal was successfully created and is
active. No recurring monitor was created.

## Reproduction launched

Service `arc-drm569-local-reproduction-20260904.service` started at
2026-09-05 02:13:48 UTC, output
`/media/jcole75/8T/arc2026-runs/drm569_local_reproduction_20260904`.
The live first cohort targets1604 updates. No score is read mid-run.
`scripts/verify_drm569_reproduction_settings.py` passes:25 notebook settings
match,64 published runtime file hashes match, and the runner reports the
challenge-only hidden branch with no solution path. Hardware, local paths and
the public development panel are the disclosed reproduction differences.
The local panel uses the notebook's balancing policy, not the earlier
hand-frozen partition; this is intentional full-recipe reproduction.

## Reproduction terminal: low score did not reproduce

The unchanged recipe completed all 10 groups / 30 tasks / 50 queries in about
2h31m on the local RTX3090. The service exited with status 0. Independent
`audit_drm569_terminal.py` passed after GENERATION_COMPLETE and COMPLETE:
6.0/30 official points, 4 exact tasks, 10/50 query hits, zero both-empty queries.
All 25 settings and 64 published runtime hashes still match. The external
NVARC waiter was restored and observed in state Ss, not stopped.

Actual updates by group were 1356,1334,1334,1195,1195,1200,1200,1201,1312,1312.
Thus the update shortfall is real, but this run does not support blaming it or
pool583 for a severe score collapse: the complete recipe scored 6.0/30 versus
the historical selected recipe's 5.5/30 on this development panel. Different
partition/seeds/runtime settings prevent interpreting that comparison as an
isolated improvement. Nor is 6.0/30 an estimate of the Kaggle hidden score.

Next: audit remaining reproduction differences and per-task prediction overlap,
then choose a controlled comparison that can discriminate hidden-panel
generalization from a runtime/partition issue. Do not launch a speculative pool
fix as if pool583 has now been established as the cause. Notebook preparation
and cause isolation remain incomplete; the goal remains active.

## Exact reference search

Prepared `drm1361_reference_plan_20260905.json` directly from the downloaded
13.61 notebook AST: g30,3200 epochs/cap,batch32,pool300,AIRV128/evalbatch128,
train seed0/eval seed20260803. It is metadata only, not a launched run.

The closest inspected historical reference,
`drm_w1280_step1600k_proven_adamatan2_20260813`, is terminal and records
3500 updates,500 warmup,batch32; AIRV128 has9/50 query hits and4 exact tasks.
It is not the exact3200-update submission recipe. The misleadingly named
`drm_exact_notebook_holdout30_20260809` instead used W2048 step1525000 and
batch12, so cannot substitute for this W1280 reproduction. No exact match was
found in the inspected documentation and these likely reference roots; this
is not an exhaustive claim about every archived run.

The live external NVARC waiter PID3335249 remains Ss and reserves capacity.
No follow-on training has launched. Continue historical recipe lookup or safe
CPU/package work without treating an empty NVML list as permission to preempt it.
