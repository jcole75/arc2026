# Full120 interim resource evidence

At the bound status snapshot from **2026-09-08 07:54:30 UTC**, the uncapped
Qwen3.8-27B RLM reference had completed **81/120 tasks**, with **40 official
top-2 task points banked**. Missing predictions count as zero, so the full-panel
rate so far is **33.33%**. This is not the final score and is not a promotion
claim on a clean held-out cohort. The run remains active with its frozen policy.

All 81 completed tasks report training verification passed. The difference
between that coverage and query points demonstrates that supplied-example fit
alone is insufficient for generalization. Do not use query correctness to alter
candidate selection or scheduling in the live run.

Reported usage is a lower bound of **48,205,441 total tokens**, including
**10,802,839 completion tokens**, at **19,184.52 seconds (5.33 hours)** of
startup-inclusive wall time. This is about 7.51 banked task points per hour on
this GH200 run so far; it is not an L4 throughput estimate. Repeated prompt
tokens are counted on each request, and unreported interrupted generations can
be missing.

Among completed tasks, task duration is 224.40 seconds minimum, 2,084.17 seconds
median, 5,112.98 seconds at the 90th percentile, and 7,991.92 seconds maximum.
The median task reports 111,217 completion tokens and 494,908 total tokens.
These are completed-task distributions, biased toward work that has already
finished. Durations overlap under concurrency and must not be summed into run
wall time.

The observer reports 14 helper calls, 13 timed out. Partial reasoning may still
have reached the parent, and timeout usage is incomplete. Together with the
existing context-cost audit, this supports the already queued summary treatment
and a separate helper-delivery check. It does not justify changing this reference
mid-run or assuming all timeout cost can be recovered.

The companion `opencode_rlm_full120_interim_resources_20260908.json` binds these
statistics to a SHA256-addressed complete status snapshot on the 8T archive.
Final reporting must include all tasks, unsuccessful/unfinished coverage,
provenance cohorts, and the completed runtime distribution. This descriptive
report stays host-side and is not solver feedback.
