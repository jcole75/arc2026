# Earlier rescue after two unchanged-stub steps

Completed all15 task jobs on the fixed random15 ARC-AGI-2 public evaluation panel, with host-scored official top1/top2 **1/15 (6.67%)**. Startup-inclusive completion: **31.24minutes**, or 1.92score points/hour. These are task-job returns under the existing stage stopping policy, not proof that each model reached a natural successful answer. The outer35-minute limit was not reached.

The same-seed original run scored6/15 in34.97minutes. Its secondseed scored1/15 in35.03minutes, so the baseline quality already has substantial run-to-run variation. Earlier rescue2 used about0.89x baseline wall time and returned only1point; it does not meet either the40% or half-time target. It should not replace the tested plainRLM L4configuration.

3tasks wrote source and2passed training verification. Completed-task token receipts total2,207,989, a lower bound rather than complete inference-server accounting.

Decision: stop this branch pending evidence of a specific correctable cause. Proceed with the frozen27B analysis to9B coder pilot, separately recording unfinished teacher notes, full teacher cost, and infrastructure failures.

Source: `eval_out/opencode_original_early_rescue2_random15_20260909/live_score/LIVE_SCORE.json`; all15 tasks retained in the official-score denominator.
