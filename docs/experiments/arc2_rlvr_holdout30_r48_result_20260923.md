# R48 holdout30 result and R49 rescue-time repair

> September 24 audit: this pair is invalid as a checkpoint comparison. The served checkpoint74 tensor namespace matched no language modules, so the recorded arm differences cannot establish RL gain. Raw scores and traces below are preserved. See [the historical namespace audit](arc2_rlvr_lora_namespace_history_audit_20260924.md).

R48 completed on September 23 with the preserved R29 checkpoint74 improving
from 1/50 to 6/50 exact top-2 outputs against its matched base. All 50 output
receipts returned in both arms. This is a positive within-run signal, but the
known rescue-budget defect limits it as evidence for the intended policy.
R49 is a fresh matched comparison with that defect repaired; no prompt change
was combined with the repair.

| Measure | Base | Checkpoint74 |
| --- | ---: | ---: |
| Exact top-1 / top-2 outputs | 1 / 1 | 6 / 6 |
| Denominator | 50 | 50 |
| Returned output receipts | 50 | 50 |
| Output rows with a written solver | 11 | 13 |
| Output rows passing training verification | 11 | 11 |
| Charged seconds | 2,889.07 | 2,918.77 |
| Charged correct outputs/hour | 1.25 | 7.40 |
| Parsed native tool calls | 387 | 374 |
| Native tool integrity | Pass | Pass |

The five gained outputs are `247ef758/0`, `36a08778/0`, `36a08778/1`,
`332f06d7/0` and `8f215267/0`. There were no losses; both solved `53fb4810/0`.
Output rows from the same task are correlated. This is one seed, not five
independent task wins. Returned receipts include failures and do not imply
50 usable solver predictions.

The evaluator charges the shared server-startup duration to each arm plus that
arm's runner duration. These rates retain the existing timing convention;
cleanup is not included. Total measured GPU wall time before final cleanup
was 5,689.01 seconds. No cross-panel or historical record claim is made.

## What was repaired

All 30 base main stages hit the six-unmodified-turn guard. Twenty-four base
rescues subsequently timed out. The scheduler reserved rescue time but then
treated that reserve as a hard maximum, even when the main stage returned
early. An infinite requested rescue could therefore use only one quarter of
the task allowance while substantial time remained.

R49 retains the original requested rescue ceiling and uses the actual remaining
task time, with a ten-second host-finalization tail. Explicit finite and disabled
rescue limits remain binding. The outer task/global deadline is unchanged.
The repair passed 27 relevant tests, and the frozen bundle's deployment gate
exercises early-return time reclamation and deadline exhaustion.

## R49 identity

- Run: `arc2_rlvr_rescue_reclaim_r49_20260923`.
- Service: `arc2-rlvr-rescue-reclaim-r49-20260923.service` on the GH200.
- Panel: existing public holdout30, 30 official evaluation tasks, 50 outputs.
- Same seed `2026092301`, base-first order, multiple-test-first task order,
  c15 rolling queue, one-hour maximum per arm and thinking-enabled rescue.
- Same NVFP4 model, pinned vLLM 0.27.1 and exact R29 checkpoint74 adapter.
- Same SWE system prompt and external-training user prompt. The user's prompt
  question requested an assessment; it did not authorize an automatic switch.
- Bundle manifest SHA256:
  `2c515b19bfa8d074ce17dce80e0897fddd21c34a74aba40288cfbb15531d1554`.
- Exactly three source files differ from frozen R48: the scheduler budget
  function, evaluator rescue allowance and deployment contract. No optimizer
  update or training is performed.

The remote preflight verified R48 completion, native tools, all bundle hashes,
the three-file change set, scheduler contract, existing holdout identity,
dataset/adapter hashes and an idle GPU before dispatch. Launch verification
is stored separately: 69 real generation requests, 91 parsed native tool calls,
valid tool capture and 89% GPU utilization were observed. The captured system
prompt and tool schema match R48 exactly. The dashboard collector shows R49's
base arm running and trained arm queued; all four dashboard-view tests passed.
See [launch verification](arc2_rlvr_rescue_reclaim_r49_dispatch_20260923/LAUNCH_VERIFIED.json).

Wait for R49 before deciding whether the 27B warrants bounded continuation
under the corrected policy. Keep R48 as evidence for its actual restricted
budget policy; do not silently relabel it as a repaired run.

Receipts: [R48 result](arc2_rlvr_holdout30_r48_result_20260923/RESULT.json),
[base integrity](arc2_rlvr_holdout30_r48_result_20260923/base/TOOL_INTEGRITY.json),
[trained integrity](arc2_rlvr_holdout30_r48_result_20260923/trained/TOOL_INTEGRITY.json).
