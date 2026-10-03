# R56 final arm results and date-contract review

R56 finished both arms on September 24 at 01:50 UTC. The saved checkpoint74 was actually applied during the trained arm: live adapter-effect tests and native solver acceptance passed. Its observed score was lower than the unmodified base.

| Model | Exact top-2 outputs | Fully charged seconds | Correct outputs/hour | Solver-written outputs | Training-verified outputs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unmodified base | 9/50 | 3581.89 | 9.05 | 29/50 | 25/50 |
| R29 checkpoint74 | 4/50 | 3576.98 | 4.03 | 22/50 | 17/50 |

Top-1 equals top-2 for both arms. Both actually attempted and returned all 50 outputs, with zero evaluator errors or deadline skips. Native tool and execution audits passed. Checkpoint74 gained two outputs, lost seven and shared two with the base. The panel remains the existing public holdout30, excluded from training and repeatedly used for development evaluation.

The final strict comparison check **failed** because OpenCode inserted the current calendar date into its system prompt. The trained arm crossed UTC midnight: its tool-bearing requests contained 82 September 23 dates and 201 September 24 dates. All 350 tool-bearing base requests contained September 24. The difference was exactly `Today's date: Wed Sep 23 2026` versus `Today's date: Thu Sep 24 2026`; all solver system messages become byte-identical after replacing only that line. Task prompt hashes and tool schema hashes also match.

These are real individual model outcomes, with a documented date-only mismatch. The original failed `STATUS.json` remains unchanged, the service exited 1, and no accepted paired `RESULT.json` was issued. The GPU was idle after cleanup. The separate [PAIR_CONTRACT_REVIEW.json](arc2_rlvr_corrected_checkpoint74_r56_result_20260924/PAIR_CONTRACT_REVIEW.json) preserves score/check/identity hashes, exact paired output IDs and the post-run audit. It does not retroactively bypass the frozen gate.

This result provides no reason to resume R29. Its intended RL process was invalid because its generation episodes used the unchanged base instead of successive trained adapters. R56 tests the saved candidate with that loading defect fixed; it does not validate the earlier training. New training and automatic GPU successors remain on hold pending the prompt-presentation decision.

## Repairs prepared after completion

The local comparison controller now chooses one UTC date at experiment start and records it in the plan. Its capture proxy pins only OpenCode's environment date for both arms and their native gates, preserving original request bytes and recording each replacement. The strict prompt/tool equality gate stays intact. Unknown or ambiguous solver environment blocks fail closed; compaction requests without that block stay unchanged.

The prepared proxy was replayed against all 780 actual R56 forwarded chat requests on CPU: 348 trained and 432 base. All 633 solver requests then had one identical system hash. User/tool messages and tool schemas were unchanged. No GPU evaluation was launched. This is CPU acceptance of the repair, not fresh serving acceptance or a new score.

The dashboard now keeps final 4/50 and 9/50 arm scores visible while labelling the pair's failed comparison check and date-only review. A finished pair can no longer conceal a controller-level failure. Twenty-nine focused evaluation/dashboard tests and Python/JavaScript syntax checks passed. R56's frozen bundle and all original receipts were left untouched.

Remote root: `/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_corrected_checkpoint74_r56_20260923`. Post-run audit: `PAIR_CONTRACT_REVIEW.json`; prepared-fix replay: `DATE_PIN_CPU_REPLAY.json`.
