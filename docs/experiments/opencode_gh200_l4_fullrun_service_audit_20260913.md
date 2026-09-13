# Matched public30 OpenCode service-clock audit: GH200 versus Kaggle L4x4

The [host-only audit receipt](</media/jcole75/8T/arc2026-runs/opencode-l4-v7-20260912/GH200_L4_SERVICE_AUDIT.json>) compares the frozen seed-1846 30-task, c8 Qwen3.8-27B RLM policy on GH200 with the valid Kaggle four-L4 v7 diagnostic. Both runs use the same task IDs in the same order. The script, `scripts/audit_opencode_gh200_l4_fullrun_v7.py`, verifies the Kaggle artifact SHA-256 against its terminal receipt and reads captured HTTP request timing and final SSE token usage. It does not read query labels. The separate host-side score receipts remain 7/40 top-2 for GH200 and 1/40 for L4 within their respective budgets; these are censored score-time observations, not natural 30-task completion rates.

| Measure | GH200 c8 | Kaggle L4x4 c8 |
| --- | ---: | ---: |
| Cold start to ready marker | 290.1 s, GH200 runner `READY` | 782.9 s, L4 server `SERVER_READY` |
| Cold start to first captured solver request | 297.5 s | 833.6 s |
| Solver phase available | 3,600.0 s budget, including startup | 2,482.9 s |
| Complete captured HTTP requests | 513/550 | 84/98 |
| Recorded output tokens, lower bound | 1,309,626 | 425,095 |
| Recorded prompt tokens, lower bound | 41,740,399 | 2,117,248 |
| Mean overlapping HTTP requests | 7.08, including startup | 6.37 during solver phase |
| Phase with at least one HTTP request | 91.7%, including startup | 99.5% during solver phase |
| Median complete request | 8.9 s | 29.4 s |

The L4 solver was almost continuously making an HTTP generation request; a large idle gap in the agent/tool loop does not explain this run's low task turnover. The cold-start-to-solver cost consumed 827.6 seconds (24.6%) of the L4 notebook's 3,359.8-second charged wall. In the overlapping 8k–32k-prompt-token bucket, complete requests had median duration 4.91 seconds on GH200 (119 requests) and 22.37 seconds on L4 (50 requests), with median outputs 150 and 156 tokens respectively. In the 32k–100k bucket, medians were 9.00 versus 38.34 seconds (215 versus 29 requests), but median outputs differed (553 versus 796 tokens). These are descriptive bucket comparisons, not a per-request matched-pair estimate.

The run trajectories diverged substantially: GH200 issued 177 captured requests above 100k prompt tokens and the L4 run issued none. The L4 server also used TP4, an 8,192-token batch limit, and an 8 GiB per-GPU KV reservation; the GH200 server used a single GPU, a 32,768-token batch limit, and a larger KV reservation. Thus neither the 513/84 request ratio nor the 1.31M/0.43M output-token ratio is an isolated GPU speed factor. Partial requests have no final usage and make both token totals lower bounds. The score difference likewise cannot be explained by multiplying one duration ratio.

**Decision:** The present full 27B RLM policy is not a practical one-hour L4x4 route to the 40%/half-time target. Further L4 work should first reduce the model service and cold-start cost, or reduce the amount of generation the solver requires, then confirm with a physical-L4 diagnostic. The running GH200 DiffusionGemma code-SFT and 256-sample ARC-1 mechanism gate are a useful test of the latter route. A calibrated runtime/score projector still needs a second matched panel or seed and actual request-stratified prediction error; these data alone do not justify a dashboard conversion factor.
