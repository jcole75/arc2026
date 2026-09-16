# Direct 9B screening: two-seed agreement

Both fixed seeds completed on the same 15-task development panel (20 query inputs), using the local Qwen3.5-9B Q4 model to judge the GH200 Qwen3.8-27B solver. The only inference change between seeds was the sampling seed. No query outputs or solver scores were supplied to either screen.

| Seed | Valid forecasts | Abstentions | Request wall time | Generated tokens | Total token lower bound |
|---|---:|---:|---:|---:|---:|
| 20260909 | 13/15 | 2 | 65.107 s | 5,953 | 84,709 |
| 20260910 | 11/15 | 4 | 61.317 s | 5,037 | 83,793 |

Nine tasks have valid forecasts in both seeds. On these nine, rank correlation is **0.613**, but mean absolute probability change is **0.338** (33.8 percentage points). Several estimates move from 0.45 to 0.85 solely with the seed. Two seeded rows are repeated measurements of one task, not independent examples: there are 15 task units, and only nine contribute to the paired statistic.

This rules out treating the raw probabilities as dependable scheduling thresholds without validation. It does not establish whether coarse rankings have useful predictive signal. Keep the screen in shadow mode and compare its ranking with actual budgeted solver outcomes and simple visible task features before enabling routing. Abstentions remain unavailable information, never negative labels. No extra model-screen variants are justified before that comparison.

The 65.107 s and 61.317 s measurements exclude server startup. Both servers were stopped automatically after completion. The first corrected direct run took 68.258 s from server launch to summary with warmed filesystem cache; its separate failed launch and earlier startup cost remain in the pilot report. These are local screening costs, not four-L4 solver throughput measurements.

Validated receipt-bound agreement data: `/media/jcole75/8T/arc2026-runs/opencode_local9b_direct_screen_paired_20260909/AGREEMENT.json`. Model forecast agreement is available; outcome accuracy, official score, and routing benefit remain unavailable.
