# OpenCode + NVARC complementarity audit — 2026-09-07

This is the terminal audit of the frozen random-15 public-evaluation panel. The solver bundle contained only challenge inputs; the Qwen3-4B NVARC workers did not open evaluation solutions or score during generation. Gold was read once by the local host scorer after the run, and no gold grid is stored in these artifacts.

## NVARC run

The panel is `eval_out/opencode_random_eval15_20260907/MANIFEST.json`: 15 tasks, 23 test queries, selection seed `202609072127`, challenge SHA-256 `d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0`. The panel is a uniform sample from the 105 evaluation tasks left after excluding the prior smallest-15 panel; it is not claimed historically untouched.

The Qwen3-4B NVARC step-93000 runtime used two independent Vast L4 workers, one process per GPU, a frozen deterministic partition, and a 2,700-second global cap. The run started at 22:54:41Z, reached terminal at 23:38:03Z, and released both GPUs at 23:38:05Z. Global wall time was 2,601.869 seconds (43.36 minutes). Rank 0 was valid and completed its seven-task partition; rank 1 stopped with incomplete coverage after its ten-task partition. The label-free partial merge has predictions for 12/15 whole tasks and 18/23 queries. Missing tasks are `6e4f6532`, `16b78196`, and `dd6b8c4b`; all missing query slots are represented by two empty attempts.

The canonical partial submission is [PARTIAL_SUBMISSION_2GPU.json](/home/jcole75/arc2026/eval_out/nvarc_random_eval15_20260907/PARTIAL_SUBMISSION_2GPU.json) (SHA-256 `bd4af87639c06092fb5d1770c36e863648030fc5a74e5e4428e3a04136f02f75`). The host-only score receipt is [HOST_SCORE_2GPU.json](/home/jcole75/arc2026/eval_out/nvarc_random_eval15_20260907/HOST_SCORE_2GPU.json) (SHA-256 `acb1db76fc0be1aa638beac3be8de8e30fff3ad956e53e66d7cfe00956ce91f3`). No token counters were emitted, so token totals and tokens per item are unavailable rather than zero.

## Results

Scores use the ARC-2 official-equivalent task macro: each task contributes the fraction of its test queries solved, top-2 is the union of the two attempts, and the denominator remains all 15 tasks even though three tasks were incomplete.

| Frozen policy | Top-1 points / rate | Top-2 points / rate | Query hits top-1 / top-2 | Fully solved tasks top-1 / top-2 |
|---|---:|---:|---:|---:|
| NVARC fill-only, partial coverage | 1.5 / 10.00% | 3.5 / 23.33% | 2/23 / 4/23 | 1 / 3 |
| 27B visual primary on whole-task verified records, NVARC secondary | 2.5 / 16.67% | 4.5 / 30.00% | 3/23 / 5/23 | 2 / 4 |

The visual alternate is a predeclared protocol merge, not an oracle union. It used the 27B visual candidate only for whole-task records that passed training verification and shape checks (`58490d8a`, `db695cfb`), and retained NVARC's second attempt. Relative to NVARC alone, it added one query hit and one official task-macro point in both top-1 and top-2. The added visual candidate made `58490d8a` an exact top-1 task; `db695cfb` did not become an exact task. These are partial-run panel results, not a competition deployment score.

At the 43.36-minute wall time, the partial NVARC arm corresponds to about 2.08 top-1 points/hour and 4.85 top-2 points/hour on this panel. The visual alternate corresponds to about 3.46 top-1 points/hour and 6.23 top-2 points/hour. These rates combine two L4s and an incomplete run, so they are complementarity evidence rather than a Kaggle runtime claim. A useful deployment comparison remains incremental official top-2 points divided by startup-inclusive wall time after a matched, complete run.

## Interpretation and next decision

The useful signal is modest but positive: the verified 27B visual arm added one macro point to the incomplete NVARC run without label-based routing. The NVARC run itself is not promotion-ready because rank 1 failed to produce all assigned queries. The failure is operationally material: incomplete coverage erased three tasks from any possible score, and the runner did not emit token accounting. A rerun should preserve the same panel and policy while fixing completion/coverage handling before drawing a model-quality conclusion.

The RLM portfolio policies were frozen before candidate-score ingestion. `rlm_nvarc_alternate` means NVARC primary plus an RLM primary in the second slot only when the whole task is protocol-clean and training-verified. `rlm_fill_only` was amended before any RLM score was ingested: it preserves occupied NVARC slots and fills only empty slots with a distinct verified RLM candidate. Neither RLM arm is scored in this receipt yet.

The run status used by the dashboard is [REMOTE_RUN_2GPU_STATUS.json](/home/jcole75/arc2026/eval_out/nvarc_random_eval15_20260907/REMOTE_RUN_2GPU_STATUS.json), now marked terminal-partial with GPU release and 12/15-task, 18/23-query coverage. The frozen policy is [PORTFOLIO_POLICY_2GPU_RLM.json](/home/jcole75/arc2026/eval_out/nvarc_random_eval15_20260907/PORTFOLIO_POLICY_2GPU_RLM.json).
