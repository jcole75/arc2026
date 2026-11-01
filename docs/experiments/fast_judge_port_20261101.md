# Fast x3 holdout28 judge — 2026-11-01

Validation is running; the table below contains the verified slow references only.
No fast score or speedup has been established yet.

The [launcher](../../flashnext_vllm/jobs/fast_judge/README.md) pins Son's serving
stack to `d23e8147` and the slow audit's exact client to `98d360b1`. It preserves
the 28-task/47-output panel, h2h-A variant, 64k adaptive cap, 98k context, seed
20261030, T=0.6 and top_p=1.0. v2 uses keep256_reap **without skip-4** and applies
stop bias −3 server-side. RL adapters are merged after pruning and before INT8
requantization, with a required 156-tensor receipt.

| Slow reference | submission_2att | score_x3 | first_two_grids | first_pass | 2.5M | 3M | 4M | 5M | 6M | tokens M | cap rate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base, seed 20261030 | 22 | 24 | 18 | 13 | 11 | 13 | 16 | 17 | 18 | 8.29 | 0.263 |
| step 24, seed 20261030 | 26 | 27 | 26 | 18 | 16 | 16 | 23 | 25 | 26 | 8.56 | 0.272 |

The new scorer reproduced these rows from saved records, independently of the
slow server's zero-record summary (which looked in the wrong variant directory).
The slow base/step-24 client times were 10,742/11,132 seconds, setup-inclusive
times 11,409/11,696 seconds, and scheduler preemptions 0/0.

Two Spot L4x4 validations were submitted: base `f6bbc4d00ebc4062`, step 24
`69c66e448cfe3520`. Each has a 3.5-hour limit. A scoped watcher cancels at $19
combined API spend or a Spot restart. No other jobs, Kaggle pushes, or competition
submissions are part of this port.

Run one arm from the repository root:

```bash
python3 flashnext_vllm/jobs/fast_judge/launch.py submit \
  --out tmp/fast_judge_port_20261101/step24_bundle \
  --key fastx3h28-1101-step24-s20261030 --step 24 --seed 20261030
```

Omit `--step` for base; use a fresh output directory. Submission keys are
idempotent. `launch.py collect KEY --out DIR` downloads and produces the original
audit columns, including the completion-order token-budget curve. The README
gives the two-arm watcher and collection commands. Solutions remain local.

L4x4 uses Son's DP2×TP2, MTP-1, 64-lane v2 setup. `--machine rtx6000x1` includes
the TP1/SM120 adaptation, but these two validations do not establish TP1 v2
compatibility or speed. Removing skip-4 and changing serving arithmetic also
means this is a port comparison, not a bit-identical replay of the slow judge.
