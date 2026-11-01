# Fast x3 holdout28 box judge

`launch.py` packages Son's `d23e8147` r64v2 configuration and plugin wheel. It uses
the exact slow-audit client from `98d360b1`, the fixed 28-task/47-output holdout,
and `h_variants_h2h_a_eos3.json`. Sources and SHA-256 hashes travel in the bundle.
The working tree's newer ensemble client does not change this judge.

The default is Spot **L4x4, DP2 × TP2, 64 server lanes**, MTP-1, keep256_reap,
INT8 dense/HC/lm_head, INT4 KV, FP8 indexer, block 1280, compact rejection,
GDN replay/private speculative state, and private PLE/indexer state slots.
`FNX_STACK_SKIP=0` is mandatory. Stop bias `248046:-3;248044:-3` is applied
server-side; the client request-bias flags are removed to preserve compact rejection.
T=0.6, top_p=1.0; seed defaults to 20261030. Client concurrency remains 47.

An optional GCS RL step is downloaded **on the box**, checked against GCS size/MD5,
rank 32, keep256_reap, step number and 156 modules, then merged into BF16 weights
**after pruning and before INT8 requantization**. The 156-tensor apply receipt and
adapter SHA-256 hashes are saved. Twelve-hour signed reads use `fnx-cache-rw`
impersonation; credentials and signed URLs must not be committed.

From the repository root, with `~/.arc2jobs/key` and gcloud authentication ready:

```bash
J=flashnext_vllm/jobs/fast_judge
W=tmp/fast_judge_port_20261101
python3 "$J/launch.py" prepare --out "$W/preflight"
python3 "$J/launch.py" submit --out "$W/base_bundle" \
  --key fastx3h28-1101-base-s20261030 --seed 20261030
python3 "$J/launch.py" submit --out "$W/step24_bundle" \
  --key fastx3h28-1101-step24-s20261030 --step 24 --seed 20261030
python3 "$J/watch.py" fastx3h28-1101-base-s20261030 fastx3h28-1101-step24-s20261030 \
  --out "$W/watch"
python3 "$J/launch.py" collect fastx3h28-1101-base-s20261030 --out "$W/base"
python3 "$J/launch.py" collect fastx3h28-1101-step24-s20261030 --out "$W/step24"
```

Use a fresh empty bundle directory. `prepare` creates no box or signed URLs.
Submission is idempotent by key and refuses a third job with this task's prefix.
Each box is limited to 3.5 hours; `watch.py` cancels this task's jobs at combined
API spend $19 or on a Spot restart. The runner also refuses to repeat a restored
audit. A cutoff or server failure is **partial**, not a completed score.
The client keeps its original 4-hour launch/7-hour tail clocks but must finish
naturally inside the box budget; clocks are not shortened to manufacture a speedup.

`collect` downloads receipts/traces/metrics and scores locally with exactly the
audit table's columns. No evaluation solutions are uploaded. Metrics distinguish
client time, setup-inclusive wall time, generation tok/s after minute 1, steady
tok/s after minute 20, scheduler preemptions, and box preemptions/cost.

`--machine rtx6000x1` applies Son's TP1 adaptation, removes L4-specific kernels,
and sets `TORCH_CUDA_ARCH_LIST=12.0`, `VLLM_USE_FLASHINFER_SAMPLER=0`. The two
validation jobs use L4x4; TP1 v2 compatibility remains unverified by this task.
See [the validation report](../../../docs/experiments/fast_judge_port_20261101.md).
