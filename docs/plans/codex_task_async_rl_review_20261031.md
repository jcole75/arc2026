# Codex task (10-31): review the asynchronous RL implementation and the B300 plan; find blind spots

You are an independent reviewer for Team ARC Mutants (ARC Prize 2026, ARC-AGI-2). Claude wrote an asynchronous RL mode for our
trainer today, and the team intends to run it on a rented 8x B300 node for ~4 hours, continuing our keep192 Flash-Next RL from
step 47. Find bugs, unsafe assumptions and blind spots before money is spent. Analysis and review only: no GPU, cloud or
Kaggle jobs, no spending.

## What to review (commit 29af84a0 on dev, plus the earlier DP commits a207f729 / 2f760b28)

- `flashnext_vllm/router_kd/fn_rl_gen.py` (new): a continuous generator per answer server. It keeps --lanes samples in flight,
  scores each finished group like fn_rl.rollout, tags it with "version", writes it to <queue>/ready/, and loads newer weights
  into the running server with arc_load (in place, PipelineRL-style).
- `flashnext_vllm/router_kd/fn_rl.py`, `--async-queue`: the trainer claims --async-groups groups by atomic rename, drops groups
  more than --async-max-stale versions old, trains, and rank 0 publishes merged weights + cooldown. It also has data-parallel
  mode (`--dp-world/--dp-rank/--dp-dir`, a file-based token-weighted gradient average) and resume.
- Tests: `flashnext_vllm/router_kd/test_fn_rl_async.py`, `test_fn_rl_dp.py`, `test_fn_rl_resume.py`.
- Kit: `flashnext_vllm/jobs/gb300_kit/kit.sh`, `run_dp.sh` (how lines/servers/trainers are launched on the B300).
- The weight-sync worker: `flashnext_vllm/fnx/plugins/arc2_fnx_plugins/weight_sync.py` (arc_load).

## The intended run

8x B300 (275 GB each), keep192 + RL LoRA (attention only). 3 GPUs serve answers (fn_rl_gen, ~320-400 lanes each, 64k cap,
T 1.0, n 8). 5 GPUs train one adapter data-parallel with --async-queue, 64 answers (8 groups) per update in total (~13 per
rank), LR 5e-6, correct_len reward with cap penalty 0.5, correctness cooldown. Target: an update every ~3.5 min, ~55 updates.
Measured: generation ~5.5-7.5k tok/s per B300 at 256-320 lanes; training ~400-450 trained tok/s per GPU (last night,
checkpointing on).

## Questions

1. Correctness: race conditions (claim/rename, weights publish, cooldown file, DP ranks of different speeds), the version /
   staleness accounting, resume after a crash of a generator or a trainer rank, holdout guard, reward parity with the
   synchronous rollout.
2. arc_load in flight: is swapping attention weights inside a running vLLM server while requests decode safe (CUDA graphs,
   KV already computed with old weights, MTP, concurrent steps)? What could corrupt state or crash, and how should it be
   gated?
3. Off-policy: fn_rl's policy gradient has no importance ratio. With 1-2 versions of staleness, LR 5e-6 and LoRA, how much
   bias? Should --async-max-stale be 1, 2 or more?
4. Throughput and memory: is the 3/5 split right; will DP gradient exchange and the 5 GB merged-weight publish every ~3.5 min
   become the bottleneck; NFS or local disk for the queue and weights?
5. Anything else that will waste the lease (the 10-30 lease lost time to an OpenMP oversubscription stall, a recipe copied
   from a smaller GPU, and 7 independent single-GPU runs instead of one model).

## Deliverable

`docs/experiments/async_rl_review_codex_20261031.md` (at most 1,200 words): numbered findings, each with severity (blocker /
should-fix / note), file:line, and a concrete fix. Then a short go / no-go recommendation for the B300 run. Commit only that
file to dev (`git pull --rebase origin dev` first; `git commit <path>`), message `codex: async RL review 10-31`.
