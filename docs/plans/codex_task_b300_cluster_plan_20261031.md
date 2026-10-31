# Codex task (10-31): the best way to arrange RL inference and training on an 8x B300 lease

You are an independent reviewer for Team ARC Mutants (ARC Prize 2026, ARC-AGI-2). Another analyst (Claude) is doing the same
analysis separately; work from the numbers and code, say where you disagree, and give estimates with arithmetic, not adjectives.
Analysis only: no GPU, cloud or Kaggle jobs, no spending, no network needed.

## Goal

One 4-hour lease of 8x B300 (Keith's node, $32/h). Continue RL of our keep192 Flash-Next model (Qwen3.8-Flash-Next pruned to
192 experts, LoRA r32 on attention, all experts active, no skip-4) from its step-40 checkpoint. The goal is to maximise the useful
training signal (correct-vs-wrong contrast on tasks the model sometimes solves) in the time left after setup. Last night's lease
was wasted: 7 independent single-GPU runs of the GH200 recipe (64 answers/step, KV about 20% used, trainer 58 GB of 275 GB),
and an OpenMP oversubscription stall. Do not repeat that.

## Hardware

8x NVIDIA B300 SXM6 (275 GB HBM each, sm_103), NVLink NV18 all-to-all, 2x Xeon 6776P (240 threads), 2.9 TB RAM, 14 TB NVMe,
x86_64. Setup takes about 40 min (images from the GH200, 121 GB model download, prune, smoke). The disk is wiped on return.
Details: docs/reference/b300_node_specs_20261030.txt (read all of it, including the run record and lane sweep).

## Measured numbers

Lane sweep, one B300, keep192, RL server stack, real RL prompts, n=8 per request, fresh server per level, 8-min windows:
64 lanes 2,642 tok/s, 128 5,179, 192 5,856, 256 6,919, 320 7,533, 512 8,725 (KV 81%, 0 preemptions), 768 9,208 (KV 100%,
94 preemptions). KV capacity is 13.9M tokens. Caveat: within an 8-min window answers reach only about 10-15k tokens, while real
RL answers average 28-55k (cap 64k, 6-55% capped), so real KV per answer is 2-4x higher.

Last night's B300 steps at 64 answers/step: rollout 1,050-1,460 s. The rollout is tail-bound: it waits for the longest answers,
with a mean length of about 54k and 48% capped. Train 700-3,400 s at 280-470 grad tok/s (GPU busy 0.81, peak 58 GiB, gradient
checkpointing on, chunk 8192, segment 8192). About 5.4k grad tokens per sample (headtail: first 4k + up to 8k more of each answer).
The GH200 (96 GB) runs train at about 240 grad tok/s. The 10-31 GH200 keep192 step 41 had mean length 28k and took 62 min.

## Code to read

- flashnext_vllm/router_kd/fn_rl.py (the trainer: rollout via the vLLM server, sleep/wake, pg_backward, the new data-parallel
  mode `--dp-world/--dp-rank/--dp-dir`, a file-based token-weighted gradient average; autotune; cooldown).
- flashnext_vllm/router_kd/test_fn_rl_dp.py.
- flashnext_vllm/jobs/gb300_kit/kit.sh, run_dp.sh, lane_sweep.py, README.md (how a line is served and trained: one GPU per rank;
  the server sleeps level 1 while the trainer holds the GPU; weight sync via arc_load).
- docs/plans/b300_practice_runbook_20261031.md.

## Questions (answer each with estimates)

1. Layout:
   - (a) colocated: every GPU serves, then trains, in turn (current DP kit);
   - (b) disaggregated: k GPUs only serve and 8-k only train, rollouts one step stale (async), adapters synced each step;
   - (c) anything better: tensor- or expert-parallel serving, overlapping the next rollout with this update, etc.
   For each, estimate answers per hour, grad tokens per hour, step time, staleness, implementation effort (hours) and risk.
2. Lanes per GPU and tasks x samples per step, given real answer lengths and 13.9M KV tokens. Where does preemption start in a real
   step? Should a step stop early (drop or truncate the slowest 5-10% of answers) to cut the tail?
3. Training: how to raise grad tok/s on 275 GB (chunk, segment, gradient checkpointing off, more samples per backward, sequence
   packing). Is grad tokens per sample (5.4k) the right amount? What update time balances the rollout?
4. Data: about 2,700 candidate tasks (docs/experiments + scripts/build_big_rl_pool.py). With your plan, how many tasks per step and
   how many steps fit, and does the pool run out?
5. Recommended plan: exact per-rank settings (lanes, TPS, n, CHUNK, CKPT, PG tokens), expected step time, steps in the lease,
   total answers, and the 3 biggest risks with mitigations. Include what to measure in the first 15 minutes and the go/no-go
   thresholds.

## Deliverable

docs/experiments/b300_cluster_plan_codex_20261031.md (at most 1,500 words, with a table of layouts and estimates). Commit only that
file to dev with message `codex: B300 cluster RL plan 10-31` (`git pull --rebase origin dev` first; commit with
`git commit <path>` only). Finish with a 10-line summary.
