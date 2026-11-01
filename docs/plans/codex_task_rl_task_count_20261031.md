# Codex task (10-31 evening): how many RL tasks does tonight's 8x B300 async run need?

Independent estimate requested by Jack (team lead). Analysis only: no GPU, cloud or Kaggle jobs, no spending, never touch arc3-*.
Deliverable: `docs/experiments/rl_task_count_codex_20261031.md` (at most 700 words), committed to dev
(`git pull --rebase origin dev`, then `git commit <path>`), message `codex: RL task-count estimate 10-31`.

## The run
- Keep192 Flash-Next + LoRA RL, continuing from step 47, on Keith's 8x B300 for about 4 h (possibly up to ~12 h).
- 2 GPUs generate answers (fn_rl_gen.py), 6 GPUs train one adapter data-parallel (fn_rl.py --async-queue).
- Each update uses 8 groups of 8 answers (64 answers) at a 64k-token cap and temperature 1.0. Only groups with both right and wrong answers train ("mixed").
- Planned rate: about 20 updates per hour, i.e. about 160 task draws per hour.
- Measured rates: generation ~7.5k tok/s per B300 at 320 lanes; training ~430 tok/s per GPU; mean answer ~30–45k tokens on hard tasks.

## The pool
481 outputs (staged pool_nvarc.json):
- 359 NVARC synthetic tasks: v2 rebuilt, derived from combinations of ARC-AGI-2 eval items; priors 0.25/0.5, never measured on this model.
- 58 ARC-AGI-2 public eval outputs outside the 28-task holdout.
- 64 Concept Forge tasks.

## Mechanisms that consume the pool (code: flashnext_vllm/router_kd/fn_rl.py and fn_rl_gen.py, commit at dev HEAD)
- **Correctness cooldown** (`--cooldown-on correct`, cooldown 1000 steps): an output whose group comes back all correct leaves the draw.
- **Online re-rating** (`--online-rate 0.5`): p ← (p + group accuracy) / 2.
- **Weighting:** p(1-p) × max(cap rate, 0.05) for priors; once an output has been seen, × (1-p).
- **Fallback augmentation:** repeats, and every draw once the whole pool is cooled down, use a random dihedral transform plus a permutation of colours 1–9.

## Evidence from the synchronous run so far (steps 1–47, 8 tasks x 8 answers per step)
- Steps 1–40 (eval + Forge mix): group accuracy ~0.2–0.5, about 50% of groups mixed.
- Steps 41–47 (mostly NVARC): accuracy 0.62–0.81, 54 distinct outputs in 56 draws.
- Per-step groups: /tmp/claude-1000/-home-jcole75-arc2026/4580f443-d735-47b2-a5e8-f63091c0bef7/scratchpad/k192charts/train_groups.json (step, output, source, prior p, group accuracy, mean length, cap rate per group).
- rl_log: /media/jcole75/8T/arc2026-runs/runs_20261031/k192rl47_full/rl_log.jsonl.
- Holdout: steps 40 and 47 scored 22 and 23 of 47 (keep192 base 16–19, keep256 base 20–26), so steps 41–47 added little.

## Questions
1. Expected fraction of draws that come back mixed, all-right or all-wrong, by source, given the evidence. From that, how many distinct non-augmented tasks a 4 h and a 12 h run consume before relying on augmentation.
2. Is 481 enough? If not, how many more are needed and of what difficulty?
   - Candidates: the 1,958 Forge + 295 NVARC "big pool" built earlier (scripts/build_big_rl_pool.py; /media/jcole75/8T/arc2026-data/rl_bigpool_20261031), and the rest of the NVARC v2 rebuilt set.
3. How many repeats per task (augmented) are acceptable before overfitting to the pool becomes the main risk, given ~250+ updates at LR 5e-6 on a LoRA r32 attention adapter?
4. Any blind spot in the consumption mechanics above. For example, does all-wrong (zero-variance) also cool down, and do augmented solves cooling the original starve the pool?

Give numbers with stated assumptions; be explicit where the evidence is thin.
