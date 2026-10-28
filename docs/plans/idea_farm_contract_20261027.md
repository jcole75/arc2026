# Idea farm: shared contract (draft 10-27, Lattice with Bubba)

Split (Jack asked Lattice to work it out with Bubba on 10-27): Lattice packages the harness, writes the scorer, the
first idea list and the retire/promote rules. Bubba builds the external worker, the balanced job generator with block
tracking, and runs the DGX Spark feasibility test. All new work lives in the AutoResearchArena organization (Mark,
10-27). Nothing runs until Mark approves the scope.

## Part 1: baseline, jobs, results

**Baseline model (the 41.81 setup; the alternative is Son's current r64 build, his own REAP-256 mask keep256_reap.json
from the private sonphamorg/arc2fnx-r64-bundle, pick once its score is in):**
- Base Hugging Face albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE at revision c6af9fee7ad2cb8ef44b534a99b8c1b81fb0f6da
  (the Kaggle copy is mirzamilanfarabi/qwen3-8-flash-next-w4a16-fp8ple-albucino).
- Mask keep340_tau.json (sha256 c2774b50d07b76b0422985af51f466acbc400dbc314966847b4c711cc65404b9).
- Son's s48_config.py from sonphamorg/arc2fnx-s56k-bundle: INT8 dense, INT4 KV, runtime skip-4 experts, vLLM 0.30 plus
  the plugin wheels in that bundle.
- The Spark lane count comes from the feasibility test.

**Baseline harness:** the direct_arm.py in Son's 41.81 notebook, with his settings: xhigh effort, adaptive first-pass
cap 65,536, second guess with chained tests, tail pass with resume (98,304 total), finish priority, 3 tail tries.

**Job:** {job_id, block_id, arm, task_id, seed, flags, token_cap, deadline_seconds}. One job is one task with all its
test outputs, run by the harness on a one-task challenges file.

**Result (one row per output):** {job_id, block_id, arm, task_id, test_index, attempt_1_correct, attempt_2_correct,
correct (either attempt), completion_tokens, prompt_tokens, cached_tokens, finish_reasons, seconds, worker,
server_preemptions_during_job, error}.

## Part 2: failures, task sets, scoring

**Failures:**
- An infrastructure failure (server crash, worker died, lost job) reruns the job, up to 2 times. If it still fails,
  the whole block is dropped for every arm.
- A harness outcome (no grid, cut off, wrong answer) counts as incorrect.
- One arm's output is never dropped on its own.

**Task sets:**
- Screening uses ARC-2 training tasks the baseline solves sometimes, about 10 to 90% by our base rates.
- Confirmation uses the 120 public eval tasks (172 outputs). They are never used for screening or for designing ideas.

**Scoring:**
- Per block, take the idea's correct count minus baseline's on the same task and seed.
- The null distribution comes from the do-nothing arm against baseline, plus shuffled arm labels.
- Retire an idea after 20 blocks if it sits below the 25th percentile of the null.
- An idea becomes a candidate after 40 blocks at or above the 90th percentile.
- A candidate gets a paired confirmation run on all 172 outputs at entry settings, over 2 seeds. It is promoted only if
  the paired 95% interval excludes zero.
- At most 12 ideas are active at once.
- One block in five runs at the full entry budget.
