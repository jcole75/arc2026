# ARCsmith adaptation: RL audit and rejection-sampling fine-tuning prep (2026-09-30)

## Why revisit
- R29's "RL" rollouts came from the unchanged base, not from the updated
  adapter (noted in the R56 doc), so it was not on-policy RL.
- Checkpoint 48 was evaluated on dev8 on 2026-09-21 and tied the base at 4/8.
  The adapter-namespace fix only landed around 09-23, so that eval may have
  served the base on both arms. A correctly served checkpoint 48 has never been
  measured.
- A read-only audit of the RL pipeline is running as a background agent.
  Findings will be appended here.

## Rejection-sampling fine-tuning (expert iteration) plan
1. Run the base ARCsmith agent (27B, R56 harness, c15) on puzzles from the
   NVARC v2 rebuilt set. ARC-2 training is excluded because it's too easy for
   the 27B.
2. Keep trajectories whose final answer is exactly correct on the known test
   output.
3. Fine-tune a LoRA on the model-generated turns of those trajectories, with
   tool outputs masked.
4. Evaluate on holdout30 against the fresh base (about 10.5/50 per
   GH200-hour).
5. Iterate while it gains.

- **Pool:** `/lambda/nfs/east-3/arc2026-drm/data/nvarc_v2_rft_pool_v1`, 540
  puzzles (60 each from nvarc_full, nvarc_training, re_arc_eval, rearc_train,
  arc_one_point_five, concept, mini, code_offspring and symbolic_offspring).
  Built by `scripts/sample_nvarc_v2_rebuilt_tasks.py` with one augmentation per
  base puzzle and the final pair as test. The source dataset excludes all
  holdout30 ids and pair hashes.
- **Existing local trajectories:** 1,151 correct outputs on 40 distinct
  non-holdout public-eval tasks. Records keep content, reasoning and tool
  traces.
- **GPU cost:** about 13 tasks per GH200-hour, so one 540-puzzle pass is about
  40 h. That competes with the 27B segment training. Schedule between
  segments, or on a subset such as 150–300 puzzles.

## RL pipeline audit results (2026-09-30, read-only)

Frozen bundle copy used: `scratchpad/bundle/`. Local `scripts/` is the
fresh-RL (R60+) version.

- **Confirmed: R29 / checkpoints 12–74 (including 48) trained on base
  rollouts throughout.** The R56-era bundle's `rlvr_serving.py` mounted the
  trainer adapter without the `model.layers` → `model.language_model.layers`
  export and without an effect gate, so vLLM ignored every adapter even though
  the server restarted per update (`run_rlvr_harness_continuation_20260920.py`
  lines 475, 500–501 and 533). TIS masked this. Fresh RL (R60+) is truly
  on-policy (local `rlvr_serving.py` lines 71–95, 118–163 and 239–275).
  Re-testing checkpoint 48 is low value.
- **Minor bug:** undefined `folder` in `no_solver_written`
  (continuation line 205 in the bundle, 208 locally), on the error path only.
- **Math checks out:** logprob alignment, TIS direction/cap, k3 KL sign,
  advantage pairing and masking (only vLLM-generated tokens are trained),
  full-context coverage, and nonzero LoRA deltas.
- **Why the fixed RL still couldn't work:**
  1. One AdamW step (lr 2e-6) per single-task group of 4, so each step is a
     full-size sign-like step on noisy directions. Probe logprobs moved up to
     0.31 after one update.
  2. The PPO ratio is always 1 (old = new before a single step), so there is
     no trust region.
  3. Train/eval policy mismatch: BF16 with unfiltered sampling in training,
     NVFP4+MTP with top_p .95 / top_k 20 in evaluation.
  4. About 20% of trained requests are auxiliary (compaction/title) calls
     sharing the task advantage.
  5. The reward depends on a 600 s wall clock.
  6. Tiny data: 2–8 updates, and about half the groups had zero contrast.
  7. Evaluation noise (base 9–12/50) swamps the effect.
- **Conclusion:** rejection-sampling fine-tuning avoids nearly all of this.
  - Accept only query-correct trajectories.
  - Drop auxiliary requests.
  - Cap trajectories per task.
  - Use a normal SFT LR over dozens to hundreds of tasks.
  - Evaluate with several seeds.
