# Coverage, Not Cleverness: Serving a Pruned Flash-Next for ARC-AGI-2 on Four L4s

**Subtitle:** Most of our progress came from converting a fixed 12-hour budget into more independent attempts. Pruning depth, reinforcement learning and harness tricks mattered mainly through that lens.

*Team ARC Mutants: Mark Barney, Son Pham, Ronen Dunlea, Jack Cole. Track: ARC-AGI-2. Linked submission: keep192 RL step 47, 50.83 ([notebook](https://www.kaggle.com/code/jcole75/arc2026-fnx-k192rl47-ovl-20261031?scriptVersionId=364318571)).*

**With thanks to [Lambda](https://lambda.ai), who donated $24,000 in GPU credits for our ARC work.** Our 192-expert RL ran on a Lambda GH200. The 256-expert RL ran for four hours on rented 8×B300.

## 1. Summary

We ran Qwen3.8-Flash-Next, a 512-expert mixture-of-experts model, on Kaggle's 4×L4 machine by removing half of its experts, quantizing the rest and building a serving stack that sustains about 1,380 generated tokens per second. A direct-prompting harness asks the model for the output grid, retries each test output as many times as the clock allows, and submits the two most-voted answers.

Our official leaderboard score is **50.83**. Kaggle's GPU queue delayed our last two entries, so they scored after the deadline: **53.61**, and **56.39** for the same model without reinforcement learning (RL).

The central finding is that on this hardware the score is limited by **coverage**: the number of independent attempts each test output receives. On a 47-output holdout drawn from the public evaluation set, the share of outputs answered correctly rose with fresh attempts per output:

| Fresh attempts per output | Outputs correct |
|---|---|
| 1 | 44% |
| 2 | 52% |
| about 2.5 (our full run) | 56% |
| one more attempt each (estimated) | about 68% |

Almost every gain either bought more attempts per hour or made each attempt cheaper.

## 2. Serving: buying attempts

The serving stack runs vLLM 0.30 with the four GPUs split two ways: two engine copies, each spread across two GPUs. The main pieces:

- **Speculative decoding:** a separate small draft model (MTP) proposes one token ahead for the main model to check.
- **Quantization and memory:**
  - INT8 dense layers, with the experts in 4-bit weights.
  - INT4 KV cache and an FP8 attention indexer.
  - Compact rejection of failed draft tokens and replayed recurrent state for the linear-attention layers.
- **A gated GPU-to-GPU all-reduce:** profiling showed that one engine's reduction pushed data into the other engine's GPUs while their transfer was still in flight, stalling it 150–650 µs in about a quarter of calls. Making each GPU wait for its peer before pushing removed the stall. Output stayed bit-identical, and decoding was 16.5% faster on a box test.
- **Exactly 64 parallel request lanes:** the speculative kernel holds 128 rows, which 64 lanes with one draft token each fill exactly. Above that, speed falls off sharply.

**State reload** saves a conversation's model state and restores it when the next request extends that conversation, instead of re-reading the history. It is exact and does not change speed per token. Yet on a 60-task timed evaluation it raised the score from 45.83 to 51.67 at 98k context, and to **60.00** at 120k context. Skipping re-reads let more attempts finish inside the clock. Reload never engaged on Kaggle in time for an entry: host memory sat at the container's limit. It is our clearest unrealised gain.

**Rejected:** hybrid prefix caching needs an "align" mode that breaks KV packing; a 3-hour A/B gave 15 correct versus 29 without it.

## 3. Pruning depth

Expert pruning uses REAP scores: each expert's router-weighted activation, measured on real ARC-2 reasoning traces. The number of experts kept per layer is set by a shared threshold on routing mass. The resulting per-layer profile is strikingly stable: most experts are kept in early layers, with sharp dips at layers 15 and 31 and a taper toward the end. An independent pruning effort converged on almost the same profile and total (12,288 experts).

| Experts kept | No RL | With RL |
|---|---|---|
| 192 of 512 | 47.78 | 50.83 |
| 256 of 512 | **56.39** | 50.83 / 53.61* |
| 384 of 512 | pending | n/a |

\* 53.61 adds the all-reduce gate and 120k context.

Pruning to 192 experts damaged the model mostly in *when it stops*: about a third of its replies ended without an answer.

## 4. Reinforcement learning

We trained a LoRA adapter (rank 32, attention layers only) with group policy-gradient RL. The reward was correctness, minus a penalty for ending without an answer. The task pool was the public evaluation set minus our holdout, plus synthetic tasks from our own concept-recombination generator ("ARC breeding") and from NVARC-style data. On the B300s it ran asynchronously:
- separate generator and trainer GPUs;
- training only on groups that mixed right and wrong answers;
- a cool-down period for tasks with no answer variation;
- online difficulty re-rating;
- dihedral and colour augmentation of repeated tasks.

**Holdout effect:** RL raised the holdout from 23.7 to 26.0 of 47 by step 24. Every later checkpoint was within noise of it, and the run drifted back to baseline by step 31.

**Leaderboard effect:** RL **helped the over-pruned 192-expert model** (+3.05), which had a stopping defect for the reward to fix. It **hurt the 256-expert model** (−5.56). On our holdout, RL sharpened single attempts but made the candidates within a run less diverse, so later passes found fewer new correct answers. In a coverage-limited regime, losing diversity costs more than single-attempt accuracy gains.

## 5. Harness

The harness asks for the grid directly. Sampling uses temperature 0.6, which beat 1.0 by 7–13 outputs on 129. The stop token is penalised (−3) to cut replies that end without an answer. Each answer gets one same-conversation "suppose you were wrong" follow-up, which costs about 10% of tokens and solved 2–3 outputs per 47 by itself. After two full passes over every output, any output whose answers agree gets a third attempt. Fresh passes then continue until the clock runs out, and the two most-voted grids are submitted.

**Code-based solving** was our main line before Flash-Next: ARCSmith (an agent that writes, runs and repairs programs against the training pairs; 7/50 → 11/50 once we lifted OpenCode's hidden 32k output cap) and verified program synthesis on the 27B. After the deadline we tested this on Flash-Next: the model writes `transform(grid)`, failing pairs are fed back, and outputs whose program passes stop early. Holdout result: 16/47 against 22/47 without it. Programs passing every training pair were right only 65% of the time, so stopping on them cut needed attempts. Code and repair turns also cost a third of attempts. Verification precision, not verification itself, decides whether early stopping helps.

## 6. Small models from scratch

- **Embedding-free DRM.** We trained a 40M-parameter Denoising Recursion Model (width 1280) with no per-task embeddings. The original DRM, like the Tiny Recursive Model (TRM), learns an embedding vector for every training puzzle and adapts only those embeddings at test time. Ours replaces the table with a shared encoder that reads each task's demonstration pairs, and adapts the whole network on each group of three tasks (1,750 updates). Its answers come from votes across 128 augmented views. It scored **15.69 on two separate submissions**, two months apart. To our knowledge it is the first embedding-free member of the recursion-model family. TRM-style models carry a per-puzzle table outside their advertised size. The official ARC-AGI-2 TRM checkpoint holds 617M values, 610M of them embeddings. NVARC's Kaggle TRM rebuilds a ~16M table for the test tasks on top of a 6.8M trunk. Their best Kaggle scores we found are 10.0 (NVARC) and 6.67 (Trelis). Ours reaches 15.69 with no per-task parameters.
- **Other routes.** A replication of the Giotto approach reached **18.47**. A modified T5Gemma2 1B-1B encoder-decoder with test-time training reached **10.42**. Both trailed the large-model path by a wide margin under the same hardware budget.

## 7. Why it works, and what we would do next

Under a fixed clock, expected score is roughly the sum over outputs of P(a correct answer appears among the attempts made) × P(the vote picks it). Our measured curve is concave but far from flat at 2.5 attempts. Each 40% of throughput buys about one more attempt per output and about 12 points on the holdout.

This explains several results:
- 120k context beat 98k, because it lets long attempts finish rather than restart.
- Reload's gain came entirely from coverage.
- RL hurt the healthy model: it traded diversity for single-attempt accuracy.
- Early stopping on verified programs failed: imprecise verification removed attempts from outputs that still needed them.

Next steps:
1. Make state reload work within Kaggle's host-memory limit.
2. Prune only as deep as the KV budget requires. 256 experts was better than 192, and 384 is pending.
3. Keep RL away from healthy models unless it explicitly rewards diversity across samples.
4. Gate any early stop on agreement between independent attempts, not on one passing program.

*Figures: pass curve, pruning-depth bar chart, per-layer expert profile.*
