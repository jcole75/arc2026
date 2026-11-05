# Programs, Explicit and Implicit: A Pruned Flash-Next for ARC-AGI-2 on Four L4s

**Subtitle:** We spent most of the year making models write, run and repair programs. The final entry asks a pruned 512-expert model for the grid directly, because its reasoning already carries the program; our job became giving that reasoning enough attempts inside a 12-hour budget.

*Jack Cole, for ARC Mutants (Mark Barney, Son Pham, Ronen Dunlea; serving stack by Son Pham and Jack Cole). Track: ARC-AGI-2. Linked submission: keep192 RL step 47, 50.83 ([notebook](https://www.kaggle.com/code/jcole75/arc2026-fnx-k192rl47-ovl-20261031?scriptVersionId=364318571)).*

**With thanks to [Lambda](https://lambda.ai), who donated $11,500 in GPU credits for our ARC work.** Our 192-expert RL ran on a Lambda GH200. The 256-expert RL ran for four hours on rented 8×B300.

## 1. Summary

We ran Qwen3.8-Flash-Next, a 512-expert mixture-of-experts model, on Kaggle's 4×L4 machine by removing half of its experts, quantizing the rest and building a serving stack that sustains about 1,380 generated tokens per second. The harness asks for the output grid, retries each test output as often as the clock allows, and submits the two most-voted answers.

Our official score is **50.83**. Kaggle's GPU queue delayed our last two entries past the deadline: they scored **53.61**, and **56.39** without reinforcement learning (RL).

Two findings carry the paper. First, explicit program synthesis was our main line for most of the year, and it taught us what a verified program is worth (section 2). On Flash-Next, a program that passes every training pair almost always reproduces the grid the model already answered directly: the model builds its own task-specific rule language while reasoning and applies it in its head. Second, with that model the score is limited by **coverage**, the number of independent attempts each test output receives. On a 47-output holdout from the public evaluation set:

| Fresh attempts per output | Outputs correct |
|---|---|
| 1 | 44% |
| 2 | 52% |
| about 2.5 (our full run) | 56% |
| one more attempt each (estimated) | about 68% |

## 2. Program synthesis: from explicit to implicit

**ARCSmith.** Our first system was an agent that writes Python transforms in a sandbox, runs them on the training pairs and repairs them from the diffs, using a 27B model. On a 50-output holdout it solved 7/50, then 11/50 once we found and lifted OpenCode's hidden 32k output cap. It was complementary to a neural test-time-training model (NVARC-style): 6/50 alone, 14/50 combined.

**Verified synthesis on the 27B.** We then built a leaner loop: sample programs, verify on every training pair, feed failures back. Repair worked only in the same conversation, with the original reasoning kept: +3 outputs and −1 of 35, while stripped-history or isolated code-only repair gained nothing. A train-passing program that reproduced the model's answer marked it correct 8/15 times against 4/20 without one, so programs also served as a selector.

**Stand-in models.** On 42 public-evaluation outputs, asking for a direct answer and a program in the same turn, then submitting the program's own output when all demonstrations pass, added +9/−1 for Claude Haiku and +13/−0 for GPT-6 Luna. Train-passing programs were right on the test 80–84% of the time.

**Flash-Next.** The same recipe stopped paying. Verified programs matched the model's own direct grid 13 of 14 times. After the deadline we ran the full verify-repair loop with early stopping on passing programs: 16/47 against 22/47 for direct answers. Train-passing programs were right only 65% of the time, and code turns consumed a third of the attempt budget. Our reading: a strong reasoning model already synthesises and executes the rule in its reasoning, so an external interpreter mostly re-confirms it. Verification still has value as a stopping signal, but only above a precision the model's own votes already reach.

**Weight-space programming.** As a probe of how far a fixed rule library reaches, we compiled 41 hand-written index-map and colour-map rules directly into transformer weights (97k nonzero values). It solves 22 of 1,076 ARC-2 training outputs and 0 of 172 evaluation outputs: ARC-2 rules are rarely in any fixed library, so the rule language has to be built per task.

## 3. Serving: buying attempts

vLLM 0.30 runs as two engine copies, each across two GPUs:
- one-token speculative decoding with a small MTP draft model;
- INT8 dense layers, 4-bit experts, INT4 KV cache;
- a gated GPU-to-GPU all-reduce: one engine's reduction was pushing into the other's GPUs mid-transfer, stalling it 150–650 µs in a quarter of calls; waiting for the peer removed the stall, bit-identically, for +16.5% decode speed;
- exactly 64 request lanes, which fill the speculative kernel's 128 rows.

**State reload** restores a conversation's saved model state instead of re-reading history. On a 60-task timed evaluation it raised the score from 45.83 to 51.67 at 98k context and **60.00** at 120k, purely by letting more attempts finish. Kaggle's container memory limit kept it out of every entry; it is our clearest unrealised gain.

## 4. Pruning depth

Experts are ranked by REAP (router-weighted activation on real ARC-2 reasoning traces); a shared routing-mass threshold sets each layer's count. The profile is stable: most experts kept early, sharp dips at layers 15 and 31, a taper at the end. An independent team effort converged on almost the same profile and total.

| Experts kept | No RL | With RL |
|---|---|---|
| 192 of 512 | 47.78 | 50.83 |
| 256 of 512 | **56.39** | 50.83 / 53.61* |
| 384 of 512 | 47.92† | n/a |

\* 53.61 adds the all-reduce gate and 120k context. † 384 experts fit only 48 lanes (1,030 against 1,317 tokens/s), so it reached fewer attempts.

At 192 experts the damage is mostly in *when the model stops*: a third of replies ended without an answer.

## 5. Reinforcement learning

A rank-32 LoRA on attention layers, trained with group policy-gradient RL. Reward: correctness, minus a penalty for ending without an answer. Tasks: public evaluation minus our holdout, plus synthetic tasks from our concept-recombination generator ("ARC breeding") and NVARC-style data. It ran asynchronously with separate generator and trainer GPUs, trained only on groups mixing right and wrong answers, and re-rated difficulty online.

RL **helped the over-pruned 192-expert model** (+3.05), which had a stopping defect to fix, and **hurt the 256-expert model** (−5.56). On the holdout it sharpened single attempts but made a run's candidates less diverse, so later passes found fewer new correct answers.

## 6. Harness

Temperature 0.6 (beat 1.0 by 7–13 outputs of 129); the stop token penalised to cut answerless replies; one same-conversation "suppose you were wrong" follow-up per answer (about 10% of tokens, 2–3 outputs per 47); a third attempt for outputs whose first two agree; then fresh passes until the clock ends, submitting the two most-voted grids.

## 7. Small models from scratch

- **Embedding-free DRM.** A 40M-parameter Denoising Recursion Model (width 1280). The original DRM, like the Tiny Recursive Model (TRM), learns an embedding per training puzzle and adapts only those at test time. Ours replaces the table with a shared encoder over each task's demonstrations and adapts the whole network per group of three tasks, voting across 128 augmented views. It scored **15.69 on two submissions** two months apart, to our knowledge the first embedding-free recursion model. For comparison, the official ARC-AGI-2 TRM checkpoint holds 617M values, 610M of them embeddings; NVARC's Kaggle TRM rebuilds a ~16M table on a 6.8M trunk. Their best Kaggle scores we found are 10.0 (NVARC) and 6.67 (Trelis).
- **Other routes.** A Giotto replication reached **18.47**; a modified T5Gemma2 1B-1B with test-time training reached **10.42**.

## 8. Why it works, and what next

The model already holds the skills these tasks need, including the ability to invent and apply a rule language per task; efficiency is what lets them surface inside the clock. Expected score is roughly the sum over outputs of P(a correct answer appears among the attempts) × P(the vote picks it). Our curve is concave but far from flat at 2.5 attempts: each 40% of throughput buys about one more attempt per output and about 12 holdout points. This explains why 120k context beat 98k, why reload helped, why RL hurt a healthy model, and why early stopping on imprecise verification failed.

Next steps:
1. Make state reload fit Kaggle's memory limit.
2. Prune only as deep as the KV budget requires.
3. Reward diversity across samples in any RL on a healthy model.
4. Use program verification as a stop signal only when its precision beats agreement between independent attempts, and extract the model's implicit rules as executable programs for analysis.

*Figures: pass curve, pruning-depth chart, per-layer expert profile.*
