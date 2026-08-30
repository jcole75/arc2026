# ARC-2 ideas mined from recent X bookmarks and likes

Date: 2026-08-30

## Scope and evidence policy

This review started from the recent posts saved or liked on the user's X account,
then checked the original paper, repository, or upstream issue before drawing a
technical conclusion. A social post is discovery evidence only. Promotion still
requires the repository's usual matched ARC-AGI-2 task-macro score, strict
no-test-execution audit, complete wall/token accounting, and immutable artifacts.

Primary sources:

- Prefix Sliding paper and code: <https://arxiv.org/abs/2608.26070>,
  <https://github.com/Muennighoff/prefix-sliding>
- TTPO paper and code: <https://arxiv.org/abs/2608.27448>,
  <https://github.com/ZJU-REAL/TTPO>
- WikiSkill paper: <https://arxiv.org/abs/2608.27454>
- NextLat paper and code: <https://arxiv.org/abs/2511.05963>,
  <https://github.com/JaydenTeoh/NextLat>
- Qwen3.8 engineering-agent quant comparison:
  <https://github.com/sandst1/qwen3.8-27b-bench>
- Harness-sensitivity paper: <https://arxiv.org/abs/2608.21382>
- Upstream Flash-Next concurrent-serving failure matching our crash:
  <https://github.com/ggml-org/llama.cpp/issues/27911>
- Current vLLM DFlash2 24 GB loader defects and structured-output interaction:
  <https://github.com/vllm-project/vllm/issues/53612>,
  <https://github.com/vllm-project/vllm/issues/53777>

## Ranked conclusions

### 1. Prefix-preserving transcript compaction: highest immediate value

Prefix Sliding retains a fixed task/tool prefix and a recent sliding window,
discarding intermediate reasoning. The paper reports up to 3x inference speed on
long single-stream reasoning without retraining. Its authors also report a
specific code-generation limitation: a short window can lose the start of an
implementation while the model is still reasoning about it, so code tasks need a
larger window or external state.

The paper's custom vLLM/FlashAttention branch is not a drop-in production change
for our current runtime, and its headline speedup must not be projected directly
onto OpenCode. OpenCode makes a series of model calls and replays a growing tool
transcript, while the workspace already persists the actual solver and test
state. The closest low-risk analogue is therefore request-level transcript
compaction in the isolated model relay:

1. Keep every system/tool-definition message and the original ARC task message.
2. Keep complete recent assistant/tool-call rounds using a deterministic
   65,536-character tail (a tokenizer-free proxy for the desired recent window,
   not a claim of 16K model tokens).
3. Never split a tool call from its result or retain an orphaned tool result.
4. Activate only after serialized messages exceed 131,072 characters; earlier
   message bodies remain byte-identical to control.
5. Keep the task workspace and OpenCode session unchanged.
6. Log original/retained tokens and message IDs for every request; fail open to
   the unmodified request on any parse or linkage ambiguity.

Frozen diagnostic gate after the already-queued no-precommit arms:

- Tasks: `332f06d7`, `446ef5d2`, `581f7754`, `dd6b8c4b`.
- Rationale: a deliberately biased development panel containing long no-write
  and late-write paths. It measures systems behavior, not expected ARC score.
- Control: matched standard-prompt, no-precommit, xhigh, 1,800-second records.
- Candidate: identical settings with prefix plus 16K recent-round compaction.
- Promotion to a label-free 15-task confirmation requires no lost fully solved
  control task and either at least 20% less end-to-end wall/processed-input
  volume or one additive exact task. Protocol or tool-linkage failure rejects it.

This is more likely to help the L4 notebook than native Prefix Sliding alone,
because it also reduces repeated prefill volume. A later native kernel test is
reasonable only after the request-level gate succeeds.

### 2. WikiSkill-style ARC skill evolution: high score upside, moderate cost

WikiSkill separates immutable raw traces, a persistent structured wiki, and the
executable skill. That separation fits our existing ARC solver skill and trace
archives well. The paper samples up to eight traces per iteration, biased toward
five failures and three successes, and reports that evolved skills often help
larger models more.

ARC adaptation must be more conservative than the paper's generic workflow:

- Raw layer: only protocol-clean public training/development executions.
- Wiki layer: transformation families, failed hypotheses, verifier failures,
  useful inspection procedures, and implementation pitfalls; never predicted or
  true outputs from the untouched holdout.
- Skill layer: compact procedural edits to executable induction, not task IDs,
  memorized grids, or answer-bearing examples.
- Gate: two frozen evolution iterations at most; accept an edit only if it
  improves a disjoint validation panel without losing baseline solves, then run
  an untouched 8-task confirmation before any 15-task arm.

This should follow the current OPSD and no-precommit queue. It is complementary:
OPSD changes weights; WikiSkill changes reusable procedure.

### 3. Lightweight TTPO after OPSD/AIRV: promising but not the published scale

TTPO creates a majority pseudo-label from multiple rollouts, applies OPSD to
agreeing rollouts, and grouped-RL penalties to disagreeing rollouts. The published
recipe uses 64 trajectories per problem, selects eight for each update, trains
LoRA for 100 steps, and evaluates Avg@12. That is far outside our solves/hour
budget.

The transferable part is the asymmetric use of agreement. It belongs after the
already-staged light TTT/AIRV gate:

- Use four AIRV rotations, inverse-transform every prediction, and require 3/4
  canonical agreement before forming a pseudo-label.
- Treat training-verified programs that produce the consensus output as the
  positive group; treat valid disagreement as the negative group.
- Start from the selected five-step OPSD LoRA, use one update first, and expand
  only if agreement or exact coverage improves.
- Keep generation, pseudo-label construction, training, and solution-bearing
  scoring in separately audited processes.
- A four-task systems gate may earn an independent eight-task validation; it
  cannot earn direct Kaggle integration.

This is a hypothesis inspired by TTPO, not a reproduction. ARC program outputs,
AIRV equivalence, and our tiny rollout count differ materially from the paper.

### 4. Qwen quant/reasoning evidence: useful sanity check, not an ARC promotion

The saved Qwen benchmark is a four-run, single engineering-task comparison. Its
NVFP4 medium-reasoning arm scored 34.88/40, the generic 4-bit medium arm 33.38,
the 2-bit medium arm 32.25, and NVFP4 no-thinking 19.50 with high variance. It
supports two conservative choices already reflected in our work:

- do not replace the 27B NVFP4 control with a lower-bit model on generic claims;
- use no-thinking as a cheap candidate/escalation stage, not as the sole solver.

The benchmark does not measure ARC, task-macro score, or our tool protocol, so it
cannot override matched GH200 evidence.

### 5. Flash-Next: quality is interesting; the concurrent runtime is still invalid

The saved benchmark's Q3_K_XL Flash-Next arm is strong on its engineering task,
but the exact llama.cpp failure we saw at concurrency 8 and 15 now has an open
upstream reproduction: mixed prefill/decode batches abort inside CUDA RMS norm,
and the report says multi-slot serving is unsuitable until fixed. This is not a
quantization or simple OOM problem.

Do not spend another full ARC arm by merely lowering concurrency. Re-open this
track only for one of:

1. an upstream fix with a focused long-context mixed-phase stress test;
2. a locally verified kernel patch plus the same stress test; or
3. a different production-capable runtime.

Single-slot serving may avoid the crash but is unlikely to beat the current 27B
solver on total solves in the submission window.

The newer vLLM DFlash2 path is not a safe L4 substitute yet either. Current
main/nightly has an open Qwen3.8-27B DFlash2 loader report showing transient OOM
on a 24 GB card plus an ignored decoder-layer override; a second report shows a
deterministic DFlash2/xgrammar retry failure for JSON-object constraints. Our
OpenCode traffic depends on long multi-turn tool JSON, so neither an unpatched
24 GB deployment nor structured-generation workaround clears the production
gate. Retain the already validated native MTP2 setting for v23.

### 6. NextLat and gated recurrent models: longer-horizon training ideas

NextLat's self-speculative decoding comes from a model trained with the NextLat
auxiliary objective; it cannot be retrofitted to the current Qwen3.8-27B
checkpoint. The repository already has a CodeT5-small NextLat path, and the
recorded hard100 run was negative as configured: 32 top-1, 42 top-2, and 60
top-max after reranking versus a stronger ordinary-CE AIRV lineage. That does not
invalidate the paper, but it makes another immediate production diversion a low
priority.

Gated recurrent transformer posts likewise imply architectural training rather
than an inference flag. Keep both ideas in the inductive-model training roadmap,
not the current Kaggle notebook.

### 7. Neutral-harness and multi-agent posts: methodological, not throughput wins

The harness-sensitivity work reinforces frozen prompts, exact runtime hashes,
paired task panels, processed-token accounting, and independent rescoring. The
multi-agent proposer/critic pattern may eventually be useful, but paying for
several full 27B agents per task conflicts with the current coverage bottleneck.
A compact critic/rescue pass or a WikiSkill-derived checklist is the cheaper
form to test first.

## Queue decision

Do not interrupt either current GH200 arm or its already-installed no-precommit
successor. The next additions are ordered as follows:

1. Implement and unit-test fail-open, tool-round-safe transcript compaction.
2. Run the frozen four-task compaction systems gate after a current successor
   finishes, then promote only to a label-free 15-task confirmation.
3. Let the existing light TTT/AIRV post-OPSD gate run before adding a TTPO loss.
4. Build the label-safe WikiSkill raw/wiki/skill pipeline off-GPU while the
   inference arms run; queue its untouched evaluation only after a frozen edit
   passes validation.
5. Monitor llama.cpp issue 27911; do not restart concurrent Flash-Next merely by
   reducing the slot count.

Primary decision metrics remain fully solved tasks per hour and terminal official
task-macro solves, with strict score and token volume reported separately.
