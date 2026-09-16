# FlashREINFORCE feasibility for the OpenCode ARC agent

Prepared 2026-09-15. This is a label-safe feasibility decision and pinned
implementation plan. It is not a trained checkpoint, an inference result, or a
new GH200 arm.

## Decision

**Use FlashREINFORCE as a gated training branch. Start with the trainable NVARC
Qwen3-4B checkpoint for a direct-grid RL canary, and use a standard-vocabulary
checkpoint for the separate OpenCode-agent canary. Do not replace the current
inference harness or try to train the deployed 27B NVFP4 checkpoint first.**

FlashREINFORCE addresses a real inefficiency in the earlier ARC GRPO work: it
uses one rollout per prompt and consumes completed trajectories
asynchronously, so a training batch can cover distinct tasks without waiting
for sibling rollouts from the same task. Its sample-mean loss also prevents a
long failed agent trace from receiving more weight solely because it contains
more tokens. The sequence trust region and stored behavior log probabilities
are intended to control stale asynchronous trajectories.

This is an offline policy-training method. It will not make the current 27B
OpenCode inference run faster until it produces a better deployable checkpoint.
The reported paper gains are evidence for the method on other agentic tasks,
not an ARC score forecast.

The first exposed-transfer seed now gives a concrete harness bottleneck that RL
could target: rescue ON used at least 18,725,452 model-reported tokens and
returned 7/30 tasks in 3,723.43 charged seconds, while matched rescue OFF used
3,278,759 tokens and returned 30/30 in 1,320.66 seconds. ON produced five
correct top-2 outputs and OFF produced zero, so simply removing the long policy
destroys quality. FlashREINFORCE is relevant only if it can learn shorter
successful tool trajectories, not merely shorter trajectories. This is one
exposed seed pending the counterbalanced seed and is not a training result.

## Why the previous corpus is not ready

The frozen prior GRPO corpus has 32 prompt groups and 128 samples. Although 104
samples execute and all 32 groups have shaped-reward variance, only four
samples solve all visible demonstrations and none solves the held-out
demonstration. None of the 63 positive-advantage samples establishes held-out
generalization. FlashREINFORCE removes group synchronization, but it does not
turn an ambiguous shaped reward into a useful ARC learning signal. Reusing
that corpus and reward unchanged is rejected.

## Harness mapping

NVIDIA Molt's `ChatAgent` contract is a close match for our solver. It exposes
an OpenAI-compatible session URL to an external caller and explicitly supports
OpenCode. It records token IDs, the behavior probabilities actually used for
sampling, action spans and rewards. When OpenCode compacts or rewrites the
conversation prefix, Molt seals the current token-exact segment and starts a
new segment; the segments retain one rollout ID and reward.

The ARC adapter should:

1. Create a fresh task workspace containing only the task prompt, training
   fixtures, the solver scaffold and allowed tools.
2. Launch the existing OpenCode agent against Molt's per-rollout OpenAI endpoint.
3. Preserve the complete prompt, tool transcript, source revisions, token IDs,
   behavior log probabilities, action masks, termination reason and timing.
4. Grade only training examples. Keep query outputs and public-evaluation
   labels entirely outside the training environment and reward path.
5. Return one normalized scalar reward plus diagnostic components. Discard the
   trajectory after its one optimizer update, as required by the method.

## Reward and data correction

Use task-disjoint ARC training sources and leave at least one training pair out
of the model-visible prompt. Execute the generated program on both the visible
and held-out training pairs in a protected host verifier. The scalar reward must
be comparable across tasks; a proposed first version is a bounded combination
of syntax/execution, output-shape agreement, cell agreement, visible exactness,
held-out shape/cell agreement and held-out exactness. Held-out exactness gets
the largest increment. A visible-only memorizer must not receive the maximum.

Before any optimizer run, collect a fixed corpus and require:

- nontrivial reward variance across distinct tasks rather than sibling-only
  variance;
- successful execution on a useful fraction of samples;
- a nonzero and practically useful fraction of held-out-exact trajectories;
- positive-advantage samples that include held-out-exact candidates; and
- no task or content overlap with the fixed evaluation panels.

The exact promotion threshold should be frozen after a cheap 4B rollout pilot
and before examining evaluation outcomes. As an initial resource gate, do not
train if fewer than 10% of completed trajectories are held-out exact; expand or
repair the curriculum first. This 10% value is a conservative engineering gate,
not a claim of an optimal theoretical threshold.

## Hardware path

The lowest-risk optimizer/memory canary is the existing full Hugging Face NVARC
Qwen3-4B checkpoint on the 8T drive. Inspection found `model_type=qwen3`, BF16
weights and `vocab_size=16`. That deliberately restricted ARC vocabulary makes
it appropriate for direct-grid generation and inappropriate for natural-language
OpenCode prompts or tool calls. Its first canary therefore validates the
FlashREINFORCE objective, direct-grid ARC reward, optimizer update and memory
footprint, not the OpenCode trajectory interface. Molt supports FSDP2 and
optimizer CPU offload.

The OpenCode canary needs a normal language vocabulary. The locally cached
Qwen3.5-9B BF16 checkpoint has a 248,320-token vocabulary and can express the
agent protocol, but Molt's current source has explicit Qwen3.5-MoE support rather
than a demonstrated dense Qwen3.5-9B recipe. Treat backend compatibility as an
unpassed gate. A standard Qwen3-4B checkpoint matching Molt's shipped recipe is
the preferred agent-contract target if it is staged on approved storage.

A full 9B actor is the second fit test only if the 4B canary learns and the 9B
BF16 memory smoke passes with optimizer offload. Prior 9B OpenCode inference was
weak and expensive, so model size alone does not justify that spend. The 27B
NVFP4 checkpoint is an inference quantization, not the first trainable actor;
full-parameter BF16 27B weights and gradients alone consume about 108 GB before
activations and optimizer state. Keep 27B as a teacher, trajectory generator or
evaluation reference unless a memory-efficient trainable adapter path is first
demonstrated.

## Promotion sequence

### Implemented CPU contract gate

The first two local gates are now implemented without starting an optimizer:

- `scripts/opencode_flashreinforce_reward.py` creates a training-only
  leave-one-pair-out episode, exposes only the withheld support input, and
  retains its output in the host-side Molt label. Its bounded `0..1` reward is
  dominated by held-out generalization; visible-pair memorization cannot earn
  the maximum. Compile failures receive a valid zero reward, while verifier
  timeouts and infrastructure failures remain unavailable and must be dropped.
- `scripts/opencode_flashreinforce_agent.py` is a real Molt `ChatAgent` adapter.
  It passes Molt's session-scoped loopback URL through the existing isolated
  OpenCode relay, preserves the session path required for token/logprob
  attribution, and grades the immutable final source outside the model-facing
  workspace. It never writes the withheld output into that workspace.

On 2026-09-15, 46 focused reward, adapter, verifier, postprocessing and
dashboard tests passed. The adapter also imported and instantiated as a
`ChatAgentRunner` against pinned Molt commit
`7e796e4e2648f905ae2a44dfc1b2ab98b07b68c3`. This establishes the source/API
contract, not an end-to-end vLLM trajectory or optimizer result.

1. **Upstream objective check:** run the pinned standalone FlashREINFORCE CPU
   suite and preserve its result. This completed locally on 2026-09-15: 48
   passed and 2 optional integration tests skipped.
2. **CPU agent-contract tests:** the adapter/reward/source boundary, session URL,
   invalid-program, timeout and infrastructure-error paths pass. The remaining
   part is a Molt server integration smoke proving token-exact segments and
   behavior log probabilities across a real OpenCode tool call and forced
   compaction.
3. **Reward audit:** generate a small task-disjoint 4B corpus and publish the
   visible/held-out reward distribution, exact rates and advantage composition.
4. **GH200 direct-grid fit canary:** run one NVARC 4B forward/backward/update
   with its real direct-generation sequence length and measured peak memory.
5. **GH200 OpenCode fit canary:** after a standard-vocabulary backend passes a
   CPU load/contract check, run one forward/backward/update with the real maximum
   retained trace length, optimizer offload and measured peak memory. Stop on
   incompatibility rather than silently shortening the task contract.
6. **Short training canary:** use distinct prompts per completed batch, one
   update per fresh batch, actual behavior log probabilities, sample-mean loss
   and sequence trust filtering. Compare checkpoint 0 and trained checkpoint on
   a task-disjoint development panel with identical inference settings.
7. **Promotion:** only after a positive paired development result, run at least
   three paired seeds and then a frozen unexposed confirmation30. Report
   startup-through-cleanup time and official top-2 correct outputs per hour.

The current rescue transfer pair and its successor remain higher priority until
their already-dispatched evidence is sealed. The local project environment has
PyTorch 2.8.0+cu128 and vLLM 0.10.2, while pinned Molt's `vllm` extra requires
vLLM 0.29.0. Do not upgrade that shared environment. A real trajectory smoke
therefore requires an isolated environment on approved storage. This branch
becomes a GH200 optimizer run only after the real trajectory and reward gates
pass.

## Pinned upstream evidence

- FlashREINFORCE reference repository, commit
  `a1ebe22c6951e40b7be83395f9f15e9b41ab36dc`:
  <https://github.com/yifanzhang-pro/FlashREINFORCE>
- NVIDIA Molt, commit `7e796e4e2648f905ae2a44dfc1b2ab98b07b68c3`:
  <https://github.com/NVIDIA-NeMo/labs-molt>
- OpenRLHF reference launcher:
  <https://github.com/OpenRLHF/OpenRLHF/blob/main/examples/scripts/train_flash_reinforce_ray_agent_async.sh>
- Paper page supplied by the user:
  <https://www.alphaxiv.org/abs/2609.flashreinforce-asynchronous-rl-agentic-models>
