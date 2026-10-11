# Qwen3.8-27B tuning: a synthesis of four research chats

**Prepared October 11, 2026.** Sources: the latest matching ChatGPT, Claude, Gemini and Grok chats, their downloaded Markdown reports, additional primary-source research, and selected local ARC3 research records. Hardware discussion assumes H100 **80GB** GPUs. Recommendations below are proposed experiments; this work did not run training or establish a new performance result.

## Recommendation

Start with the official post-trained Qwen3.8-27B checkpoint, make the deployed harness and learner agree, and compare a small verified-trajectory adapter against a frozen control. On one H100, alternate native data generation with LoRA SFT. Prefer BF16 LoRA when a measured short-sequence configuration fits; use a verified QLoRA implementation when memory requires it. On two H100s, a learner plus a rollout server makes a bounded adapter-RL experiment practical to investigate. Neither arrangement is a published guarantee of long-context ARC convergence.

The most useful training targets are decisions inside the actual workflow: choosing an informative probe, revising a contradicted hypothesis, executing a known plan, repairing a failed check, preserving useful state through compaction, and finishing before the deadline. Lower token counts are useful only when they improve completed-task outcomes at the deployment budget.

There is now exact-model adaptation evidence: Pi uses successful-session SFT followed by adapter GRPO; AfterQuery reports DeepSWE improvement after full-language-model GRPO; HuatuoGPT-3-27B supplies an RL-first medical example. These support investigating adaptation. Their tasks, rewards and compute differ from ARC, and none establishes ARC3 transfer or a complete one-/two-H100 recipe.

## What the four chats contributed—and what changed after checking

| Report | Useful contribution | Synthesis decision |
|---|---|---|
| ChatGPT | Strong separation of exact-model facts, adjacent-model evidence and hardware arithmetic; native-state training, reward design, export evaluation | Retain as the main experimental structure. Its preference for one-GPU QLoRA becomes conditional on compatibility and measured memory. Its OpenCode/RLM and four-L4 context is not assumed to describe this ARC3 repository. |
| Claude | Detailed hybrid-attention failure modes, template constraints, forgetting and train–inference parity | Retain the infrastructure checks. Update fixed bugs; reject universal claims that infrastructure causes most failures, SFT is always inferior, or no dense-27B harness RL exists. |
| Gemini | Clear learner/rollout/verifier layout; useful concern about reward hacking and recurrent state | Retain the layout. Exclude its asserted exact original RL recipe, mandatory 2,000–10,000-example warm start, unsupported memory table, unsupported `high` effort setting, and claims of demonstrated long-horizon one-H100 Qwen3.8 convergence. |
| Grok | Leads to AfterQuery, OnePO and multi-harness data; low-compute framework options | Retain verified leads. Remove the inference that Qwen3.8 necessarily inherited the original Qwen3 GRPO recipe. Qualify generic full-parameter and 24GB training feasibility claims. |

Agreement between these reports is not independent replication: they often draw on the same papers and model cards. The final recommendations use the underlying evidence, not a vote among assistants.

## 1. Model identity and original RL

The official release is a dense, post-trained vision-language model using the Qwen3.5 implementation family. Its language backbone has 64 layers: 48 Gated DeltaNet layers and 16 full-attention layers. The vocabulary has 248,320 entries; the hidden and intermediate sizes are 5,120 and 17,408. This is not a conventional transformer with the same attention projections in every layer. Matching dimensions across releases does not make their adapters interchangeable. [Official card](https://huggingface.co/Qwen/Qwen3.8-27B), [configuration](https://huggingface.co/Qwen/Qwen3.8-27B/raw/main/config.json).

The official model API identified revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` when checked. This is a provenance reference for the research, not an automatically selected training revision. Pin model, tokenizer/processor and template together. [Model API](https://huggingface.co/api/models/Qwen/Qwen3.8-27B).

The exact 27B original RL algorithm, reward mixture and reproducible training schedule remain undisclosed in the inspected official materials. The original Qwen3 report establishes GRPO in that generation's reasoning-RL stage; the Qwen3-Next card establishes GSPO for that checkpoint. Neither proves that Qwen3.8-27B used the same method. “GSPO is likely” is an inference, not a fact needed to choose an adaptation objective. [Qwen3 report](https://arxiv.org/html/2505.09388v1), [Qwen3-Next card](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Thinking).

Qwen's Qwen3.8-Max disclosure describes scaling environments across tasks, workspaces and harnesses, with execution-based, rubric and agentic reward evaluation. This is useful inspiration for curriculum and evaluation, but does not identify the dense 27B recipe or establish whether it received RL, distillation, or both in the same proportions. The public 27B target inspected here is post-trained; no official raw 27B Base release was identified. [Qwen3.8-Max disclosure](https://www.alibabacloud.com/blog/qwen3-8-max-a-new-bar-for-coding-and-cowork_603421), [official releases](https://github.com/QwenLM/Qwen3.8).

Keep these distinctions in every experiment:

- Official model versus learned derivatives such as Pi and Swift.
- Training parameterization (LoRA/QLoRA) versus objective (SFT, distillation, GRPO).
- BF16, FP8, NF4 and NVFP4 as different numerical/runtime choices.
- Dense 27B versus Flash-Next or MoE siblings; active parameter counts are not resident-weight memory.
- Text-only versus multimodal adaptation; preserve and evaluate perception if the agent uses images.

## 2. What exact-model adaptation evidence supports

| Evidence | Verified scope | What it does not establish |
|---|---|---|
| NVIDIA NeMo AutoModel | Exact Qwen3.8-27B SFT/LoRA recipes; published 100-step, eight-H100 loss demonstrations with validation disabled | Held-out domain improvement, one-H100 feasibility or RL convergence |
| NVIDIA NeMo RL | Exact text-only 27B GRPO functional validation through Megatron/MBridge and vLLM, with a two-node/eight-GPU-per-node recipe | Long-run convergence, one-/two-GPU feasibility, or ARC improvement |
| Qwen3.8-27B-Pi | Developer reports LoRA SFT on successful Pi sessions followed by efficiency-shaped GRPO | Independent replication, ARC transfer or a clean attribution of all gain to RL |
| AfterQuery DeepSWE | Developer reports 500 training tasks, eight attempts/task, 15 GRPO updates of all language-model parameters; DeepSWE 27.8%→39.1% under its matched setup | Adapter efficacy, cheap hardware requirements, or comparison with Qwen's Claude Code/xhigh scores |
| HuatuoGPT-3-27B / OnePO | Released Qwen3.8 medical adaptation implementation using a single RL stage and temporary teacher guidance | An ARC reward recipe or proof that RL-first dominates SFT→RL for this project |
| Swift 1.5 | Developer reports RL plus on-policy distillation and workload-dependent reasoning savings | Universal speedup, unchanged accuracy on every benchmark, or ARC transfer |

Sources: [NeMo SFT recipe](https://docs.nvidia.com/nemo/automodel/recipes-e2e-examples/qwen3-8-27b), [NeMo RL guide](https://github.com/NVIDIA-NeMo/RL/blob/main/docs/guides/models/qwen/qwen3-8.md), [Pi card](https://huggingface.co/bytkim/Qwen3.8-27B-pi), [AfterQuery report](https://www.afterquery.com/blog/improving-qwen38-27b-on-deepswe), [HuatuoGPT-3](https://github.com/FreedomIntelligence/HuatuoGPT-3), [Swift card](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27b).

**Pi is the clearest adapter/harness example.** Its developer compares successful low/medium trajectories with successful higher-effort trajectories on the same task, keeping xhigh correctness-oriented. Pi medium reportedly matched base xhigh at 67/89 Terminal-Bench solves with about 41% fewer output tokens. One training seed and checkpoint selection limit inference; Pi low was slower on that benchmark despite token savings. Preserve separate measurements of success, tokens, tool calls and elapsed time. [Developer account](https://huggingface.co/blog/bytkim/qwen38-27b-pi).

**AfterQuery corrects Claude's “no dense-27B harness RL” claim.** Its October 8 report gives an 11.3 **percentage-point** DeepSWE increase, with additional coding benchmarks improved. It uses private enterprise training tasks and has no training validation split. Hardware and rollout cost are not disclosed sufficiently to price “15 updates.” Treat this as a promising developer before/after experiment, not independently reproduced evidence or an H100-budget prescription. [AfterQuery](https://www.afterquery.com/blog/improving-qwen38-27b-on-deepswe).

**Swift's largest percentage is workload-specific.** Terminal-Bench changes from 69.21% to 72.13%, with 16.3% lower overall mean reasoning tokens and only 0.1% lower median. The headline 58.5% reduction concerns GPQA median tokens. Some benchmark scores decline. Check derivative license terms before adopting or distributing its weights. [Swift card](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27b).

**OnePO is a legitimate alternative to mandatory domain SFT.** Its implementation uses Adaptive Objective Evolution and Teacher Retirement to support RL-first medical adaptation. The linked paper's full content/publication status could not be independently checked because OpenReview presented an access challenge; the released code and model card were accessible. Its medical rubric rewards do not supply an ARC verifier. [Implementation](https://github.com/FreedomIntelligence/HuatuoGPT-3), [model card](https://huggingface.co/FreedomIntelligence/HuatuoGPT-3-27B).

## 3. Fix the execution contract before choosing an optimizer

### Template and parser

The inspected official template accepts `low`, `medium` and `xhigh` reasoning effort while thinking is enabled; xhigh is the default. Historical thinking is preserved unless explicitly disabled. It rejects unsupported roles and system messages outside the leading system position. Thus Gemini's additional `high` setting is not a valid native setting. Normalize any harness role/effort mapping explicitly and apply the same mapping to training and serving. Preserve chronology when handling later instructions; moving them to the beginning can change what earlier actions were conditioned on. [Official template](https://huggingface.co/Qwen/Qwen3.8-27B/raw/main/chat_template.jinja).

Test native calls through the actual endpoint, including streaming, thinking, tool results and resumption. Detect raw tool-call markup with an empty parsed-call result. Do not “fix” a parser by globally stripping reasoning or silently changing the tool protocol. A changed parser/template is a new experimental configuration.

### Kernels, packing and adapter support

| Risk | Updated evidence | Practical response |
|---|---|---|
| DeltaNet fallback kernels | Shared-architecture implementations can take slower fallback paths | Profile the actual forward/backward path and inspect warnings; ordinary flash attention does not establish fast DeltaNet execution |
| Packed sample state leakage | ms-swift #9618 reports affected Transformers 5.2.0–5.8.1; fixes include kwargs forwarding in 5.9.0 | Start unpacked. Before packing, compare the trailing sample's logits/gradients with isolated execution and verify explicit sequence-boundary metadata |
| Incomplete DeltaNet LoRA targets crash serving | vLLM #47639 was closed by merged fix #47640 on August 19; the guard is absent in tags 0.27.1/0.28.0 and present in 0.29.0–0.31.0 | Verify source inclusion and the exact adapter; neither “still unfixed upstream” nor a date-based minimum-version guess is adequate |
| Qwen3.8 QLoRA loses quantization state | Unsloth #10010 was closed by fix #11016 on October 2; exact-model tests implicated Transformers 5.5.0 losing `quant_state`, corrected with the updated dependency path | Verify the fixed package/checkpoint combination. The reported 24.6GB workaround used sequence length 256 and batch 3; it is not a long-context RL estimate |
| Trainer modules ignored/mapped differently by vLLM | vLLM #38085 is an older Qwen3.5 report, closed after the author reported warnings gone with 0.18.1 | Inspect load warnings and establish a trainer→serving adapter round trip; do not label this a confirmed current 3.8 defect |

Primary records: [ms-swift #9618](https://github.com/modelscope/ms-swift/issues/9618), [Transformers #46093](https://github.com/huggingface/transformers/issues/46093), [vLLM fix #47640](https://github.com/vllm-project/vllm/pull/47640), [Unsloth issue #10010](https://github.com/unslothai/unsloth/issues/10010), [Unsloth fix #11016](https://github.com/unslothai/unsloth/pull/11016), [vLLM #38085](https://github.com/vllm-project/vllm/issues/38085).

A merged fix is not proof that the installed wheel or downloaded mirror includes it. Pin a tested combination rather than copying broad minimum-version inequalities from the reports.

For reproducibility, the Unsloth fix commit is `9f85f534e1b7af8827cbf67b63847dc880f9840e`; the vLLM partial-adapter fix is `c2e7242ab7287cc9e2bdbea5901c560fc2d17bff`. The latter correction is visible in [pinned vLLM 0.29.0 source](https://raw.githubusercontent.com/vllm-project/vllm/v0.29.0/vllm/lora/layers/column_parallel_linear.py). These address specific defects, not every possible adapter configuration.

LoRA should include a supported MLP component rather than assuming attention-only adaptation is sufficient. Examine actual trainable modules and count parameters; DeltaNet projection names and serving packed names differ. Treat expansion into DeltaNet projections as a measured ablation, not a universally validated improvement. Adjacent experiments support low-rank RL and MLP adaptation but do not select the optimal modules/rank for Qwen3.8 ARC. [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/).

### Train–inference parity

Different sampling transformations, quantization, recurrent arithmetic, cache lifetime and adapter versions can produce different behavior probabilities. Establish which logprob distribution the trainer expects. Raw logits and temperature/top-k/top-p-processed sampler logprobs are different objects; compare like with like. The ServiceNow migration specifically required processed logprobs, explicit runtime/cache settings, weight-update fixes and matched output-head precision. These are diagnostic lessons from its stack, not universal launch flags. [Correctness Before Corrections](https://huggingface.co/blog/ServiceNow-AI/correctness-before-corrections).

Record signed and absolute logprob differences, their tails, likelihood ratios, clipping and effective sample size. The chat's mean-difference threshold of 0.03 and ESS threshold of 0.3 are borrowed heuristics, not validated acceptance limits for this dense 27B. Build tolerances from same-policy parity tests. Importance correction can address a remaining known mismatch; it should not hide a wrong tokenizer, stale adapter or broken cache boundary.

## 4. Select the learning method from the observed failure

| Observed deficiency | First intervention | Next experiment if needed |
|---|---|---|
| Missing domain facts | Retrieval/context; confirm a knowledge gap | Domain training with retained general-capability evaluation |
| Correct skill, invalid tool protocol | Correct deterministic rendering/parser; then native-format examples | Small format/trajectory adapter |
| Poor repair, probe, execution or finalization choices | Verified continuations from real student states | Adapter outcome RL on learnable states |
| Nearly all RL samples fail | Easier but representative tasks, verified repairs, selective teacher guidance | Expand difficulty when groups contain useful contrasts |
| Correct but wasteful behavior | Measure repeated actions and deadline losses | Separate efficiency branch with correctness guardrails |

**Verified SFT/rejection sampling** is a useful inexpensive comparator. Generate native continuations, execute them, and retain demonstrably helpful assistant actions. Include failures as *inputs* paired with verified repairs. Successful whole sessions can still contain redundant actions; avoid imitating everything. There is no universal required dataset size. Fixed teacher traces and cached student self-samples become off-policy as the student changes.

**GRPO** is a reasonable first outcome-RL objective when trustworthy execution rewards exist. It avoids a separate learned critic, but does not remove rollout, reference-policy or activation costs. Begin synchronously with a frozen snapshot per collection batch and few learner updates. RLOO or GSPO can be controlled alternatives when a diagnosed baseline/ratio issue warrants them; do not change objective, quantization and harness together. Current TRL exposes multiple normalization/loss options, and documentation defaults are not an optimal exact-model recipe. [GRPO documentation](https://huggingface.co/docs/trl/main/en/grpo_trainer).

**On-policy distillation** scores the student's own visited prefixes using a teacher distribution. Verified teacher repairs followed by SFT are a useful cheaper approximation, but are not the same algorithm. Thinking Machines reports promising knowledge/behavior recovery on Qwen3-8B, while also showing that even SFT on a model's own samples can degrade instruction following. Self-sampling is therefore not a guarantee against forgetting. [Primary experiment](https://thinkingmachines.ai/blog/on-policy-distillation/).

The SDFT reference implementation explicitly cautions that its original demonstrations can work poorly with Qwen3.5/3.6 long-thinking models unless regenerated. Treat that as a relevant warning for a 3.8 port, not a demonstrated 3.8 failure. RL's Razor supplies adjacent evidence that smaller policy distribution shifts can preserve prior capabilities; neither result establishes a universal RL-over-SFT ranking for this harness. [SDFT documentation](https://tinker-docs.thinkingmachines.ai/cookbook/recipes/sdft/), [RL's Razor](https://arxiv.org/abs/2509.04259).

The repeated “75% reasoning data” recommendation is presented in the chats as a tool vendor's rule of thumb, not an exact-model optimum. The cited exact 3.8 `train.md` URL could not be retrieved during this verification; the current main 3.8 guide is primarily about inference. Preserve native thinking/tool structure where relevant and evaluate the mixture. Do not invent or uncritically imitate reasoning solely to meet a percentage.

## 5. Native-harness data and rewards

TRL/OpenEnv/Harbor now provide an experimental route where the actual agent owns its loop and a proxy records actions. This is preferable to an approximation when compaction, tools, files and stop conditions materially affect behavior. Current documentation and examples need pinned commits. Implementation availability does not imply exact-model convergence or support for every multimodal tool flow. [OpenEnv integration](https://huggingface.co/docs/trl/openenv), [Harbor tutorial](https://huggingface.co/docs/openenv/tutorials/harbor-harness).

For each policy call retain:

1. Exact rendered input tokens and sampled output tokens, sampling settings, behavior logprobs and policy/adapter version.
2. Loss masks distinguishing sampled policy actions from tool output, inserted context and auxiliary calls.
3. Task/trajectory identifiers, state/workspace snapshot, tool feedback, timestamps and termination cause.
4. Parentage for branches/subagents and explicit boundaries for compaction or rewritten prompts.

Do not reconstruct RL actions by cleaning and retokenizing transcript text. Merge calls only when token-prefix extension is verified. Preserve session weighting when one rollout becomes several training sequences; otherwise long or highly fragmented sessions can dominate. For SFT, inspect actual assistant/target masks rather than trusting the option name. [SFT masking documentation](https://huggingface.co/docs/trl/main/en/sft_trainer).

FineEnvs' Qwen3.8 Harbor collection illustrates successful multi-harness teacher data: 3,189 retained successes across OpenCode, mini-swe-agent, Claude Code and Codex, from a fixed 1,000-task pool with up to three attempts. It includes token/logprob/mask records. Success-only filtering is not pass@1, and different harness versions of the same task must not cross train/evaluation splits. The card does not assert a public redistribution license. Inspect provenance and rights before importing data. It demonstrates collection, not improved Qwen3.8 student policies. [Dataset card](https://huggingface.co/datasets/FineEnvs/qwen38-27b-harbor-rollouts).

### Learnable groups and trustworthy feedback

For independent binary-success samples with success probability `p` and group size `G`, the probability of a group containing both outcomes is `1 - p^G - (1-p)^G`. At `p=0.01`, `G=4`, it is only 3.94%. Correlation can reduce useful diversity further. This arithmetic motivates measuring initial success rates rather than assuming a larger rollout budget creates learning signal.

For ARC3, useful training states include contradicted goal hypotheses, no-op probes, misunderstood controls, and a correct plan that remains unexecuted. Partial progress can help only when it corresponds to trusted game advancement or a separately tested objective; do not reward a shrinking resource bar, arbitrary visual change or the agent's own success claim.

For ARC2/program synthesis, visible demonstration checks are useful but do not prove the inferred rule generalizes. Use designated training problems with protected generated cases; keep evaluation query labels out of rewards, repairs and checkpoint selection. Split by task/generator/repository family, not by trajectory row.

For a first experiment, use a correctness branch. A conservative *proposed* efficiency branch is:

```text
y = verified success within the assigned budget
c = normalized deployment cost in [0, 1]
r_correctness = y
r_efficiency = y * (1 - lambda * c), with illustrative lambda = 0.1
```

This keeps failures at zero and successes at 0.9–1.0, but does not mathematically optimize correct outputs per hour. Group standard-deviation normalization can magnify tiny success-cost differences. Inspect actual advantages, and choose normalization deliberately. Avoid positive format reward overwhelming failed-task outcomes. Treat timeout, token truncation, infrastructure failure and valid task failure as distinct recorded causes; masking a truncated loss must not erase its deployment cost or evaluation outcome.

## 6. One or two H100s: memory and complete-cycle cost

These are nominal arithmetic floors for 27 billion parameters, not measured peak VRAM:

| Component | Approximate storage |
|---|---:|
| BF16 weights, 2 bytes/parameter | 54GB / 50.3GiB |
| Eight-bit weights | 27GB / 25.1GiB |
| Four-bit weights before metadata/unquantized components | 13.5GB / 12.6GiB |
| Full mixed-precision Adam model/training state, 12–16 bytes/parameter | 324–432GB before activations |
| One 8,192-position full-vocabulary BF16 logit tensor | 4.07GB |
| Same logit tensor in FP32 | 8.14GB |

Actual checkpoint parameter counts and extra modules can raise these floors. The 432GB figure is **combined training state**, not optimizer moments alone. LoRA reduces trainable state; it does not eliminate backbone activations, recurrent backward computation or vocabulary logits. Compatible fused/chunked loss can avoid materializing large tensors. Freezing an already allocated vision tower does not remove its resident weights; a validated language-only loading path may.

The chats' BF16-versus-QLoRA disagreement is unresolved by a single advertised memory number. Unsloth's current Qwen3.5 training guide lists about 56GB for 27B BF16 LoRA and discourages four-bit QLoRA for that family; the exact Qwen3.8 guide's roughly 17–19GB figures concern GGUF inference. Shared architecture makes the older warning relevant, but exact 3.8 load/forward fixes mean it is not proof QLoRA cannot work. Use a measured BF16 control when feasible and qualify QLoRA on the exact stack. [Qwen3.5 training guidance](https://unsloth.ai/docs/models/qwen3.5/fine-tune), [Qwen3.8 inference guidance](https://unsloth.ai/docs/models/qwen3.8).

| Available hardware | Proposed initial layout | Limiting condition |
|---|---|---|
| One H100 | Offline generation, then short-context BF16 LoRA if profiled to fit; verified QLoRA otherwise | Alternate phases; two separate BF16 backbone copies already exceed the device's capacity |
| Two H100s | One learner, one rollout server; CPU-hosted isolated environments | Profile learner activations and generation cache; synchronize policy snapshots |
| Two H100s with long examples | Shard the learner and alternate rollout/learning phases | Sacrifices simultaneous generation; measure full-cycle throughput |

CPU offload can make otherwise oversized configurations possible, so “full fine-tuning is impossible on two GPUs” is too absolute. It is a poor first use of this budget without a concrete offload-throughput reason.

QeRL is valuable adjacent feasibility evidence: quantized frozen weights, LoRA and adaptive quantization noise allow a 32B-scale RL configuration on one H100. Its single-H100 measurements are speed/feasibility tests with short sequences; final evaluated models trained on eight H100s, using Qwen2.5-family math models. It does not demonstrate one-H100 long-context Qwen3.8 agent learning. H100 compatibility also depends on the implementation: weight-only NVFP4 kernels are distinct from native Blackwell FP4 arithmetic. [QeRL paper](https://arxiv.org/html/2510.11696v1), [implementation](https://github.com/NVlabs/QeRL).

Budget complete collection/update cycles. For illustration, `1,000 tasks × 4 rollouts × 8,000 generated tokens = 32 million generated tokens` per round, before prefill, repeated histories, verification, rejected trajectories, backward passes and evaluation. Do not use the chats' projected H100 tokens/second, training hours or vendor-price arithmetic as a budget. Measure native task-length distributions and the actual host/interconnect.

## 7. A bounded experimental sequence

The following values are search starting points, not executable framework configuration or an endorsed converged recipe.

| Stage | Proposed work | Evidence needed before expanding |
|---|---|---|
| A. Frozen control | Pin checkpoint, precision, template, parser, harness and deployment budget | Valid native actions, reproducible outcomes, baseline cost and failure taxonomy |
| B. Toolchain pilot | One forward/backward adapter update, save/reload, serve the adapter, parity tests | Intended parameters change; masks and tokens agree; adapter affects serving; packed state and cache boundaries are valid |
| C. Verified continuation SFT | Hundreds of useful states first; rank 8 or 16, microbatch 1, checkpointing, 4K then 8K total sequence profiling | Held-out native outcomes improve or define a useful failure-specific effect without unacceptable regression |
| D. Adapter RL | Four continuations per state initially; frozen snapshot per collection batch; small accumulated updates | Informative groups, correct weight synchronization, stable outcome/entropy/ratio diagnostics |
| E. Expand horizon | Whole native episodes, more difficult families, targeted compaction if required | Benefit survives full deployment budget, startup/cleanup and independent matched runs |
| F. Export qualification | Merge/hot-load, quantize if needed, recheck multimodal/MTP/tool behavior | Exported deployment artifact retains measured gain and provenance |

A narrow SFT learning-rate pilot might compare `2e-5` and `5e-5`; an adapter-RL pilot might compare `1e-6` and `3e-6`. Rank, scaling, loss normalization, token count and update count alter the effective step. Escalate only after diagnosing underfitting rather than malformed data. Keep long examples whose state is necessary; shorten by selecting genuine intermediate states, not silently truncating away the problem.

Start with supported MLP/attention targets and an explicitly measured DeltaNet extension if needed. For text-only objectives freeze vision/aligner initially; for image-dependent ARC3, retain multimodal traces and a perception regression check. Avoid changing effort during training and then treating higher-effort evaluation as the same policy configuration. If using a KL reference after SFT, define whether the reference is the original model or frozen SFT policy; disabling all adapters is not equivalent to the latter.

Online adapter RL should be compared with both the frozen model and equally budgeted verified SFT. Direct RL from the released checkpoint is a valid additional comparator when initial success is informative; mandatory SFT is unsupported. Keep a separate efficiency candidate. Add teachers, asynchronous collection or QeRL noise as individual experiments after the basic cycle works.

## 8. Implications for this repository

The local evidence inspected is mainly inference/harness tuning, not demonstrated Qwen3.8-27B fine-tuning. The August 29 review records a dense FP8/vLLM 0.19 Public25 anchor: 5.607025 score, 27 levels, with 65,536 server context, 32,768 analyzer context, thinking enabled and no explicit generation cap. This is a historical reproducibility anchor, not a declaration of the current October winner. [Local review](qwen38_harness_system_review_20260829.md).

Relevant cautionary results:

- A five-seed NVFP4 reasoning schedule was **not confirmed**: mean score delta −0.049349 with a wide interval crossing zero. Reduced reasoning is not an established local win.
- A causal-discipline prompt looked promising in short FP8 screens but did not advance in the matched NVFP4 replication. Learned behavior, quantization and serving stack must be qualified together.
- Aggressive history compaction and compact representations failed to establish useful performance gains. Teach state retention or better decisions before assuming less context is better.
- Recent Flash-Next and dense-BF16 TPU evidence belongs to separate model/runtime strata. It cannot establish dense GPU-adapter performance.

The first two assessments were read in the prior source workspace and remain contextual evidence: `C:/Users/jcole/Documents/development/kaggle/arc3-llm/arc3-qwen-h100/submission_snapshots/qwen38_nvfp4_reasoning_schedule_pooled_replication_assessment_20260830.md` and `qwen38_nvfp4_hypothesis_recovery_repeats_assessment_20260829.md` in the same directory. Additional current-repository evidence: [board-format review](qwen38_board_formatting_goal_20260821.md), [September GPU follow-up](harness_ablation_gpu_followup_20260922.md).

Use independent matched runs as the uncertainty unit, with games/tasks clustered appropriately. Report fixed-budget score, completed coverage, quality conditional on completion, valid actions, token/prefill cost, tool calls, latency tails and deadline failures. H100 development throughput cannot substitute for evaluation on the chosen deployment hardware. OpenCode/RLM program-synthesis metrics and ARC3 interactive-game metrics should remain separate.

The best next research question is: **Does a small native-state adapter improve verified decisions and completed outcomes under the real deployment budget, beyond the frozen model and deterministic harness fixes?** That question is more testable than reproducing an undisclosed original RL recipe.

## 9. Collection provenance and editorial exclusions

All four services exposed the same initial research request about domain adaptation, harness specialization, original RL and one/two H100s. Each matching chat was the latest relevant conversation in its visible recents, dated today or recently completed. The source Markdown was downloaded through the attachment controls or Gemini Canvas `.md` export, then preserved unchanged. Browser downloads appeared in Windows Downloads as temporary filenames; contents, endings, lengths and hashes were checked before naming the preserved copies. The repeated ChatGPT download was byte-identical.

| Service | Latest matching chat | Preserved file | Bytes |
|---|---|---|---:|
| ChatGPT | [Qwen RL Fine Tuning](https://chatgpt.com/c/6acbced5-0534-83ea-b252-edf26b07525d) | `chatgpt_qwen3_8_27b_domain_harness_rl_report_2026-10-11.md` | 43,336 |
| Claude | [Fine-tuning Qwen 27B with RL](https://claude.ai/chat/81dd8fc8-f84e-4d7f-a89d-28c957f197b8) | `Qwen3.8-27B_RL_fine-tuning_claude.md` | 48,815 |
| Gemini | [Qwen 27B Reinforcement Learning Adaptation](https://gemini.google.com/app/a4f26a6847db01b8) | `gemini_qwen_3.8_27b_rl_guide.md` | 11,179 |
| Grok | [Fine-Tuning Qwen 3.8B 27B RL for Domain Adaptation](https://grok.com/c/cb301f11-d263-4f40-a31c-1c791daea4ef) | `qwen3.8-27b-rl-fine-tuning-grok.md` | 9,379 |

Original files and `source_manifest.json` are in `../downloaded_results/qwen38_tuning_chats_20261011/`, excluded from Git. SHA-256 receipts:

```text
ChatGPT 424e97fcbc681c633e69d9215507361f767f087e5f4817ce741bd9d03e108bbe
Claude  6f2f838c7cad269e6454bc82a93b5f3271ebaf8bf50cb1ef190f1e2de2cb8ef6
Gemini  8e471359031217f6576e875ae3030d0f686ec3dcee0843425e21006b3a034bbf
Grok    d059dec3c90e8e6524d248afd55550da2b44fa2c2c20c09b718d3921593a758d
```

Excluded from the final recommendations: unsupported original-RL attribution; broad claims that one objective or teacher source always wins; exact GPU-hour/cost projections; blanket current-bug claims contradicted by merged fixes; unverified dataset-size and memory prescriptions; cross-benchmark headline comparisons; speculative derivation from Max; and medical/coding benchmark improvements presented as ARC results. The originals retain these claims for audit. Primary sources were checked October 11, 2026; model cards and development documentation may change, so implementation should pin exact revisions.
