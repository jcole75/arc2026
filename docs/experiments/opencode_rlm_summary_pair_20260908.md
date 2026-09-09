# RLM native compaction-policy comparison

The completed random15 reference spent 1,033,851 recorded output tokens on 111 automatic compactions. This experiment tests whether a thinking-off hidden compaction policy improves task throughput while retaining the RLM solver's full reasoning allowance. It is queued after the frozen text/vision pair; the active full120 reference and that pair are unchanged.

## Matched arms

Both arms use the same fixed 15-task ARC-AGI-2 public-training panel as the vision canary (challenge SHA256 `8da48cdb70c3525764b6a5ae10be0db26df0163cbe6eee60c800898ead403dc0`). Both are text-only RLM solves on the same vision-enabled Qwen3.8-27B NVFP4 server configuration, MTP2, KV40GiB, c15, seed20260909, root context 65,536 and root output allowance 32,768. They have no root-task or run wall deadline. Existing helpers retain two calls, 8,192 tokens and 90 seconds each; this experiment does not change helper policy.

1. `default_summary`: unchanged native OpenCode compaction.
2. `nonthinking_summary`: the current queued amendment uses the same served model and limits, with only the hidden compaction agent's `chat_template_kwargs.enable_thinking=false` switch. It does not override `reasoning_effort` and inherits the matched 32,768-token configured output limit (32,000 native request limit).

The treatment adds only a compaction model alias and the hidden agent configuration. It preserves the original solver model configuration, prompts, permissions, root output/context limits, global compaction settings and model endpoint. Re-entering a solver phase now retains the separate compaction alias. No cheap model, different root context or different root reasoning cap is introduced.

This is a **compaction thinking-policy** treatment, not a summary-length treatment: the current amendment holds root and compaction context/output limits fixed and changes only the hidden compaction thinking switch. Score, summary fidelity, truncation, and repeated compactions must be inspected before promotion.

## Validation and evidence

The current native OpenCode routing proof passed 30 checks, including a configuration shaped exactly like the production harness with implicit root model ID and provider`llama.cpp`. The saved teacher tokenizer/template confirms the explicit no-thinking switch. Both root and compaction requests identify the same remote model. The proof used no ARC data, labels, GPU or external endpoint. The archived 42-check proof belongs to the superseded 8,192-token/`reasoning_effort=none` policy; the current proof verifies the amended policy actually integrated here.

The current queued amendment's frozen plan records 20 passed integration/paired-runner checks plus the native one-factor synthetic proof. The earlier 25-test integration record remains historical evidence. These are implementation checks, not accuracy or speed results.

Plan, frozen source and proof receipt: `eval_out/opencode_rlm_summary_pair_training15_20260908/bundle/`.
Current queued manifest SHA256: **`a012f116d74777adb5a8087d3856eea1660d4c1cfc291e947af853276b37d8bb`**.
Remote bundle/run: `/lambda/nfs/east-3/arc2026-drm/{bundles,runs}/opencode_rlm_summary_pair_training15_20260908`.
Current detached queue PID: **3531117**, verified with `queued_no_inference`; predecessor PID **3497698** is retained as a superseded pre-inference artifact.

The runner waits for the vision pair's terminal and successful-completion markers, then requires an empty GPU process inventory. It neither interrupts nor restarts another GPU owner. Both arms start their own startup-inclusive clocks, use the same synthetic image-admission preflight, and archive commands, model identity and HTTP traffic. A mismatched preflight response model is rejected. Dashboard scoring remains host-only.

## Interpretation and promotion

Compare these two new arms directly. Their server settings differ from the earlier language-only random15 reference, so a historical time comparison would not isolate the summary effect. Default-first order can favor the second arm through cache or compilation reuse; report startup and generation separately and reverse/repeat order before treating a timing advantage as established.

Measure official-equivalent top1/top2, immutable prediction checkpoints versus startup-inclusive time, completed coverage, total/per-task tokens, solver versus summary tokens, summary truncation, failures and runtime distribution. Intermediate source snapshots are source evidence, not retrospectively available query predictions. The public-training panel is an implementation/throughput canary and cannot meet the public-evaluation goal. Promising results still require fixed random public-evaluation15 comparisons and separate confirmation, including the matched original OpenCode baseline.

**Current state at dispatch: queued; no inference result and no speedup claim.**

## Server admission correction before inference

The frozen random15 native audit found summary inputs up to 56,647 tokens and solver inputs up to 47,858 tokens. Exact native HTTP captures still request 32,000 output tokens despite the configured 32,768 allowance. A server admission limit of 65,536 could therefore reject requests produced by the frozen native context policy. This is distinct from the solver working-context setting.

Both queued comparison servers now retain the original reference server admission limit **262,144**, while the native solver working context remains **65,536**, configured root output **32,768**, and all prompts, seeds, concurrency, KV allocation and arm policies stay unchanged. Only waiting wrappers were replaced after confirming neither pair had begun inference and the full120 remained live. No active GPU process was changed.

The superseded pre-inference queue PID **3497698** used manifest **`470e7d7c4523a3bc0a6880a79b9da39aa3514439ecb49a66aef43ef6dc9c2816`**. Its archived plan retained the earlier 8,192-token compaction cap and `reasoning_effort=none`; it never performed inference. That record is preserved under `eval_out/opencode_rlm_summary_pair_training15_20260908/matched_output_amendment_20260908/` and is not the current policy.

The current queued amendment is recorded in `eval_out/opencode_rlm_summary_pair_training15_20260908/MATCHED_OUTPUT_AMENDMENT_DISPATCH.json` with manifest **`a012f116d74777adb5a8087d3856eea1660d4c1cfc291e947af853276b37d8bb`**. It removes that pre-inference summary cap and reasoning-effort override, restores the matched configured/native output limits (**32,768 / 32,000**), retains server admission **262,144** and root context **65,536**, and changes no inference already in progress because none had started. The new nonthinking arm is `qwen27_nonthinking_matched`; its only policy delta is hidden `enable_thinking=false`.
