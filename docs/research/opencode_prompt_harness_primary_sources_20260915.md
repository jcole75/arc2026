# Prompt and harness evidence for the current OpenCode treatment

## Decision question

Should the current user-authored system prompt be followed by progressively shorter prompt-only treatments, or should further work move to failure-specific tool-boundary changes?

## Primary-source evidence

- Zhao et al., *Beyond Prompts: Measuring and Optimizing LLM Tool-Agent Harnesses* (arXiv:2609.05736v2, 2026), studies fixed-model, resource-bounded harness selection. Its protocol reports held-out lift, worst-condition lift, repeatability and cost; its PRISM experiments attribute much of the gain to classifying a failure surface and constraining edits to prompt, tool-boundary middleware or both. Relevance: use trace-defined failures and isolated edits, rather than continuing an undirected shorter-prompt sweep. Source: https://arxiv.org/abs/2609.05736
- Shi et al., *Large Language Models Can Be Easily Distracted by Irrelevant Context* (ICML 2023; arXiv:2302.00093v3), demonstrates lower reasoning accuracy from irrelevant context on GSM-IC. Relevance: removing irrelevant OpenCode SWE/user-interaction language has a plausible behavioral mechanism, but this is cross-domain evidence and does not establish an ARC benefit. Source: https://arxiv.org/abs/2302.00093
- Srivatsa et al., *Preble: Efficient Distributed Prompt Scheduling for LLM Serving* (arXiv:2407.00023v2, 2024), documents substantial shared-prefix reuse in real LLM workloads and optimizes reuse of prompt KV state. Relevance: static prompt bytes need not translate linearly into charged runtime when prefix caching is enabled. Source: https://arxiv.org/abs/2407.00023

## Current harness evidence

- The current and matched transfer source both run vLLM with `--enable-prefix-caching`, `--max-num-seqs 15`, `--max-num-batched-tokens 32768`, a 40 GiB KV cache and two-token MTP speculation.
- The earlier short-versus-stripped comparison removed 1,022 system characters but tied at 8/43 correct outputs. The stripped arm issued more requests and recorded more aggregate prompt-token processing. Prompt length alone therefore did not reduce the realized run cost in that observation.
- The current requested prompt is a 2,052-character exact prefix of the model-facing message. OpenCode appends 1,022 characters, duplicating the environment text supplied by the user. The appended footer is a small static shared prefix relative to growing multi-turn histories, so its main plausible cost is behavioral distraction rather than uncached prefill time.

## Next action

Finish the current frozen prompt arm and compare its score-time curve, returned tasks, request count, total tokens and task mechanisms with its exact transfer seed18 rescue-ON source. Do not promote from one run. If it shows a material positive signal, replicate a cleaned form that preserves the user's ARC/competition/conciseness instructions while omitting the duplicated environment and the unavailable `Task`-tool instruction; leave OpenCode's generated footer untouched so only the user-authored redundancy is removed. If it does not show a positive signal, return to trace-defined repair-handoff and allocation interventions rather than testing prompt length for its own sake.

