# Berman's ARC Lang and the efficiency experiments

Primary sources checked on 2026-09-05:

- [Jeremy Berman's September 2025 write-up](https://jeremyberman.substack.com/p/how-i-got-the-highest-score-on-arc-agi-again)
- [ARC Lang repository](https://github.com/jerber/arc-lang-public)
- [Prompt mechanics](https://github.com/jerber/arc-lang-public/blob/main/PROMPT_MECHANICS.md)

The natural-language version used Grok-4 and reported 79.6% on ARC-AGI-1 and 29.4% on ARC-AGI-2. Those are the author's reported benchmark results, not a reproduction by this project. This was not simply a weak older base model generating one description: it used evolutionary test-time search.

Its structure separates instruction discovery from model-based instruction following. Natural-language candidate programs are applied to training inputs by further model calls; generated grids are compared with known training outputs. Feedback supports instruction revision and pooling, then final instruction following supplies two answer candidates. The published search can consider up to 40 instruction candidates. These steps add cost even though no Python transformation is executed.

This corrects our earlier assumption that pseudocode necessarily prevents verification. We cannot deterministically execute arbitrary English, but can compare a model's application of the instructions to training targets. That measures both rule quality and the model's ability to follow it. It is not a guarantee of test generalization.

Being newer and having 27B parameters does not establish that our quantized Qwen checkpoint surpasses Grok-4 on these tasks or instruction-following stages. That is an empirical question. Different hardware, model runtimes, panels, and search budgets also prevent direct score or cost comparisons.

Current implementation: preserve the original no-verifier pseudocode trial. The efficiency screen reduces its generation limits and compares task ordering with/without a cheap self-assessment pass. A separate candidate for later implementation is a bounded Berman-style variant: two concise hypotheses, model-following checks on a deterministically chosen training example, and at most one revision, all under one task budget. The full evolutionary search is not adopted; its suitability for L4x4 is unproven. No training-check arm has been queued by this note.
