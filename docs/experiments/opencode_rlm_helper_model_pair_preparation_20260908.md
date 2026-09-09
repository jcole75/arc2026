# Matched 27B-root helper comparison preparation

Status: **prepared, not dispatched**. No server or queue entry was changed.

The existing random15 RLM reference uses short helper allowances that can censor 9B answers. A direct helper-model comparison should give both helpers the same explicit allowance. The new pair uses a 27B root in both arms, the same fixed public-evaluation random15, seed 20260910, concurrency 15, text digits, root context 65536 and output request cap 32768. Root reasoning and compaction policy remain the default RLM policy.

Each helper may request up to 32768 output tokens, with no helper-specific wall deadline. The native Bash default is explicitly 300 seconds. Up to two sequential helper calls remain available per task. A model-selected shorter tool timeout can still interrupt a call; timeout, length finish, missing final content and normal completion must be reported separately. Larger budgets are delivery allowances, not evidence of efficient solving.

The only parsed command differences are the helper endpoint/model and each arm's output paths. The control sends helper calls to the 27B server; the treatment sends them to 9B. The plan requires the same two models resident for both arms, fresh run-owned servers between arms, and charging both server startups and preflight to each arm. This controls memory residency while measuring the practical consequences of routing requests to a smaller model. It is not a matched timing comparison against the older single-server original baseline; any promising policy still needs that baseline and separate-panel confirmation.

The bundle is at `/media/jcole75/8T/arc2026-runs/opencode_rlm_helper_model_pair_random15_20260908/bundle`. Its manifest SHA-256 is `56c7f839c753e938b08d5ffbc37b97b8f9f47f08fdc7d248cd3be8b2d48f9988`. The preparation starts from the verified frozen random15 input/runtime manifest and records explicit current-runtime overlays in `PROVENANCE.json`. It contains no query solutions or scored candidates. The panel retains its disclosed six-task prior collection overlap; it is exploratory, not an untouched confirmation panel.

Validation receipt: `eval_out/opencode_rlm_helper_model_pair_random15_20260908/PREPARATION_VALIDATION.json`. Both full argument vectors parsed using imports from the frozen bundle in an isolated Python process. The source syntax and file hashes verified. The validator confirmed the same seed, prompt-only queries, sandbox, uncapped task policy, stop-on-training-pass and exactly the expected command differences.

Before dispatch, finish and verify the dual-server admission and owned lifecycle at this budget envelope. Record actual per-model concurrency, KV use, preemptions, helper final-answer delivery and all root/helper tokens. The retired synthetic 8k/nonthinking mixed-server plan is not sufficient admission evidence for this new 32k/thinking helper envelope. Lifecycle code and a passed real canary are still required; the old paired controllers were deliberately omitted because they do not implement this plan.

Reproduction utilities: `scripts/prepare_rlm_helper_model_pair_20260908.py` and `scripts/validate_rlm_helper_model_pair_20260908.py`. These prepare and inspect artifacts only; neither launches GPU inference.
