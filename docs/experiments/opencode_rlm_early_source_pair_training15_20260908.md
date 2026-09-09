# Earlier solver delivery: controlled RLM comparison

Status: preparation only; no GPU dispatch or model result. The frozen reference and already queued experiments remain unchanged.

The active-tail audit found models exploring for hours while `solver.py` remained the initial stub. This experiment tests whether asking for a continuously updated executable candidate makes useful predictions available earlier, without reducing reasoning allowances.

Both arms use the same 15 public-training tasks, seed 20260909, concurrency 15, Qwen3.8-27B NVFP4, root context 65,536, configured output 32,768, and existing helper limits. Both capture immutable solver sources and run the same independent sandboxed candidate consumer and training-only selection. Query outputs are excluded from the generation bundle. The only treatment is:

> Keep a runnable version of your current transformation hypothesis in solver.py during exploration, even while some training examples fail. Check and refine it with python3 tests.py, updating solver.py as your hypothesis improves.

There is no first-draft deadline, tool-call ceiling, or shorter reasoning budget. The control has the same capture infrastructure without this addendum. The existing consumer publishes predictions without returning query results or host scores to generation.

Compare official-equivalent top1/top2 versus startup-inclusive wall time, first non-stub and first training-verified source times, completion time, and prompt/completion tokens. Report terminal failures and incomplete accounting separately. Early source publication alone is not success: predictions must retain useful accuracy and improve points per hour.

The draft plan names the all-9B comparison as predecessor, preserving the current queue's priority. Control-first ordering and possible compilation/cache reuse remain limitations. This training panel is an implementation experiment; promotion still requires matched public-eval15 score and runtime plus a separate 15-task confirmation panel.

Plan: `eval_out/opencode_rlm_early_source_pair_training15_20260908/DRAFT_PLAN.json`. Freeze and dispatch require controller tests, a complete dependency manifest, an actual sandbox/consumer smoke, and dashboard registration.
