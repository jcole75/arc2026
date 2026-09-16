# Primary reconciliation: GPT-6 Pro compaction and Arcgentica source review

Review: [ChatGPT conversation](https://chatgpt.com/c/6aa8b7a4-8d08-83e9-8b41-e49451c9db1a)  
Frozen packet SHA-256: `f75d7022870c6c50614b628d7bd1f427721cea7b69b13724215d7c007a47a9d3`  
Saved response SHA-256: `f83d4588729163f81733bbc9ea50341e28f51c0122ea5b12190770258122d209`  
Displayed model: `6 Pro`; displayed work time: `12m 48s`.

The review was source-first and received no experiment results. It correctly declared that it had not inspected the complete files, native OpenCode compaction implementation, Agentica request adapter, or `_eval` implementation. The findings below are therefore reconciled against the complete pinned local sources before any experiment decision.

## Compaction findings

- **State-layer loss is a valid measurement question, not yet an observed failure.** Conversation, durable files, and live REPL state are distinct. The current pair does not enable the optional native REPL tool or state ledger. Post-run evidence must count compactions, rereads, source rewrites, verifier work, and candidate timing before attributing a throughput difference to summary quality.
- **The static configuration is one-factor, but the sealed effective treatment is broader.** The complete `apply_compaction_thinking_only_policy` changes only the configured compaction agent, and the September 8 synthetic probe observed one initial solver request without an override plus one compactor request with `enable_thinking=false`. That probe did not exercise a native post-compaction root continuation. The final label-free payload audit shows 550 captured requests in default and 1,234 in matched. Default had 76 compactor requests and 245 resumed roots (186 null kwargs, 59 nonthinking). Matched had 105 compactor requests and 923 resumed roots (113 null, 763 nonthinking, 47 thinking). Compactor identities were as intended: default only null and matched only nonthinking. See `opencode_c15_compaction_effective_payload_20260914.json`. The pair therefore measures the combined effect of nonthinking summaries and predominantly nonthinking resumed-root decoding, not summary generation alone.
- **The full-system effect remains empirical.** Lower compactor decoding can be offset by worse summaries, rereads, repairs, later compactions, or shared-server scheduling. The running one-seed pair can screen this; it cannot establish expected performance. Any promotion needs reversed/interleaved paired seeds.
- **Preparation matching is strong but run order remains a real alternative explanation.** The current order is default then matched. Results must retain startup, cutoff, cleanup, model identity, payload identity, and censoring receipts.

## Arcgentica findings

- **Delegation-budget mismatch is confirmed.** The root occupies one of `max_num_agents=2`, leaving one child slot, while the unchanged upstream prompt illustrates two simultaneous children and permits recursive delegation. The frozen six-task pilot should expose whether Qwen actually attempts unavailable calls. Do not rewrite this already-queued pilot.
- **Nominal token limits do not establish efficient work.** The first pilot must record request usage, finish reasons, rounds, child reservations/spawns/completions, tool time, parse failures, and complete `FinalSolution` returns. Do not increase caps before observing the failure distribution.
- **Mandatory connected-component wording is a plausible prompt cost.** It becomes a one-factor follow-up only if traces show unnecessary decomposition work.
- **Fresh serialized-code validation already exists.** `_eval` executes the exact returned `transform_code` in a new subprocess on every training and query input. This substantially answers the REPL-to-source concern. It does not feed training failures back to the agent, and dependency/serialization failures remain measurable outcomes.
- **Only one official candidate is exported.** One root `FinalSolution` is evaluated; a child is advisory. Alternative-candidate retention is justified only if the pilot contains complete executable candidates that were materialized before cutoff and discarded.
- **Cancellation suppression is confirmed.** `_attempt` returns from `finally`, so cancellation or other `BaseException` propagation can be overridden. The queued pilot has an external `systemd-run`/`timeout` process boundary, which limits total occupation, but its internal result semantics remain defective. Preserve the frozen pilot; repair and cancellation-inject a successor before any larger Arcgentica run.
- **Lifecycle accounting is partly protected externally but the bundle receipt is wrong.** The dispatch wrapper enforces a 3,600-second process limit. `run_remote.sh` nevertheless writes `resource_release_unix` before artifact copy and the EXIT cleanup trap, suppresses cleanup errors, and may leave status at `building` on failure. Use the host-owned unit state and verified container/GPU release as authoritative for this pilot.
- **The nonempty-output predicate is confirmed invalid.** `_eval` returns a JSON string for any successfully executed Python value, so `null`, scalar, dictionary, ragged, oversized, or out-of-color-range values can pass the pilot's old counter. Host exact scoring is not inflated because equality with the target remains exact. The local observer now applies a rectangular 1–30 by 1–30 integer-color grid contract; its focused test passes.
- **Attempt persistence is non-atomic and analytics can block it.** Usage aggregation and log parsing precede `attempt_0.json`, which is written directly. After the unchanged pilot, move prediction persistence before optional analytics and write atomically.

## Decision chain

1. **Compaction:** reject the tested combined route and retain default compaction as the baseline. Default returned 19/30 tasks and produced 13/43 correct outputs (10.0 official-equivalent task points; 12.99 outputs/hour), while matched returned 14/30 and produced 9/43 (6.5 points; 8.99 outputs/hour) in essentially the same charged hour. This single exposed pair does not estimate the population effect, but it supplies no reason to spend replication on the losing combined route. A future summary-only mechanism requires a newly frozen route that keeps resumed-root decoding unchanged.
2. **Arcgentica:** run the already-frozen six-task pilot unchanged under the external supervisor. Treat it as compatibility and failure-exposure evidence, not a score comparison.
3. **Before a larger Arcgentica test:** fix cancellation propagation, verified release accounting, canonical output validation, and atomic candidate persistence. Choose at most one prompt/candidate intervention from observed traces.
4. **Results review:** send the sealed compaction and Arcgentica evidence, this reconciliation, negative results, and explicit gaps back to the same GPT-6 Pro conversation for outcome adjudication. No source-review finding is credited as a solver gain.

## Evidence limits

This reconciliation validates source contracts and corrects one dashboard validity metric. It does not establish a score or throughput gain, Arcgentica compatibility, compaction benefit, or four-L4 feasibility. Query labels remain host-only.
