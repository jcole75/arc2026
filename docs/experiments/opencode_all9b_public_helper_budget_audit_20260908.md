# All-9B public helper budget audit and matched helper-model plan

This is a read-only, label-safe audit as of 2026-09-08T19:56:36Z. I did not read query inputs, query outputs, or query labels for this audit, and I did not modify the frozen all-9B bundle or any queue.

## What is frozen

The all-9B public random15 arm is prepared but has not run ARC inference. Its dispatch receipt is `queued`, with `started_unix: null`:

- Runtime bundle: `/home/jcole75/arc2026/eval_out/opencode_rlm_all9b_random15_20260908/bundle_efficiency_priority`
- `PLAN.json` SHA-256: `0a91d914f6183f7f6c5994cf53fbee797d8876f84a00eb71355464b50fee26c0`
- `COMMANDS.json` SHA-256: `ee41fb31ece171fbd07eb98c3c6283ef931a9a2265b5aadd44386603afe03059`
- `SHA256SUMS` SHA-256: `dbbc90ef3b6ffeeb0a20e46adefd276ad8d7c814054df36db8bd96a38da02ec0`

The frozen configuration is Qwen3.5-9B BF16 (`qwen35-9b`), text-only, concurrency 15, root context 65,536, root output limit 32,768, and server admission 131,072. The helper is the same configured endpoint/model identity because this older runtime has no separate helper endpoint or helper model option. It allows two sequential helper calls per task, each with `max_tokens=8192` and an absolute 90-second helper deadline. The root has no task or run deadline, but that does not remove the helper deadline.

The relevant frozen source hashes are:

| Component | SHA-256 |
| --- | --- |
| `scripts/arc_rlm_support.py` | `fc5bf8cf56bd5ebf73dc5e3a1a649c9ca9f6c04e54c3c8c9fe14b9923f607c27` |
| `scripts/arc_training_repl.py` | `e85101a07a8f050ec384a6fe4e86acd670ac8517899e0c52f12774b63b803b5e` |
| `scripts/capture_openai_http_traffic.py` | `7410514ff59a068ac457978eb5311bba0fcf379235f1bfc78fe76a9cedd7080a` |
| `src/modules/opencode_arc_runner.py` | `3cbaec8878c95862880e7ea815f7f533fa2386e4b91e4c3a79dc53085085e03a` |

The old REPL adds more timing layers: a cell with `llm_query` has a 100-second alarm, the client waits 110 seconds, and the server has a 1,200-second idle setting when a task deadline exists. The installed OpenCode native Bash tool defaults to 120,000 ms when a call omits an explicit timeout. The frozen capture proxy reads upstream data with `read(64 * 1024)`, unlike the newer `read1` path in the current workspace. These are separate from the 90-second helper cap.

## What the 9B delivery evidence says

The closest matched delivery evidence is training-only local Qwen3.5-9B Q4, so it is a transport and answer-delivery diagnostic rather than BF16 GH200 or ARC score evidence.

The corrected 90-second, 8,192-token run (`/home/jcole75/8T/arc2026-runs/opencode_local9b_helper_delivery_20260908/VERIFIED_RESULT.json`, result SHA `1ad435195975b3ea2dced832899e33c19cd1b765343ed9edfe206cfe47de0c00`) delivered a complete final answer for only 1 of 3 training tasks. The other two ended at approximately 90 seconds with reasoning but no final content. This matches the configured wall censoring.

The later local token-budget diagnostic kept the helper wall uncapped and used the same three training tasks, but exercised the REPL/relay directly rather than a model-driven native Bash tool. Its verified result is `/media/jcole75/8T/arc2026-runs/opencode_local9b_helper_token_budget_20260908/ROOT_VERIFIED_RESULT.json` (result SHA `1e091e3da4ff877473492cece72feb85616a2ac8c51df12160c3281be50e6a14`):

| Helper cap | Complete final answers | Wave wall | Generated tokens |
| --- | ---: | ---: | ---: |
| 8,192, no helper wall | 2/3 | 139.5 s | 22,229 |
| 32,768, no helper wall | 3/3 | 221.7 s | 27,777 |

The hard task used all 8,192 tokens with `finish_reason=length` and no final content in the smaller-cap wave; at 32,768 it returned a final answer after 16,611 completion tokens and 216.5 seconds. Training-only checks found usable hypotheses, but they did not score ARC queries. This is strong evidence that an 8,192 cap can consume the whole response in reasoning, while it does not establish that a larger cap improves public solves.

The separate synthetic native-Bash audit found that a 125-second helper is cut off by the native 120-second default, while an explicit or host-owned 300,000 ms default passes in about 132.6 seconds. That audit used no model weights, ARC inputs, labels, or GPU. For the frozen all-9B arm, the fixed 90-second helper cap normally fits below the old 100/110/120-second REPL/Bash layers; it should therefore be interpreted as intentionally wall-censored at 90 seconds. A future uncapped or 32,768-token arm must raise the native Bash budget as well.

Consequently, a future public result from the frozen all-9B arm would be a combined system result: 9B root model, BF16/GH200 serving, old proxy, and an 8,192-token/90-second helper policy. It would not isolate model size. A low score could reflect helper final-answer starvation as well as the root model, and no ARC score exists yet because the arm has not started.

## Minimal matched 27B-root helper27/helper9 comparison

The prepared follow-up is:

- Bundle: `/media/jcole75/8T/arc2026-runs/opencode_rlm_helper_model_pair_random15_20260908/bundle`
- Plan SHA-256: `f47a2d53d9ccaafd9683f0d889c6e5849e5d83c46b0a6a66d703b381e9ce04be`
- Command SHA-256: `e9bc2c9a56fc2723ca47fd924af1108f917d1bee65cee582d67fdab9f0537218`
- Manifest SHA-256: `56c7f839c753e938b08d5ffbc37b97b8f9f47f08fdc7d248cd3be8b2d48f9988`
- Preparation validation: `/home/jcole75/arc2026/eval_out/opencode_rlm_helper_model_pair_random15_20260908/PREPARATION_VALIDATION.json`

Both arms keep the Qwen3.8-27B root, random15 panel, c15, seed 20260910, root context 65,536, root output 32,768, default root compaction, two helper calls, no task/run deadline, helper cap 32,768, no helper wall deadline, and native Bash default 300,000 ms. The sole planned factor is the helper endpoint/model identity:

- `helper27`: Qwen3.8-27B at the root-model helper endpoint.
- `helper9`: Qwen3.5-9B at a separate helper endpoint.

The plan explicitly requires both model servers to be resident in each arm, sequential fresh run-owned server lifecycles, startup/preflight charges in each arm, an empty-GPU gate, and KV-pressure/request-concurrency telemetry. Preparation parsed both frozen command lines and found only output directories, helper endpoint, and helper model ID differing. It is still `prepared_not_dispatched`; the validation receipt reports `lifecycle_verified: false` and `gpu_action: false`.

Before admitting ARC tasks, the controller should complete these gates:

1. Verify that the root and helper capture proxies are distinct and that captured request model IDs match the intended root/helper pair. The plan’s client root context of 65,536 is not proof that a serving process can admit a long prompt plus a 32,768-token response.
2. Run a label-free, tokenized admission canary for each root and helper endpoint. Require `prompt_tokens + 32768 <= max_model_len`, a natural nonempty completion, correct model identity, usage, and a terminal stream. Record actual `max_model_len`, KV pressure, queueing, and preemption events.
3. Use the same 32,768 cap, no helper wall deadline, 300-second native Bash budget, REPL/relay transport idle ceiling, two-call allowance, and prompt construction in both arms. Explicit per-tool timeouts must be rejected or recorded because they can silently reintroduce a shorter cap.
4. Run a small training-only delivery canary through the full native OpenCode/Bash/REPL path before the random15 panel. Only after both arms pass should the public panel run and be scored host-side after terminal completion.
5. Compare helper final-content delivery, finish reason, first-final-content time, prompt/completion usage, helper wall time, root task time, and training-only verification. For the public panel, score only host-side immutable terminal records; never route labels or prior public answers back to either model.

The prepared pair is the correct direction for answering whether a stronger 27B root benefits from a 27B helper versus a faster 9B helper. It should not be compared as a pure continuation of the frozen all-9B public arm: the root model, precision, serving profile, helper plumbing, native timeout, and proxy version differ. The random15 panel also records six IDs with prior training-collection overlap and is marked `historically_untouched: false`, so it is a reproducible deployment comparison rather than a claim of an untouched benchmark.
