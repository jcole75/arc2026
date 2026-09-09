# Fixed-failure replay malformed-output audit (2026-09-07)

This report audits the malformed responses from the valid retry2 of the fixed-failure replay. It does not open any query labels or claim query accuracy.

## Evidence and scope

- Valid archived run: `/media/jcole75/8T/arc2026-runs/opencode_failure_replay14_20260907_retry2`
- Remote run root: `/lambda/nfs/east-3/arc2026-drm/runs/opencode_failure_replay14_20260907_retry2`
- Records: `run/results/records.json`, SHA256 `45fa6ba5bf71fbda567d5ee1dc026101b31bb098ddd2c0ce4fa19f69bf558a1c`
- Terminal receipt: `ARCHIVE_RECEIPT.json` reports `COMPLETED`; 42/42 jobs completed, 14 tasks × 3 arms.
- `cohort.json` contains 14 query inputs with test rows shaped as `{"input": ...}`. Those query inputs are visible in the model prompts by design. They were not executed: every record and the aggregate settings report `query_inputs_executed=false`, `query_outputs_available=false`, and the runner invokes the host verifier with `test_inputs=[]`. No query output or label was deployed.

The retry2 server started after two preserved setup attempts had already populated the vLLM compile cache. Its startup marker is 93.6 seconds, so that number is warm-after-abort evidence rather than a cold-start benchmark. The first root was stopped during cold loading; retry1 reached a ready server but stopped when the frozen proxy rejected a launcher-precreated capture directory. Neither produced model-quality records.

## Malformed-response taxonomy

The runner records `ValueError: response contains no complete Python transform` when the final assistant `content` does not contain a complete extractable function. Character counts below are diagnostic only; they are not token counts.

| Arm / task | Stage finish | Completion / prompt tokens | Content / reasoning chars | Finding |
|---|---:|---:|---:|---|
| `repair_think4k` / `88e364bc` | `stop` | 8127 / 4604 | 7119 / 7383 | Analysis stopped without a final function or code fence. This is not a hard length cutoff. |
| `repair_think4k` / `a47bf94d` | `length` | 8192 / 5238 | 7165 / 7767 | Hit the global completion ceiling while still analyzing; no complete function. |
| `repair_think4k` / `8b9c3697` | `length` | 8192 / 4081 | 8867 / 7220 | Hit the ceiling; no complete function in final content. |
| `repair_think4k` / `13e47133` | `length` | 8192 / 3855 | 9994 / 8077 | Hit the ceiling during analysis; no complete function. |
| `repair_think4k` / `a395ee82` | `length` | 8192 / 4879 | 10801 / 7655 | Hit the ceiling during analysis; no complete function. |
| `repair_think4k` / `2c181942` | `length` | 8192 / 3252 | 10742 / 8387 | Hit the ceiling during analysis; no complete function. |
| `repair_think4k` / `aa4ec2a5` | `length` | 8192 / 5205 | 7581 / 8960 | Hit the ceiling; quoted code-like examples were present, but no complete function. |
| `repair_nothink` / `aa4ec2a5` | `length` | 8192 / 5165 | 14172 / 0 | Hit the ceiling after extended analysis and example quoting; 34 fences but no complete `transform`. |
| `fresh` / `88e364bc` (`code_seed`) | `length` | 8192 / 2513 | 19567 / 0 | Began `def transform`, then ended mid-comment. The extracted body is syntactically incomplete. |

The fresh arm's preceding `pseudocode_prepass` stopped at 8429 completion tokens and produced a pseudocode proposal; the malformed result came from its following code stage. It should not be counted as a second fresh malformed job.

At the job level, malformed rates were 7/14 (50%) for `repair_think4k`, 1/14 (7.1%) for `repair_nothink`, and 1/14 (7.1%) for `fresh`. The malformed jobs consumed 88,393, 13,357, and 21,386 total prompt-plus-completion tokens respectively.

## Budget and parser interpretation

The repair calls sent `thinking_token_budget=4096`, the compatible `reasoning_budget` fields, `enable_thinking=true`, and `max_tokens=8192`. The archived usage reports only aggregate `completion_tokens`; vLLM did not provide a separate reasoning-token count. Therefore the receipt cannot prove whether the provider used exactly 4096 reasoning tokens, but it does show that six of seven thinking repairs reached the explicit 8192 completion ceiling. There is no evidence that the hard ceiling was ignored.

The one thinking response with `finish_reason=stop` ended below the ceiling without emitting a final function. The other six thinking responses, the no-thinking malformed repair, and the fresh code stage all returned `finish_reason=length` at exactly 8192 completion tokens. The parser did not discard a valid complete program: the thinking responses contain no complete final function in `content`, the no-thinking response contains no `def transform`, and the fresh response's function begins but is truncated and fails Python parsing. The parser intentionally does not treat hidden `reasoning` text as executable final code.

This means candidate-quality comparison is limited by delivery/truncation. The 7/14 thinking-repair rate cannot be interpreted as evidence that 4K reasoning is intrinsically worse until the total output budget leaves room for both reasoning and a complete function.

## Smallest next experiment

Keep the same 14-task cohort, prompts, seed mapping, model server, verifier, and label-safe protocol, but run a matched `repair_think4k` control with `max_tokens` at least 12,288 (4,096 reasoning allowance plus room for an 8,192-token final response). Report `finish_reason`, aggregate usage, complete-function rate, training-verification rate, and wall time before comparing candidate quality. A CPU/fake-endpoint smoke should first confirm that the new setting preserves the same capture and verification contract. Do not promote this replay to an evaluation score; the cohort was selected from prior training failures.
