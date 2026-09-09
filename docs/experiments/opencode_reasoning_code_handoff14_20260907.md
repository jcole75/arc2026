# OpenCode reasoning-to-code handoff, 14-task diagnostic

This run tested a separate no-thinking code pass after the completed
`repair_think4k` response. Each request received the original failed program,
training-only verifier feedback, the prior model's `reasoning` field, the prior
visible response/draft, and the same training pairs plus query inputs used by
the frozen cohort. The code pass used the same frozen task/view/seed, Qwen3.8
27B NVFP4 base server, v50 runtime, `temperature=1.0`, `top_p=0.95`, `top_k=20`,
and `max_tokens=8192` with `enable_thinking=false`.

The cohort and launcher were prepared and tested before launch:

- CPU smoke through the real v50 capture proxy and bwrap verifier passed 1/1.
- The smoke started from empty capture/results roots and recorded one request
  with `max_tokens=8192`, `thinking_token_budget=0`, and no query execution.
- The remote run used concurrency 14, a 900-second wall budget beginning before
  server startup, and the warm vLLM cache from the completed retry2 diagnostic.
- No query outputs or labels were present or executed. The query inputs were
  visible by protocol design.

## Result

All 14 handoff requests completed within budget, returned extractable Python,
and passed the delivery parser. None passed the training verifier:

| arm | tasks | extractable code | training-perfect | prompt tokens | completion tokens | total tokens | mean seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| prior `repair_think4k` | 14 | 10 | 0 | 67,677 | 83,365 | 151,042 | 101.84 |
| code handoff | 14 | 14 | 0 | 151,076 | 29,301 | 180,377 | 38.60 |

The handoff repaired the prior delivery failure on the four malformed source
responses: `5961cc34`, `8b9c3697`, `a25697e4`, and `a47bf94d` all produced
extractable code in the handoff. The other ten source responses already had
extractable code but failed training semantically. The handoff did not convert
any of those fourteen attempts into a training-perfect program.

The incremental handoff cost was 151,076 prompt tokens plus 29,301 completion
tokens, or 180,377 total tokens. Including the inherited first-pass cost gives
331,419 tokens across the two requests per task. The shorter handoff elapsed
time is descriptive of this run; it is not an isolated throughput benchmark
because the comparison runs used shared batched servers and different prompt
work.

## Provenance

- Bundle: `/home/jcole75/arc2026/eval_out/opencode_reasoning_code_handoff14_20260907`
- Archived run: `/media/jcole75/8T/arc2026-runs/opencode_reasoning_code_handoff14_20260907`
- Records SHA256: `e7394d5fc5adc7919fb263f7e3dd8732e8332465529b63196306483e99183c52`
- Remote run: `/lambda/nfs/east-3/arc2026-drm/runs/opencode_reasoning_code_handoff14_20260907`
- Archive receipt: `ARCHIVE_RECEIPT.json` with terminal marker `COMPLETED`
- Server startup: 93.2397 seconds with the prior warm cache; generation exit and
  cleanup exit were both zero.

This is a training-fold diagnostic only. It supplies no public ARC score and
does not justify an official-evaluation claim. The result supports retaining a
separate code-delivery pass only if its extra prompt cost is acceptable; this
particular handoff needs a better correction mechanism before promotion.
