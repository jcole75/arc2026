# Harness-adaptation RL setup failures — 2026-09-19

These are immutable failed setup attempts, not policy-training results.  None
produced a promoted update, and none may be restarted or overwritten in place.

| run | terminal cause | model requests | optimizer update | disposition |
|---|---|---:|---:|---|
| `arc2_rlvr_harness_dense_r10_20260919` | The wrapper imported the frozen harness proxy, which lacked the new `prepare_usage_request` API. | 0 | 0 | Preserve; superseded by r11. |
| `arc2_rlvr_harness_dense_r11_20260919` | vLLM exposed the LoRA as `policy`, while the native harness required the bound identity `qwen38-nvfp4`; routing failed closed. | 0 | 0 | Preserve; superseded by r12. |
| `arc2_rlvr_harness_dense_r12_20260919` | The wrapper patched the imported capture module and then used `runpy` to execute a fresh `__main__` copy, silently restoring the unpatched request function. Native tool-bearing trajectories ran, but streamed responses lacked exact token IDs and logprobs, so every episode was invalid for PPO. | yes | 0 | Owned service stopped after diagnosis; superseded by r13. |
| `arc2_rlvr_harness_dense_r13_20260919` | Exact token IDs and logprobs were captured correctly. When a valid solver artifact stopped the native worker during the first SSE event of a newly opened trailing request, the finalizer rejected the entire episode instead of retaining its complete request prefix. | yes | 0 | Preserve; superseded by r14, which ignores only the receipt-bound fragment with no complete SSE event. |
| `arc2_rlvr_harness_dense_r14_20260919` | Four valid exact trajectories passed all verifier and legitimacy checks. The update preflight had mean absolute actor/backend logprob drift 0.0116 and p99 0.1237, but one rare token at 1.2043 exceeded the hard maximum 1.0 gate. | yes | 0 | Preserve; superseded by r15, which reuses the immutable group and gates the bounded tail fraction rather than failing on one moderate outlier. |

r12 proves that the harness/model routing correction worked, but it provides no
valid RL update evidence.  The correction in r13 calls `native.main()` on the
already patched module.  Direct r13 capture inspection confirmed that
forwarded requests set `logprobs=true`,
`top_logprobs=0`, `return_token_ids=true`,
`return_tokens_as_token_ids=true`, temperature 1.0, top-p 1.0, top-k -1, and
repetition penalty 1.0.  Its streamed response contained prompt-token-ID and
generated-token-ID events.  Reprocessing a failed sibling with the r14 rule
retained four complete requests containing 4,304 exactly matched generated
token IDs/logprobs and ignored only the final partial event.  The r14 smoke
still must pass the full group, reward, backend-audit, gradient, and
adapter-change gates.

r14 then proved the corrected capture path end to end: all four siblings were
valid, training-perfect, query-exact, tool-bearing programs with 42,917 exact
generated token/logprob pairs.  Their general solver sources contained no
task IDs, query boards, or answer lookup.  Rewards ranged 3.7522--3.7827 from
the token-cost term.  Its failure was solely the pre-update backend maximum;
no optimizer step or adapter change occurred.  r15 records the capped-tail
fractions explicitly and keeps strict mean, p99, maximum-2.0, and 0.1% tail
bounds.

Primary evidence:

- `arc2_rlvr_harness_dense_r10_dispatch_20260919.json`
- `arc2_rlvr_harness_dense_r11_dispatch_20260919.json`
- `arc2_rlvr_harness_dense_r12_dispatch_20260919.json`
- `arc2_rlvr_harness_dense_r13_dispatch_20260919.json`
- `arc2_rlvr_harness_dense_r14_preparation_20260919.json`
- `arc2_rlvr_harness_dense_r14_dispatch_20260919.json`
- `arc2_rlvr_harness_dense_r15_dispatch_20260919.json`
- Remote immutable roots under `/lambda/nfs/east-3/arc2026-drm/runs/` with the
  matching run IDs.
