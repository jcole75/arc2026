# 9B L4 context admission failure

The first all-9B training15 pilot is a context-limited diagnostic, not a clean
estimate of model accuracy. A read-only audit of its captured HTTP result files
found **13 HTTP 400 responses and 706 HTTP 200 responses** at the observation
timestamp in the companion JSON receipt. No query solutions or prompt content
were loaded for this audit.

Every captured 400 reports that the server's 65,536-token context limit cannot
admit the request's 32,000-token output allowance together with its input. The
error reports **at least 33,537 input tokens**; that is an admission lower bound,
not a measurement of the complete prompt. Requests contain between 17 and 70
messages. Their request hashes and exact error bodies are retained in
`opencode_rlm_9b_context_admission_audit_20260908.json`.

The client was configured with a 65,536-token context and 32,768-token output
limit, with 32,000 output tokens observed on the wire. Matching the server's
maximum context to the client's nominal context did not provide enough headroom
for actual requests. Provider rejection and subsequent emergency compaction
occurred during this run. Separate trajectory inspection found unfinished or
invalid solver files in several terminal failures, including a claim of
verification that disagreed with the saved stub. The HTTP evidence alone does
not establish which individual failed task was caused by which rejected request.

Preserve all completed records, intermediate predictions, raw native sessions,
and request captures. Do not replace historical scores with zeros or delete the
failed attempts. Label the old run as a diagnostic with this runtime defect and
record its deliberate stop separately from a crash or natural completion.

The authorized replacement raises server admission to **131,072 tokens** while
preserving the root context, output allowance, model, TP2, MTP1, KV reservation,
concurrency 15, panel, seed, and stopping policy. Installing the missing ripgrep
dependency also repairs native glob; thus the replacement is a repaired-runtime
comparison, not an isolated context-only ablation. Neither change is applied to
the frozen GH200 references or the live four-L4 original control.

Before dispatch, require an actual synthetic request whose tokenized prompt plus
the original 32,000-token output allowance exceeds 65,536, verify admission and
first streamed output, then cancel it. Also verify native glob with the real
OpenCode executable. Use a new run ID and fresh artifact directory. Increased
admission is not evidence that peak-length concurrency fits in the KV cache;
record request waiting, preemption, failures, and actual throughput during the
replacement. This training15 panel cannot satisfy public-evaluation promotion.

## Replacement dispatch verified

The replacement `opencode_rlm_qwen35_9b_training15_l4_context131072_20260908`
dispatched at Unix time 1788855605.195095. Root independently verified live
controller 44873, proxy 44875, consumer 44876, generation 44877, and model server
42762. The server reported 15 running requests and zero waiting; the fresh
capture directory contained 15 requests. Generation tokens increased beyond
the synthetic-canary total. This is actual inference, not merely a staged plan.

The final bundle manifest SHA256 is
`29556d763b55f273f49854985aa5c454eb7606e9863bb5e59ae32e17b6f1e00a`.
All 28 bound files verified locally; the owner reported the same remote manifest.
Root independently compared the old and new plans: solver arguments, seed,
challenge hash, task IDs, root context/output, concurrency, and helper policy
are unchanged. The repaired bundle also includes the independently tested
incremental SSE proxy. No frozen reference bundle was modified.

The long-input canary admitted 40,001 input tokens plus 32,000 output tokens,
returned nonempty content, and drained to zero requests after stream closure.
Native read/glob/write/bash was checked with PRoot; the generation pilot itself
continues to use its previously admitted Landlock RLM bridge. Preserve that
canary-backend distinction.

The receipt includes 184.48 seconds of server startup and 891.20 seconds of
post-readiness canary/setup time before generation. Do not hide this engineering
gap or use it as a representative automated startup benchmark. The dashboard
should report generation and startup-inclusive wall time separately.
