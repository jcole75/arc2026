# Long-helper admission gate

Status: **prepared and remotely validated; GPU probe not dispatched**.

This separate v2 canary precedes the prepared 27B-root helper-model comparison. It keeps the same dual-server memory plan as the retired mixed-model smoke (27B NVFP4 with 24 GiB KV, 9B BF16 with 8 GiB KV), but requests a thinking-enabled 9B helper with 32768 output tokens and exactly 24000 synthetic prompt characters. The root receives the existing 40000-token-target synthetic prompt and 32768 output allowance. Ports are 8032/8033; both containers have new run-owned names. The retired canary and all frozen ARC runs remain unchanged.

The helper request must finish naturally with final content and usage. The v2 gate rejects reported prompts below 10000 tokens and rejects prompt plus requested output above the helper's 65536-token context limit. This conservative floor rejects obviously incomplete admission evidence; it is not a claim that every 24000-character input tokenizes identically. Request receipts preserve actual token counts and the requested admission total.

The profile schema is retained consistently in validation, ownership labels, status, request, result and error receipts. Container cleanup checks the profile, run and stage labels. The result receipt is written before COMPLETED/FAILED and TERMINAL markers. Regression coverage exercises both profile lifecycles, incorrect prompt usage, context overflow, thinking mismatch, and terminal publication order. **25 tests passed** across the mixed-helper runtime and dashboard tests.

The validated bundle is `/media/jcole75/8T/arc2026-runs/opencode_rlm_long_helper_admission_20260908/bundle_v2`, mirrored to `/lambda/nfs/east-3/arc2026-drm/bundles/opencode_rlm_long_helper_admission_20260908_v2`. Manifest SHA-256: `15558eac93879729d2462c1e9f754d9d9999c89bfd038c9886d2f249b785a6cd`. Plan SHA-256: `74fe66a040201f16da0c5294523b2d2e2ca727abcfeef29631234c29af7cd077`.

Remote `--validate-only` checked both actual source-container image IDs, derived server arguments and read-only model mounts against the frozen identities. It performed zero GPU queries and zero lifecycle actions. Evidence: `eval_out/opencode_rlm_long_helper_admission_20260908/REMOTE_VALIDATION.json`. The initial local preparation failed a source-snapshot mount-field conversion; it was excluded before transfer or dispatch, and its path is recorded separately.

This probe tests one concurrent request per model. Passing it will not prove full concurrency-15 capacity, helper usefulness, capture-proxy routing or public-evaluation score. Those remain separate requirements before the complete helper-model experiment. No queue entry or background controller has been created for this gate.
