# Native OpenCode Bash timeout audit — 2026-09-08

This audit checked whether the longer RLM helper path can return through actual OpenCode, the Landlock sandbox, the persistent REPL, and the host relay. It used configuration, tool trace, and timing metadata only. No ARC query rows or labels were read for this audit. A prior debug print had accidentally exposed a truncated candidate payload; that is retained as provenance, but it was not used here or for intervention.

## Findings

The installed `/home/jcole75/.opencode/bin/opencode` is OpenCode 1.18.21 (SHA-256 `c9485f62576606dbde6404647405df2401fada964b7f669f799dc125dbbeff99`). Its native Bash tool defaults to **120,000 ms** when no host override is supplied. The active schema exposes an optional positive numeric timeout and the execution body rejects only negative values; no upper bound is established from the active executable path. The environment override is `OPENCODE_EXPERIMENTAL_BASH_DEFAULT_TIMEOUT_MS`.

The four helper calls in the frozen public RLM records were found by metadata-only matching of Bash tool commands. Their explicit timeouts were 120,000, 110,000, 180,000, and 120,000 ms, all with completed tool trace status. The frozen helper itself was capped at 90 seconds and 8,192 output tokens, so those calls fit inside their Bash budgets. This does not establish their quality, but it means the frozen run cannot be diagnosed as a helper exceeding the native Bash timeout.

The current opt-in helper settings allow `helper_wall_seconds: null` and up to 32,768 helper tokens. With `deadline_unix: null`, the working REPL has no fixed cell alarm; the relay still applies an 1,800-second per-request transport idle safety ceiling. The outer `run_opencode_agent` timeout remains a separate guard.

## Native delayed-helper evidence

A synthetic loopback helper was delayed by 125 seconds. It used no model weights, ARC query inputs, labels, or GPU requests.

- The default run was terminated by native Bash at 120,000 ms. The helper endpoint received the request, but the REPL never returned the helper answer; the overall OpenCode process still exited 0, so the receipt requires the protocol checks rather than trusting process exit.
- Setting the parent process environment to 300,000 ms did not change that result because the Landlock child environment is cleared.
- An explicit Bash tool argument `timeout: 300000` passed in 132.58 seconds.
- The current host-owned `bash_default_timeout_ms=300000` opt-in passed with no explicit model timeout in 132.59 seconds. The receipt confirms the helper answer was consumed, host budget incremented once, direct upstream sockets denied, temporary relay configs restored, and all children drained.
- A fast synthetic canary with explicit `timeout: 600001` also passed, confirming that no fixed hard ceiling should be claimed.

Receipts and temporary canary scripts are preserved under [`eval_out/opencode_rlm_helper_bash_timeout_audit_20260908`](/home/jcole75/arc2026/eval_out/opencode_rlm_helper_bash_timeout_audit_20260908) and the 8T archive at `/media/jcole75/8T/arc2026-runs/opencode_rlm_helper_bash_timeout_audit_20260908`.

## Future arm contract

Use the host-owned 300,000 ms Bash default or emit an explicit 300,000 ms Bash timeout. Keep `helper_wall_seconds: null`, `helper_max_tokens: 32768`, and `deadline_unix: null` only when the outer stage/supervisor guard is separately recorded and long enough. Keep the delayed-helper canary as a preflight gate. Use 300,000 ms as the controlled default. No native upper bound is claimed; the executable accepted 600,001 ms in the fast synthetic probe, so longer calls still need a separately bounded supervisor.

The canary proves timeout and transport compatibility only. It does not prove ARC solve quality or a public score.
