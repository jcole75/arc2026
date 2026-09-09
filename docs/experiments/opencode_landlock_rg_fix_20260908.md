# Landlock native `glob` backend fix (2026-09-08)

## Finding

The local 9B control's native `glob` calls failed with `ripgrep execution
failed`. The host executable is present and executable at
`/home/jcole75/.local/bin/rg` (ripgrep 14.1.0), but the Landlock child
environment previously used only `PATH=/usr/bin:/bin`. The sandbox also
whitelisted the OpenCode executable without whitelisting the host `rg`
binary. Thus this was a sandbox PATH/read-policy omission, rather than a
missing host dependency or an ARC-model failure.

## Working-source fix

`src/modules/opencode_arc_runner.py` now resolves `rg` before entering the
Landlock sandbox with `resolve_landlock_ripgrep()`. When it is available, the
Landlock launch:

1. adds the resolved executable to the read-only allowlist;
2. prepends its parent directory to the child `PATH`; and
3. records the resolved path in the run result as `landlock_ripgrep_path`.

When no executable can be resolved, the existing `/usr/bin:/bin` fallback is
preserved and the recorded field is `null`. The change is scoped to the
Landlock OpenCode path; it does not install packages or alter any active or
frozen run.

## Evidence

The model-free native probe used the actual OpenCode binary and a loopback
scripted SSE endpoint. It performed native `read`, `glob`, `write`, and `bash`
calls inside the real Landlock sandbox. The glob returned `solver.py`, the
write changed the file to the expected content, and the run exited cleanly:

- Receipt: `eval_out/opencode_landlock_native_glob_20260908/RECEIPT.json`
- Receipt status: `passed`
- Native trace: `read`, `glob`, `write`, `bash`
- Model requests: 5 scripted requests; no GPU, ARC data, or query labels
- OpenCode SHA-256: `c9485f62576606dbde6404647405df2401fada964b7f669f799dc125dbbeff99`
- `rg` SHA-256: `be2fbcdd985161603bfa268c7647eec670b9e94374f0e972da708d7de670a8fb`
- Working-source SHA-256 at validation: `d1666ff21206f450948e2a4176f692e2dfbfc4df6911d8aae6f74608d8de8722`
- Probe-script SHA-256: `3683380ee7d93332846d7874d9ec45e4cfced93724a8a1b59ed55fd62156b192`

Focused regression tests passed:

```text
PYTHONPATH=. pytest -q src/tests/test_opencode_arc_runner.py \
  -k 'landlock_agent_uses_workspace_local_temp_directory or landlock_agent_exposes_resolved_ripgrep_to_native_children'
2 passed, 49 deselected
```

The standalone probe also passes `ruff check`.

## Applying it to a new frozen run

Include the updated `src/modules/opencode_arc_runner.py` in the new bundle,
run the native probe (or an equivalent actual OpenCode Landlock canary) before
freezing the bundle, and require a receipt with a non-null
`landlock_ripgrep_path` plus a successful native `glob` event. Bind the source
hash and probe receipt hash in the new bundle manifest. Existing frozen runs
must remain unchanged; this evidence does not retroactively repair or rescore
them.
