# OpenCode PRoot RLM bridge

The harness now has an explicit `--proot-rlm-bridge` mode for runtimes where
Landlock TCP rules are unavailable. It reuses the host-owned `LocalModelRelay`
and the existing loopback TCP bridge. The child sees the relay through the
temporary `opencode.json` and `rlm_config.json` projections, while the host
relay and its helper budget remain outside the PRoot workspace.

The option is deliberately narrow. The caller must use the PRoot sandbox,
`--rlm-training-context`, `--single-code-only`, `--prompt-only-test-inputs`,
and `--proot-allow-bash`. `--proot-native-tools-verified` remains optional;
without it the existing PRoot hardening denies native read and the prompt
directs the agent to use the permitted Bash path. Landlock and PRoot bridge
options cannot be combined. The bridge does not relax Landlock checks or turn
PRoot into a network namespace: it relies on the existing hardened minimal
root and the outer offline loopback policy.

Permission hardening runs before the temporary relay projection is written.
The workspace remains mounted at guest `/workspace`, and the relay projection
is restored after the child exits. A changed or replaced projected file is
recorded by the existing configuration audit and fails closed.

Validation on 2026-09-09:

- `PYTHONPATH=. pytest -q scripts/test_landlock_rlm_relay_20260908.py -k proot_bridge` — 2 PRoot tests passed.
- `PYTHONPATH=. pytest -q src/tests/test_opencode_arc_runner.py tests/test_arc_rlm_relay.py tests/test_rlm_helper_endpoint_config.py tests/test_opencode_proot_native_tools_policy.py` — 109 passed, 1 skipped.
- `python3 -m py_compile` passed for the runner, fallback, evaluator, and focused relay tests.
- The focused CPU transport test also sent one root and one helper request
  through the bridge. A separate real PRoot/nobody integration using a fake
  provider verified root transport, Bash read/write behavior under the current
  hardening, and restoration of both configuration files; it did not invoke the
  helper route or run an ARC model task.
