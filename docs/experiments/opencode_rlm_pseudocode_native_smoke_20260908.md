# Native RLM pseudocode-to-code routing smoke

Status: passed on the local workstation, using OpenCode 1.18.21 and the isolated
Bubblewrap runtime. This is a CPU test with scripted loopback model responses,
not a Qwen inference result, ARC score, or four-L4 runtime validation.

The full path exercised was:

1. The native teacher inspects supplied training data in the persistent REPL.
2. A native REPL call invokes the bounded helper through the host model relay.
3. The teacher writes pseudocode.txt and finishes normally. The adapter checks
   stage completion, trace policy and protected fixtures before accepting it.
4. The host freezes the resulting pseudocode and its real teacher provenance.
5. Two separately configured native coder endpoints consume the same handoff.
   Each reads the seeded source, writes the controlled reversal program, and
   runs the unchanged supplied-training verifier using actual OpenCode tools.
6. The host applies the code to the synthetic query; that result is never fed
   back into the teacher or coders.

The teacher made four root requests and one helper request, all routed to its
own model endpoint. Each coder made four requests to its own endpoint. Both
coder prompts were identical, all read/write/bash calls completed, both native
training verifiers passed, and both host predictions matched the synthetic
row-reversal transformation. No GPU model was loaded. The teacher used external
training context: its executable workspace contained training pairs only, and
query inputs were visible only in its message.

The native teacher receives no root deadline. This scripted CPU test has an
outer 120-second watchdog and 60-second coder plumbing guards solely to catch
a broken test process. They are not candidate benchmark settings. Production
comparison policy remains uncapped at the root, with matched context/output,
helper limits, seed, concurrency and startup measurement.

Evidence:

- Full smoke: `eval_out/opencode_rlm_pseudocode_native_smoke_20260908/crossmodel-v1/RECEIPT.json`
  SHA256 `f24260f2c5ea4af6d5ee463449b5b5aac1ab6f833c3e0107cf807739e4b961c5`.
- Shared handoff SHA256:
  `7db789e5dccc5c393fdf2e08f35b1219f7d7cddcf594a67fbf090ce51f295a9e`.
- Native OpenCode binary SHA256:
  `c9485f62576606dbde6404647405df2401fada964b7f669f799dc125dbbeff99`.
- Nine source files are preserved under `source_snapshot/`, with
  `CODE_SHA256.json`, alongside exact HTTP request bodies, native stage records,
  helper/REPL journals, fixtures and the frozen handoff.
- The preceding coder-only smoke is separately preserved at `coder-v2`, with
  receipt SHA256 `45b774bb2fc091856de192b724e87e8fd6f6fe930c1df9e66c3a5cbab0281086`.

Reproduce with a fresh output directory:

```bash
python3 scripts/smoke_rlm_pseudocode_crossmodel_native.py \
  --root /absolute/path/to/a/new-smoke-directory \
  --opencode-bin /home/jcole75/.local/bin/opencode \
  --bwrap-bin /usr/bin/bwrap
```

The remaining work is the measured GPU experiment controller, automatic teacher
freeze across the fixed training15 panel, and separate coder arms with actual
Qwen endpoints. The primary coders use the ordinary native code stage; the RLM
teacher/helper behavior is shared. The comparison changes the coder system
(Qwen3.8-27B NVFP4 versus Qwen3.5-9B BF16), not model size alone. These plumbing
results do not select an arm or satisfy either public-evaluation promotion gate.

## Current teacher adapter rerun

After the teacher deliverable reminder and failure-path regressions, the exact current adapter passed another native synthetic teacher/helper/two-coder smoke. Evidence is preserved at `eval_out/opencode_rlm_pseudocode_native_smoke_20260908/crossmodel-current-teacher-v2/`, including `RECEIPT.json`, `PRESERVATION.json`, and the teacher source snapshot. Teacher adapter SHA256: `b617e084c763eb12da14c816200efb66957d3e3475f271684f627ce7bcb98fbd`. The shared handoff SHA256 is `374ad3310171f5b735f38b6415601dd1044f71f1d702bdffa5ca0edfdceb1236`. This rerun again used scripted CPU endpoints and makes no model performance claim.

## Concurrent panel smoke

The panel smoke at `eval_out/opencode_rlm_pseudocode_native_smoke_20260908/panel-native-v1/RECEIPT.json` passed with two simultaneous native teacher tasks, ten HTTP requests, two delivered helper answers, clean fixtures, and one frozen two-task handoff (`90312752a55340df4ac788f96c3fd8a4953bdf0eb25cdc5c45ad93a613356d22`). Their measured task intervals overlapped by 3.30 seconds. Final task, handoff, and panel clocks are ordered, and the frozen teacher records hash re-verifies. The source snapshot and exact requests are retained. This test uses scripted CPU responses and an outer 120-second test watchdog; it does not measure Qwen throughput.
