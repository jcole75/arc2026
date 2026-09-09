# Vast L4 OpenCode PRoot v5.3.0 admission and native-tool fix

This is an isolated runtime repair record for Vast instance `50208893` (two
NVIDIA L4 GPUs). It is not an ARC score and it does not admit a public
evaluation run by itself. The model server was left running throughout the
checks.

## Root cause

The earlier L4 evaluator used the distro PRoot `5.1.0`. On this host, the
directory bind mounted at `/workspace` could be opened by ordinary Python and
shell file operations, but the `statx` path returned `ENOENT` for existing
files. Bun/OpenCode's native `read` and `edit` tools use that metadata path and
therefore reported existing workspace files as missing. The accepted v6
training-only run is preserved separately as evidence of this limitation; its
host-side training verifier eventually passed after the model wrote a solver,
but its initial native reads were not reliable.

Upstream PRoot `5.3.0` lists `statx` support in its release changes:
<https://sourceforge.net/projects/proot.mirror/files/v5.3.0/>. The static
x86-64 binary used here was downloaded from the project mirror and recorded as
SHA-256
`d1eb20cb201e6df08d707023efb000623ff7c10d6574839d7bb42d0adba6b4da`.

## Native OpenCode smoke

The model-free smoke used the actual OpenCode `1.18.21` binary and the new
PRoot. A loopback fake OpenAI-compatible SSE server drove the exact sequence
`read -> edit -> bash`; the bash command ran only a synthetic training
verifier. No real model, ARC query answer, or GPU was used for this check.

Receipt:

`/media/jcole75/8T/arc2026-runs/vast_l4_replacement_27b_tp2_visual_20260907/opencode_prroot_smoke_20260908/proot_v530_native_tools/proot-v530-native-tools-probe-20260908.json`

All of the following were true in that receipt: native read completed, native
edit completed, the source changed, bash completed, and the training verifier
printed `TRAINING_VERIFIER_OK`. Elapsed time was 6.568 seconds. The probe used
a private rootfs copy of the fixture workspace, so this establishes native
tool compatibility with PRoot v5.3.0 without relying on a directory-bind
workaround.

## Repository hardening gate

The unchanged `build_proot_python_runtime_probe_command` and
`build_proot_sandbox_command` from `src/modules/opencode_arc_runner.py` were
run against the same v5.3.0 binary. The gate passed:

* the tracee was unprivileged and the trusted Python tree was not writable;
* `/kaggle/input`, `/home`, `/root`, and `/media` were hidden;
* a foreign `/proc/<pid>/fd` handle was blocked.

Receipt:

`/media/jcole75/8T/arc2026-runs/vast_l4_replacement_27b_tp2_visual_20260907/opencode_prroot_smoke_20260908/proot_v530_hardening/proot-v530-hardening-probe-20260908.json`

The receipt has `runtime_passed`, `hidden_paths_passed`,
`foreign_proc_fd_passed`, and `hardening_gate_passed` all set to `true`.

## Production-path training smoke in progress

After the gate, one label-free training task was launched through the actual
`run_nvarc_opencode_fallback.py` bundle, with
`--proot-bin /workspace/proot-v5.3.0-x86_64-static`, the loopback 27B vLLM
server, context/output limits `65536/32768`, and no artificial agent-step or
task-wall cutoff (the per-stage safety bound is 1200 seconds). It uses
`--single-code-only`, `--prompt-only-test-inputs`, disabled runtime recovery
and direct candidates, and `--stop-on-training-pass`. This is a training-only
compatibility probe, not an evaluation result. The remote run directory is:

`/workspace/l4-v530-native-training-smoke-20260908`

The production-path command is recorded in the run process command line and
the resulting `runner.log`; the current model server remains on port 8040.
The production trace observed five completed native reads followed by a
native write with no native-read errors; the companion fake-model smoke also
covered native edit and bash. The next admission decision is made only after
this evidence and host-side training verification remain clean.

## Reproduction assets

The new hardening probe and the native-tool probe are archived with the
receipts under:

`/media/jcole75/8T/arc2026-runs/vast_l4_replacement_27b_tp2_visual_20260907/opencode_prroot_smoke_20260908/`

`SHA256SUMS` in the native-tool directory covers the v5.3.0 binary, probe
script, receipt, and the exploratory statx preload source. The preload source
is retained for diagnosis only; v5.3.0 is the tested fix and no preload shim
is part of the admission command.
