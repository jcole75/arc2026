# ARCsmith execution repair: local validation, 2026-09-26

The subsequent v12 completion-receipt repair is documented in
`docs/experiments/arcsmith_inference_receipts_20260926.md`; this report preserves
the earlier clock-repair artifact and its evidence.

The local NVARC + ARCsmith diagnostic candidate is
`notebooks/arc2026-nvarc-arcsmith-execution-clock-repair-20260926.ipynb`.
SHA-256: `abf600db2243daa3587b8030ce7c8f0aff816e76c096eef938c0a94798faf464`.
This exact candidate has not been uploaded or tested on Kaggle GPUs by this
integration. The earlier `execution-repair` notebook is retained unchanged as
failure evidence, with SHA-256
`161e20f18f526b0ce918eaf09c2bcc001ea8bff52fc2b57e6e1a7fb6199a7412`.
No throughput improvement, solve rate, or competition score is established.

## Shared-clock follow-up

The downloaded Kaggle v11 audit records a failure at notebook time 23.15
seconds, before either model executed. The first-cell receipt correctly held
4200 seconds, but the primary settings gate still required the old 2400-second
public duration. The error was `shared deadline receipt was not started by the
first execution cell`. There is no final submission or model result to score.
Evidence: `work/arcsmith_score625_audit_20260925/execution_v11_output/independent_audit.json`.
Dispatch-to-start delay is not measured GPU consumption.

The builder now takes the public gate's expected duration from the first-cell
plan and retains 43200 seconds for a hidden rerun. It also binds the clock
receipt to the complete current inline source manifest, replaces inherited
480/150-second metadata with the actual continuous-execution settings, and
labels public runtime receipts as public evaluation. Its default output is
the new clock-repair notebook, preserving the failed artifact.

The full first-cell producer, hidden clock initializer, and primary settings
gate were executed locally from the exact saved candidate. Public 4200 and
hidden 43200 receipts pass; malformed 4199 and 43199 receipts fail. The prior
candidate reproduces the original error. The CPU receipt also binds the
unchanged PRoot runner, C shim, and REPL source to their earlier component
tests: `work/arcsmith_score625_audit_20260925/execution_clock_repair_cpu_receipt_20260926.json`.

## Repairs

- Reserved code delivery and its repair continuation disable the inherited
  unchanged-source watchdog while retaining their timeout and training checks.
- The diagnostic's actual `SETTINGS.visible_max_seconds` is now 4200. Previously
  its acceptance metadata advertised 4200 while the runtime still read 2400.
  The public launch uses continuous reasoning under that shared clock.
- The exact bundled PRoot 5.1.0 binary reports ENOENT for absolute workspace
  `ls` and `stat` calls while `cat` can read the same file. The notebook includes
  the small C compatibility source, verifies its hash, compiles it locally,
  and sets `LD_PRELOAD` inside the PRoot guest. Model, wheel, and runtime dataset
  attachments are unchanged; no uploaded custom-code dataset is introduced.
- The REPL uses a detached server, health checks, and durable request IDs to
  recover a lost response without repeating a possibly committed cell.
  Recovery events have their own journal so the existing audit journal keeps
  one row per completed cell.
- Task completion and exceptions clean up the exact task/view REPL workspaces,
  after all solver, delivery, and rescue stages. Cleanup respects the client
  lock and socket inode, so a replacement endpoint is not unlinked.

## Clock and quota interpretation

The 70-minute clock includes NVARC, setup, serving, generation, and finalization.
The generation cutoff is at most 3960 seconds from pipeline start: the existing
120-second archive reserve and 120-second publication allowance remain inside
the 4200-second total. The watchdog is at 4155 seconds.

The proposed provider cap is 4500 seconds, or at most 5 four-L4 GPU-hours. It
must be set with the validation wrapper's explicit
`--provider-timeout-seconds 4500` argument. Notebook metadata does not enforce
the provider cap, and the wrapper's default is still 2700 seconds. No new
provider cap has been applied remotely by this integration.

## CPU evidence and limits

The earlier combined local suite passed **57 tests** across the REPL lifecycle,
legacy REPL behavior, notebook repair, and fallback scheduler. Earlier PRoot and
public-command checks passed 27 tests with one platform-specific skip. The
delivery-stage focused checks passed five tests. The clock follow-up repair
suite passed **17 tests**, including the full primary gate regression. These
counts overlap and are not additive. Ruff passed for the repair builder and its tests; undefined-name
and unused-import checks passed for the changed runtime modules.

The notebook verifier accepts all 20 inline source files, the NVARC source
gates, and the embedded runner's actual CLI. The final receipt is
`work/arcsmith_score625_audit_20260925/execution_clock_repair_local_verification_20260926.json`.

With the exact bundled PRoot binary, the paired local reproduction fails
absolute `ls`, directory `stat`, and file `stat` without the shim; all three
plus `cat` succeed with it. The runner source and shim source tested there are
identical to the final notebook's inline files. Evidence:
`work/arcsmith_score625_audit_20260925/execution_repair_statx_cpu_receipt_20260926.json`.

The native OpenCode read tool still fails both absolute and relative-path
probes. The relative path is normalized to `/workspace/solver.py`. The candidate
therefore retains `proot_native_tools_verified=False` and the verified shell-read
plus native-write contract. Passing a process exit code alone does not establish
native-read success. Probe receipts are under
`work/arcsmith_score625_audit_20260925/proot_statx_frozen_cpu_probe_20260926/`.

An actual PRoot parent-teardown probe disproved preservation of the live Python
namespace across stage termination. The subsequent client safely restarted,
reported `namespace_restored=false` with an explicit warning, and succeeded.
Host-side ownership checks identified both actual server PIDs; task cleanup
removed the owned server and socket. Thus restart and cleanup are verified,
but seamless namespace persistence under PRoot is not. The exact REPL source
hash matches the final notebook:
`a1101bee2c19ba6306ee9485fbc336fffaaa10ee678698b454e77ff7bd03e5df`.
Evidence:
`work/arcsmith_score625_audit_20260925/repl_actual_proot_recovery_cpu_receipt_20260926.json`.

The local PRoot tests ran as UID 1000. Kaggle's compiler, root-to-sandbox launch,
and full model execution still require a bounded GPU integration test before
promoting this diagnostic candidate.
