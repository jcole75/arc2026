# NVARC + OpenCode progressive fallback budget audit (2026-08-26)

## Decision

Use `progressive2` for the NVARC + OpenCode Kaggle ensemble:

1. Run label-free identity, code-only, whole-task rollouts for tasks containing a
   query with both NVARC attempts empty.
2. Publish each clean identity result atomically as soon as all test rows for the
   task validate.
3. Run identity rollouts for tasks that have only one empty NVARC slot.
4. Spend remaining time on independent `rot90` upgrades for the phase-1 tasks,
   inverse-transforming on the host and voting over coherent whole-task bundles.

Within each phase, tasks use a deterministic shortest-visible-job order based on
training/test cell counts and pair counts. Test outputs never contribute to the
cost, routing, manifest, resume identity, or voting. A failed or unfinished
rotation cannot remove an already committed identity result. Existing valid
NVARC slots remain immutable.

The older strict `adaptive2` mode remains available for controlled experiments;
`single` remains the standalone notebook default because that notebook retains
the manual-before-code protocol.

## NVARC provenance

- Scored Kaggle submission: `55756564`.
- Kernel: `jcole75/qwen93k-drm-w1280-safe-ensemble-grp3`, version 2.
- Public score: `29.86`.
- Exact local source:
  `dist/kaggle-kernels/qwen93k-drm-w1280-safe-ensemble-grp3/arc2026-qwen93k-drm-w1280-ensemble-kaggle.ipynb`.
- Source SHA-256:
  `831fcc6e5e91622791fc31493f43c2a4df811c08dea413b770efe9b32b9842db`.
- Model: `jcole75/nvarc-qwen3-4b-step93000/Transformers/bfloat16/1`.
- Accelerator metadata: four NVIDIA L4 GPUs.

The current generated ensemble preserves the scored notebook's NVARC code cells
3 through 8 byte-for-byte. Effective NVARC settings remain 1,320 seconds per
key, training augmentation 4, inference augmentation 2, `kgmon=both`, and
candidate occurrence thresholds 1/1. Only the prior DRM reserve is reassigned.

Kaggle does not expose the scored hidden-rerun submission or decode sidecars.
`kaggle kernels output` for version 2 returns only a visible warning log, and a
private version-2 source pull returns HTTP 403. Exact hidden-run hole counts are
therefore unavailable and must not be inferred from the visible placeholders.

## Visible artifact and budget bounds

The closest local artifact is:

- `artifacts/kaggle-qwen93k-drm-v12/qwen_submission.json`
- `artifacts/kaggle-qwen93k-drm-v12/qwen_slot_report.json`
- `artifacts/kaggle-qwen93k-drm-v12/arc-2026-qwen93k-drm-w1280-safe-ensemble.log`

Under the current 1/1 classifier it contains 172 query rows: 167 both-empty,
one exactly-one-empty, and four with no holes. At task level that is 116
both-empty, one one-slot-only, and three no-hole tasks. This is a visible smoke:
only four `EVAL_ONLY_KEYS` actually ran, so the other placeholders are not a
hidden-abstention measurement.

The four visible NVARC tasks took about 1,253 seconds as one four-GPU wave.
Extrapolating the 30,000-second NVARC budget suggests roughly 96 processed tasks,
but the four selected public tasks are too small a sample for a reliable hidden
count. A directional split is about 24 both-empty, 24 one-slot-only, and 72
no-hole tasks, or 72 OpenCode views under strict AIRV2.

Clean GH200 code-only AIRV evidence before progressive scheduling comprised six
views over three tasks:

- mean 837 seconds per view;
- median 817 seconds;
- range 345 to 1,368 seconds.

At that mean, 72 views require about 4.18 ideal hours on four workers. The full
visible-placeholder plan would require 233 views and about 13.54 ideal hours.
Even the fastest observed 345-second view would require 5.59 hours for 233
views. The notebook has only a 3.5-hour OpenCode reserve (less model startup and
the ten-minute final buffer), so strict task-by-task identity-plus-rotation is
not production-safe.

The audit-clean 30-task GH200 production baseline required 43,501.53 aggregate
task-seconds and scored 11.833333/30 = 39.4444% under official fractional
task-macro scoring. Its second candidate added zero points. That baseline is at:

- `http://127.0.0.1:8791/grouped-gh200-production-baseline-finalcoverage.html`
- `/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200-production-baseline-finalcoverage.json`

## GH200 progressive2 runtime smoke

The first exact `progressive2` runtime smoke completed on a GH200 with tasks
`409aa875` and `78332cb0` (three query rows), two endpoint workers, 65,536-token
context, 32,768-token code output, and the production isolated/no-feed/no-tool-
first/no-reconcile policy. It finished all four planned views without reaching
the cutoff in 1,131.36 seconds.

Phase A published `78332cb0`'s two query rows together at 428.04 seconds and
`409aa875` at 500.11 seconds. All three phase-A `attempt_1` grids remained
byte-identical through the final artifact. Phase C then demonstrated both
upgrade cases:

- `78332cb0`'s inverse-transformed rotation bundle was exactly identical to its
  identity bundle, so it was deduplicated and did not create false diversity;
- `409aa875`'s rotation produced a distinct coherent bundle, filled
  `attempt_2`, and that second candidate was host-label exact while its identity
  candidate remained unchanged.

Independent Kaggle-style scoring on the selected two-task smoke was 0.0/2
top-1 and 1.0/2 top-2. The score is not an estimate of hidden-set quality; the
important acceptance result is that breadth-first publication, whole-task
atomicity, inverse transformation, distinct-bundle voting, deduplication, and
identity preservation all executed in the real runtime. The final merge used
all three rows, rejected none, filled three first slots plus one second slot,
and left only the duplicate task's two second slots empty.

All four views were protocol-clean. A scan of 192 unique saved trace entries
found no host paths, solution/checkpoint references, or network commands. Three
URL-shaped matches were the static OpenCode `$schema` string read from the local
configuration, not external access; embedded attempted-blocked and successful
forbidden-access counts were both zero. The exact manifest is format 3 with
protocol `nvarc-opencode-progressive-airv-v3` and selected-jobs SHA-256
`6922497af050bb919fee97df445b3f9d8ca80bd2d18ee216e033fa89c28326c4`.

Full pre-upgrade checkpoints, final records/submission, dashboard, and audit
are archived at:

- `/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260826T0917Z-gh200a-progressive2-smoke-409-783-c2`
- `http://127.0.0.1:8791/grouped-gh200a-progressive2-smoke-409-783-c2-20260826.html`

## Checkpoint and safety contract

For `progressive2`:

- each model future owns exactly one transformed whole-task view and one model
  endpoint;
- all queries for a multi-test task share one solver and publish atomically;
- the resume manifest hashes a label-free challenge projection, NVARC state,
  slot report, the final selected whole-task jobs, model ID, routing mode, and
  generation/runtime/sandbox settings;
- a clean identity aggregate contains its raw view record once, including code,
  host execution, reasoning/tool traces, and audit evidence;
- successful attempt metadata stores compact hashes and counts rather than
  duplicating the raw trace;
- failed or unpublished attempts retain their exact raw rows and errors;
- identity checkpoints explicitly report planned/completed views and
  `airv_upgrade_pending=true`;
- a successful identity code rollout publishes its first bundle immediately;
  it does not delay breadth-first coverage for a direct second-guess call;
- phase-C `rot90` is the independent second-answer mechanism. If the hard
  cutoff prevents that upgrade, the clean identity remains and attempt 2 may
  stay empty. This is deliberate: direct/manual second attempts added zero
  points in the 30-task clean baseline, while a rotation supplied a selected-
  miss top-2 solve;
- a clean rotation upgrade reports both views complete and atomically replaces
  only the OpenCode-filled slots;
- an unclean identity cannot enter `submission.json`;
- duplicate, partial, unexpected-index, or partly unclean task groups are
  rejected atomically at the merge boundary;
- an unclean, interrupted, or missing rotation leaves the identity submission
  unchanged;
- no new view starts after the fallback deadline, and the notebook's outer
  timeout terminates the entire fallback process group before final submission
  validation.

## Generated artifacts and validation

Current notebook hashes after the progressive integration:

- Ensemble: `notebooks/arc2026-nvarc-opencode-qwen38-l4x4-kaggle.ipynb`
  SHA-256 `3273199c7c3f3bdb31b17b22425f07997c3e61cfb6795ea90308eee91ee1e6b1`.
- Standalone: `notebooks/arc2026-opencode-qwen38-l4x4-standalone-kaggle.ipynb`
  SHA-256 `64a2bdd95bb279d6798f0baf2c70d485a91d1020ee5defda08c27110812a7bdf`.

After an independent fail-closed audit, the related OpenCode/push/staging suite
passed 124 tests with one explicit root-only sandbox smoke skipped. Ruff,
`py_compile`, and both notebook builder-equality checks passed. A separate root
rerun after the GH200 smoke passed 138 tests with the same explicit root-only
skip. The audit fixed stale subset checkpoint reuse, atomic rejection of
malformed task groups, and non-atomic post-run evidence annotation. A later
matched smoke exposed direct fallbacks that copied their test inputs. The
producer now rejects such copies per query, promotes an already parsed non-copy
second guess when possible, and otherwise uses at most one existing bounded
whole-task replacement request. Training-error provenance remains available in
the nested AIRV records. Both notebooks were regenerated after this fix.

No additional Kaggle GPU run is permitted before quota reset. The authoritative
quota closeout after cancelling ensemble v1 was 48.478759444 of 60 accelerator
hours consumed, 11.521240556 hours remaining, with reset on 2026-08-29. The
first post-reset action should be a private visible progressive ensemble smoke,
followed by a pull of the exact remote source/metadata and an audit of the actual
runtime records before any hidden competition rerun.

## Post-reset push and acceptance procedure

Do not push from a previously exported directory. The project wrappers below
regenerate the default checked-in notebook first, then export and push the exact
private bundle:

```bash
cd /home/jcole75/arc2026
PYTHONPATH=. .venv/bin/python scripts/push_nvarc_opencode_kernel.py --timeout 43200
PYTHONPATH=. .venv/bin/python scripts/push_opencode_qwen38_standalone_kernel.py --timeout 43200
```

The ensemble target is `jcole75/nvarc-plus-opencode-qwen3-8-l4x4`; the
standalone target is `jcole75/opencode-qwen3-8-l4x4-standalone`. Both wrappers
request `NvidiaL4`, private/offline execution, the exact runtime dataset and
Qwen GGUF source, and the ARC 2026 competition source. The ensemble additionally
pins the scored NVARC model, utility kernel, and Docker digest.

The shared push helper now exits successfully only after pulling the exact
remote slug once and verifying semantically exact notebook contents (normalizing
only Kaggle's cell-source string/list representation), private/offline GPU
settings, exact competition/dataset/kernel/model source multisets,
`machine_shape=NvidiaL4`, notebook accelerator `nvidiaL4`, and the pinned Docker
contract where applicable. Both production wrappers reject `--public` before
generation or upload. They also default to a fail-closed requirement of at
least 50 unreserved accelerator-hours before constructing a push: the guard
queries authoritative used, reserved, total, remaining, and reset values and
handles Kaggle SDK's whole-second duration serialization bug in memory. The
post-push and quota guards have 20 focused passing tests. The omission exception
is deliberately limited to an exact-digest `original` pin; a missing `latest`
pin still fails closed. A
quota-free pull of both exact saved slugs exposed and fixed two real Kaggle
serialization cases: pulled metadata omits the input-only
`docker_image_pinning_type` even when it preserves the ensemble's exact pinned
digest, and it injects a default Docker digest for standalone notebooks that did
not request an override. The verifier now requires an explicitly requested
digest exactly, accepts a missing pinning-type field only because the immutable
digest proves the image, and ignores a platform-injected digest only when no
Docker override was requested. Every other metadata and source check remains
fail-closed. Before spending GPU quota, recheck the authoritative accelerator
quota. A local export, a successful CLI upload, or a running Kaggle status is
not runtime acceptance.

### Quota-free readiness refresh

On 2026-08-26 after the final copy-input repair:

- both checked-in notebooks regenerated deterministically at the hashes listed
  above;
- fresh temporary bundles exported as private, offline, GPU-enabled
  `NvidiaL4`/`nvidiaL4` notebooks with the exact intended competition and
  attachment multisets;
- the exact remote runtime dataset was `ready` and private, and its downloaded
  `runtime-manifest.json` was byte-identical to the local staging manifest at
  SHA-256 `177b776917d4bd105dd03578c916cc48a4d7464609e264f0594b1ae062c8bc7a`;
- all 13 local runtime assets matched the downloaded manifest's byte counts and
  SHA-256 values, including static hardened PRoot
  `198525ee66c651cb9f93a4122509d0d9b767ff14e8bc17dab635993c836deb6a` and
  Kaggle-compatible `libggml-cuda.so.0`
  `aaf9f8a8a53e1022498595946f1e580b8360da998d45903587f7e860fb897350`;
- both currently saved remote kernels still pulled as private/offline
  `NvidiaL4`/`nvidiaL4` with the exact intended sources, but the verifier
  correctly reported notebook-source drift because those versions predate the
  final progressive manifest, timeout, and copy-input repairs;
- the complete `test_*opencode*.py` suite passed 137 tests with one explicit
  root-only sandbox smoke skipped, and focused push verification passed all 20
  tests;
- an authoritative read-only quota query still reported
  `48.47875944444445 / 60` GPU-hours used, zero reserved, and
  `11.52124055555555` remaining until the 2026-08-29 00:00 UTC reset.

No kernel was pushed or launched during this refresh.

Both real production wrappers were then invoked against the live pre-reset
quota. Each regenerated its notebook, read the exact authoritative quota, and
exited 1 before bundle export or `kaggle kernels push`, reporting
11.52124055555555 unreserved hours below the 50-hour gate. This is an executed
no-launch control, not only a unit-test assertion.

For the first post-reset ensemble version, use a private visible smoke and stop
before a hidden rerun. Acceptance requires actual downloaded artifacts proving:

- four L4 servers became ready and the hardened PRoot/Python probes passed;
- `progressive2` published a clean identity checkpoint before any rotation
  upgrade on at least one both-empty whole task;
- a failed or time-cut rotation left the identity candidate intact;
- valid NVARC slots were byte-for-byte unchanged and only classified holes were
  filled;
- every expected query row is present, the official fractional task-macro score
  is independently recomputed, and saved traces contain no successful forbidden
  host, label, solution, checkpoint, URL, or network access.

Only after those conditions pass should the exact remote version be eligible for
the hidden competition rerun. The standalone notebook should receive the same
remote-source, L4 metadata, sandbox, row-count, score, and trace audit; its
existing visible v12 result does not validate the newer regenerated notebook.
