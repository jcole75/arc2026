# 4xL4 27B RLM Landlock teacher canary readiness — 2026-09-09

**Status: `command_contract_invalid_not_dispatched`.** Root source review found
that the command below invokes the pseudocode teacher, whose prompt explicitly
forbids implementing or verifying `solver.py`. It therefore cannot meet this
document's executable-solver acceptance criteria. Do not dispatch this recipe
as a solver canary. The CLI-option checks below establish argument support
only, not the required behavior. An ordinary RLM solver command and its complete
dependency bundle must replace this proposal before admission. No GPU was
started for this proposal. The intended panel remains training-only, without
query labels.

### Root correction and actual staging

The corrected ordinary-solver plan is documented in
[opencode_l4_rlm_solver3_landlock_preparation_20260909.md](opencode_l4_rlm_solver3_landlock_preparation_20260909.md).
Its exact argv has passed local argument and policy checks. The historical
teacher command below remains invalid for executable-solver acceptance.

A separate ordinary-solver source bundle is now staged at
`/media/jcole75/8T/arc2026-runs/opencode_l4_rlm_solver3_landlock_20260909_prepared`.
It contains 27 current Python source files, including the Landlock relay and
the scratch-permission repair, the three challenge-only tasks, and an empty
baseline. Historical teacher plans and validation receipts were not copied.
`PREPARATION_RECEIPT.json` records every source hash; the bundle manifest hash
is `b818f68b66f8112b188e4f8d1a62fbce94079fcb82224cc48b03ebddf4a3a072`.
`LOCAL_IMPORT_PREFLIGHT.json` records successful manifest verification and
ordinary fallback CLI imports with `/tmp` as cwd and the staged bundle as
PYTHONPATH. These checks made zero model requests. Exact command admission,
lazy runtime dependencies, and model-backed Landlock validation remain pending.

## Scope and fixed panel

The canary uses the existing label-safe cross-model training panel, restricted
for this short run to these three task IDs:

```text
332efdb3
d4c90558
18286ef8
```

The subset must be written as a new file; the 15-task source panel and its
frozen bundle remain unchanged. The canonical compact sorted JSON SHA-256 of
the intended subset is:

```text
667473ea30b35b53ba793b08d83e40e25d90d9ebbfd1e6a8624f67db26581209
```

The source `challenges.json` from the existing bundle has SHA-256
`8da48cdb70c3525764b6a5ae10be0db26df0163cbe6eee60c800898ead403dc0`.
Each selected task must contain only `input`/`output` keys in training pairs
and only `input` keys in test pairs. The test grids are carried for prompt
shape only; their outputs are absent and must stay absent.

The run must preserve the following contract:

- Qwen3.8-27B NVFP4 with the validated 4xL4 TP4/MTP2 server profile.
- Native OpenCode plus the Landlock RLM relay, with the host helper as the only
  model-facing network path.
- `seed=20260909`, root context `65536`, output allowance `32768`, and
  `concurrency=3`.
- Natural task termination; no artificial per-task timeout is added to this
  diagnostic.
- A coherent solver is saved and run through the immutable training verifier
  before the task checkpoint is published. Training correctness is recorded
  separately from infrastructure status.
- Query labels and query outputs are absent from the runtime, receipts, and
  prompts. The canary is not a public/eval score.

## Evidence available before this canary

The final native-tools L4 server receipt recorded Qwen3.8-27B NVFP4, TP4,
MTP2, `max_model_len=262144`, `max_num_seqs=15`, 8 GiB KV allocation per GPU,
and 240.058 seconds of cold server readiness. It is historical evidence in
[`SERVER_READY.json`](/home/jcole75/arc2026/eval_out/opencode_original_random15_l4_native_tools_verified_20260908/SERVER_READY.json),
not a current instance reservation.

The model-free native canary passed actual OpenCode plus REPL/helper routing,
Landlock ABI 4, direct-upstream denial, host-budget-file denial, and protected
configuration restoration. It issued zero model requests, so it proves policy
plumbing only. The receipt is
[`RECEIPT_V2.json`](/home/jcole75/arc2026/eval_out/opencode_l4_rlm_landlock_native_canary_20260908/RECEIPT_V2.json).

The completed 15-task native-tools control is a censored reference: all 15
stages reached the saved stage boundary, but every task group had at least one
`stage_timeout=1200`; 14 groups had no source and one produced a verified
source. Its 2,291.66-second clock and one top-1/top-2 point must not be treated
as an uncensored natural-completion baseline. Details are in
[`opencode_l4_original_random15_censoring_receipt_20260908.json`](/home/jcole75/arc2026/docs/experiments/opencode_l4_original_random15_censoring_receipt_20260908.json).

The existing GH200 cross-model bundle is a useful source of prompts and panel
code, but it does not contain the current
`src/modules/landlock_rlm_relay_20260908.py`. A new canary bundle must stage
that module and the current runner together and record their hashes. It must
not mutate or relabel the frozen GH200 bundle. At staging time, recheck all
source hashes because the shared worktree is active.

## Prepare-only staging recipe

This recipe creates a new 8T archive and does not launch a model or remote
process. Run it only after reviewing the current source hashes and available
storage:

```bash
set -eu
ARCH=/media/jcole75/8T/arc2026-runs/opencode_l4_rlm_teacher3_landlock_20260909
BASE=/home/jcole75/arc2026/eval_out/opencode_rlm_pseudocode_crossmodel_training15_20260908/bundle
mkdir -p "$ARCH/bundle/src/modules"
cp -a "$BASE/." "$ARCH/bundle/"
install -m 0444 /home/jcole75/arc2026/src/modules/landlock_rlm_relay_20260908.py "$ARCH/bundle/src/modules/landlock_rlm_relay_20260908.py"
install -m 0444 /home/jcole75/arc2026/src/modules/opencode_arc_runner.py "$ARCH/bundle/src/modules/opencode_arc_runner.py"
python3 - "$ARCH/bundle/challenges.json" "$ARCH/bundle/challenges_l4_teacher3.json" <<'PY'
import json, pathlib, sys
src, dst = map(pathlib.Path, sys.argv[1:])
panel = json.loads(src.read_text(encoding="utf-8"))
ids = ("332efdb3", "d4c90558", "18286ef8")
if set(ids) - set(panel):
    raise SystemExit("selected task is absent from the source panel")
subset = {task_id: panel[task_id] for task_id in ids}
if any(set(pair) - {"input", "output"} for task in subset.values() for pair in task["train"]):
    raise SystemExit("training pair has unexpected keys")
if any(set(pair) - {"input"} for task in subset.values() for pair in task["test"]):
    raise SystemExit("test pair contains output labels")
dst.write_text(json.dumps(subset, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
PY
python3 - "$ARCH/bundle" <<'PY'
import hashlib, pathlib, sys
root = pathlib.Path(sys.argv[1])
rows = []
for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS"):
    rows.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root)}")
(root / "SHA256SUMS").write_text("\n".join(rows) + "\n", encoding="utf-8")
PY
sha256sum "$ARCH/bundle/challenges_l4_teacher3.json" "$ARCH/bundle/SHA256SUMS"
```

The staging receipt should include the archive path, source bundle digest,
subset digest, every staged source hash, the effective command, and
`prepared_not_dispatched=true`. It should explicitly state that the current
workspace runner was copied after its hash was checked. Do not reuse a retired
SSH endpoint or silently substitute a different model image.

## Model-backed command after fresh admission

After a fresh 4xL4 instance is independently admitted and its server receipt
matches the profile, the intended remote command is:

```bash
REMOTE=/workspace/opencode_l4_rlm_teacher3_landlock_20260909
cd "$REMOTE"
PYTHONPATH="$REMOTE/bundle" /usr/bin/python3 -u \
  "$REMOTE/bundle/scripts/run_opencode_rlm_pseudocode_teacher_panel.py" \
  --runtime "$REMOTE/bundle" \
  --challenges "$REMOTE/bundle/challenges_l4_teacher3.json" \
  --output "$REMOTE/teacher" \
  --base-url http://127.0.0.1:8042 \
  --model-id qwen38-l4-tp4-context262144-v2 \
  --model-family 'Qwen3.8-27B NVFP4' \
  --concurrency 3 \
  --opencode-bin /workspace/arc-runtime/opencode \
  --bwrap-bin /workspace/arc-runtime/bwrap \
  --sandbox-python-bin /usr/bin/python3 \
  --sandbox-network-mode landlock \
  --landlock-rlm-bridge \
  --board-encoding digits \
  --seed 20260909 \
  --variant xhigh \
  --context-size 65536 \
  --output-limit 32768
```

The historical model ID and port are admission constraints, not proof that a
server is currently running. The server receipt must bind the actual image,
model path, TP/MTP settings, port, and command-line options before this command
is allowed. If the host has a different image or server profile, prepare a new
matched plan rather than silently changing this one.

## Required receipts and acceptance evidence

The run archive should contain at least:

- `COST_GUARD.json` with provider billing scope and its exact/unknown time
  coverage;
- `DISPATCH_RECEIPT.json` and a staged bundle `SHA256SUMS`;
- `SERVER_READY.json` binding the actual image, model, TP/MTP, context, KV, and
  served model ID;
- `LANDLOCK_MODEL_ADMISSION.json` showing a real model request through the
  relay, direct upstream denial, host budget-file denial, and protected-config
  restoration;
- `teacher/panel_state.json`, per-task `teacher/records/*.json`, and
  `teacher/panel_result.json`;
- a terminal receipt with `query_labels_deployed=false` and
  `query_outputs_available=false`.

Every task record should distinguish `infrastructure_error`, `natural_terminal`,
`training_verifier_pass`, `training_verifier_fail`, and `unfinished`. A missing
source is not a zero-quality label until the task has naturally terminated or
an infrastructure cause is independently established.

## Cost and portability limits

The latest read-only budget guard reports no active instances and verified
stopped state for the retained IDs 50192591 and 50208893. It reports account
credit `$17.671701`, a conservative provider-bucket charge total of `$5.375`,
and `allowed=false` under the `$5/day` guard. The charge rows are UTC provider
buckets outside the requested America/Chicago local-day window, so `$5.375` is
**not** an exact local-day spend and the exact current-day burn is unknown. The
retained storage rows are already included in the provider charge total; do not
add the approximately `$3/day` historical storage estimate again. This guard
output is an admission warning, not a current rental quote or an authorization
to start anything.

The stopped 4xL4 instance's historical all-in rate was approximately `$1.3772/h`
(`$1.28/h` compute plus `$0.0972/h` storage), implying about `$0.69` for 30
minutes, `$1.38` for one hour, `$2.75` for two hours, and `$4.13` for three
hours. Cold server startup was approximately four minutes, or `$0.09` at that
historical rate. These are planning estimates from a stopped instance, not a
current provider quote. Three-task natural completion time is not yet measured;
allow a 30–90 minute planning range after startup only as a scheduling estimate,
with an unbounded tail possible because this diagnostic intentionally has no
per-task timeout.

The Kaggle L4 image lacks vLLM, FlashInfer, compressed-tensors, and the native
OpenCode runtime. A successful Vast canary therefore does not establish Kaggle
deployability or a competition score. A separate offline packaging/runtime
gate is required before any Kaggle submission.

## Readiness decision

The isolation plumbing and a historical 27B L4 server are evidenced, but this
model-backed Landlock RLM path has not been run on the current host. The next
legitimate step is to stage the new bundle, perform fresh provider/model
admission, and run only the three training tasks. Do not claim a score,
throughput, natural-completion rate, or current cost until those receipts exist.
