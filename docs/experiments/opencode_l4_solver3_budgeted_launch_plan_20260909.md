# Solver3 L4 budgeted launch plan — 2026-09-09

Status: **prepared, not dispatched**. This document is an exact admission and
launch procedure for the already prepared three-task ordinary RLM canary. It
does not start, stop, destroy, or otherwise mutate a Vast instance.

## Frozen run to launch after admission

The source archive is:

```text
/media/jcole75/8T/arc2026-runs/opencode_l4_rlm_solver3_landlock_20260909_prepared
```

The authoritative plan is `PLAN.json` (SHA-256
`8d61e608ac2ce38c8c6c911b7631b1c282dd18fea310105c885a468f335c81d7`) and the
bundle manifest is `b818f68b66f8112b188e4f8d1a62fbce94079fcb82224cc48b03ebddf4a3a072`.
The three label-safe training tasks are `332efdb3`, `d4c90558`, and `18286ef8`.
The bundle contains no query labels. The run is a runtime canary, not a public
score experiment.

The planned runner command is the `argv` array in `PLAN.json`. Its important
fixed properties are ordinary executable RLM, digits encoding, Landlock relay,
`concurrency=3`, root context `65536`, output allowance `32768`, seed
`20260909`, `--stop-on-training-pass`, and **no per-task timeout**. The only
allowed wall limit is the host-level budget envelope described below. A host
budget stop produces `unfinished`/`censored` evidence and preserves completed
records; it is never converted into a solver failure or a zero-quality label.

Before using the archive, verify the manifest from its own directory. The
manifest paths are bundle-relative:

```bash
ARCH=/media/jcole75/8T/arc2026-runs/opencode_l4_rlm_solver3_landlock_20260909_prepared
(cd "$ARCH/bundle" && sha256sum -c SHA256SUMS)
sha256sum "$ARCH/PLAN.json" "$ARCH/bundle/SHA256SUMS"
```

## Current admission decision

At `2026-09-09T14:08:36Z`, a read-only check using the exact retained IDs
reported:

```text
50192591  arc-l4-deadline-debug-20260907  exited/stopped  4x L4
50208893  arc-l4-recovery-2gpu-safe-20260907 exited/stopped 2x L4
```

The exact current API records report `dph_base=1.28` for 50192591 and storage
rates of `0.097222/h` and `0.027778/h`, for a retained-disk total of
`0.125/h`. Existing storage charges are already included in the provider
charge total and must not be added a second time.

The conservative UTC-bucket admission command is:

```bash
set +e
python3 scripts/vast_daily_budget_guard.py \
  --env-file .env \
  --daily-limit 5 \
  --timezone UTC \
  --reserve-dollars 1.28 \
  --reserve-remaining-utc-storage \
  --require-no-active \
  --known-instance-id 50192591 \
  --known-instance-id 50208893 \
  > /media/jcole75/8T/arc2026-runs/opencode_l4_solver3_budget_admission_20260909.json
GUARD_RC=$?
set -e
```

Here `--reserve-dollars 1.28` is a one-hour **compute-only** envelope for the
4×L4 instance, while `--reserve-remaining-utc-storage` separately reserves
only future storage through the current provider UTC midnight. It does not
recount already billed storage. The guard requires verified rates for both
known stopped IDs and fails closed if the provider bucket is stale, incomplete,
or not shaped as a current UTC bucket.

The live result was `charged_dollars=5.472`,
`future_storage_reservation.reserve_dollars=1.232068`,
`reserve_dollars=1.28`, `projected_dollars=7.984068`, and `allowed=false`.
The charge records are provider UTC records; `charged_dollars_is_exact_local_day`
remains false. No provider action is permitted under this result. A later
attempt must rerun the command and bind its output to a new receipt; the old
result must not be reused. The account credit is not the limiting resource.

## Fresh start and endpoint binding

Only after the guard returns zero and the JSON says `allowed=true` may the
owner issue the provider state transition. The documented Vast API operation is
`PUT https://console.vast.ai/api/v0/instances/50192591/` with
`{"state":"running"}`. Use the token from `.env`; never put it in a command
argument or receipt. Save the response, timestamp, exact ID, and expected label
in `START_RECEIPT.json`, then poll the exact v0 instance endpoint until
`actual_status=running`.

Do not reuse the old SSH endpoint. The stopped instance's historical values
(`162.210.22.189:40124` for the previous proxy mapping and `ssh8.vast.ai:32590`
from an older instance record) are provenance only. Read the fresh
`ssh_host`, `ssh_port`, `public_ipaddr`, `image_uuid`, `dph_base`, `dph_total`,
and `actual_status` from the exact API response, and save a redacted
`INSTANCE_READY.json` without credentials.

The known historical machine contract is `nvidia/cuda:12.8.1-devel-ubuntu22.04`
with four L4 GPUs. It is evidence for the retained instance, not a substitute
for the fresh response. Establish the actual runtime over the dynamically
retrieved SSH endpoint:

```bash
ssh -i /home/jcole75/.ssh/vast_ai_ed25519 -p "$SSH_PORT" \
  -o BatchMode=yes -o IdentitiesOnly=yes -o ConnectTimeout=12 \
  "$SSH_HOST" 'set -eu; \
    nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader; \
    test -x /workspace/arc-runtime/opencode; \
    test -x /workspace/arc-runtime/bwrap; \
    test -x /workspace/arc-runtime/proot-v5.3.0-x86_64-static; \
    test -x /usr/bin/python3; \
    test -r /workspace/models/Qwen3.8-27B-NVFP4; \
    command -v vllm; vllm --version'
```

The historical L4 run used host-installed vLLM 0.27.1 and the paths above. No
Docker-in-Docker or GH200 container name is assumed. If any path, model, GPU
count, vLLM version, or image differs, stop the admission procedure and make a
new plan; do not silently retarget this frozen canary.

Create a fresh run root, without modifying the prepared archive, and copy the
bundle with a content manifest:

```bash
REMOTE_BASE=/workspace/opencode_l4_rlm_solver3_landlock_20260909
ARCH=/media/jcole75/8T/arc2026-runs/opencode_l4_rlm_solver3_landlock_20260909_prepared
ssh -i /home/jcole75/.ssh/vast_ai_ed25519 -p "$SSH_PORT" \
  -o BatchMode=yes -o IdentitiesOnly=yes "$SSH_HOST" \
  "mkdir -p '$REMOTE_BASE/bundle' '$REMOTE_BASE/solver3'"
rsync -a -e "ssh -i /home/jcole75/.ssh/vast_ai_ed25519 -p $SSH_PORT -o BatchMode=yes -o IdentitiesOnly=yes" \
  "$ARCH/bundle/" "$SSH_HOST:$REMOTE_BASE/bundle/"
```

## Server receipt and model admission

The historical server receipt binds the following profile: model path
`/workspace/models/Qwen3.8-27B-NVFP4`, vLLM 0.27.1, local endpoint
`127.0.0.1:8042`, served ID `qwen38-l4-tp4-context262144-v2`, tensor parallel 4,
MTP 2, `max_model_len=262144`, `max_num_seqs=15`, 8 GiB KV per GPU,
prefix caching, and `max_num_batched_tokens=8192`. The prior cold readiness was
240.058 seconds. Start a fresh server only after recording the exact executable
and command in `SERVER_COMMAND.txt`; the historical command shape is:

```bash
vllm serve /workspace/models/Qwen3.8-27B-NVFP4 \
  --host 127.0.0.1 --port 8042 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 --max-model-len 262144 \
  --quantization compressed-tensors \
  --served-model-name qwen38-l4-tp4-context262144-v2 \
  --distributed-executor-backend mp --tensor-parallel-size 4 \
  --disable-custom-all-reduce --kv-cache-memory-bytes 8589934592 \
  --enable-prefix-caching --max-num-batched-tokens 8192 \
  --max-num-seqs 15 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}'
```

The previous server also carried its multimodal limit configuration, while the
observed model ran text-only for that control. Preserve the prepared solver's
text/digits contract and record any multimodal setting actually used; do not
claim a vision result from this canary.

Write `SERVER_READY.json` only after all of the following pass on the fresh
process: `/health` is HTTP 200, `/v1/models` returns exactly the planned served
ID, `/proc/$SERVER_PID/cmdline` matches the recorded command, all four L4s are
visible, and a label-free `scripts/smoke_rlm_model_admission.py` request
completes through `http://127.0.0.1:8042`.

The prepared bundle does not contain a model-backed Landlock denial probe. The
existing fake-upstream helper proves policy plumbing only. Before accepting a
model-backed run, either stage a separately hashed admission helper from the
current worktree or retain raw relay/OpenCode evidence showing one real model
request, direct-upstream denial, host-budget-file denial, and protected-config
restoration. Record this as `LANDLOCK_MODEL_ADMISSION.json`; otherwise classify
the canary as runtime-only and do not call the model path admitted.

## Launch and host budget envelope

Record one `RUN_ORIGIN_UNIX` immediately before the fresh server start. Start
the server, wait for `SERVER_READY.json`, and launch the exact `PLAN.json`
`argv` with only its three allowed task IDs. The runner's output and records
remain label-free. Launch it from the fresh remote root, using the staged
bundle's `PYTHONPATH` and its recorded seed. Do not add a stage timeout,
per-task deadline, repair ceiling, or query output.

Use a separate host watchdog for the one-hour compute envelope. It may send
`SIGTERM` to the owned runner at the envelope boundary, wait for a bounded
grace period for atomic publication, and then use `SIGKILL` only if the owned
process remains. The watchdog must write `HOST_BUDGET_CENSORED.json` with the
origin, deadline, runner PID, signal, and list of completed records. A natural
runner exit writes a normal terminal receipt; a watchdog stop is
`unfinished/censored`, never `infrastructure_error` unless the process itself
failed independently. The server and runner PIDs must be captured before the
watchdog starts so it cannot signal unrelated work.

The ordinary runner updates `submission.json` and `records.json` incrementally,
but those files are mutable. Copy them only as progress snapshots and retain a
final immutable archive after the runner exits or is censored. Do not claim the
early-prediction requirement from these files alone; a separate verified
checkpoint capture is still needed for an early-score experiment.

## Archive, verification, and stop

After natural terminal exit or the watchdog grace period, stop new writes,
record runner/server return codes, and archive the exact fresh remote root to a
new 8T directory, excluding only reproducible caches. Verify the archive's
manifest before stopping the provider instance:

```bash
ARCHIVE=/media/jcole75/8T/arc2026-runs/opencode_l4_rlm_solver3_landlock_20260909
mkdir -p "$ARCHIVE"
rsync -a --partial --timeout=30 \
  --exclude='*.part' --exclude='.cache/' --exclude='node_modules/' --exclude='__pycache__/' \
  -e "ssh -i /home/jcole75/.ssh/vast_ai_ed25519 -p $SSH_PORT -o BatchMode=yes -o IdentitiesOnly=yes" \
  "$SSH_HOST:$REMOTE_BASE/" "$ARCHIVE/"
(cd "$ARCHIVE" && sha256sum -c SHA256SUMS)
```

The archive must include the staged manifest, `PLAN.json` copy, instance and
server receipts, model-admission receipt, runner records/submission, runner
return code, and either the natural terminal receipt or the censored watchdog
receipt. Verify `query_labels_deployed=false` and
`query_outputs_available=false` before provider shutdown.

Only after the archive is verified, stop the **exact ID and expected label** by
the provider API, retaining the disk:

```bash
curl --fail-with-body -X PUT \
  "https://console.vast.ai/api/v0/instances/50192591/" \
  -H "Authorization: Bearer $VAST_API_KEY" \
  -H 'Content-Type: application/json' \
  --data '{"state":"stopped"}' > "$ARCHIVE/STOP_RECEIPT.json"
```

Before that mutation, re-fetch the exact instance and refuse the stop if its ID
or label does not match `50192591` / `arc-l4-deadline-debug-20260907`. Poll
until `actual_status=exited` and `cur_state=stopped`, then save the redacted
final instance status. Destruction is outside this plan; the existing
`scripts/vast_instance_guard.py` is a delete guard and must not be used for this
retained-disk stop.

## Unresolved admission items

- The current budget guard denies the one-hour envelope (`projected=7.984068`)
  under the user's approximately $5/day policy. Root must obtain a later
  successful admission or explicitly revise the envelope; this plan does not
  override the guard.
- The provider charge API cannot prove exact America/Chicago-day spend. The
  UTC-bucket guard and its `exact_local_day=false` field must remain in the
  receipt.
- The current endpoint, SSH mapping, model process, and vLLM path must be
  revalidated after a fresh start. Historical paths are planning evidence.
- A model-backed Landlock denial receipt and immutable early-checkpoint capture
  are not in the prepared bundle and must be supplied before those claims are
  made.
- This canary is training-only and cannot establish public accuracy, L4 score
  per hour, Kaggle portability, or the primary goal's 40%/half-time gate.
