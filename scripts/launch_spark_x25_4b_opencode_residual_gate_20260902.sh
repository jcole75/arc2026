#!/usr/bin/env bash
set -Eeuo pipefail

# Controlled, synthetic Spark-X2.5 runtime handoff.
#
# This launcher is deliberately fail-closed and is local/staging-only until an
# operator supplies SPARK_LAUNCH_CONFIRM.  When used by a systemd service on a
# GH200 it verifies the exact model snapshot, image, and preserved Qwen
# container, then stops only that container, starts Spark on loopback port
# 18000, runs the real OpenCode 1.18.23 native tool smoke, and unconditionally
# restores Qwen.  It does not run ARC scoring and contains no labels.
#
# Do not invoke this from a shell as a substitute for the later ARC residual
# gate.  The OpenCode smoke is a runtime/protocol prerequisite only.

umask 027

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly REPO_ROOT
readonly MODEL_REVISION="${SPARK_MODEL_REVISION:-1e4c2477f330d1f11304d0dc092a9dbf4075f470}"
readonly DEFAULT_MODEL_PATH="/lambda/nfs/east-3/arc2026-drm/models/spark_x25_4b_${MODEL_REVISION}"
readonly MODEL_PATH="${SPARK_MODEL_PATH:-$DEFAULT_MODEL_PATH}"
readonly MODEL_MANIFEST="${SPARK_MODEL_MANIFEST:-$REPO_ROOT/docs/experiments/spark_x25_4b_snapshot_manifest_20260902.json}"
readonly SNAPSHOT_RECEIPT="${SPARK_MODEL_SNAPSHOT_RECEIPT:-$MODEL_PATH/SNAPSHOT_COMPLETE.json}"
readonly MODEL_REPO="XHToken/Spark-X2.5-4B"
readonly VLLM_COMMIT="2cf0a6915ce544dc493a0990f2ea38d81601128a"
readonly SPARK_PLUGIN_COMMIT="3e1040e63a5907e4c748a485d6795d739dcd5bd6"

readonly OUTPUT_ROOT="${SPARK_OUTPUT_ROOT:-$REPO_ROOT/eval_out/spark_x25_4b_opencode_tool_smoke_20260902}"
readonly SPARK_CONTAINER="${SPARK_CONTAINER_NAME:-spark-x25-opencode-tool-smoke-20260902}"
readonly SPARK_PORT="${SPARK_PORT:-18000}"
readonly PRODUCTION_CONTAINER="${SPARK_PRODUCTION_CONTAINER:-qwen38-nvfp4-opencode-taskgroup-c30}"
readonly PRODUCTION_CONTAINER_ID="${SPARK_PRODUCTION_CONTAINER_ID:-f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943}"
readonly PRODUCTION_PORT="${SPARK_PRODUCTION_PORT:-8000}"
readonly SPARK_IMAGE="${SPARK_IMAGE:-}"
readonly SPARK_IMAGE_ID="${SPARK_IMAGE_ID:-}"
readonly SPARK_GPU_DEVICE="${SPARK_GPU_DEVICE:-0}"
readonly SPARK_GPU_MEMORY_UTILIZATION="${SPARK_GPU_MEMORY_UTILIZATION:-0.70}"
readonly SPARK_MAX_MODEL_LEN="${SPARK_MAX_MODEL_LEN:-65536}"
readonly SPARK_MAX_NUM_SEQS="${SPARK_MAX_NUM_SEQS:-8}"
readonly SPARK_MAX_NUM_BATCHED_TOKENS="${SPARK_MAX_NUM_BATCHED_TOKENS:-16384}"
readonly OPENCODE_BIN="${SPARK_OPENCODE_BIN:-/home/ubuntu/.opencode/bin/opencode}"
readonly OPENCODE_SHA256="${SPARK_OPENCODE_SHA256:-}"
readonly BWRAP_BIN="${SPARK_BWRAP_BIN:-/usr/bin/bwrap}"
readonly SERVICE_NAME="${SPARK_SERVICE_NAME:-arc-spark-x25-4b-opencode-residual-gate-20260902.service}"
readonly EXPECTED_USER="${SPARK_EXPECTED_USER:-ubuntu}"
readonly MODEL_MANIFEST_SHA="${SPARK_MODEL_MANIFEST_SHA256:-}"
readonly SNAPSHOT_RECEIPT_SHA="${SPARK_MODEL_SNAPSHOT_RECEIPT_SHA256:-}"

if [[ "$(id -u)" == 0 ]]; then
  readonly DOCKER=(docker)
else
  readonly DOCKER=(sudo docker)
fi

production_stopped=0
spark_container_id=""
restore_failed=0

say() {
  printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"
}

die() {
  say "ERROR: $*" >&2
  return 1
}

sha256_file() {
  sha256sum -- "$1" | awk '{print $1}'
}

seal_sha256sums() {
  local root=$1
  local sumfile="$root/SHA256SUMS"
  (
    cd -- "$root" || exit 1
    # Hash paths relative to the run root.  This keeps SHA256SUMS verifiable
    # with `sha256sum -c SHA256SUMS` and avoids the absolute/relative path mixup
    # that can silently produce a partial or unusable archive.
    find . -type f ! -name SHA256SUMS -print0 |
      sort -z |
      xargs -0 -r sha256sum >"$sumfile"
    sha256sum -c "$sumfile" >/dev/null
  )
}

atomic_marker() {
  local target=$1
  shift
  local pending="${target}.pending.$$"
  printf '%s\n' "$@" >"$pending"
  mv -- "$pending" "$target"
}

container_exists() {
  "${DOCKER[@]}" inspect "$1" >/dev/null 2>&1
}

container_running() {
  [[ "$("${DOCKER[@]}" inspect --format '{{.State.Running}}' "$1" 2>/dev/null || true)" == true ]]
}

container_id() {
  "${DOCKER[@]}" inspect --format '{{.Id}}' "$1" 2>/dev/null || true
}

metric_values() {
  # Print running and waiting totals, while requiring both gauges to exist.
  # vLLM has emitted both labelled and unlabelled forms across releases.
  python3 -c '
import re
import sys

seen = {"running": False, "waiting": False}
totals = {"running": 0.0, "waiting": 0.0}
pattern = re.compile(
    r"^vllm:num_requests_(running|waiting)(?:\{[^}]*\})?\s+"
    r"([-+0-9.eE]+)\s*$"
)
for raw in sys.stdin:
    match = pattern.match(raw.strip())
    if match is None:
        continue
    key, value = match.groups()
    seen[key] = True
    totals[key] += float(value)
if not all(seen.values()):
    raise SystemExit("missing vLLM running/waiting gauge")
print("{:.12g} {:.12g}".format(totals["running"], totals["waiting"]))
'
}

assert_zero_requests() {
  local metrics values running waiting
  metrics="$(curl -fsS --max-time 10 "http://127.0.0.1:${1}/metrics")" || die "metrics endpoint unavailable on port $1"
  values="$(metric_values <<<"$metrics")" || die "vLLM metrics did not expose both request gauges on port $1"
  read -r running waiting <<<"$values"
  [[ "$running" == 0 && "$waiting" == 0 ]] || die "requests remain on port $1: running=$running waiting=$waiting"
}

assert_model_id() {
  local port=$1 expected=$2 payload
  payload="$(curl -fsS --max-time 10 "http://127.0.0.1:${port}/v1/models")" || return 1
  printf '%s\n' "$payload" |
    python3 -c '
import json
import sys

expected = sys.argv[1]
payload = json.load(sys.stdin)
ids = sorted(str(row.get("id")) for row in payload.get("data", []))
if ids != [expected]:
    raise SystemExit(f"served model IDs {ids!r} != {[expected]!r}")
' "$expected"
}

assert_loopback_port_free() {
  ! ss -H -ltn "sport = :${1}" | grep -q .
}

active_arc_services() {
  systemctl list-units --type=service --all --no-legend 'arc-*' |
    awk '$3 == "active" || $3 == "activating" {print $1}'
}

assert_service_ownership() {
  [[ "${SPARK_ALLOW_UNMANAGED_SERVICE:-0}" == 1 ]] && return 0
  mapfile -t active_services < <(active_arc_services)
  [[ "${#active_services[@]}" == 1 && "${active_services[0]}" == "$SERVICE_NAME" ]] ||
    die "ARC service ownership is not exclusive to $SERVICE_NAME: ${active_services[*]-none}"
}

assert_no_other_gpu_containers() {
  local cid name requests env_value
  while read -r cid; do
    [[ -n "$cid" ]] || continue
    name="$("${DOCKER[@]}" inspect --format '{{.Name}}' "$cid")"
    [[ "$name" == "/$PRODUCTION_CONTAINER" ]] && continue
    requests="$("${DOCKER[@]}" inspect --format '{{json .HostConfig.DeviceRequests}}' "$cid")"
    env_value="$("${DOCKER[@]}" inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$cid")"
    if [[ "$requests" != "null" && "$requests" != "[]" && "$requests" != "<no value>" ]]; then
      die "another running container requests a GPU: ${name#/}"
    fi
    if grep -Eq '^NVIDIA_VISIBLE_DEVICES=(all|[0-9])' <<<"$env_value"; then
      die "another running container advertises a GPU: ${name#/}"
    fi
  done < <("${DOCKER[@]}" ps -q)
}

gpu_state() {
  nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,power.draw \
    --format=csv,noheader
}

gpu_compute_pids() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null |
    tr -d '[:space:]' |
    grep -E '^[0-9]+$' || true
}

assert_production_identity() {
  [[ "$(container_id "$PRODUCTION_CONTAINER")" == "$PRODUCTION_CONTAINER_ID" ]] ||
    die "production container ID is not the preserved exact ID"
  container_running "$PRODUCTION_CONTAINER" || die "preserved production container is not running"
  curl -fsS --max-time 10 "http://127.0.0.1:${PRODUCTION_PORT}/health" >/dev/null ||
    die "preserved Qwen health endpoint failed"
  assert_model_id "$PRODUCTION_PORT" qwen38-nvfp4 || die "preserved Qwen model identity failed"
  assert_zero_requests "$PRODUCTION_PORT"
}

verify_snapshot() {
  [[ -f "$MODEL_MANIFEST" ]] || die "model manifest missing: $MODEL_MANIFEST"
  [[ -f "$SNAPSHOT_RECEIPT" ]] || die "snapshot completion receipt missing: $SNAPSHOT_RECEIPT"
  [[ -n "$MODEL_MANIFEST_SHA" ]] || die "set SPARK_MODEL_MANIFEST_SHA256; do not infer manifest identity"
  [[ -n "$SNAPSHOT_RECEIPT_SHA" ]] ||
    die "set SPARK_MODEL_SNAPSHOT_RECEIPT_SHA256; do not infer snapshot identity"
  [[ "$(sha256_file "$MODEL_MANIFEST")" == "$MODEL_MANIFEST_SHA" ]] ||
    die "model manifest SHA-256 does not match the supplied binding"
  [[ "$(sha256_file "$SNAPSHOT_RECEIPT")" == "$SNAPSHOT_RECEIPT_SHA" ]] ||
    die "snapshot receipt SHA-256 does not match the supplied binding"

  python3 - "$MODEL_MANIFEST" "$MODEL_PATH" "$SNAPSHOT_RECEIPT" "$MODEL_MANIFEST_SHA" <<'PY'
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys

manifest_path, model_root_text, receipt_path, manifest_sha = sys.argv[1:]
root = Path(model_root_text).resolve()
manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
if manifest.get("repo_id") != "XHToken/Spark-X2.5-4B":
    raise SystemExit("unexpected Spark repository")
if manifest.get("revision") != "1e4c2477f330d1f11304d0dc092a9dbf4075f470":
    raise SystemExit("unexpected Spark revision")
rows = manifest.get("files")
if not isinstance(rows, list) or len(rows) != 23:
    raise SystemExit(f"expected 23 manifest files, got {len(rows) if isinstance(rows, list) else rows!r}")
seen = set()
total = 0
for row in rows:
    if not isinstance(row, dict):
        raise SystemExit("manifest file row is not an object")
    raw = str(row.get("path", ""))
    relative = PurePosixPath(raw)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts or raw in seen:
        raise SystemExit(f"unsafe or duplicate manifest path: {raw!r}")
    seen.add(raw)
    target = root.joinpath(*relative.parts)
    if target.is_symlink() or not target.is_file():
        raise SystemExit(f"missing or symlinked model file: {target}")
    expected_size = int(row["size"])
    if target.stat().st_size != expected_size:
        raise SystemExit(f"size mismatch for {raw}")
    expected_sha = str(row.get("sha256") or row.get("lfs_sha256") or "")
    expected_git = str(row.get("git_blob_sha1") or "")
    if expected_sha:
        if len(expected_sha) != 64:
            raise SystemExit(f"invalid SHA-256 for {raw}")
        digest = hashlib.sha256()
        with target.open("rb") as handle:
            for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected_sha:
            raise SystemExit(f"SHA-256 mismatch for {raw}")
    elif expected_git:
        if len(expected_git) != 40:
            raise SystemExit(f"invalid Git blob SHA-1 for {raw}")
        digest = hashlib.sha1(usedforsecurity=False)
        digest.update(f"blob {expected_size}\0".encode())
        with target.open("rb") as handle:
            for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected_git:
            raise SystemExit(f"Git blob SHA-1 mismatch for {raw}")
    else:
        raise SystemExit(f"missing digest for {raw}")
    total += expected_size
if manifest.get("total_bytes") is not None and int(manifest["total_bytes"]) != total:
    raise SystemExit("manifest total_bytes mismatch")

config = json.loads((root / "config.json").read_text(encoding="utf-8"))
if config.get("model_type") != "spark2_5":
    raise SystemExit(f"unexpected model_type={config.get('model_type')!r}")
if config.get("architectures") != ["Spark2_5ForCausalLM"]:
    raise SystemExit(f"unexpected architectures={config.get('architectures')!r}")
if not (root / "chat_template.jinja").is_file():
    raise SystemExit("chat_template.jinja missing")

receipt = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
if receipt.get("status") != "complete":
    raise SystemExit("snapshot receipt is not complete")
if receipt.get("revision") != manifest["revision"]:
    raise SystemExit("snapshot receipt revision mismatch")
if receipt.get("source_manifest_sha256") != manifest_sha:
    raise SystemExit("snapshot receipt does not bind the model manifest")
if int(receipt.get("file_count", -1)) != len(rows):
    raise SystemExit("snapshot receipt file_count mismatch")
print(json.dumps({"files": len(rows), "total_bytes": total, "revision": manifest["revision"]}, sort_keys=True))
PY
}

image_preflight() {
  [[ -n "$SPARK_IMAGE" ]] || die "set SPARK_IMAGE to the built Spark image tag"
  [[ "$SPARK_IMAGE_ID" =~ ^sha256:[0-9a-f]{64}$ ]] ||
    die "set SPARK_IMAGE_ID to the full sha256 image ID"
  local actual_id actual_vllm_commit plugin_entrypoint
  actual_id="$("${DOCKER[@]}" image inspect --format '{{.Id}}' "$SPARK_IMAGE")" ||
    die "Spark image is not present locally: $SPARK_IMAGE"
  [[ "$actual_id" == "$SPARK_IMAGE_ID" ]] ||
    die "Spark image ID changed or is not the supplied binding: $actual_id"
  actual_vllm_commit="$("${DOCKER[@]}" image inspect --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$SPARK_IMAGE")"
  [[ "$actual_vllm_commit" == "$VLLM_COMMIT" ]] ||
    die "Spark image does not bind the tested vLLM commit: $actual_vllm_commit"
  # The already-built overlay predates the plugin-revision image label.  Its
  # exact image ID still immutably binds the installed bytes; additionally
  # require the native vLLM plugin entry point before touching production.
  plugin_entrypoint="$("${DOCKER[@]}" run --rm --entrypoint python3 "$SPARK_IMAGE" -c \
    'import importlib.metadata as m; print([(e.name, e.value) for e in m.entry_points(group="vllm.general_plugins") if e.name == "spark2_5"])')" ||
    die "could not inspect Spark plugin entry point in the exact image"
  [[ "$plugin_entrypoint" == "[('spark2_5', 'vllm_spark2_5_plugin:register')]" ]] ||
    die "unexpected Spark plugin entry point: $plugin_entrypoint"
}

wait_http_model() {
  local port=$1 model=$2 deadline now
  deadline=$((SECONDS + 900))
  while ((SECONDS < deadline)); do
    if curl -fsS --max-time 5 "http://127.0.0.1:${port}/health" >/dev/null 2>&1 &&
      assert_model_id "$port" "$model" >/dev/null 2>&1; then
      return 0
    fi
    sleep 5
  done
  now="$(date -u +%FT%TZ)"
  say "server did not become ready by $now; recent Spark logs follow" >&2
  "${DOCKER[@]}" logs --tail 200 "$SPARK_CONTAINER" >&2 || true
  return 1
}

write_preflight_receipt() {
  local root=$1
  python3 - "$root/PREFLIGHT.json" <<PY
import json
from pathlib import Path
import sys

payload = {
    "schema_version": "spark-x25-4b-controlled-tool-smoke-preflight-v1",
    "quality_claim": False,
    "model_repo": ${MODEL_REPO@Q},
    "model_revision": ${MODEL_REVISION@Q},
    "vllm_commit": ${VLLM_COMMIT@Q},
    "spark_plugin_commit": ${SPARK_PLUGIN_COMMIT@Q},
    "model_path": ${MODEL_PATH@Q},
    "model_manifest": ${MODEL_MANIFEST@Q},
    "model_manifest_sha256": ${MODEL_MANIFEST_SHA@Q},
    "snapshot_receipt": ${SNAPSHOT_RECEIPT@Q},
    "snapshot_receipt_sha256": ${SNAPSHOT_RECEIPT_SHA@Q},
    "spark_image": ${SPARK_IMAGE@Q},
    "spark_image_id": ${SPARK_IMAGE_ID@Q},
    "production_container": ${PRODUCTION_CONTAINER@Q},
    "production_container_id": ${PRODUCTION_CONTAINER_ID@Q},
    "production_port": int(${PRODUCTION_PORT@Q}),
    "spark_port": int(${SPARK_PORT@Q}),
    "spark_max_model_len": int(${SPARK_MAX_MODEL_LEN@Q}),
    "spark_max_num_seqs": int(${SPARK_MAX_NUM_SEQS@Q}),
    "spark_max_num_batched_tokens": int(${SPARK_MAX_NUM_BATCHED_TOKENS@Q}),
    "gpu_memory_utilization": float(${SPARK_GPU_MEMORY_UTILIZATION@Q}),
    "service_name": ${SERVICE_NAME@Q},
    "opencode_binary": ${OPENCODE_BIN@Q},
    "opencode_sha256": ${OPENCODE_SHA256@Q},
    "opencode_smoke_sha256": ${SMOKE_SHA@Q},
}
Path(sys.argv[1]).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
PY
}

restore_production() {
  local deadline
  if (( ! production_stopped )); then
    return 0
  fi
  say "restoring exact production container $PRODUCTION_CONTAINER"
  if ! container_exists "$PRODUCTION_CONTAINER" ||
    [[ "$(container_id "$PRODUCTION_CONTAINER")" != "$PRODUCTION_CONTAINER_ID" ]]; then
    say "production identity disappeared during handoff" >&2
    restore_failed=1
    return 1
  fi
  if ! "${DOCKER[@]}" start "$PRODUCTION_CONTAINER" >/dev/null; then
    say "docker start failed for exact production container" >&2
    restore_failed=1
    return 1
  fi
  deadline=$((SECONDS + 900))
  while ((SECONDS < deadline)); do
    if container_running "$PRODUCTION_CONTAINER" &&
      curl -fsS --max-time 5 "http://127.0.0.1:${PRODUCTION_PORT}/health" >/dev/null 2>&1 &&
      assert_model_id "$PRODUCTION_PORT" qwen38-nvfp4 >/dev/null 2>&1; then
      if assert_zero_requests "$PRODUCTION_PORT" >/dev/null 2>&1; then
        production_stopped=0
        atomic_marker "$OUTPUT_ROOT/SERVER_RESTORED" \
          "utc=$(date -u +%FT%TZ)" \
          "container=$PRODUCTION_CONTAINER" \
          "container_id=$PRODUCTION_CONTAINER_ID" \
          "requests_running=0" \
          "requests_waiting=0"
        say "exact Qwen production is healthy and idle again"
        return 0
      fi
    fi
    sleep 5
  done
  say "exact Qwen production did not return healthy and idle" >&2
  restore_failed=1
  return 1
}

cleanup() {
  local rc=$? current_id
  trap - EXIT INT TERM HUP
  set +e

  if [[ -n "$spark_container_id" ]]; then
    current_id="$(container_id "$SPARK_CONTAINER")"
    if [[ "$current_id" == "$spark_container_id" ]]; then
      say "stopping only the exact Spark smoke container $SPARK_CONTAINER"
      "${DOCKER[@]}" stop --time 120 "$SPARK_CONTAINER" >/dev/null 2>&1 || true
      # The name and ID were both checked immediately above; never use -f and
      # never remove the preserved production container here.
      "${DOCKER[@]}" rm "$SPARK_CONTAINER" >/dev/null 2>&1 || true
    elif [[ -n "$current_id" ]]; then
      say "Spark container name was reused by another ID; refusing removal" >&2
      rc=96
    fi
  fi

  if ((production_stopped)); then
    restore_production || rc=97
  fi
  if ((restore_failed)); then
    rc=97
  fi
  if [[ -d "$OUTPUT_ROOT" ]]; then
    if [[ "$rc" == 0 ]]; then
      atomic_marker "$OUTPUT_ROOT/AUDIT_COMPLETE" \
        "utc=$(date -u +%FT%TZ)" \
        "status=PASS" \
        "quality_claim=false" \
        "protocol=synthetic_native_opencode_tool_smoke" \
        "production_restored=true"
    else
      atomic_marker "$OUTPUT_ROOT/FAILED" "utc=$(date -u +%FT%TZ)" "rc=$rc"
    fi
    if ! seal_sha256sums "$OUTPUT_ROOT"; then
      say "failed to create or verify run-root SHA256SUMS" >&2
      rc=98
    fi
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM HUP

[[ "${SPARK_LAUNCH_CONFIRM:-}" == "I_UNDERSTAND_REMOTE_GPU" ]] ||
  die "refusing launch; set SPARK_LAUNCH_CONFIRM=I_UNDERSTAND_REMOTE_GPU only after review"
[[ "$(id -un)" == "$EXPECTED_USER" ]] || die "must run as $EXPECTED_USER"
[[ "$SPARK_PORT" =~ ^[0-9]+$ && "$SPARK_PORT" == 18000 ]] || die "Spark port is fixed at 18000"
[[ "$PRODUCTION_PORT" == 8000 ]] || die "production port must remain 8000"
[[ "$SPARK_GPU_MEMORY_UTILIZATION" =~ ^0\.[0-9]+$|^1(\.0+)?$ ]] ||
  die "invalid SPARK_GPU_MEMORY_UTILIZATION"
[[ -x "$BWRAP_BIN" ]] || die "Bubblewrap binary missing: $BWRAP_BIN"
[[ -x "$OPENCODE_BIN" ]] || die "OpenCode binary missing: $OPENCODE_BIN"
[[ "$OPENCODE_SHA256" =~ ^[0-9a-f]{64}$ ]] ||
  die "set SPARK_OPENCODE_SHA256 to the full lowercase SHA-256 digest"
[[ "$(sha256_file "$OPENCODE_BIN")" == "$OPENCODE_SHA256" ]] ||
  die "OpenCode binary SHA-256 does not match the supplied binding"
command -v curl >/dev/null 2>&1 || die "curl is required"
command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi is required"
command -v ss >/dev/null 2>&1 || die "ss is required"
command -v systemctl >/dev/null 2>&1 || die "systemctl is required"
"${DOCKER[@]}" info >/dev/null 2>&1 || die "Docker is unavailable"
assert_service_ownership
assert_loopback_port_free "$SPARK_PORT" || die "port $SPARK_PORT is already listening"
[[ ! -e "$OUTPUT_ROOT" ]] || die "refusing to overwrite output root: $OUTPUT_ROOT"
! container_exists "$SPARK_CONTAINER" || die "Spark container name already exists: $SPARK_CONTAINER"
verify_snapshot
image_preflight
assert_no_other_gpu_containers
assert_production_identity

mkdir -p "$OUTPUT_ROOT"
readonly SMOKE_SCRIPT="$REPO_ROOT/scripts/run_spark_x25_4b_opencode_tool_smoke_20260902.py"
[[ -f "$SMOKE_SCRIPT" ]] || die "missing OpenCode smoke script: $SMOKE_SCRIPT"
SMOKE_SHA="$(sha256_file "$SMOKE_SCRIPT")"
readonly SMOKE_SHA
write_preflight_receipt "$OUTPUT_ROOT"
gpu_state >"$OUTPUT_ROOT/GPU_BEFORE.csv"
"${DOCKER[@]}" image inspect "$SPARK_IMAGE" >"$OUTPUT_ROOT/spark_image.inspect.json"
"${DOCKER[@]}" inspect "$PRODUCTION_CONTAINER" >"$OUTPUT_ROOT/production_container.before.inspect.json"
atomic_marker "$OUTPUT_ROOT/STARTED" \
  "utc=$(date -u +%FT%TZ)" \
  "mode=synthetic_native_opencode_tool_smoke" \
  "model_repo=$MODEL_REPO" \
  "model_revision=$MODEL_REVISION" \
  "vllm_commit=$VLLM_COMMIT" \
  "spark_plugin_commit=$SPARK_PLUGIN_COMMIT" \
  "spark_image=$SPARK_IMAGE" \
  "spark_image_id=$SPARK_IMAGE_ID" \
  "spark_port=$SPARK_PORT" \
  "production_container=$PRODUCTION_CONTAINER" \
  "production_container_id=$PRODUCTION_CONTAINER_ID" \
  "arc_labels_or_hidden_outputs_supplied=false"

say "stopping only the exact zero-request Qwen production container"
"${DOCKER[@]}" stop --time 180 "$PRODUCTION_CONTAINER"
production_stopped=1
[[ "$(container_id "$PRODUCTION_CONTAINER")" == "$PRODUCTION_CONTAINER_ID" ]] ||
  die "production container identity changed after stop"
container_running "$PRODUCTION_CONTAINER" && die "production container is still running after stop"
if mapfile -t remaining_gpu_pids < <(gpu_compute_pids) && [[ "${#remaining_gpu_pids[@]}" != 0 ]]; then
  die "an unattributed GPU owner remains after stopping production: ${remaining_gpu_pids[*]}"
fi

say "starting isolated Spark vLLM server on loopback port $SPARK_PORT"
"${DOCKER[@]}" run -d \
  --name "$SPARK_CONTAINER" \
  --gpus "device=$SPARK_GPU_DEVICE" \
  --ipc=host \
  --shm-size=8g \
  --network host \
  -v "$MODEL_PATH:/models/Spark-X2.5-4B:ro" \
  "$SPARK_IMAGE" \
  --model /models/Spark-X2.5-4B \
  --host 127.0.0.1 \
  --port "$SPARK_PORT" \
  --dtype bfloat16 \
  --trust-remote-code \
  --served-model-name spark25 \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization "$SPARK_GPU_MEMORY_UTILIZATION" \
  --max-model-len "$SPARK_MAX_MODEL_LEN" \
  --max-num-seqs "$SPARK_MAX_NUM_SEQS" \
  --max-num-batched-tokens "$SPARK_MAX_NUM_BATCHED_TOKENS" \
  --enable-auto-tool-choice \
  --tool-call-parser spark25 \
  --chat-template /models/Spark-X2.5-4B/chat_template.jinja \
  >"$OUTPUT_ROOT/spark_container_id"
spark_container_id="$(tr -d '[:space:]' <"$OUTPUT_ROOT/spark_container_id")"
[[ "$spark_container_id" =~ ^[0-9a-f]{12,64}$ ]] || die "unexpected Spark container ID"
[[ "$(container_id "$SPARK_CONTAINER")" == "$spark_container_id" ]] ||
  die "Spark container ID changed immediately after start"
[[ "$("${DOCKER[@]}" inspect --format '{{.Image}}' "$SPARK_CONTAINER")" == "$SPARK_IMAGE_ID" ]] ||
  die "Spark container does not use the supplied image ID"

wait_http_model "$SPARK_PORT" spark25 || die "Spark server failed readiness"
assert_zero_requests "$SPARK_PORT"
"${DOCKER[@]}" inspect "$SPARK_CONTAINER" >"$OUTPUT_ROOT/spark_container.inspect.json"
"${DOCKER[@]}" logs "$SPARK_CONTAINER" >"$OUTPUT_ROOT/spark_server.ready.log" 2>&1 || true
gpu_state >"$OUTPUT_ROOT/GPU_SPARK_READY.csv"

say "running actual OpenCode 1.18.23 native tool smoke"
python3 -u "$REPO_ROOT/scripts/run_spark_x25_4b_opencode_tool_smoke_20260902.py" \
  --base-url "http://127.0.0.1:${SPARK_PORT}" \
  --opencode-bin "$OPENCODE_BIN" \
  --bwrap-bin "$BWRAP_BIN" \
  --expected-opencode-sha256 "$OPENCODE_SHA256" \
  --output-root "$OUTPUT_ROOT/opencode_smoke" \
  >"$OUTPUT_ROOT/opencode_smoke.log" 2>&1
[[ -f "$OUTPUT_ROOT/opencode_smoke/SMOKE_COMPLETE" ]] || die "OpenCode smoke did not produce SMOKE_COMPLETE"
gpu_state >"$OUTPUT_ROOT/GPU_AFTER_SMOKE.csv"
atomic_marker "$OUTPUT_ROOT/SPARK_TOOL_SMOKE_COMPLETE" \
  "utc=$(date -u +%FT%TZ)" \
  "status=PASS" \
  "quality_claim=false" \
  "opencode_version=1.18.23" \
  "spark_model=spark25" \
  "arc_labels_or_hidden_outputs_supplied=false"
say "Spark tool smoke passed; cleanup will restore Qwen production"
