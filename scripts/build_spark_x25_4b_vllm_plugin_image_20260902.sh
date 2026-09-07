#!/usr/bin/env bash
set -Eeuo pipefail

# Build a hermetic Spark-X2.5 overlay without touching the preserved Qwen
# production image.  This script is intentionally local/staging-only: it does
# not SSH, start a GPU, download model weights, or mutate a remote host.

readonly VLLM_REPO="https://github.com/vllm-project/vllm.git"
readonly SPARK_PLUGIN_REPO="https://github.com/XHToken/Spark-plugin.git"
readonly VLLM_COMMIT="81efe7883f30582696b69f9b9ea93c4819a8c608"
readonly SPARK_PLUGIN_COMMIT="3e1040e63a5907e4c748a485d6795d739dcd5bd6"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly REPO_ROOT
readonly BUNDLE_ROOT="$REPO_ROOT/runtime/spark_x25_4b_20260902"
readonly SOURCE_MANIFEST="$REPO_ROOT/docs/experiments/spark_x25_4b_snapshot_manifest_20260902.json"

say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
die() { say "ERROR: $*" >&2; exit 2; }

usage() {
  cat <<'EOF'
Usage: build_spark_x25_4b_vllm_plugin_image_20260902.sh

Required environment (pin base image digests before a real build):
  SPARK_BUILD_BASE_IMAGE  value for upstream Dockerfile BUILD_BASE_IMAGE
  SPARK_FINAL_BASE_IMAGE  digest-pinned nvidia/cuda final base image

Optional environment:
  SPARK_IMAGE_TAG         final image tag (default is commit-derived)
  SPARK_BASE_IMAGE_TAG    intermediate image tag
  SPARK_BUILD_OUTPUT      receipt directory (default: eval_out/...)
  SPARK_VLLM_SOURCE_DIR   existing checkout at the exact vLLM commit
  SPARK_PLUGIN_SOURCE_DIR existing checkout at the exact plugin commit
  SPARK_KEEP_BUILD_DIR=1  retain the temporary Docker build context

The script builds the upstream vLLM `vllm-openai` target at the exact commit,
then installs Spark-plugin with --no-deps in a separate overlay image. It
requires an explicit digest-pinned final base image; it will not accept the
upstream Dockerfile's mutable CUDA default.
EOF
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  usage
  exit 0
fi

command -v git >/dev/null 2>&1 || die "git is required"
command -v docker >/dev/null 2>&1 || die "docker is required (not available in this workstation shell)"
docker buildx version >/dev/null 2>&1 || die "docker buildx is required for the pinned upstream Dockerfile"

[[ -n "${SPARK_BUILD_BASE_IMAGE:-}" ]] || die "set SPARK_BUILD_BASE_IMAGE to a digest-pinned builder image"
[[ -n "${SPARK_FINAL_BASE_IMAGE:-}" ]] || die "set SPARK_FINAL_BASE_IMAGE to a digest-pinned CUDA base image"
[[ "$SPARK_BUILD_BASE_IMAGE" == *@sha256:* ]] || die "SPARK_BUILD_BASE_IMAGE must include @sha256:"
[[ "$SPARK_FINAL_BASE_IMAGE" == *@sha256:* ]] || die "SPARK_FINAL_BASE_IMAGE must include @sha256:"
[[ -f "$BUNDLE_ROOT/Dockerfile" ]] || die "missing bundle Dockerfile: $BUNDLE_ROOT/Dockerfile"
[[ -f "$BUNDLE_ROOT/spark_plugin_cpu_smoke.py" ]] || die "missing CPU smoke fixture"
[[ -f "$SOURCE_MANIFEST" ]] || die "missing pinned Spark source manifest: $SOURCE_MANIFEST"

readonly short_vllm="${VLLM_COMMIT:0:12}"
readonly short_plugin="${SPARK_PLUGIN_COMMIT:0:12}"
readonly base_tag="${SPARK_BASE_IMAGE_TAG:-local/vllm-spark-base:${short_vllm}}"
readonly image_tag="${SPARK_IMAGE_TAG:-local/spark-x25-4b-vllm-plugin:vllm-${short_vllm}-plugin-${short_plugin}}"
readonly receipt_root="${SPARK_BUILD_OUTPUT:-$REPO_ROOT/eval_out/spark_x25_4b_runtime_build_20260902}"
[[ ! -e "$receipt_root" ]] || die "refusing to overwrite existing receipt root: $receipt_root"
mkdir -p "$receipt_root"

tmp_root="$(mktemp -d /tmp/spark-x25-build.XXXXXX)"
cleanup() {
  local rc=$?
  if [[ "${SPARK_KEEP_BUILD_DIR:-0}" != 1 ]]; then
    rm -rf -- "$tmp_root"
  else
    say "retained build context: $tmp_root"
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM HUP

clone_at() {
  local repo=$1 commit=$2 destination=$3
  git clone --filter=blob:none --no-checkout "$repo" "$destination"
  git -C "$destination" fetch --depth=1 origin "$commit"
  git -C "$destination" checkout --detach "$commit"
  [[ "$(git -C "$destination" rev-parse HEAD)" == "$commit" ]] || die "unexpected checkout for $destination"
}

if [[ -n "${SPARK_VLLM_SOURCE_DIR:-}" ]]; then
  [[ -d "$SPARK_VLLM_SOURCE_DIR/.git" ]] || die "SPARK_VLLM_SOURCE_DIR is not a git checkout"
  [[ "$(git -C "$SPARK_VLLM_SOURCE_DIR" rev-parse HEAD)" == "$VLLM_COMMIT" ]] || die "vLLM source checkout is not pinned"
  cp -a "$SPARK_VLLM_SOURCE_DIR" "$tmp_root/vllm"
else
  clone_at "$VLLM_REPO" "$VLLM_COMMIT" "$tmp_root/vllm"
fi
if [[ -n "${SPARK_PLUGIN_SOURCE_DIR:-}" ]]; then
  [[ -d "$SPARK_PLUGIN_SOURCE_DIR/.git" ]] || die "SPARK_PLUGIN_SOURCE_DIR is not a git checkout"
  [[ "$(git -C "$SPARK_PLUGIN_SOURCE_DIR" rev-parse HEAD)" == "$SPARK_PLUGIN_COMMIT" ]] || die "Spark plugin checkout is not pinned"
  cp -a "$SPARK_PLUGIN_SOURCE_DIR" "$tmp_root/Spark-plugin"
else
  clone_at "$SPARK_PLUGIN_REPO" "$SPARK_PLUGIN_COMMIT" "$tmp_root/Spark-plugin"
fi

mkdir -p "$tmp_root/overlay/runtime"
cp -- "$BUNDLE_ROOT/Dockerfile" "$tmp_root/overlay/Dockerfile"
cp -- "$BUNDLE_ROOT/spark_plugin_cpu_smoke.py" "$tmp_root/overlay/runtime/spark_plugin_cpu_smoke.py"
cp -- "$SOURCE_MANIFEST" "$tmp_root/spark_x25_4b_snapshot_manifest_20260902.json"
cp -a "$tmp_root/Spark-plugin" "$tmp_root/overlay/Spark-plugin"

git -C "$tmp_root/vllm" archive --format=tar "$VLLM_COMMIT" | sha256sum >"$receipt_root/vllm_source.archive.sha256"
git -C "$tmp_root/Spark-plugin" archive --format=tar "$SPARK_PLUGIN_COMMIT" | sha256sum >"$receipt_root/spark_plugin_source.archive.sha256"
printf '%s\n' "$VLLM_COMMIT" >"$receipt_root/vllm_commit"
printf '%s\n' "$SPARK_PLUGIN_COMMIT" >"$receipt_root/spark_plugin_commit"
printf '%s\n' "$SPARK_BUILD_BASE_IMAGE" >"$receipt_root/build_base_image"
printf '%s\n' "$SPARK_FINAL_BASE_IMAGE" >"$receipt_root/final_base_image"
sha256sum -- "$SOURCE_MANIFEST" >"$receipt_root/spark_snapshot_manifest.sha256"

say "building exact vLLM base target $base_tag"
docker buildx build \
  --progress=plain \
  --load \
  --target vllm-openai \
  --build-arg "BUILD_BASE_IMAGE=$SPARK_BUILD_BASE_IMAGE" \
  --build-arg "FINAL_BASE_IMAGE=$SPARK_FINAL_BASE_IMAGE" \
  --build-arg "VLLM_BUILD_COMMIT=$VLLM_COMMIT" \
  --build-arg "VLLM_IMAGE_TAG=$base_tag" \
  -t "$base_tag" \
  "$tmp_root/vllm" 2>&1 | tee "$receipt_root/vllm_base_build.log"

say "building isolated Spark overlay $image_tag"
docker buildx build \
  --progress=plain \
  --load \
  --pull=false \
  --build-arg "VLLM_BASE_IMAGE=$base_tag" \
  --build-arg "VLLM_COMMIT=$VLLM_COMMIT" \
  --build-arg "SPARK_PLUGIN_COMMIT=$SPARK_PLUGIN_COMMIT" \
  -t "$image_tag" \
  -f "$tmp_root/overlay/Dockerfile" \
  "$tmp_root/overlay" 2>&1 | tee "$receipt_root/spark_overlay_build.log"

docker image inspect "$base_tag" >"$receipt_root/base_image.inspect.json"
docker image inspect "$image_tag" >"$receipt_root/spark_image.inspect.json"
docker image inspect --format '{{.Id}}' "$image_tag" >"$receipt_root/spark_image_id"
docker image inspect --format '{{json .RepoDigests}}' "$image_tag" >"$receipt_root/spark_image_repo_digests.json"
printf 'utc=%s\nimage=%s\nbase_image=%s\nvllm_commit=%s\nspark_plugin_commit=%s\n' \
  "$(date -u +%FT%TZ)" "$image_tag" "$base_tag" "$VLLM_COMMIT" "$SPARK_PLUGIN_COMMIT" \
  >"$receipt_root/BUILD_COMPLETE"

say "build complete; image identity recorded in $receipt_root"
