#!/usr/bin/env bash
set -Eeuo pipefail

umask 022

readonly REPO_ID='XHToken/Spark-X2.5-4B'
readonly REVISION='1e4c2477f330d1f11304d0dc092a9dbf4075f470'
readonly BASE_URL="https://huggingface.co/${REPO_ID}/resolve/${REVISION}"
readonly MANIFEST='/home/ubuntu/arc2026-staged/spark_x25_4b_1e4c2477f330d1f11304d0dc092a9dbf4075f470/spark_x25_4b_hf_manifest_20260902.json'
readonly PARENT='/lambda/nfs/east-3/arc2026-drm/models'
readonly PARTIAL="${PARENT}/spark_x25_4b_${REVISION}.partial"
readonly FINAL="${PARENT}/spark_x25_4b_${REVISION}"
readonly LOCK='/lambda/nfs/east-3/arc2026-drm/models/.spark_x25_4b_download.lock'
readonly MIN_FREE_EXTRA_BYTES=$((2 * 1024 * 1024 * 1024))

say() {
  printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"
}

fail() {
  say "FAIL: $*" >&2
  return 1
}

manifest_rows() {
  /usr/bin/python3 - "$MANIFEST" <<'PY'
import json
import sys

from pathlib import PurePosixPath

manifest = json.load(open(sys.argv[1], encoding="utf-8"))
assert manifest["repo_id"] == "XHToken/Spark-X2.5-4B"
assert manifest["revision"] == "1e4c2477f330d1f11304d0dc092a9dbf4075f470"
files = manifest["files"]
assert isinstance(files, list) and files
seen = set()
for row in files:
    path = str(row["path"])
    assert path not in seen
    seen.add(path)
    parsed = PurePosixPath(path)
    assert not parsed.is_absolute() and ".." not in parsed.parts
    size = int(row["size"])
    sha256 = str(row["sha256"])
    assert size >= 0 and len(sha256) == 64
    print(f"{path}\t{size}\t{sha256}")
PY
}

expected_total() {
  /usr/bin/python3 - "$MANIFEST" <<'PY'
import json
import sys

manifest = json.load(open(sys.argv[1], encoding="utf-8"))
print(sum(int(row["size"]) for row in manifest["files"]))
PY
}

file_ok() {
  local path=$1 expected_size=$2 expected_sha=$3 actual_size actual_sha
  [[ -f "$path" ]] || return 1
  actual_size=$(stat -c '%s' -- "$path")
  [[ "$actual_size" == "$expected_size" ]] || return 1
  actual_sha=$(sha256sum -- "$path" | awk '{print $1}')
  [[ "$actual_sha" == "$expected_sha" ]]
}

preserve_bad() {
  local path=$1 stamp
  stamp=$(date -u +%Y%m%dT%H%M%SZ)
  mv -- "$path" "${path}.bad.${stamp}.$$"
}

verify_tree() {
  local root=$1 path size sha
  while IFS=$'\t' read -r path size sha; do
    [[ -n "$path" ]] || continue
    if ! file_ok "$root/$path" "$size" "$sha"; then
      say "verification failed: $root/$path"
      return 1
    fi
  done < <(manifest_rows)
}

write_sums() {
  local root=$1 path size sha tmp
  tmp="$root/SHA256SUMS.tmp.$$"
  : >"$tmp"
  while IFS=$'\t' read -r path size sha; do
    [[ -n "$path" ]] || continue
    printf '%s  %s\n' "$sha" "$path" >>"$tmp"
  done < <(manifest_rows)
  mv -- "$tmp" "$root/SHA256SUMS"
  (cd "$root" && sha256sum -c --quiet SHA256SUMS)
}

write_complete_marker() {
  local root=$1 manifest_sha total_bytes marker_tmp
  manifest_sha=$(sha256sum -- "$MANIFEST" | awk '{print $1}')
  total_bytes=$(expected_total)
  marker_tmp="$root/DOWNLOAD_COMPLETE.tmp.$$"
  {
    printf 'status=complete\n'
    printf 'repo_id=%s\n' "$REPO_ID"
    printf 'revision=%s\n' "$REVISION"
    printf 'manifest_sha256=%s\n' "$manifest_sha"
    printf 'total_bytes=%s\n' "$total_bytes"
    printf 'file_count=%s\n' "$(manifest_rows | wc -l)"
    printf 'completed_utc=%s\n' "$(date -u +%FT%TZ)"
  } >"$marker_tmp"
  mv -- "$marker_tmp" "$root/DOWNLOAD_COMPLETE"
}

on_exit() {
  local rc=$?
  trap - EXIT
  if ((rc != 0)) && [[ -d "$PARTIAL" ]]; then
    {
      printf 'status=failed\n'
      printf 'repo_id=%s\n' "$REPO_ID"
      printf 'revision=%s\n' "$REVISION"
      printf 'failed_utc=%s\n' "$(date -u +%FT%TZ)"
      printf 'rc=%s\n' "$rc"
    } >"$PARTIAL/DOWNLOAD_FAILED.$$" || true
  fi
  exit "$rc"
}
trap on_exit EXIT

[[ "$(id -un)" == ubuntu ]] || fail "must run as ubuntu"
[[ -f "$MANIFEST" ]] || fail "manifest missing: $MANIFEST"
[[ ! -L "$PARTIAL" && ! -L "$FINAL" ]] || fail "refusing symlinked model path"
command -v curl >/dev/null || fail "curl is required"
command -v sha256sum >/dev/null || fail "sha256sum is required"
command -v flock >/dev/null || fail "flock is required"

exec 9>"$LOCK"
flock -n 9 || { say 'another Spark download owner is active'; exit 75; }

manifest_sha=$(sha256sum -- "$MANIFEST" | awk '{print $1}')
total_bytes=$(expected_total)
file_count=$(manifest_rows | wc -l)
say "repo=$REPO_ID revision=$REVISION files=$file_count expected_bytes=$total_bytes"
say "partial=$PARTIAL"
say "final=$FINAL"

if [[ -d "$FINAL" ]]; then
  if [[ -f "$FINAL/DOWNLOAD_COMPLETE" ]]; then
    grep -Fxq "revision=$REVISION" "$FINAL/DOWNLOAD_COMPLETE" || fail "final marker revision mismatch"
    grep -Fxq "manifest_sha256=$manifest_sha" "$FINAL/DOWNLOAD_COMPLETE" || fail "final marker manifest mismatch"
    verify_tree "$FINAL" || fail "completed final tree failed verification"
    say 'already complete and verified'
    exit 0
  fi
  say 'recovering final directory published before its completion marker'
  verify_tree "$FINAL" || fail "unmarked final tree failed verification; refusing overwrite"
  write_sums "$FINAL"
  write_complete_marker "$FINAL"
  say 'recovered and marked verified final directory'
  exit 0
fi

[[ ! -e "$FINAL" ]] || fail "final path exists and is not a directory; refusing overwrite"

mkdir -p "$PARTIAL"
[[ -d "$PARTIAL" ]] || fail "partial path is not a directory"
avail_bytes=$(df --output=avail -B1 "$PARENT" | tail -n 1 | tr -d '[:space:]')
required_free=$((total_bytes + MIN_FREE_EXTRA_BYTES))
((avail_bytes >= required_free)) || fail "insufficient NFS space: available=$avail_bytes required=$required_free"

while IFS=$'\t' read -r path size sha; do
  [[ -n "$path" ]] || continue
  target="$PARTIAL/$path"
  part="$target.part"
  mkdir -p -- "$(dirname -- "$target")"

  if file_ok "$target" "$size" "$sha"; then
    say "verified existing $path"
    continue
  elif [[ -e "$target" ]]; then
    say "preserving mismatched target $path"
    preserve_bad "$target"
  fi

  for attempt in 1 2; do
    if [[ -f "$part" ]]; then
      part_size=$(stat -c '%s' -- "$part")
      if ((part_size > size)); then
        say "preserving oversized partial $path size=$part_size expected=$size"
        preserve_bad "$part"
      elif ((part_size == size)) && file_ok "$part" "$size" "$sha"; then
        mv -- "$part" "$target"
        break
      elif ((part_size == size)); then
        say "preserving same-size mismatched partial $path"
        preserve_bad "$part"
      fi
    fi
    say "downloading $path (attempt $attempt/2; resumable)"
    curl --fail --location --retry 8 --retry-delay 10 --retry-all-errors \
      --continue-at - --output "$part" "$BASE_URL/$path?download=true"
    if file_ok "$part" "$size" "$sha"; then
      mv -- "$part" "$target"
      break
    fi
    say "hash/size mismatch after download for $path"
    preserve_bad "$part"
    ((attempt < 2)) || fail "official file failed verification: $path"
  done
  file_ok "$target" "$size" "$sha" || fail "target verification failed: $path"
  say "verified $path size=$size sha256=$sha"
done < <(manifest_rows)

verify_tree "$PARTIAL" || fail 'partial tree verification failed'
write_sums "$PARTIAL"
say 'all files verified in partial tree; atomically publishing final directory'
mv -- "$PARTIAL" "$FINAL"
verify_tree "$FINAL" || fail 'published final tree verification failed'
write_sums "$FINAL"
write_complete_marker "$FINAL"
[[ -f "$FINAL/DOWNLOAD_COMPLETE" ]] || fail 'completion marker missing after publish'
say 'Spark model download complete and atomically marked verified'
