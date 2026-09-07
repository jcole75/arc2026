#!/usr/bin/env bash
set -Eeuo pipefail

root=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_opencode_full_context_capture16_gh200b_20260902
bundle=/home/ubuntu/arc2026-staged/qwen38-opencode-full-context-capture16-20260902
panel=$bundle/eval_out/qwen38_opencode_full_context_capture16_prepared_20260902/panel.json
expected_container=f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943
unit=arc-gh200b-qwen38-opencode-full-context-capture16-20260902.service

[[ "$(id -un)" == ubuntu ]]
[[ -d "$root" && -s "$root/FAILED" && -s "$root/final.records.json" ]]
[[ ! -e "$root/REMOTE_GENERATION_COMPLETE" && ! -e "$root/SHA256SUMS" ]]
[[ ! -e "$root/TRANSPORT_PARTIAL_FINALIZED" ]]
grep -Fxq 'rc=1' "$root/FAILED"
[[ "$(systemctl is-active "$unit" 2>/dev/null || true)" != active ]]
for pattern in \
  '/scripts/run_nvarc_opencode_fallback\.py' \
  '/scripts/capture_openai_http_traffic\.py' \
  '/scripts/eval_opencode_precommit_reconcile_arc2\.py'; do
  if pgrep -af "$pattern" >/dev/null; then
    printf 'owned process is still active: %s\n' "$pattern" >&2
    exit 20
  fi
done
if ss -ltnH 'sport = :8001' | grep -q .; then
  printf 'capture port 8001 is still active\n' >&2
  exit 21
fi
[[ "$(sudo docker inspect --format '{{.Id}}' qwen38-nvfp4-opencode-taskgroup-c30)" == "$expected_container" ]]
[[ "$(sudo docker inspect --format '{{.State.Running}}' "$expected_container")" == true ]]
curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
for _ in 1 2; do
  curl -fsS --max-time 5 http://127.0.0.1:8000/metrics | python3 -c '
import re,sys
text=sys.stdin.read()
values=[float(x) for name in ("running","waiting") for x in re.findall(rf"^vllm:num_requests_{name}.*? ([0-9.]+)$",text,re.M)]
assert values and max(values)==0.0, values
'
  sleep 3
done

python3 - "$root" "$panel" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root, panel_path = map(Path, sys.argv[1:])
panel = json.loads(panel_path.read_text())
expected_tasks = panel["dev_task_ids"]
if expected_tasks != [
    "dbff022c", "bf45cf4b", "20270e3b", "78332cb0", "7b5033c1", "97d7923e",
    "b0039139", "6e453dd6", "dd6b8c4b", "8f3a5a89", "1ae2feb7", "247ef758",
    "7491f3cf", "1818057f", "291dc1e1", "f931b4a8",
]:
    raise SystemExit("capture panel identity changed")
document = json.loads((root / "final.records.json").read_text())
records = document.get("records")
if not isinstance(records, list) or len(records) != 24:
    raise SystemExit("final record count is not 24")
if {str(row.get("task_id")) for row in records} != set(expected_tasks):
    raise SystemExit("final records do not match the exact 16-task panel")
if (root / "records.json").read_bytes() != (root / "final.records.json").read_bytes():
    raise SystemExit("frozen final records differ from runner records")

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

capture_dirs = sorted(path for path in (root / "http_capture").iterdir() if path.is_dir())
rows = []
for expected_sequence, capture_dir in enumerate(capture_dirs, 1):
    request = json.loads((capture_dir / "request.json").read_text())
    result = json.loads((capture_dir / "result.json").read_text())
    if request.get("sequence") != expected_sequence or result.get("sequence") != expected_sequence:
        raise SystemExit(f"non-contiguous capture sequence at {capture_dir}")
    request_body = capture_dir / "request.body"
    response_body = capture_dir / "response.body"
    partial_response = capture_dir / "response.body.partial"
    is_broken_pipe = (
        result.get("complete") is False
        and result.get("error") == "BrokenPipeError: [Errno 32] Broken pipe"
        and result.get("method") == "POST"
        and str(result.get("path", "")).split("?", 1)[0] == "/v1/chat/completions"
    )
    if is_broken_pipe:
        if response_body.exists() or not partial_response.is_file():
            raise SystemExit(f"broken-pipe response layout changed at {capture_dir}")
        response_body = partial_response
    elif partial_response.exists():
        raise SystemExit(f"unexpected partial response at {capture_dir}")
    if not request_body.is_file() or not response_body.is_file():
        raise SystemExit(f"capture body missing at {capture_dir}")
    if request_body.stat().st_size != result.get("request_body_bytes"):
        raise SystemExit(f"request length mismatch at {capture_dir}")
    if response_body.stat().st_size != result.get("response_body_bytes"):
        raise SystemExit(f"response length mismatch at {capture_dir}")
    if sha256(request_body) != result.get("request_body_sha256"):
        raise SystemExit(f"request hash mismatch at {capture_dir}")
    if sha256(response_body) != result.get("response_body_sha256"):
        raise SystemExit(f"response hash mismatch at {capture_dir}")
    rows.append(result)

broken = [row for row in rows if not row.get("complete") or row.get("error")]
if len(rows) != 189 or len(broken) != 24:
    raise SystemExit(f"capture cardinality changed: total={len(rows)} broken={len(broken)}")
for row in broken:
    if not (
        row.get("complete") is False
        and row.get("error") == "BrokenPipeError: [Errno 32] Broken pipe"
        and row.get("method") == "POST"
        and str(row.get("path", "")).split("?", 1)[0] == "/v1/chat/completions"
        and int(row.get("upstream_status") or 0) == 200
        and int(row.get("response_body_bytes") or 0) > 0
    ):
        raise SystemExit(f"unexpected incomplete capture class: {row}")
complete = [row for row in rows if row.get("complete") and not row.get("error")]
complete_posts = [
    row for row in complete
    if row.get("method") == "POST" and str(row.get("path", "")).split("?", 1)[0] == "/v1/chat/completions"
]
if len(complete) != 165 or len(complete_posts) != 164:
    raise SystemExit("complete capture counts changed")
summary = {
    "format_version": 1,
    "status": "TRANSPORT_PARTIAL_FINALIZED",
    "original_failed_marker_preserved": True,
    "original_failure": (root / "FAILED").read_text().splitlines(),
    "generation_records_complete": True,
    "task_count": 16,
    "query_count": 24,
    "capture_transactions": len(rows),
    "complete_transactions": len(complete),
    "complete_chat_posts": len(complete_posts),
    "explicit_broken_pipe_transactions": len(broken),
    "explicit_broken_pipe_sequences": [int(row["sequence"]) for row in broken],
    "explicit_broken_pipe_response_bytes": sum(int(row["response_body_bytes"]) for row in broken),
    "salvage_boundary": (
        "partial streams are retained as evidence but excluded from behavior-cloning examples; "
        "every state-journal turn must independently match a complete captured response"
    ),
    "promotion": False,
}
(root / "transport_partial_summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n"
)
print(json.dumps(summary, sort_keys=True))
PY

printf 'status=transport_partial_finalized\noriginal_failed_marker_preserved=true\npromotion=false\n' \
  >"$root/TRANSPORT_PARTIAL_FINALIZED"
manifest_tmp=$(mktemp /tmp/qwen38-full-context-capture16-transport-partial.XXXXXX)
(cd "$root" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum) >"$manifest_tmp"
mv "$manifest_tmp" "$root/SHA256SUMS"
(cd "$root" && sha256sum -c --quiet SHA256SUMS)
sha256sum "$root/SHA256SUMS"
