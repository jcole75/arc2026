#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_harness_checkpoint_queue_holdout30_c15_fixed_20260921
mkdir "$ROOT"
for step in 12 19 34 48; do
  script="/tmp/launch_gh200_rlvr_harness_checkpoint_${step}_holdout30_c15_1h_fixed_20260921.sh"
  started=$(date +%s)
  set +e
  "$script" >"$ROOT/checkpoint_${step}.log" 2>&1
  rc=$?
  set -e
  python3 - "$ROOT" "$step" "$started" "$rc" <<'PY'
import json,pathlib,sys,time
root=pathlib.Path(sys.argv[1]); step=int(sys.argv[2]); started=int(sys.argv[3]); rc=int(sys.argv[4])
(root/f'checkpoint_{step}.queue_result.json').write_text(json.dumps({'step':step,'started_unix':started,'finished_unix':int(time.time()),'returncode':rc},indent=2)+'\n')
PY
  [[ "$rc" == 0 ]] || exit "$rc"
done
printf '%s\n' "$(date +%s)" > "$ROOT/TERMINAL"
