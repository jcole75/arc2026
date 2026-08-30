#!/usr/bin/env bash
set -euo pipefail

checkpoint=/media/jcole75/8T/arc2026-runs/qwen38-27b-fp8-vast-tp2-stage1-20260828/quality_medium_identity_holdout15_65k_c2/result.checkpoint.json
eval_unit=arc-vast-qwen38-fp8-mtp1-65k-c2-transition-now-20260828.service
expected_pid=2143618
expected_starttime=32736341
archive_unit=arc-vast-qwen38-fp8-quality-archive-48962813-20260828.service
archive_timer=arc-vast-qwen38-fp8-quality-archive-48962813-20260828.timer
destroy_unit=arc-vast-qwen38-fp8-tp2-stage1-48962813-destroy-final.service
destroy_timer=arc-vast-qwen38-fp8-tp2-stage1-48962813-destroy-final.timer

log() {
  printf '[%s] %s\n' "$(date -Is)" "$*"
}

while systemctl --user is-active --quiet "$eval_unit"; do
  if [[ -s "$checkpoint" ]]; then
    set +e
    /home/jcole75/arc2026/.venv/bin/python - "$checkpoint" <<'PY'
import json
from pathlib import Path
import sys

rollouts = json.loads(Path(sys.argv[1]).read_text()).get("rollouts") or []
if len(rollouts) < 4:
    raise SystemExit(2)
first_four = rollouts[:4]
has_candidate = any(
    isinstance(row.get("canonical_att1"), list)
    or isinstance(row.get("canonical_att2"), list)
    for row in first_four
)
raise SystemExit(0 if has_candidate else 10)
PY
    decision=$?
    set -e
    case "$decision" in
      0)
        log "at least one of the first four 65K rollouts has a valid candidate; leaving the bounded quality arm running"
        exit 0
        ;;
      10)
        current_pid=$(systemctl --user show "$eval_unit" --property=MainPID --value)
        current_starttime=$(awk '{print $22}' "/proc/$current_pid/stat" 2>/dev/null || true)
        if [[ "$current_pid" != "$expected_pid" || "$current_starttime" != "$expected_starttime" ]]; then
          log "refusing early stop: evaluator identity changed to pid=$current_pid starttime=$current_starttime"
          exit 1
        fi
        log "first four 65K rollouts produced no candidate; stopping only exact evaluator pid=$current_pid"
        systemctl --user stop "$eval_unit"
        while systemctl --user is-active --quiet "$eval_unit"; do sleep 2; done
        log "starting immediate evidence archive"
        systemctl --user start "$archive_unit"
        while systemctl --user is-active --quiet "$archive_unit"; do sleep 2; done
        if [[ "$(systemctl --user show "$archive_unit" --property=Result --value)" != success ]]; then
          log "archive failed; preserving instance and scheduled safety timers"
          exit 1
        fi
        log "archive succeeded; destroying exact Vast instance through the label guard"
        systemctl --user start "$destroy_unit"
        while systemctl --user is-active --quiet "$destroy_unit"; do sleep 2; done
        if [[ "$(systemctl --user show "$destroy_unit" --property=Result --value)" == success ]]; then
          systemctl --user stop "$archive_timer" "$destroy_timer"
          log "exact Vast instance destroyed; obsolete safety timers stopped"
          exit 0
        fi
        log "destroy guard did not succeed; leaving the scheduled destroy timer in place"
        exit 1
        ;;
      2)
        ;;
      *)
        log "checkpoint gate failed with rc=$decision; leaving the evaluator and timers untouched"
        exit 1
        ;;
    esac
  fi
  sleep 30
done

log "evaluator reached its ordinary terminal before the four-query no-candidate gate"
