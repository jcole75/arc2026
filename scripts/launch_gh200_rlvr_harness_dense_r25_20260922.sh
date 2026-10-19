#!/usr/bin/env bash
set -euo pipefail

host=${GH200_HOST:-ubuntu@192.222.56.189}
repo=$(cd "$(dirname "$0")/.." && pwd)
root=/lambda/nfs/east-3/arc2026-drm/runs
run=$root/arc2_rlvr_harness_dense_r25_20260922
base=$root/arc2_rlvr_harness_dense_r22_20260921/bundle
python=$root/arc2_rlvr_setup_20260917_r1/venv-lego/bin/python
unit=arc-rlvr-harness-dense-r25-20260922

ssh "$host" "test \"\$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sed '/^$/d' | wc -l)\" -eq 0"
ssh "$host" "rm -rf '$run' && mkdir -p '$run/bundle/rlvr' '$run/work/smoke' && cp -a '$base/harness' '$run/bundle/' && cp -a '$base/rlvr/'*.py '$run/bundle/rlvr/'"
scp "$repo/scripts/rlvr_harness_adaptation_update.py" "$host:$run/bundle/rlvr/rlvr_harness_adaptation_update.py"

ssh "$host" "cat > '$run/RUN.sh'" <<'REMOTE'
#!/usr/bin/env bash
set -euo pipefail
root=/lambda/nfs/east-3/arc2026-drm/runs
run=$root/arc2_rlvr_harness_dense_r25_20260922
prior=$root/arc2_rlvr_harness_dense_r24_20260922/work/campaign
python=$root/arc2_rlvr_setup_20260917_r1/venv-lego/bin/python
smoke=$run/work/smoke
campaign=$run/work/campaign

cat > "$run/STATUS.json" <<JSON
{"phase":"validating_repaired_gate_on_candidate_58","verified_checkpoint":57}
JSON
"$python" "$run/bundle/rlvr/rlvr_harness_adaptation_update.py" \
  --group "$prior/group_011/GROUP.json" \
  --adapter "$prior/update_057/policy_adapter" \
  --optimizer "$prior/update_057/optimizer.pt" \
  --output "$smoke/update_058" --lr 2e-6 --max-sequence-tokens 20000 \
  > "$smoke/update_058.log" 2>&1
test "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$smoke/update_058/RESULT.json")" = PASS
date +%s > "$smoke/TERMINAL"
cat > "$run/STATUS.json" <<JSON
{"phase":"candidate_58_verified_continuing_to_62","verified_checkpoint":58}
JSON
exec "$python" -u "$run/bundle/rlvr/run_rlvr_harness_continuation_20260920.py" \
  --source "$run/bundle/harness" --output "$campaign" \
  --updates 4 --max-groups 20 --seconds 600 --seed 20260929 \
  --predecessor "$smoke" \
  --initial-adapter "$smoke/update_058/policy_adapter" \
  --initial-optimizer "$smoke/update_058/optimizer.pt" --initial-update 58 \
  --exclude-campaign "$root/arc2_rlvr_harness_dense_r16_20260920/work/campaign" \
  --exclude-campaign "$root/arc2_rlvr_harness_dense_r17_20260920/work/continuation/smoke" \
  --exclude-campaign "$root/arc2_rlvr_harness_dense_r17_20260920/work/continuation/campaign" \
  --exclude-campaign "$root/arc2_rlvr_harness_dense_r18_20260921/work/campaign" \
  --exclude-campaign "$root/arc2_rlvr_harness_dense_r19_20260921/work/campaign" \
  --exclude-campaign "$root/arc2_rlvr_harness_dense_r22_20260921/work/campaign" \
  --exclude-campaign "$root/arc2_rlvr_harness_dense_r23_20260922/work/campaign" \
  --exclude-campaign "$root/arc2_rlvr_harness_dense_r24_20260922/work/campaign"
REMOTE
ssh "$host" "chmod +x '$run/RUN.sh'; systemctl --user reset-failed '$unit.service' 2>/dev/null || true; systemd-run --user --unit='$unit' --collect bash '$run/RUN.sh'"
