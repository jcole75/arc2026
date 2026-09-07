#!/usr/bin/env bash
set -Eeuo pipefail
bundle=${1:?frozen bundle}
root=${2:?unique root}
[[ ! -e "$root" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
mountpoint -q /lambda/nfs/east-3
mkdir "$root"
cp "$bundle/PLAN.json" "$root/STARTED.json"
server=qwen38-nvfp4-opencode-taskgroup-c30
owned=false
cleanup() {
  rc=$?; trap - EXIT
  if [[ "$owned" == true ]]; then sudo docker stop --time 30 "$server" >/dev/null || true; fi
  if [[ "$rc" != 0 ]]; then printf '%s\n' "$rc" > "$root/FAILED"; fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' TERM
for replicate in 0 1; do
 for mode in fast screened; do
  [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]
  [[ "$(sudo docker inspect --format '{{.State.Running}}' "$server")" == false ]]
  arm="$root/$mode-r$replicate"
  extra=()
  [[ "$mode" != screened ]] || extra+=(--screen)
  mkdir "$arm"
  python3 -c 'import time; print(time.time())' > "$arm/GLOBAL_STARTED_UNIX"
  sudo docker inspect "$server" > "$arm/container_before.json"
  owned=true
  sudo docker start "$server" > "$arm/server_start.txt"
  ready=false
  for _ in $(seq 1 120); do
    if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then ready=true; break; fi
    sleep 5
  done
  [[ "$ready" == true ]]
  remaining=$(python3 -c 'import time,sys; print(max(1,int(1800-(time.time()-float(open(sys.argv[1]).read())))))' "$arm/GLOBAL_STARTED_UNIX")
  set +e
  timeout --signal=TERM --kill-after=30 "$remaining" /lambda/nfs/east-3/arc2026-drm/venv/bin/python "$bundle/run_arc_efficiency.py" \
    --challenges "$bundle/challenges.json" --root "$arm" --replicate "$replicate" "${extra[@]}" > "$arm/run.log" 2>&1
  rc=$?
  set -e
  printf '%s\n' "$rc" > "$arm/GENERATION_EXIT_CODE"
  [[ "$rc" == 0 || "$rc" == 124 ]]
  date -Is > "$arm/GENERATION_FROZEN"
  sudo docker stop --time 30 "$server" > "$arm/server_stop.txt"
  owned=false
 done
done
date -Is > "$root/ALL_ARMS_FROZEN"
