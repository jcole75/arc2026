#!/bin/bash
# arc2-jobs box (20-Oct-2026). One Spot 4x L4 box runs a user's .ipynb / .py / .sh from their upload the way Kaggle
# runs a notebook:
#   - Kaggle's GPU image; the upload at /kaggle/input/job/ (read-only), mounts at /kaggle/input/<name>/
#   - outputs in /kaggle/working, copied to the bucket every 5 minutes and at the end; after a preemption the next
#     box starts with them put back
#   - no network unless the job asks; with network, still no route to this box's credentials or private networks
#   - stopped at the job's hours limit; DONE.json (why, exit code) is written last, then the box shuts down
# The box's account can touch only its user's folders in the bucket (box_agent.py names exact objects).
# Metadata: arc2-agent (box_agent.py), arc2-bucket, arc2-attempt-root, arc2-run-id.
set -uo pipefail
exec >> /var/log/arc2-box.log 2>&1
K=/opt/arc2
R=/kaggle-root
mkdir -p "$K" "$R/input" "$R/working"
meta() { curl -sf -H 'Metadata-Flavor: Google' "http://metadata.google.internal/computeMetadata/v1/instance/$1"; }
if [ -f "$K/started" ]; then   # a reboot must not run the job a second time over the same outputs
  echo "second boot: stopping"
  shutdown -h now
  exit 0
fi
touch "$K/started"
meta attributes/arc2-agent > "$K/agent.py" || { echo "no agent"; shutdown -h now; exit 0; }
ARC2_BUCKET=$(meta attributes/arc2-bucket)
ROOT=$(meta attributes/arc2-attempt-root)
RUN_ID=$(meta attributes/arc2-run-id)
export ARC2_BUCKET
A() { /usr/bin/python3 "$K/agent.py" "$@"; }
phase() {
  printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$(cut -d' ' -f1 /proc/uptime)" "$1" >> "$K/phases.tsv"
  timeout 60 /usr/bin/python3 "$K/agent.py" put "$K/phases.tsv" "$ROOT/phases.tsv" > /dev/null 2>&1 || true
}
SYNC_PID=""
finish() {  # finish WHY OK [EXIT_CODE]
  phase "finish $1"
  [ -n "$SYNC_PID" ] && kill "$SYNC_PID" 2> /dev/null
  timeout 3600 /usr/bin/python3 "$K/agent.py" sync "$R/working" "$ROOT" || echo "final sync failed"
  timeout 120 /usr/bin/python3 "$K/agent.py" put /var/log/arc2-box.log "$ROOT/vm.log" || true
  /usr/bin/python3 "$K/agent.py" done "$ROOT" "$1" "$2" "${3:-}" "$RUN_ID"
  shutdown -h now
  exit 0
}
phase "start $RUN_ID $(meta zone | awk -F/ '{print $NF}')"
A get "$ROOT/spec.json" "$K/spec.json" || finish spec_failed false
SPEC() { /usr/bin/python3 "$K/agent.py" spec "$K/spec.json" "$1"; }
HOURS=$(SPEC hours)
NETWORK=$(SPEC network)
IMAGE=$(SPEC container_image)

# GPU driver, docker and the NVIDIA container toolkit: Deep Learning VM images ship them (the driver may still be
# installing on first boot); anything missing is installed here.
for _ in $(seq 1 90); do nvidia-smi -L > /dev/null 2>&1 && break; sleep 10; done
nvidia-smi -L > "$K/gpus.txt" 2>&1 || finish gpu_missing false
phase "host gpus $(grep -c '^GPU' "$K/gpus.txt")"
if ! command -v docker > /dev/null; then
  (apt-get update -q && apt-get install -yq docker.io) || finish docker_missing false
fi
if ! command -v nvidia-container-cli > /dev/null; then
  (curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
     | gpg --batch --yes --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg \
   && curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
     | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
     > /etc/apt/sources.list.d/nvidia-container-toolkit.list \
   && apt-get update -q && apt-get install -yq nvidia-container-toolkit \
   && nvidia-ctk runtime configure --runtime=docker && systemctl restart docker) || finish toolkit_missing false
fi
phase docker_ready

(timeout 2400 docker pull "$IMAGE" > "$K/pull.log" 2>&1) &
PULL=$!
A inputs "$K/spec.json" "$R/input" || finish inputs_failed false
phase inputs_ready
A restore "$K/spec.json" "$R/working" || finish restore_failed false
phase "restored $(find "$R/working" -type f | wc -l) files"
wait "$PULL" || finish image_pull_failed false
phase image_ready
docker run --rm --gpus all --network none --entrypoint bash "$IMAGE" -c 'nvidia-smi -L' > "$K/preflight.txt" 2>&1 \
  || finish preflight_failed false
phase "container gpus $(grep -c '^GPU' "$K/preflight.txt")"

NETFLAG="--network none"
if [ "$NETWORK" = true ]; then
  # Filter only what leaves the container (-i docker0): replies to it must pass, and the metadata server, GCE's DNS
  # (169.254.169.254) and private ranges stay unreachable; containers resolve names through public DNS.
  for net in 169.254.0.0/16 10.0.0.0/8 172.16.0.0/12 192.168.0.0/16 100.64.0.0/10; do
    iptables -I DOCKER-USER -i docker0 -d "$net" -j REJECT || finish firewall_failed false
  done
  NETFLAG="--network bridge --dns 8.8.8.8 --dns 1.1.1.1"
fi
A envfile "$K/spec.json" "$K/env.list" || finish spec_failed false
ENTRY=$(SPEC entry)
GPU_DEVS=""
for d in /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidia-modeset /dev/nvidia[0-9]*; do
  [ -e "$d" ] && GPU_DEVS="$GPU_DEVS --device $d"
done
(while true; do
   sleep 300
   timeout 1800 /usr/bin/python3 "$K/agent.py" sync "$R/working" "$ROOT" >> "$K/sync.log" 2>&1
   /usr/bin/python3 "$K/agent.py" progress "$R/working" "$K/progress.json" \
     && timeout 60 /usr/bin/python3 "$K/agent.py" put "$K/progress.json" "$ROOT/progress.json" > /dev/null 2>&1
 done) &
SYNC_PID=$!
# The entry path reaches the container as a variable, never pasted into the command line.
# shellcheck disable=SC2086,SC2016
docker run -d --name box --gpus all $GPU_DEVS $NETFLAG --shm-size=64g --ulimit memlock=-1 \
  --env-file "$K/env.list" -e "ARC2_ENTRY=$ENTRY" -e KAGGLE_KERNEL_RUN_TYPE=Batch \
  -v "$R/input:/kaggle/input:ro" -v "$R/working:/kaggle/working" -w /kaggle/working --entrypoint bash "$IMAGE" -c '
    set -o pipefail
    f="/kaggle/input/job/$ARC2_ENTRY"
    case "$ARC2_ENTRY" in
      *.ipynb) jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
                 --ExecutePreprocessor.kernel_name=python3 --output-dir /kaggle/working --output __notebook__.ipynb "$f" ;;
      *.py)    python3 -u "$f" ;;
      *.sh)    bash "$f" ;;
      *)       echo "entry must be .ipynb, .py or .sh"; exit 2 ;;
    esac 2>&1 | tee -a /kaggle/working/run.log' > /dev/null || finish docker_run_failed false
phase "running (network $NETWORK, limit $HOURS h)"
/usr/bin/python3 "$K/agent.py" progress "$R/working" "$K/progress.json" \
  && timeout 60 /usr/bin/python3 "$K/agent.py" put "$K/progress.json" "$ROOT/progress.json" > /dev/null 2>&1
SECS=$(/usr/bin/python3 -c "import sys; print(int(float(sys.argv[1]) * 3600))" "$HOURS")
RC=$(timeout "$SECS" docker wait box)
if [ $? -eq 124 ]; then
  docker stop -t 120 box > /dev/null 2>&1
  RC=$(docker wait box 2> /dev/null || true)
  WHY=time_limit
else
  WHY=exited
fi
docker rm box > /dev/null 2>&1 || true
phase "ended $WHY exit ${RC:-?}"
finish "$WHY" true "$RC"
