#!/bin/bash
# Builds the arc2-jobs box image (20-Oct-2026): Google's Deep Learning VM (driver 580, NVIDIA container toolkit) plus
# docker and Kaggle's GPU image already pulled, so a box skips ~7 of its ~8 boot minutes. Runs once as the startup
# script of a throwaway Spot builder VM (no GPU needed), then shuts it down; an image is made from its disk.
# Progress goes to the serial console: gcloud compute instances get-serial-port-output <builder>
set -uo pipefail
exec > >(tee -a /var/log/arc2-build.log > /dev/ttyS0) 2>&1
say() { echo "ARC2BUILD $(date -u +%T) $*"; }
if [ -f /var/log/arc2-build-done ]; then say "already built"; exit 0; fi
IMAGE=gcr.io/kaggle-gpu-images/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461
say start
export DEBIAN_FRONTEND=noninteractive
for i in 1 2 3; do apt-get update -q && apt-get install -yq docker.io && break; sleep 20; done
command -v docker > /dev/null || { say "FAILED docker"; exit 1; }
systemctl enable --now docker
command -v nvidia-container-cli > /dev/null && say "toolkit present" || say "WARNING no nvidia toolkit"
for i in 1 2 3; do timeout 3600 docker pull "$IMAGE" && break; sleep 30; done
docker image inspect "$IMAGE" > /dev/null 2>&1 || { say "FAILED pull"; exit 1; }
say "pulled $(docker image inspect "$IMAGE" --format '{{.Size}}') bytes"
apt-get clean
rm -rf /var/lib/apt/lists/* /opt/arc2
sync
say "disk $(df -h / | tail -1)"
touch /var/log/arc2-build-done
say DONE
shutdown -h now
