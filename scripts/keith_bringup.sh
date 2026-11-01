#!/bin/bash
# Bring up the async RL run on Keith's 8x B300 from this machine (Lattice 31-Oct; the GH200 is gone, so the kit goes from here).
# Keith's node is compute only: we send the kit, it builds its own images and downloads the public model there.
#   usage: H=user@host [P=22] bash scripts/keith_bringup.sh check|send|setup|launch [run_async args, e.g. MODEL=k256 EXTRA=nvarc]
# check : GPUs, disk, RAM, docker, leftovers from 10-30 (kit dirs, images, downloaded models)
# send  : the kit tar (536 MB) + sha256, unpacked to $ROOT/gb300_kit (keeps an existing work/ dir with models)
# setup : DOCKER="sudo docker" setup.sh (images, 121 GB model, prunes, smoke) in a detached tmux session; poll with check
# launch: run_async.sh with the given args + monitor.py, both in tmux
set -u
H=${H:?H=user@host}; P=${P:-22}; ROOT=${ROOT:-\$HOME}; MODE=${1:?check|send|setup|launch}; shift || true
KEY=$HOME/.ssh/arc2_gb300_ed25519
KIT=/media/jcole75/8T/arc2026-runs/runs_20261031/kit/gb300_kit_step47.tar
SHA=42f9bb8fd6be28b3ca3101f05403e18f3e6aa9978c819169a9b112eda0391aad
S="ssh -i $KEY -p $P -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 $H"
case $MODE in
check)
  $S 'echo "== host"; uname -m; nproc; free -g | head -2; echo "== gpu"; nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
      echo "== disk"; df -h $HOME / 2>/dev/null | tail -n +1; echo "== docker"; (docker info >/dev/null 2>&1 && echo docker ok) || (sudo -n docker info >/dev/null 2>&1 && echo "sudo docker ok") || echo "docker NOT usable"
      (sudo -n docker images 2>/dev/null || docker images 2>/dev/null) | grep -E "vllm-openai|moeprune" ; echo "== leftovers"; ls -d $HOME/gb300_kit* $HOME/*/gb300_kit 2>/dev/null
      for d in $HOME/gb300_kit/work/models/*; do [ -e "$d" ] && echo "$d $(du -sh $d 2>/dev/null | cut -f1) $(ls $d/.complete $d/PRUNE_RECEIPT.json 2>/dev/null | xargs -n1 basename 2>/dev/null | tr "\n" " ")"; done
      tmux ls 2>/dev/null; tail -3 $HOME/gb300_kit/work/runs/smoke/kit.txt 2>/dev/null' ;;
send)
  echo "$SHA  $(basename $KIT)" > /tmp/kit.sha256
  scp -i $KEY -P $P -o StrictHostKeyChecking=accept-new $KIT /tmp/kit.sha256 $H:~/ && \
  $S 'cd ~ && sha256sum -c kit.sha256 && mkdir -p kit_new && tar -xf gb300_kit_step47.tar -C kit_new && \
      if [ -d gb300_kit/work ]; then mv gb300_kit/work kit_new/gb300_kit/work_old && rsync -a kit_new/gb300_kit/work/ kit_new/gb300_kit/work_old/ && rm -rf kit_new/gb300_kit/work && mv kit_new/gb300_kit/work_old kit_new/gb300_kit/work; fi; \
      rm -rf gb300_kit.prev; [ -d gb300_kit ] && mv gb300_kit gb300_kit.prev; mv kit_new/gb300_kit gb300_kit && rmdir kit_new; \
      cd gb300_kit && sha256sum -c MANIFEST.sha256 --quiet && echo "KIT OK $(cat BASE_STEP)"' ;;
setup)
  $S 'cd ~/gb300_kit && tmux new-session -d -s setup "DOCKER=\"sudo docker\" NLINES=8 bash setup.sh 2>&1 | tee setup.log" && echo "setup started in tmux session setup"' ;;
launch)
  ARGS="$*"
  $S "cd ~/gb300_kit && tmux new-session -d -s rl 'DOCKER=\"sudo docker\" bash run_async.sh $ARGS 2>&1 | tee work/runs/run_async.out' && sleep 5 && \
      tmux new-session -d -s mon 'python3 monitor.py --work work 2>&1 | tee work/monitor.out' && echo launched: run_async.sh $ARGS" ;;
*) echo "mode: check|send|setup|launch"; exit 2;;
esac
