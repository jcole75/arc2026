#!/bin/bash
# Wake me when a rented GPU has had no compute process for 20 consecutive minutes. Checks every 5 min.
# Prints IDLE_ALERT <host> and exits so the task notification fires; relaunch after acting.
GH=ubuntu@192.222.56.189; H1=ubuntu@$(cat /home/jcole75/arc2026/work/lambda_h100_ip.txt)
declare -A idle; idle[gh200]=0; idle[h100]=0
while true; do
  for pair in "gh200 $GH" "h100 $H1"; do set -- $pair; name=$1; host=$2
    n=$(timeout 25 ssh -o BatchMode=yes -o ConnectTimeout=10 $host 'nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c "[0-9]"' 2>/dev/null)
    if [ -z "$n" ]; then continue; fi            # unreachable: don't count
    if [ "$n" = 0 ]; then idle[$name]=$(( ${idle[$name]} + 5 )); else idle[$name]=0; fi
    if [ ${idle[$name]} -ge 20 ]; then echo "IDLE_ALERT $name: no GPU compute process for ${idle[$name]} min at $(TZ=America/Chicago date '+%F %H:%M')"; exit 0; fi
  done
  sleep 300
done
