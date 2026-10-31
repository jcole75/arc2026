#!/bin/bash
# Stage-2 cutoff for the running q100 (10-30, coordinator: stage 2 to about 02:00 CT): at CUT (CT), stop the stage-2 sampling client;
# q100 then writes the final merge and logs "stage 2 done".  Its own command line never contains the client's, so pgrep is safe.
CUT=${CUT:-02:00}; S=/home/ubuntu/rl_screen_20261030
T=$(TZ=America/Chicago date -d "today $CUT" +%s); [ $T -lt $(date +%s) ] && T=$((T + 86400))
until [ $(date +%s) -ge $T ] || grep -q "stage 2 done" $S/q100.txt; do sleep 30; done
for p in $(pgrep -f "screen_client.py sample .*stage2_records.jsonl"); do kill $p; done
echo "$(TZ=America/Chicago date '+%F %H:%M:%S') stage 2 cut at $CUT" >> $S/q100.txt
