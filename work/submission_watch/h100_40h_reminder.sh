#!/bin/bash
T=$(TZ=America/Chicago date -d "2026-10-12 13:00" +%s); until [ $(date +%s) -ge $T ]; do sleep 1800; done
echo "H100_40H: launched 10-10 21:05 CT at \$4.29/h; decide terminate or extend at $(TZ=America/Chicago date '+%F %H:%M')"
