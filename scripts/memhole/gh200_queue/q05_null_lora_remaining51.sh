#!/bin/bash
# Re-run of the null-LoRA resume: at 21:15 CT the resume passed hard stop "17:30", which the script resolved to
# today 17:30 (already past), so it stopped after 2 minutes with no records. Remaining 51 half-panel outputs, hard stop
# tomorrow 17:30 CT (effectively none; ~1.5 h).
A=/lambda/nfs/east-3/arc2026-drm; L=$A/models/null_lora_r16_from_c1f
exec bash /home/ubuntu/arc2026-staged/memhole/scripts/null_lora_halfpanel_gh200_20261012.sh "tomorrow 17:30" $L/remaining_targets.json
