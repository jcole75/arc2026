#!/bin/bash
# Async RL dashboard relay (Lattice 31-Oct; Jack: "a cluster monitoring system showing utilization and charts").  Runs on this machine:
# every EVERY s copies work/monitor/{metrics.jsonl,updates.json} from the RL host (gb300_kit/monitor.py writes them), renders the
# dashboard locally (OUT/dashboard.html, served on http://127.0.0.1:PORT/dashboard.html) and every POST_MIN minutes posts a screenshot
# of it to #arc-2 through the Lattice bot.
#   FETCH: the command that prints one remote file given its path, e.g. FETCH="ssh gh200 ssh -i ~/.ssh/id_ed25519_b300 user@b300 cat"
#   usage: FETCH="..." RDIR=/root/gb300_kit/work/monitor bash scripts/rl_dash_relay.sh   (stop: kill the PID in OUT/relay.pid)
set -u
FETCH=${FETCH:?FETCH=command that cats a remote file}; RDIR=${RDIR:?RDIR=remote work/monitor dir}
OUT=${OUT:-/media/jcole75/8T/arc2026-runs/async_rl_dash}; EVERY=${EVERY:-60}; POST_MIN=${POST_MIN:-30}; PORT=${PORT:-8091}
TITLE=${TITLE:-"Async RL cluster (8x B300)"}
ROOT=$(cd "$(dirname "$0")/.." && pwd); MON=$ROOT/flashnext_vllm/jobs/gb300_kit/monitor.py
mkdir -p $OUT; echo $$ > $OUT/relay.pid
python3 -m http.server $PORT --bind 127.0.0.1 --directory $OUT > /dev/null 2>&1 & HS=$!
trap "kill $HS 2>/dev/null" EXIT
last_post=0
while true; do
  ok=1
  for f in metrics.jsonl updates.json; do
    $FETCH $RDIR/$f > $OUT/.$f 2>/dev/null && [ -s $OUT/.$f ] && mv $OUT/.$f $OUT/$f || ok=0
  done
  [ -s $OUT/metrics.jsonl ] && tail -n 1440 $OUT/metrics.jsonl > $OUT/.m && mv $OUT/.m $OUT/metrics.jsonl   # last 12 h at 30 s
  if [ -s $OUT/metrics.jsonl ]; then
    python3 $MON --render $OUT/metrics.jsonl --out $OUT/.dashboard.html --title "$TITLE" && mv $OUT/.dashboard.html $OUT/dashboard.html
    [ $ok = 1 ] || echo "$(date '+%H:%M:%S') fetch failed; dashboard shows the last copy" >&2
    now=$(date +%s)
    if [ $((now - last_post)) -ge $((POST_MIN * 60)) ]; then
      (echo '<!doctype html><meta charset="utf-8">'; cat $OUT/dashboard.html) > $OUT/.full.html
      timeout 90 google-chrome --headless=new --disable-gpu --no-sandbox --hide-scrollbars --window-size=1280,2350 \
        --screenshot=$OUT/dash.png file://$OUT/.full.html > /dev/null 2>&1 \
        && ~/.arc2-discord/venv/bin/python ~/.arc2-discord/post.py --file $OUT/dash.png \
             "RL cluster dashboard at <t:$now:t>$([ $ok = 1 ] || echo ' (the latest fetch failed: this is the last copy)')" > /dev/null 2>&1 \
        && last_post=$now
    fi
  fi
  sleep $EVERY
done
