#!/bin/bash
# ARC-2 research loop, one cycle (launchd ai.bubba.arc2-arena, every 2 hours). Plain mechanics here;
# the only judgment step is a Sonnet 5.5 run of judge_prompt.md when an experiment has finished.
#   1. keep the model loaded in LM Studio (Farm Guardian's image enrichment stays paused: Boss, 6-Oct)
#   2. notice finished experiments (pid gone + summary line in the log); restart crashed ones (resumable)
#   3. tally finished ones (summarize.py) and have Sonnet judge them against their pre-registered rule
#   4. start the next queued experiment if nothing is running
#   5. commit the loop's files and push them to master
# Stop: touch arc2/arena/HOLD (in this worktree). Runtime log: ~/arc2-arena-runtime/cycle.log
set -u
W=/Users/macmini/GitHub/autoresearch-arena/.claude/worktrees/arc2-arena
A=$W/arc2/arena
RT=$HOME/arc2-arena-runtime
mkdir -p "$RT"
LOG=$RT/cycle.log
export PATH=/Users/macmini/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin
say() { echo "$(date -u '+%F %T') $*" >> "$LOG"; }
[ -f "$A/HOLD" ] && { say "HOLD present"; exit 0; }
mkdir /tmp/arc2-arena.lock 2>/dev/null || { say "previous cycle still running"; exit 0; }
trap 'rmdir /tmp/arc2-arena.lock' EXIT
cd "$W" || exit 1

# 1. model
if ! ~/.lmstudio/bin/lms ps 2>/dev/null | grep -q arc2-qwen27; then
  say "loading qwen/qwen3.8-27b"
  ~/.lmstudio/bin/lms load qwen/qwen3.8-27b --identifier arc2-qwen27 --context-length 40960 --parallel 2 -y >/dev/null 2>&1
fi

# 2 + 4. state transitions (deterministic)
ACTIONS=$(/usr/bin/python3 - "$A" <<'EOF'
import json, os, sys, time
A = sys.argv[1]
qp = os.path.join(A, "queue.json")
q = json.load(open(qp))
def alive(e):
    p = os.path.join(A, "results", e["id"] + ".pid")
    try:
        os.kill(int(open(p).read().strip()), 0)
        return True
    except Exception:
        return False
def finished(e):
    lp = os.path.join(A, "results", e["id"] + ".log")
    try:
        return '"score_tasks"' in open(lp).read().splitlines()[-1]
    except Exception:
        return False
out = []
for e in q["experiments"]:
    if e["status"] == "running" and not alive(e):
        if finished(e):
            e["status"] = "finished"; out.append("judge " + e["id"])
        else:
            e["restarts"] = e.get("restarts", 0) + 1
            if e["restarts"] > 3:
                e["status"] = "failed"; out.append("failed " + e["id"])
            else:
                out.append("start " + e["id"])
running = any(e["status"] == "running" for e in q["experiments"]) or any(a.startswith("start") for a in out)
if not running:
    for e in q["experiments"]:
        if e["status"] == "queued":
            e["status"] = "running"; e["started"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
            out.append("start " + e["id"]); break
json.dump(q, open(qp, "w"), indent=1); open(qp, "a").write("\n")
print("\n".join(out))
EOF
)
say "actions: $(echo $ACTIONS | tr '\n' ' ')"

JUDGE=""
while read -r act id; do
  [ -z "${act:-}" ] && continue
  case $act in
    start) say "$(bash "$A/exp_run.sh" "$id")";;
    judge) vs=""; [ "$id" != "X1-untrained-27b-eval20" ] && grep -q '"--split eval' <<<"$(grep -A6 "\"$id\"" "$A/queue.json")" && vs="--vs X1-untrained-27b-eval20"
           /usr/bin/python3 "$A/summarize.py" "$id" $vs >> "$LOG" 2>&1; JUDGE="$JUDGE $id";;
    failed) say "experiment $id failed four times; left for a person";;
  esac
done <<< "$ACTIONS"

# 3. judgment
if [ -n "$JUDGE" ]; then
  say "judging:$JUDGE"
  /opt/homebrew/bin/timeout 1800 claude -p "$(cat "$A/judge_prompt.md")

Finished experiments to judge now:$JUDGE" --model claude-sonnet-5-5 --permission-mode dontAsk \
    --allowedTools "Read" "Grep" "Glob" "Edit(/$W/arc2/**)" \
    >> "$LOG" 2>&1
  say "judge rc=$?"
fi

# 5. save and publish the loop's files
git add arc2/arena arc2/IMPROVEMENT_LOG.md >/dev/null 2>&1
if ! git diff --cached --quiet; then
  git commit -q -m "arc2 research loop: cycle $(date -u '+%F %H:%M') ${JUDGE:+(judged$JUDGE)}

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>" && say "committed"
fi
if git fetch -q origin && git rebase -q origin/master >> "$LOG" 2>&1; then
  git push -q origin HEAD:master >> "$LOG" 2>&1 && say "pushed" || say "push failed"
else
  git rebase --abort >/dev/null 2>&1; say "rebase failed; left unpushed"
fi
