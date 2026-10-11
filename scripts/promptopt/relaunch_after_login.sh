#!/bin/bash
# Wait for a working Codex login, then drop every task with an errored turn from the round-2 variant runs and relaunch them.
P=/media/jcole75/8T/arc2026-runs/promptopt; cd /home/jcole75/arc2026
until (cd $P/runs/eff_only/cwd && echo "Reply with the word ok." | CODEX_HOME=$P/codex_home timeout 120 codex exec -m gpt-6.1-sol \
      -c model_reasoning_effort=low --ignore-user-config --skip-git-repo-check --json --disable shell_tool --sandbox read-only - 2>&1 \
      | grep -q '"type":"turn.completed"'); do sleep 120; done
echo "login ok at $(date +%H:%M)"
for v in eff_only eff_digits eff_digits_only; do
  python3 - "$P/runs/$v/records.jsonl" <<'PY'
import json, sys
p = sys.argv[1]; R = [json.loads(l) for l in open(p)]
bad = {r["task"] for r in R if r.get("error")}
keep = [r for r in R if r["task"] not in bad]
open(p, "w").write("".join(json.dumps(r) + "\n" for r in keep))
print(p, "dropped", len(R) - len(keep), "records of", len(bad), "tasks")
PY
  PROMPTOPT_CODEX_HOME=$P/codex_home .venv/bin/python scripts/promptopt/codex_arm.py --variants scripts/promptopt/variants.json \
    --variant $v --tasks $P/dev60.json --out $P/runs/$v --concurrency 8 >> $P/$v.log 2>&1 &
done
wait
echo "ALL_DONE $(date +%H:%M)"
