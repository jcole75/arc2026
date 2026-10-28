#!/bin/bash
# luna_one.sh HX ARM PROMPTSET T_k PASS : one GPT-6 Luna max solve, no tools, in an isolated dir
HX=$1; ARM=$2; PS=$3; TK=$4; P=$5
J=$HX/luna_jobs/$ARM/${TK}_p$P; mkdir -p $J $HX/out/$ARM
[ -s $HX/out/$ARM/${TK}_p$P.json ] && exit 0
cp $HX/prompts/$PS/$TK.txt $J/prompt.txt
t0=$(date +%s)
codex exec -C $J --skip-git-repo-check --approve-for-me -m gpt-6-luna -c model_reasoning_effort=max -o $J/final.md \
 "Read prompt.txt in this directory and solve the puzzle in it by reasoning only. Do not run code and do not open any other file. Your final message must be only a JSON object: {\"grid\": <the test output grid as a list of lists of ints>, \"rule\": \"<one or two sentences describing the transformation>\"}." \
 < /dev/null > $J/log 2>&1
echo $(( $(date +%s) - t0 )) > $J/seconds
python3 - "$J/final.md" "$HX/out/$ARM/${TK}_p$P.json" <<'PY'
import sys, json, re
t = open(sys.argv[1]).read() if __import__("os").path.exists(sys.argv[1]) else ""
m = re.search(r"\{.*\}", t, re.S)
try: j = json.loads(m.group(0))
except Exception: j = {"grid": None, "raw": t[-2000:]}
json.dump(j, open(sys.argv[2], "w"))
PY
