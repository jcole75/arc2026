#!/bin/bash
# luna_c.sh HX T_k : GPT-6 Luna max, direct answer first then code + checker repair (<=3 fixes), isolated dir
HX=$1; TK=$2; T=${TK%_*}; K=${TK#*_}
J=$HX/luna_jobs/C/${TK}_p1; mkdir -p $J/tasks $HX/out/C $HX/out/Cfirst
[ -s $HX/out/C/${TK}_p1.json ] && exit 0
cp $HX/prompts/arcprize/$TK.txt $J/prompt.txt; cp $HX/check.py $J/; cp $HX/tasks/$T.json $J/tasks/
t0=$(date +%s)
codex exec -C $J --skip-git-repo-check --approve-for-me -m gpt-6-luna -c model_reasoning_effort=max -o $J/final.md \
 "Read prompt.txt in this directory and solve the puzzle. Step 1: decide your answer by reasoning and, before running any code, write first.json containing only {\"grid\": <your test output grid>, \"rule\": \"<one or two sentences>\"}. Step 2: write sol.py defining transform(grid) (grid is a list of lists of ints) that implements your rule. Step 3: run: python3 check.py $T sol.py $K . It runs transform on every demonstration, shows PASS/FAIL with wrong cells, and prints transform(test input). Step 4: if any demonstration fails, fix the rule (not individual cells) and rerun, at most 3 fix rounds. You may read prompt.txt and create or edit first.json and sol.py in this directory, and run the check.py command; do not open any other file and do not run any other program. Your final message must be only a JSON object: {\"grid\": <final test output grid: transform's output if all demonstrations pass, else your best answer>, \"rule\": \"...\", \"all_pass\": <bool>, \"fixes\": <int>}." \
 < /dev/null > $J/log 2>&1
echo $(( $(date +%s) - t0 )) > $J/seconds
python3 - "$J" "$HX/out" "$TK" <<'PY'
import sys, json, re, os
J, O, TK = sys.argv[1:]
def grab(p):
    t = open(p).read() if os.path.exists(p) else ""
    m = re.search(r"\{.*\}", t, re.S)
    try: return json.loads(m.group(0))
    except Exception: return {"grid": None, "raw": t[-2000:]}
json.dump(grab(J + "/final.md"), open(f"{O}/C/{TK}_p1.json", "w"))
json.dump(grab(J + "/first.json"), open(f"{O}/Cfirst/{TK}_p1.json", "w"))
PY
