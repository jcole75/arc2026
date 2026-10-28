import os, sys
S = sys.argv[1]; H = S + "/hx"
outs = open(S + "/hxtools/outputs.txt").read().split()
done = {("hC","T00_0"),("hC","T01_0"),("hC","T01_1"),("hC","T02_0"),("hL","T00_0"),("hL","T01_0"),("hL","T01_1"),("hL","T02_0"),
        ("hB2","T00_0"),("hB2","T01_0"),("hB2","T01_1")}
NOTOOL = ("Use the Read tool to read {H}/prompts/{ps}/{o}.txt and solve the puzzle in it by reasoning only. Rules: do not run code or "
          "shell commands, and do not open, list or search any file other than that prompt file (and this job file). When finished, use the "
          "Write tool to create {H}/out/{arm}/{o}_p{p}.json containing only JSON: {{\"grid\": <test output grid as a list of lists of ints>, "
          "\"rule\": \"<one or two sentences describing the transformation>\"}}.\n")
CODE = """1. Use the Read tool to read {H}/prompts/arcprize/{o}.txt and solve the puzzle by reasoning. Before running anything, use the Write tool to create {H}/out/hCfirst/{o}_p1.json containing only JSON {{"grid": <your test output grid>, "rule": "<one or two sentences>"}}.
2. Write a pure-Python file {H}/work/hC/{o}/sol.py defining transform(grid) that implements your rule (grid is a list of lists of ints; return the same kind).
3. Run: python3 {H}/check.py {t} {H}/work/hC/{o}/sol.py {k}
   It runs transform on every demonstration, shows PASS/FAIL with the wrong cells, and prints transform(test input).
4. If any demonstration fails, rethink the rule (fix the rule, not individual cells), edit sol.py and rerun. At most 3 fix rounds.
5. Use the Write tool to create {H}/out/hC/{o}_p1.json containing only JSON {{"grid": <final test output grid>, "rule": "<final rule>", "all_pass": <true if every demonstration passed>, "fixes": <number of fix rounds>}}. If every demonstration passed, the grid is transform's test output; otherwise give your best answer.
Rules: do not open, list or search any file other than this job file, the prompt file, your own sol.py and check.py's output; the only command you may run is the check.py command above.
"""
n = 0; q = []
for o in outs:
    t, k = o.split("_")
    for arm in ("hC", "hL", "hB2"):
        if (arm, o) in done: continue
        if arm == "hC": txt = CODE.format(H=H, o=o, t=t, k=k)
        elif arm == "hL": txt = NOTOOL.format(H=H, ps="ledger", o=o, arm="hL", p=1)
        else: txt = NOTOOL.format(H=H, ps="arcprize", o=o, arm="hB", p=2)
        j = f"J{n:03d}"; n += 1
        open(f"{H}/jobs/{j}.txt", "w").write(txt); q.append(f"{j} {arm} {o}")
open(S + "/hxtools/queue.txt", "w").write("\n".join(q) + "\n")
print(n, "jobs")
