import json, collections, random, os, sys
R = "/home/jcole75/arc2026/"
HX = sys.argv[1]
d = json.load(open(R + "docs/experiments/fn_eval_solverates_20261025.json"))
ch = json.load(open(R + "data/arc-agi-2_evaluation_challenges.json"))
t = collections.defaultdict(list)
for k, v in d.items():
    tid, i = k.split(":"); t[tid].append(v["s"] / max(v["n"], 1))
r = {k: sum(v) / len(v) for k, v in t.items()}
rng = random.Random(1028)
easy_single = sorted(k for k, x in r.items() if x >= 0.5 and len(ch[k]["test"]) == 1)
easy_multi = sorted(k for k, x in r.items() if x >= 0.5 and len(ch[k]["test"]) > 1)
mid_multi = sorted(k for k, x in r.items() if 0.2 <= x < 0.5 and len(ch[k]["test"]) > 1)
rng.shuffle(easy_single); rng.shuffle(mid_multi)
pick = easy_single[:20] + easy_multi + mid_multi[:6]
rng.shuffle(pick)
fmt = json.dumps
arcp = open(R + "scripts/arcprize_system_prompt.txt").read()
ledg = open(R + "flashnext_vllm/jobs/fnx_acc/_job/h_m15_minimal_ledger.txt").read()
os.makedirs(HX + "/tasks", exist_ok=True)
for name in ("arcprize", "ledger"):
    os.makedirs(f"{HX}/prompts/{name}", exist_ok=True)
idmap = {}
for n, tid in enumerate(pick):
    T = f"T{n:02d}"; idmap[T] = tid
    task = ch[tid]
    json.dump({"train": task["train"], "test": [{"input": p["input"]} for p in task["test"]]}, open(f"{HX}/tasks/{T}.json", "w"))
    ex = "".join(f"--Example {i}-- \n\n INPUT: \n\n{fmt(p['input'])}\n\nOUTPUT: \n\n{fmt(p['output'])}\n\n" for i, p in enumerate(task["train"]))
    for k, p in enumerate(task["test"]):
        for name, tpl in (("arcprize", arcp), ("ledger", ledg)):
            open(f"{HX}/prompts/{name}/{T}_{k}.txt", "w").write(tpl.format(training_examples=ex, test_input=fmt(p["input"])))
json.dump(idmap, open(HX + "/../hxtools/idmap.json", "w"), indent=0)
print(len(pick), "tasks", sum(len(ch[x]["test"]) for x in pick), "outputs", "multi:", sum(len(ch[x]["test"]) > 1 for x in pick))
