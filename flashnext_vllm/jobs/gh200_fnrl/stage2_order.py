"""Rewrite stage2_targets.json to keep capped-twice outputs, last (coordinator 10-30 correction): solved once -> unsolved uncapped
-> capped twice at 16k. Run between q100's stage-1 summary and its stage-2 server restart (the client reads the file after it)."""
import json, sys
S = "/home/ubuntu/rl_screen_20261030"
by = {}
for l in open(f"{S}/stage1_records.jsonl"):
    r = json.loads(l); by.setdefault((r["task"], r["test"]), []).append(r)
surv = [tuple(x) for x in json.load(open(f"{S}/stage1_survivors.json"))]
key = lambda o: (-sum(r["correct"] for r in by[o]), sum(r["finish"] == "length" for r in by[o]))
order = sorted(surv, key=key)
json.dump([list(o) for o in order], open(f"{S}/stage2_targets.json", "w"))
print(f"stage 2 (rewritten, capped-twice kept last): {len(order)} outputs; solved once {sum(key(o)[0] == -1 for o in order)}, "
      f"capped twice {sum(key(o)[1] == 2 for o in order)}")
