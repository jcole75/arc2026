import json, glob, re, collections
T = "/tmp/claude-1000/-home-jcole75-arc2026/93ba9d46-e260-4c23-9483-f92edd347b67/tasks"
arm_tok = collections.defaultdict(list); bad = []; bash_noncheck = []
for f in glob.glob(T + "/a*.output"):
    out_tok = 0; arms = set(); 
    for line in open(f):
        try: j = json.loads(line)
        except Exception: continue
        m = j.get("message") or {}
        if not isinstance(m, dict): continue
        u = m.get("usage") or {}
        if m.get("role") == "assistant": out_tok += u.get("output_tokens", 0) or 0
        for b in (m.get("content") or []) if isinstance(m.get("content"), list) else []:
            if not isinstance(b, dict) or b.get("type") != "tool_use": continue
            inp = json.dumps(b.get("input", {}))
            if re.search(r"solution|arc-agi|idmap|/home/jcole75/arc2026/data|evaluation", inp): bad.append((f[-25:], inp[:200]))
            if b["name"] == "Write":
                mm = re.search(r"/out/(\w+)/", b["input"].get("file_path", "")); 
                if mm: arms.add(mm.group(1))
            if b["name"] == "Bash" and "check.py" not in b["input"].get("command", ""): bash_noncheck.append((f[-25:], b["input"].get("command", "")[:120]))
    key = "+".join(sorted(arms)) or "none"
    arm_tok[key].append(out_tok)
for k, v in sorted(arm_tok.items()): print(f"{k:22s} n={len(v):3d} mean output tokens {sum(v)/len(v):8.0f}")
print("suspicious tool inputs:", len(bad)); [print(" ", b) for b in bad[:10]]
print("bash other than check.py:", len(bash_noncheck)); [print(" ", b) for b in bash_noncheck[:10]]
