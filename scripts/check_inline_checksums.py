#!/usr/bin/env python3
"""Pre-push check for the C25-C27 notebook family: every %%writefile'd inline source must match its INLINE_SOURCE_SHA256
entry (the notebook's last cell raises 'inline source hash mismatch' on Kaggle otherwise; a visible-skip save run never
reaches that cell). Lattice 29-Oct, after the 10-29 entry shipped a stale c27 checksum. usage: check_inline_checksums.py NB.ipynb"""
import ast, hashlib, json, sys


def check(path):
    cells = json.load(open(path))["cells"]
    src = next("".join(c["source"]) for c in cells if "INLINE_SOURCE_SHA256 = " in "".join(c["source"]))
    tail = src.split("INLINE_SOURCE_SHA256 = ", 1)[1]
    depth, end = 0, 0
    for end, ch in enumerate(tail):  # the dict literal alone (code may follow it in the same cell)
        depth += ch == "{"
        depth -= ch == "}"
        if depth == 0 and ch == "}":
            break
    table = ast.literal_eval(tail[:end + 1])
    seen, bad = set(), []
    for c in cells:
        s = "".join(c["source"])
        if not s.startswith("%%writefile"):
            continue
        target = s.split("\n", 1)[0].split()[-1]
        for name, want in table.items():
            if target.endswith("/" + name):
                seen.add(name)
                if hashlib.sha256(s.split("\n", 1)[1].encode()).hexdigest() != want:
                    bad.append(name)
    empty = hashlib.sha256(b"").hexdigest()  # e.g. src/__init__.py, created by .touch() rather than %%writefile
    missing = sorted(n for n in set(table) - seen if table[n] != empty)
    return bad, missing


if __name__ == "__main__":
    bad, missing = check(sys.argv[1])
    print(f"{sys.argv[1]}: {len(bad)} mismatched, {len(missing)} without a cell" + (f": {bad} {missing}" if bad or missing else ""))
    sys.exit(1 if bad or missing else 0)
