#!/usr/bin/env python3
"""The continue-capped box's upload folder: the accuracy job's bundle plus fnx_cc.py, continue_capped.py and a finished
run's capped outputs (cc_input/: its records.jsonl and the capped outputs' traces only). No solutions.

  python jobs/fnx_acc_k340/make_cc_bundle.py <download>/acc_<arm>/client
"""
import gzip
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("acc_bundle", HERE / "make_bundle.py")
acc_bundle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(acc_bundle)


def main():
    run = Path(sys.argv[1])
    acc_bundle.main()
    out = HERE / "_bundle"
    for name in ("fnx_cc.py", "continue_capped.py"):
        (out / name).write_bytes((HERE / name).read_bytes().replace(b"\r\n", b"\n"))
    (out / "run_cc.sh").write_bytes((HERE / "run_cc.sh").read_bytes().replace(b"\r\n", b"\n"))
    cc = out / "cc_input"
    (cc / "traces").mkdir(parents=True)
    recs = [json.loads(l) for l in (run / "records.jsonl").read_text().splitlines() if l.strip()]
    (cc / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    capped = [r for r in recs if r.get("finish") == "length" and not r.get("grid")]
    for r in capped:
        name = f"{r['task']}_{r['test_index']}_a1.json.gz"
        shutil.copy2(run / "traces" / name, cc / "traces" / name)
        with gzip.open(cc / "traces" / name, "rt", encoding="utf-8") as fh:
            assert "solution" not in json.load(fh), "traces must not carry solutions"
    man = {str(p.relative_to(out)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
           for p in sorted(out.rglob("*")) if p.is_file() and p.name != "BUNDLE_MANIFEST.json"}
    (out / "BUNDLE_MANIFEST.json").write_text(json.dumps(man, indent=1) + "\n")
    print(out, len(man), "files;", len(capped), "capped outputs to resume")


if __name__ == "__main__":
    main()
