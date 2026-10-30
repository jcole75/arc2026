#!/usr/bin/env python3
"""Build the FN ensemble entry (Lattice 29-Oct, Jack: "build the FN ensemble ... with the serving stack in the current
submission; don't submit yet") from the 10-29 entry (Jack's fork of Son's 46.39 r64 notebook + temperature 0.6 +
visible-skip + MTP drafter input). Changes: the client (cell 27) gains --vote-slots / --extra-on-disagree
(flashnext_vllm/jobs/fnx_acc/farm/direct_arm_ens.py, tests/test_ens_vote_slots.py) with its checksum in cell 9; settings (cell 8) direct_tail_max_tries 5
and direct_ensemble_vote; the C27 scheduler (cell 42) passes both flags. NVARC stays (dropping it is a separate change)."""
import hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "kernels/arc2026_fnx_ens_20261030"  # output (kernels/ is git-ignored)
SRC = ROOT / "kernels/arc2026_r64_t06_20261029"
CLIENT = ROOT / "flashnext_vllm/jobs/fnx_acc/farm/direct_arm_ens.py"
NAME = "arc2026-fnx-r64-t06-ens-20261030"

nb = json.loads((SRC / "arc2026-nvarc38-fnx-r64-v030-20261026.ipynb").read_text())
cells = nb["cells"]
S = lambda i: "".join(cells[i]["source"])


def put(i, s):
    cells[i]["source"] = s.splitlines(keepends=True)


def swap(i, old, new):
    s = S(i)
    assert s.count(old) == 1, (i, old[:60])
    put(i, s.replace(old, new))


HERE.mkdir(parents=True, exist_ok=True)
body = CLIENT.read_text()
head = S(27).split("\n", 1)[0]
assert head.startswith("%%writefile") and head.endswith("scripts/direct_arm.py")
old_sha = hashlib.sha256(S(27).split("\n", 1)[1].encode()).hexdigest()
put(27, head + "\n" + body)
swap(9, old_sha, hashlib.sha256(body.encode()).hexdigest())
swap(8, "'direct_tail_max_tries': 3,", "'direct_tail_max_tries': 5,  # Lattice 29-Oct ensemble: up to 4 fresh attempts after a resume")
swap(8, "'run_id': 'arc2026-nvarc38-fnx-r64-v030-20261026',", f"'run_id': '{NAME}',")
swap(8, "    'visible_tail': False,\n",
     "    'visible_tail': False,\n    'direct_ensemble_vote': True,  # Lattice 29-Oct: --vote-slots + --extra-on-disagree on the finish tail\n")
old42 = hashlib.sha256(S(42).split("\n", 1)[1].encode()).hexdigest()
swap(42, '            "--tail-max-tries", str(cfg.get("direct_tail_max_tries", 2))]\n',
     '            "--tail-max-tries", str(cfg.get("direct_tail_max_tries", 2))] \\\n'
     '        + (["--vote-slots", "--extra-on-disagree"] if cfg.get("direct_ensemble_vote") else [])\n')
swap(9, old42, hashlib.sha256(S(42).split("\n", 1)[1].encode()).hexdigest())  # every edited inline source needs its checksum
(HERE / f"{NAME}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
meta = json.loads((SRC / "kernel-metadata.json").read_text())
meta.pop("id_no", None)
meta.update(id=f"jcole75/{NAME}", title=NAME, code_file=f"{NAME}.ipynb")
(HERE / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
import subprocess
subprocess.run([sys.executable, str(ROOT / "scripts/check_inline_checksums.py"), str(HERE / f"{NAME}.ipynb")], check=True)
print("built", NAME)
