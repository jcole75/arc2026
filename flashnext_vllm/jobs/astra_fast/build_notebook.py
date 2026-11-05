#!/usr/bin/env python3
"""Build kernels/arc2026_fnx_k384_astra_20261104 from the keep384 entry: Astra's arcsolver as the Flash-Next client.

Changes vs arc2026-fnx-k384base-ovl-20261104: no server stop bias; hidden run = astra_arm.py (direct_arm.py as its
fallback) over the whole clock; visible run = the unchanged four-task direct acceptance, then astra_arm.py on the
public evaluation tasks for 35 min in place of the direct speed check (visible clock 5,400 s); astra_arm.py and the
arcsolver package inlined as %%writefile cells with their hashes in INLINE_SOURCE_SHA256.
"""
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RUN_ID = "arc2026-fnx-k384-astra-20261104"
SRC = REPO / "kernels/arc2026_fnx_k384base_ovl_20261104"
DST = REPO / "kernels/arc2026_fnx_k384_astra_20261104"
INLINE = "/kaggle/working/nvarc_opencode_l4_readable_20260922/bundle/"

OVERRIDE = '''


def _to_astra(argv):
    """direct_arm.py's argv -> astra_arm.py with the same flags; direct_arm.py stays the fallback."""
    i = next(k for k, a in enumerate(argv) if str(a).endswith("scripts/direct_arm.py"))
    out = list(argv)
    out[i] = str(Path(argv[i]).with_name("astra_arm.py"))
    return out + ["--astra-fallback", str(argv[i])]


def astra_client_command(py, bundle, panel, direct, cfg, hidden, now, deadline):
    """Hidden run: Astra's search over the whole clock. Visible run: the unchanged four-task direct acceptance, then
    Astra's search on the public evaluation tasks in place of the direct speed check."""
    argv = client_command(py, bundle, panel, direct, cfg, hidden, now, deadline)
    if hidden:
        return _to_astra(argv)
    if "--speed" in argv:
        i = argv.index("--speed")
        argv[i + 1] = json.dumps(_to_astra(json.loads(argv[i + 1])))
    return argv



class AstraController(Controller):
    """First boot with hybrid prefix caching (align mode: the agent re-sends its whole conversation every turn).
    Any restart, a failed load or a stall, boots the tested configuration without it."""

    def server_argv(self):
        argv = super().server_argv()
        if self.watch.restarts == 0:
            if "--no-enable-prefix-caching" in argv:
                argv.remove("--no-enable-prefix-caching")
            argv += ["--enable-prefix-caching", "--mamba-cache-mode", "align"]
        self.event("astra_prefix_caching", on=self.watch.restarts == 0, restarts=self.watch.restarts)
        return argv


Controller = AstraController
c25.client_command = astra_client_command
'''


def main():
    nb = json.loads((SRC / "arc2026-fnx-k384base-ovl-20261104.ipynb").read_text())
    cells = nb["cells"]

    def text(i):
        return "".join(cells[i]["source"])

    def put(i, s):
        cells[i]["source"] = s.splitlines(keepends=True)

    def swap(i, pairs):
        s = text(i)
        for a, b in pairs:
            if s.count(a) != 1:
                raise ValueError(f"cell {i}: expected one {a!r}")
            s = s.replace(a, b)
        put(i, s)

    put(0, "# Flash-Next keep384 + Astra's verified program search (late entry, 4-Nov)\n\n"
           "Jack 4-Nov: Astra's from-scratch program-search harness (the model writes and tests Python `transform(grid)` "
           "in a persistent workspace, programs are verified on every training pair, independent searches vote, symmetry "
           "second guesses) as the client of our fast serving stack: keep384 (25% pruned), xhigh for every search, fresh "
           "searches until the clock ends. The direct client remains the fallback if the tool probe fails.\n\n" + text(0))
    swap(1, [("'max_seconds': 4200", "'max_seconds': 5400")])
    swap(2, [("'visible_max_seconds': 4200", "'visible_max_seconds': 5400"),
             ("'visible_speed_minutes': 5", "'visible_speed_minutes': 35"),
             ("'run_id': 'arc2026-fnx-k384base-ovl-20261104'", f"'run_id': '{RUN_ID}'")])
    swap(11, [("_os.environ['FNX_STACK_LOGIT_BIAS'] = '248046:-3;248044:-3'\n",
               "# Astra client (4-Nov): no server stop bias; tool-call turns must end normally.\n"
               "_os.environ.pop('FNX_STACK_LOGIT_BIAS', None)\n")])
    # The bundle's s48_config sets the stop bias itself; strip it from the server env the controller builds.
    swap(11, [('        env.pop("PYTHONHOME", None)\n        site = Path(str(fb.PY)).parents[1] / "lib"',
               '        env.pop("PYTHONHOME", None)\n        env.pop("ARC2_FNX_LOGIT_BIAS", None)  # Astra client: no stop bias\n'
               '        site = Path(str(fb.PY)).parents[1] / "lib"')])
    put(11, text(11).rstrip("\n") + OVERRIDE)
    files = {"scripts/astra_arm.py": (HERE / "astra_arm.py").read_text()}
    for p in sorted((HERE / "arcsolver").glob("*.py")):
        files["scripts/arcsolver/" + p.name] = p.read_text()
    new = [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": (f"%%writefile {INLINE}{name}\n" + body + ("" if body.endswith("\n") else "\n")).splitlines(keepends=True)}
           for name, body in files.items()]
    cells[13:13] = new
    t = next(i for i, c in enumerate(cells) if "INLINE_SOURCE_SHA256 = " in "".join(c["source"]))
    head, tail = text(t).split("INLINE_SOURCE_SHA256 = ", 1)
    end = tail.index("\n}") + 2
    table = json.loads(tail[:end])
    for c in cells:
        s = "".join(c["source"])
        if s.startswith("%%writefile"):
            first, body = s.split("\n", 1)
            table[first.split()[-1].split("/bundle/", 1)[1]] = hashlib.sha256(body.encode()).hexdigest()
    put(t, head + "INLINE_SOURCE_SHA256 = " + json.dumps(table, indent=1) + tail[end:])
    DST.mkdir(exist_ok=True)
    out = DST / f"{RUN_ID}.ipynb"
    out.write_text(json.dumps(nb, indent=1))
    meta = json.loads((SRC / "kernel-metadata.json").read_text())
    meta.update(id=f"jcole75/{RUN_ID}", title=RUN_ID, code_file=out.name)
    (DST / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(out, len(cells), "cells;", len(table), "hashed sources")


if __name__ == "__main__":
    main()
