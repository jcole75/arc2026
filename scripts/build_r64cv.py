#!/usr/bin/env python3
"""Build the r64cv entries (29-Oct) by surgical patches of proven notebooks, so no other build path's changes leak in.

  nvarc   arc2026-nvarc38-fnx-r64cv-v030-20261029     the 46.39 notebook (NVARC38 + FN r64) + T 0.6 + code-verify
  fnonly  arc2026-fnx-only-r64cv-v030-20261029        the FN-only r64 notebook, same FN changes, FN over the whole clock
  x2      arc2026-fnx-only-r64cvx2-v030-20261029      fnonly without the same-conversation second guess: each output's
                                                      second slot comes from an independent rerun in the tail pass

Changes against the base notebook, nothing else:
  client      scripts/direct_arm.py = the 46.39 client + --code-verify (jobs/fnx_tail_ab/direct_arm_cv.py's patch, ported;
              same local test)
  new cell    scripts/code_verify.py (the sandbox that runs the model's transform() on the training pairs)
  runtime     c27_fnx_s48_runtime.client_command appends --temperature / --code-verify from SETTINGS (as the fly build did
              for the temperature)
  settings    run_id, direct_temperature 0.6, direct_code_verify, answer room at a forced stop 6,144 / 4,096 (a program
              plus a 30x30 grid); x2: direct_independent_second (the runtime drops --second-guess; C26's
              validation still wants direct_second_guess True)
  checksums   INLINE_SOURCE_SHA256 for the three changed files

  python scripts/build_r64cv.py CLIENT_CV CODE_VERIFY [nvarc] [fnonly] [x2]
"""
import copy
import hashlib
import json
import sys
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / "notebooks"
ROOT = "/kaggle/working/nvarc_opencode_l4_readable_20260922/bundle/scripts/"
BASES = {"nvarc": "arc2026-nvarc38-fnx-r64-v030-20261026", "fnonly": "arc2026-fnx-only-r64-v030-20261025",
         "x2": "arc2026-fnx-only-r64-v030-20261025"}
SLUGS = {"nvarc": "arc2026-nvarc38-fnx-r64cv-v030-20261029", "fnonly": "arc2026-fnx-only-r64cv-v030-20261029",
         "x2": "arc2026-fnx-only-r64cvx2-v030-20261029"}
TITLES = {"nvarc": "NVARC38 + Flash-Next r64cv (T 0.6 + code-verify)", "fnonly": "Flash-Next only r64cv (T 0.6 + code-verify)",
          "x2": "Flash-Next only r64cv x2 (independent second runs, T 0.6 + code-verify)"}
RUNTIME_OLD = "    argv = with_template(_C26_CLIENT(py, bundle, panel, direct, cfg, hidden, now, deadline), bundle, cfg)\n"
RUNTIME_NEW = RUNTIME_OLD + (
    '    if cfg.get("direct_temperature") is not None:  # 28-Oct: Lattice\'s eval, 0.6 = 83 vs 60 of 172 at the default 1.0\n'
    '        argv += ["--temperature", str(cfg["direct_temperature"])]\n'
    '    if cfg.get("direct_code_verify"):  # 29-Oct: eval60 on RTX, verified programs 39/46 right, 6 program-only solves\n'
    '        argv += ["--code-verify"]\n'
    '    if cfg.get("direct_independent_second") and "--second-guess" in argv:  # Son, 29-Oct: run every puzzle twice;\n'
    '        k = argv.index("--second-guess")  # slot 2 from an independent tail rerun, not the same-conversation turn\n'
    '        del argv[k]\n'
    '        if "--second-guess-max-tokens" in argv:\n'
    '            k = argv.index("--second-guess-max-tokens")\n'
    '            del argv[k:k + 2]\n')


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def cell_index(nb, path):
    hits = [i for i, c in enumerate(nb["cells"]) if "".join(c["source"]).startswith("%%writefile " + ROOT + path)]
    assert len(hits) == 1, (path, hits)
    return hits[0]


def set_source(cell, text):
    cell["source"] = text.splitlines(keepends=True)
    cell["outputs"], cell["execution_count"] = ([], None) if cell["cell_type"] == "code" else (cell.get("outputs"), None)


def build(kind, client, code_verify):
    base = BASES[kind]
    nb = json.loads((NB / f"{base}.ipynb").read_text(encoding="utf-8"))
    nb = copy.deepcopy(nb)
    # client
    i = cell_index(nb, "direct_arm.py")
    set_source(nb["cells"][i], "%%writefile " + ROOT + "direct_arm.py\n" + client)
    # code_verify.py, right after the client
    cv_cell = copy.deepcopy(nb["cells"][i])
    set_source(cv_cell, "%%writefile " + ROOT + "code_verify.py\n" + code_verify)
    nb["cells"].insert(i + 1, cv_cell)
    # runtime
    r = cell_index(nb, "c27_fnx_s48_runtime.py")
    rt = "".join(nb["cells"][r]["source"])
    assert rt.count(RUNTIME_OLD) == 1
    rt = rt.replace(RUNTIME_OLD, RUNTIME_NEW)
    set_source(nb["cells"][r], rt)
    runtime_body = rt.split("\n", 1)[1]
    # settings
    s = next(k for k, c in enumerate(nb["cells"]) if "".join(c["source"]).lstrip().startswith("# Edit serving values here"))
    st = "".join(nb["cells"][s]["source"])
    old_id = f"    'run_id': '{base}',\n"
    assert st.count(old_id) == 1
    st = st.replace(old_id, f"    'run_id': '{SLUGS[kind]}',\n")
    for key, old, new in (("direct_tail_force_tokens", "2048", "4096"),):
        assert st.count(f"    '{key}': {old},\n") == 1, key
        st = st.replace(f"    '{key}': {old},\n", f"    '{key}': {new},\n")
    add = ("    'direct_temperature': 0.6,\n    'direct_code_verify': True,\n    'direct_adaptive_answer_tokens': 6144,\n"
           + ("    'direct_independent_second': True,\n" if kind == "x2" else ""))
    assert st.count("}\nMETA = SETTINGS") == 1
    st = st.replace("}\nMETA = SETTINGS", add + "}\nMETA = SETTINGS")
    set_source(nb["cells"][s], st)
    # checksums
    k = next(k for k, c in enumerate(nb["cells"]) if "INLINE_SOURCE_SHA256 = {" in "".join(c["source"]))
    ck = "".join(nb["cells"][k]["source"])
    for name, body in (("scripts/direct_arm.py", client), ("scripts/c27_fnx_s48_runtime.py", runtime_body)):
        old = next(v for v in json.loads("{" + ck.split("INLINE_SOURCE_SHA256 = {", 1)[1].split("}", 1)[0]
                                          .replace("'", '"') + "}").items() if v[0] == name)[1]
        assert ck.count(old) == 1, name
        ck = ck.replace(old, sha(body))
    quote = "'" if "'scripts/direct_arm.py'" in ck else '"'
    anchor = f"{quote}scripts/direct_arm.py{quote}: {quote}{sha(client)}{quote}"
    assert ck.count(anchor) == 1
    ck = ck.replace(anchor, anchor + f", {quote}scripts/code_verify.py{quote}: {quote}{sha(code_verify)}{quote}")
    set_source(nb["cells"][k], ck)
    # title
    md = "".join(nb["cells"][0]["source"])
    first, rest = md.split("\n", 1)
    set_source(nb["cells"][0], f"# {TITLES[kind]}\n\n_Built 29-Oct by scripts/build_r64cv.py from {base} (see its docstring)._\n\n" + first.lstrip("# ") + "\n" + rest)
    out_dir = NB.parent / "notebooks"
    (out_dir / f"{SLUGS[kind]}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    meta = json.loads((NB / f"{base}.kernel-metadata.json").read_text(encoding="utf-8"))
    owner = meta["id"].split("/", 1)[0]
    meta.update(id=f"{owner}/{SLUGS[kind]}", title=SLUGS[kind], code_file=f"{SLUGS[kind]}.ipynb")
    (out_dir / f"{SLUGS[kind]}.kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("built", SLUGS[kind], "cells", len(nb["cells"]), "client", sha(client)[:12], "runtime", sha(runtime_body)[:12])


def main():
    client = Path(sys.argv[1]).read_text(encoding="utf-8").replace("\r\n", "\n")
    code_verify = Path(sys.argv[2]).read_text(encoding="utf-8").replace("\r\n", "\n")
    for kind in sys.argv[3:] or ["nvarc", "fnonly", "x2"]:
        build(kind, client, code_verify)


if __name__ == "__main__":
    main()
