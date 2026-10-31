#!/usr/bin/env python3
"""Build the Flash-Next-only ensemble entry (Lattice 29-Oct, Jack: "the FN only that you gave this recipe for").

Base: Son's Kaggle-rehearsed FN-only r64 notebook (origin/son/fn-kv-levers-1029:
notebooks/arc2026-fnx-only-r64-v030-20261025.ipynb; same c25-c27 runtime as the 46.39 entry, no NVARC, zero-grid bank).
Changes:
  - the client (direct_arm.py) is flashnext_vllm/jobs/fnx_acc/farm/direct_arm_ens.py: the 46.39 entry's client (newer
    than this notebook's: logit bias, 400 clamp) + --vote-slots / --extra-on-disagree / --followup-on-agree;
  - c27 sends --temperature 0.6 --top-p 1.0 on every request (main and speed-check) and, with direct_ensemble_vote,
    the three flags;
  - settings: direct_tail_max_tries 5, direct_ensemble_vote, run_id;
  - --visible-skip: the 10-18 quota saver (placeholder on the visible run; the hidden rerun runs everything).
Every edited inline source gets its INLINE_SOURCE_SHA256 entry; scripts/check_inline_checksums.py must pass.
usage: build_fnx_only_ensemble_entry.py [--visible-skip]"""
import argparse, hashlib, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import notebook_visible_skip  # noqa: E402

NAME = "arc2026-fnx-only-r64-t06-ens-20261030"
BASE_REF = "origin/son/fn-kv-levers-1029:notebooks/arc2026-fnx-only-r64-v030-20261025"
CLIENT = ROOT / "flashnext_vllm/jobs/fnx_acc/farm/direct_arm_ens.py"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--visible-skip", action="store_true")
    ap.add_argument("--no-ensemble", action="store_true",
                    help="Son's finish scheduler unchanged (direct_ensemble_vote False, tail tries 3): only temperature 0.6 + "
                         "top_p 1.0 differ from his FN-only r64 notebook (head-to-head box A, 10-30: 113/172 vs 104 for B)")
    ap.add_argument("--admission", action="store_true",
                    help="KV admission guard on every request (--admission-kv-high 0.85 --admission-floor 32 --admission-cooldown 90, "
                         "box kvgate-on vs kvgate-off, 10-30)")
    ap.add_argument("--eos-bias", type=float, default=None,
                    help="logit bias on Flash-Next's end-of-turn ids (<|im_end|> 248046, <|endoftext|> 248044) on every request, e.g. -3 "
                         "(Jack 31-Oct: fixes no-grid stops; keep192 RL holdout no-grid 10.6%% -> 2.7%%, EV2 14.1 -> 16.4)")
    ap.add_argument("--v2-bundle", default=None,
                    help="Son's r64v2 stack bundle (e.g. jcole75/arc2fnx-r64v2-bundle) in place of sonphamorg/arc2fnx-r64-bundle; sets "
                         "FNX_STACK_LOGIT_BIAS (server-side stop-token bias, works with MTP) before the runtime imports the stack config")
    ap.add_argument("--stack-bias", default="248046:-3;248044:-3", help="with --v2-bundle: FNX_STACK_LOGIT_BIAS ('' = off)")
    ap.add_argument("--agree-then-passes", action="store_true",
                    help="Jack 31-Oct: --vote-slots --agree-then-passes on every request: after two attempts per output, a third where "
                         "the first two agree, then fresh full passes over all; submit the two most-voted grids")
    ap.add_argument("--overlay-kernel", default=None,
                    help="prebuilt overlay kernel in place of sonphamorg/arc2fnx-r64-overlay-build (its output also carries the "
                         "matching compile cache, so sonphamorg/arc2fnx-r64-cache is dropped), e.g. jcole75/arc2fnx-k192rl44-overlay-build")
    ap.add_argument("--lanes", type=int, default=None, help="llm_streams (client lanes); the bundle's s48_config.LANES must match")
    ap.add_argument("--tail-tries", type=int, default=None, help="direct_tail_max_tries")
    ap.add_argument("--name", help="kernel slug/title (default by mode)")
    ap.add_argument("--nvarc", action="store_true",
                    help="base on Son's 46.39 NVARC + FN r64 notebook (same branch, arc2026-nvarc38-fnx-r64-v030-20261026) instead of "
                         "the FN-only one: the other half of the 10-30 NVARC A/B (10-30 entry = FN-only)")
    a = ap.parse_args()
    name = a.name or ("arc2026-fnx-only-r64-t06p1-20261030" if a.no_ensemble else NAME)
    base_ref = BASE_REF.replace("arc2026-fnx-only-r64-v030-20261025", "arc2026-nvarc38-fnx-r64-v030-20261026") if a.nvarc else BASE_REF
    out_dir = ROOT / "kernels" / name.replace("-", "_")  # kernels/ is git-ignored
    show = lambda suffix: subprocess.run(["git", "-C", str(ROOT), "show", base_ref + suffix], check=True,
                                         capture_output=True, text=True).stdout
    nb, meta = json.loads(show(".ipynb")), json.loads(show(".kernel-metadata.json"))
    cells = nb["cells"]
    src = lambda c: "".join(c["source"])

    def put(c, s):
        c["source"] = s.splitlines(keepends=True)

    def swap(c, old, new):
        s = src(c)
        assert s.count(old) == 1, old[:70]
        put(c, s.replace(old, new))

    def inline(name):
        return next(c for c in cells if src(c).startswith("%%writefile") and src(c).split("\n", 1)[0].endswith("/" + name))

    table_cell = next(c for c in cells if "INLINE_SOURCE_SHA256 = " in src(c))
    settings_cell = next(c for c in cells if src(c).lstrip().startswith("# Edit serving values") and "SETTINGS = {" in src(c))

    def rewrite(name, fn):
        c = inline(name)
        head, body = src(c).split("\n", 1)
        new = fn(body)
        swap(table_cell, hashlib.sha256(body.encode()).hexdigest(), hashlib.sha256(new.encode()).hexdigest())
        put(c, head + "\n" + new)

    rewrite("direct_arm.py", lambda body: CLIENT.read_text())

    def c27(body):
        old = ("def client_command(py, bundle, panel, direct, cfg, hidden, now, deadline):\n"
               "    argv = with_template(_C26_CLIENT(py, bundle, panel, direct, cfg, hidden, now, deadline), bundle, cfg)\n")
        new = ("TEMPERATURE = 0.6  # Lattice, 29-Oct: 0.6 beat the generation_config default 1.0 in 3 of 3 public-eval farm runs\n"
               "TOP_P = 1.0  # Lattice, 29-Oct (Jack): 0.6 + top_p 1.0 scored 70 vs 59/172 for 0.6 alone in one sweep; top_k stays 20\n"
               "SAMPLING_ARGS = [\"--temperature\", str(TEMPERATURE), \"--top-p\", str(TOP_P)]\n"
               + ("# Lattice, 30-Oct: hold new requests while mean KV usage over the DP engines is above 85% (box kvgate A/B)\n"
                  "SAMPLING_ARGS += [\"--admission-kv-high\", \"0.85\", \"--admission-floor\", \"32\", \"--admission-cooldown\", \"90\"]\n"
                  if a.admission else "")
               + ("# Lattice, 31-Oct (Jack): bias the end-of-turn tokens so turns do not end mid-reasoning without a grid\n"
                  "EOS_BIAS_IDS = Path(\"/kaggle/working/eos_bias_ids.json\")\n"
                  "EOS_BIAS_IDS.write_text(json.dumps({\"tokens\": {\"248046\": \"<|im_end|>\", \"248044\": \"<|endoftext|>\"}}))\n"
                  f"SAMPLING_ARGS += [\"--logit-bias-ids\", str(EOS_BIAS_IDS), \"--logit-bias\", \"{a.eos_bias}\"]\n"
                  if a.eos_bias is not None else "")
               + ("# Jack, 31-Oct: third attempt where the first two agree, then full passes over all; two most-voted grids.\n"
                  "# Only on clients that run the finish tail (the visible acceptance client has no tail and the flags need one).\n"
                  "ENSEMBLE_ARGS = [\"--vote-slots\", \"--agree-then-passes\"]\n\n\n"
                  "def _with_ensemble(argv):\n"
                  "    i = argv.index(\"--tail-priority\") if \"--tail-priority\" in argv else -1\n"
                  "    return argv + ENSEMBLE_ARGS if i >= 0 and argv[i + 1] == \"finish\" else argv\n"
                  if a.agree_then_passes else "") + "\n\n"
               "def client_command(py, bundle, panel, direct, cfg, hidden, now, deadline):\n"
               "    argv = with_template(_C26_CLIENT(py, bundle, panel, direct, cfg, hidden, now, deadline), bundle, cfg) \\\n"
               "        + SAMPLING_ARGS\n")
        old2 = ("    speed = with_template(_C26_CLIENT(py, bundle, speed_panel, speed_dir, cfg, True, now, deadline), bundle, cfg) \\\n"
                "        + scheduler_args(cfg)\n")
        new2 = old2[:-1] + " + SAMPLING_ARGS\n"
        old3 = '            "--tail-max-tries", str(cfg.get("direct_tail_max_tries", 2))]\n'
        new3 = ('            "--tail-max-tries", str(cfg.get("direct_tail_max_tries", 2))] \\\n'
                '        + ([\"--vote-slots\", \"--extra-on-disagree\", \"--followup-on-agree\", \"--full-passes\", '
                'str(cfg.get("direct_full_passes\", 2))] if cfg.get("direct_ensemble_vote") else [])\n')
        pairs = [(old, new), (old2, new2), (old3, new3)]
        if a.v2_bundle and a.stack_bias:   # read by r64v2_config.server_env (Son, 1254183f); s48_config is imported later
            pairs.append(("import c26_flashnext_vllm_runtime as c26\n",
                          "import c26_flashnext_vllm_runtime as c26\n"
                          "import os as _os\n"
                          "# Lattice, 31-Oct: server-side stop-token bias on Son's r64v2 stack (a request logit_bias is rejected with MTP)\n"
                          f"_os.environ['FNX_STACK_LOGIT_BIAS'] = {a.stack_bias!r}\n"))
        if a.agree_then_passes:   # wrap the main client and the speed check (the C26 client already carries the tail flags)
            pairs[0] = (pairs[0][0], pairs[0][1].replace(   # the flags go on the final argv (hidden: after the tail flags;
                "def client_command(py, bundle, panel, direct, cfg, hidden, now, deadline):\n",   # visible: none, no tail)
                "def client_command(py, bundle, panel, direct, cfg, hidden, now, deadline):\n"
                "    return _with_ensemble(_client_command(py, bundle, panel, direct, cfg, hidden, now, deadline))\n\n\n"
                "def _client_command(py, bundle, panel, direct, cfg, hidden, now, deadline):\n"))
            pairs[1] = (pairs[1][0], pairs[1][1].replace(" + SAMPLING_ARGS\n", " + SAMPLING_ARGS\n    speed = _with_ensemble(speed)\n"))
        for o, n in pairs:
            assert body.count(o) == 1, o[:70]
            body = body.replace(o, n)
        return body

    rewrite("c27_fnx_s48_runtime.py", c27)
    if not a.no_ensemble:
        swap(settings_cell, "'direct_tail_max_tries': 3,",
             "'direct_tail_max_tries': 8,  # Lattice 29-Oct ensemble: extra attempts on disagreement until time runs out")
    if not a.no_ensemble:
        swap(settings_cell, "    'direct_tail_max_tries': 8,", "    'direct_full_passes': 2,  # attempts for every output before extra attempts go to disagreements (3 for keep192)\n    'direct_tail_max_tries': 8,")
    if a.lanes is not None:
        swap(settings_cell, "'llm_streams': 64,", f"'llm_streams': {a.lanes},  # Jack 31-Oct (bundle s48_config.LANES = {a.lanes})")
    if a.tail_tries is not None:
        swap(settings_cell, "'direct_tail_max_tries': 3,", f"'direct_tail_max_tries': {a.tail_tries},  # Jack 31-Oct: keep going while there is time")
    if a.v2_bundle:   # settings labels to match what is mounted (the runtime reads the bundle's s48_config, not these)
        swap(settings_cell, "'bundle_dataset': 'sonphamorg/arc2fnx-r64-bundle',", f"'bundle_dataset': '{a.v2_bundle}',")
    if a.overlay_kernel:
        for key in ("'overlay_dataset': ", "'overlay_dataset_name': "):
            swap(settings_cell, key + "'sonphamorg/arc2fnx-r64-overlay-build',", key + f"'{a.overlay_kernel}',")
    old_id = [l.strip() for l in src(settings_cell).splitlines() if "'run_id':" in l]
    assert len(old_id) == 1
    swap(settings_cell, old_id[0], f"'run_id': '{name}',")
    if not a.no_ensemble:
        swap(settings_cell, "    'visible_tail': False,\n",
             "    'visible_tail': False,\n    'direct_ensemble_vote': True,  # Lattice 29-Oct: vote slots, extra attempts on "
             "disagreement, follow-up after agreement\n")
    if a.visible_skip:
        first = next(c for c in cells if c["cell_type"] == "code")
        for anchor in ("\n\n\ndef atomic_json", "\n\n\ndef prepare_inline_acceptance"):  # FN-only / NVARC + FN first cell
            head, sep, rest = src(first).partition(anchor)
            if sep:
                break
        assert sep and "def hidden_rerun():" in head and "import os" in head
        put(first, head + "\n" + notebook_visible_skip.HEADER.replace("{marker}", notebook_visible_skip.MARKER) + sep + rest)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    if a.v2_bundle:
        assert "sonphamorg/arc2fnx-r64-bundle" in meta["dataset_sources"]
        meta["dataset_sources"] = [a.v2_bundle if d == "sonphamorg/arc2fnx-r64-bundle" else d for d in meta["dataset_sources"]]
    if a.overlay_kernel:
        ks = meta["kernel_sources"]
        assert "sonphamorg/arc2fnx-r64-overlay-build" in ks and "sonphamorg/arc2fnx-r64-cache" in ks
        meta["kernel_sources"] = [a.overlay_kernel if k == "sonphamorg/arc2fnx-r64-overlay-build" else k for k in ks
                                  if k != "sonphamorg/arc2fnx-r64-cache"]
    meta.update(id=f"jcole75/{name}", title=name, code_file=f"{name}.ipynb", keywords=["gpu"])
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    subprocess.run([sys.executable, str(ROOT / "scripts/check_inline_checksums.py"), str(out_dir / f"{name}.ipynb")], check=True)
    print("built", out_dir / f"{name}.ipynb", "(visible-skip)" if a.visible_skip else "")


if __name__ == "__main__":
    main()
