#!/usr/bin/env python3
"""Build the keep192 + RL Flash-Next-only entry (Lattice 30-Oct; Son: "test run the keep 192 notebook now").

Base: today's FN-only entry as built by build_fnx_only_ensemble_entry.py --no-ensemble (Son's FN-only r64 notebook,
0.6 + top_p 1.0, finish scheduler). Changes:
  - the keep256 overlay-build input is dropped, so c27's prepare() takes its no-overlay path and materialize() builds
    the model at load from the mounted Albucino hybrid;
  - materialize() prunes to keep192_reapsum_tau.json (uneven) from jcole75/arc2fnx-k192-rl-overlay, merges the RL
    LoRA adapter there (merge_lora_overlay.py), writes it over the pruned attention weights (apply_dense_overlay.py,
    receipt must say 156 tensors) and only then requants the dense layers INT8, the order the dataset README gives;
  - jcole75/arc2fnx-k192-rl-overlay is attached.
Every edited inline source gets its INLINE_SOURCE_SHA256 entry; scripts/check_inline_checksums.py must pass.
usage: build_fnx_k192rl_entry.py [--visible-skip] [--name SLUG]"""
import argparse, hashlib, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import notebook_visible_skip  # noqa: E402

BASE = ROOT / "kernels/arc2026_fnx_only_r64_t06p1_rehearsal_mark/arc2026-fnx-only-t06p1-rehearsal.ipynb"  # no skip header
BASE_META = ROOT / "kernels/arc2026_fnx_only_r64_t06p1_20261030/kernel-metadata.json"
OVERLAY_DS = "jcole75/arc2fnx-k192-rl-overlay"
OVERLAY_KERNEL = "sonphamorg/arc2fnx-r64-overlay-build"

OLD = '''        pruned, quant = fb.MODELS / "k340tau", fb.MODELS / "k340tau_q8lmhcd"
'''
NEW = '''        pruned, quant = fb.MODELS / "k192rl", fb.MODELS / "k192rl_q8lmhcd"
        # Lattice, 30-Oct: keep192 + RL adapter from jcole75/arc2fnx-k192-rl-overlay (mask, adapter, merge + overlay scripts)
        ovl = next(p.parent for p in Path("/kaggle/input").rglob("merge_lora_overlay.py"))
        mask, merged = ovl / "keep192_reapsum_tau.json", fb.MODELS / "k192rl_merged.safetensors"
'''
OLD_PRUNE = '''                subprocess.run([sys.executable, str(bundle / "prune_experts.py"), str(hybrid), str(bundle / self.s48.MASK),
                                str(pruned), "--allow-uneven"], check=True, stdout=open(log, "a"), stderr=subprocess.STDOUT)
            self.event("pruned", seconds=round(time.time() - t))
'''
NEW_PRUNE = '''                subprocess.run([sys.executable, str(bundle / "prune_experts.py"), str(hybrid), str(mask),
                                str(pruned), "--allow-uneven"], check=True, stdout=open(log, "a"), stderr=subprocess.STDOUT)
            self.event("pruned", seconds=round(time.time() - t))
            if not (pruned / "OVERLAY_RECEIPT.json").exists():  # merge + overlay after the prune, before the requant
                if not merged.exists():
                    subprocess.run([str(fb.PY), str(ovl / "merge_lora_overlay.py"), str(hybrid), str(ovl), str(merged)],
                                   check=True, stdout=open(log, "a"), stderr=subprocess.STDOUT, env=env)
                subprocess.run([str(fb.PY), str(ovl / "apply_dense_overlay.py"), str(pruned), str(merged)], check=True,
                               stdout=open(log, "a"), stderr=subprocess.STDOUT, env=dict(env, PYTHONPATH=str(ovl)))
            receipt = json.loads((pruned / "OVERLAY_RECEIPT.json").read_text())
            if receipt.get("tensors") != 156:
                raise RuntimeError(f"RL overlay wrote {receipt.get('tensors')} tensors, expected 156")
            self.event("rl_overlay", seconds=round(time.time() - t), tensors=receipt.get("tensors"),
                       adapter=json.loads((ovl / "adapter.json").read_text()).get("step"))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--visible-skip", action="store_true")
    ap.add_argument("--name", default="arc2026-fnx-k192rl27-t06p1-20261031")
    ap.add_argument("--k256", action="store_true",
                    help="keep256 RL instead (10-30, Son: RL on keep256): prune to the bundle's own mask (s48_config.MASK = "
                         "keep256_reap, the entry's experts) and take the adapter from --overlay-ds")
    ap.add_argument("--overlay-ds", default=None, help=f"adapter dataset (default {OVERLAY_DS}; with --k256 jcole75/arc2fnx-k256-rl-overlay)")
    ap.add_argument("--no-skip", action="store_true",
                    help="serve without the bundle's skip-experts refill (ARC2_FNX_SKIP_*): Lattice 31-Oct x3 holdout28, keep192 RL "
                         "step 40 scored 16-21 without it vs 11-15 with it at matched budgets")
    ap.add_argument("--base", type=Path, default=BASE,
                    help="base notebook without a visible-skip header (e.g. a build_fnx_only_ensemble_entry.py --eos-bias -3 rehearsal copy)")
    ap.add_argument("--tail-tries", type=int, default=None,
                    help="direct_tail_max_tries (Jack 31-Oct: no stop point, keep retrying while there is time)")
    ap.add_argument("--v2-bundle", default=None,
                    help="Son's r64v2 stack bundle dataset (e.g. jcole75/arc2fnx-r64v2-bundle: r64 bundle + r64v2_config.py as s48_config.py + "
                         "the 1254183f plugins wheel) in place of sonphamorg/arc2fnx-r64-bundle; sets FNX_STACK_UTIL 0.95, FNX_STACK_SKIP 0 and "
                         "FNX_STACK_LOGIT_BIAS (server-side stop-token bias) before the runtime imports the stack config")
    ap.add_argument("--logit-bias", default="248046:-3;248044:-3", help="with --v2-bundle: FNX_STACK_LOGIT_BIAS ('' = off)")
    a = ap.parse_args()
    overlay_ds = a.overlay_ds or ("jcole75/arc2fnx-k256-rl-overlay" if a.k256 else OVERLAY_DS)
    new_head = NEW
    if a.k256:
        new_head = (NEW.replace('"k192rl"', '"k256rl"').replace('"k192rl_q8lmhcd"', '"k256rl_q8lmhcd"')
                    .replace('# Lattice, 30-Oct: keep192 + RL adapter from jcole75/arc2fnx-k192-rl-overlay (mask, adapter, merge + overlay scripts)',
                             f'# Lattice, 30-Oct: keep256 (the bundle mask) + RL adapter from {overlay_ds} (adapter, merge + overlay scripts)')
                    .replace('mask, merged = ovl / "keep192_reapsum_tau.json", fb.MODELS / "k192rl_merged.safetensors"',
                             'mask, merged = bundle / self.s48.MASK, fb.MODELS / "k256rl_merged.safetensors"'))
        assert new_head != NEW and "self.s48.MASK" in new_head
    name = a.name
    out_dir = ROOT / "kernels" / name.replace("-", "_")  # kernels/ is git-ignored
    nb, meta = json.loads(a.base.read_text()), json.loads(BASE_META.read_text())
    cells = nb["cells"]
    src = lambda c: "".join(c["source"])
    put = lambda c, s: c.__setitem__("source", s.splitlines(keepends=True))
    table_cell = next(c for c in cells if "INLINE_SOURCE_SHA256 = " in src(c))
    settings_cell = next(c for c in cells if src(c).lstrip().startswith("# Edit serving values") and "SETTINGS = {" in src(c))

    def swap(c, old, new):
        s = src(c)
        assert s.count(old) == 1, old[:70]
        put(c, s.replace(old, new))

    c27 = next(c for c in cells if src(c).startswith("%%writefile") and src(c).split("\n", 1)[0].endswith("/c27_fnx_s48_runtime.py"))
    head, body = src(c27).split("\n", 1)
    new = body
    swaps = [(OLD, new_head), (OLD_PRUNE, NEW_PRUNE)]
    if a.v2_bundle:   # knobs read by r64v2_config.py at import (Son, 1254183f); c27 imports it after this line
        envs = {"FNX_STACK_UTIL": "0.95", "FNX_STACK_SKIP": "0"} | ({"FNX_STACK_LOGIT_BIAS": a.logit_bias} if a.logit_bias else {})
        swaps.append(("import c26_flashnext_vllm_runtime as c26\n",
                      "import c26_flashnext_vllm_runtime as c26\n"
                      "import os as _os\n"
                      "# Lattice, 31-Oct: Son's r64v2 stack knobs (util 0.95 for keep192, no skip-4, server-side stop-token bias)\n"
                      + "".join(f"_os.environ[{k!r}] = {v!r}\n" for k, v in envs.items())))
    if a.no_skip:
        swaps.append(("**LOAD_ENV, **s48_config.server_env(bundle))",
                      "**LOAD_ENV, **{k: v for k, v in s48_config.server_env(bundle).items() if not k.startswith(\"ARC2_FNX_SKIP\")})"))
    for o, n in swaps:
        assert new.count(o) == 1, o[:70]
        new = new.replace(o, n)
    swap(table_cell, hashlib.sha256(body.encode()).hexdigest(), hashlib.sha256(new.encode()).hexdigest())
    put(c27, head + "\n" + new)
    old_id = [l for l in src(settings_cell).splitlines() if "'run_id':" in l]
    assert len(old_id) == 1
    swap(settings_cell, old_id[0].strip(), f"'run_id': '{name}',")
    # the no-overlay load reads all 121 GB of the hybrid, prunes, merges and requants (keep340 on 22-Oct: 65 min before the
    # prefetch-join fix); room for it in setup and in the visible rehearsal's clock
    swap(settings_cell, "'server_startup_seconds': 3000,", "'server_startup_seconds': 4800,  # Lattice 30-Oct: prune + RL merge at load")
    swap(settings_cell, "'visible_max_seconds': 4200,", "'visible_max_seconds': 6000,  # Lattice 30-Oct: the load above")
    if a.tail_tries is not None:
        swap(settings_cell, "'direct_tail_max_tries': 3,", f"'direct_tail_max_tries': {a.tail_tries},  # Jack 31-Oct: keep retrying while there is time")
    if a.visible_skip:
        first = next(c for c in cells if c["cell_type"] == "code")
        h, sep, rest = src(first).partition("\n\n\ndef atomic_json")
        assert sep and "def hidden_rerun():" in h
        put(first, h + "\n" + notebook_visible_skip.HEADER.replace("{marker}", notebook_visible_skip.MARKER) + sep + rest)
    meta["kernel_sources"] = [k for k in meta["kernel_sources"] if k != OVERLAY_KERNEL]
    meta["dataset_sources"] = meta["dataset_sources"] + [overlay_ds]
    if a.v2_bundle:
        assert "sonphamorg/arc2fnx-r64-bundle" in meta["dataset_sources"]
        meta["dataset_sources"] = [a.v2_bundle if d == "sonphamorg/arc2fnx-r64-bundle" else d for d in meta["dataset_sources"]]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    meta.update(id=f"jcole75/{name}", title=name, code_file=f"{name}.ipynb", keywords=["gpu"])
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    subprocess.run([sys.executable, str(ROOT / "scripts/check_inline_checksums.py"), str(out_dir / f"{name}.ipynb")], check=True)
    print("built", out_dir / f"{name}.ipynb", "(visible-skip)" if a.visible_skip else "", "sources:", meta["kernel_sources"],
          meta["dataset_sources"])


if __name__ == "__main__":
    main()
