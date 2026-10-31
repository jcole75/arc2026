"""Copy a box bundle and rebuild its arc2_fnx_plugins wheel from the tree, with the same module list as
jobs/fnx_tail_ab/make_bundle.py (+ EXTRA). Prints which wheel members changed against the source bundle's wheel, then
rehashes the manifest. Optional FILES entries (name=path) replace or add bundle files.
  python -I rewheel_bundle.py SRC_BUNDLE OUT_BUNDLE [extra_module.py ...] [--file name=path ...]"""
import hashlib
import importlib.util
import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(r"D:/codex-work/arc2-vllm-fnx")
spec = importlib.util.spec_from_file_location("acc_bundle", ROOT / "jobs/fnx_acc_k340/make_bundle.py")
acc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(acc)
MODS = ["dp_tp_moe.py", "oom_margin.py", "w8a16.py", "logits_topk.py", "pause_in_place.py", "p2p_comm.py",
        "qsa_decode_tune.py", "route_fused.py", "hc_down_fused.py", "expert_placement.py", "kv_block.py",
        "indexer_shard.py", "fault_probe.py", "qsa_sparse_tune.py", "compact_sample.py", "hc_upmix.py", "hada_pad.py",
        "kv_roll.py", "state_slots.py", "qsa_select_probe.py", "compact_reject.py", "gdn_replay.py",
        "gdn_spec_private.py", "host_tier.py"]

args = sys.argv[1:]
files = [a.split("=", 1) for i, a in enumerate(args) if i and args[i - 1] == "--file"]
plain = [a for i, a in enumerate(args) if a != "--file" and not (i and args[i - 1] == "--file")]
src, out, extra = Path(plain[0]), Path(plain[1]), plain[2:]
if out.exists():
    shutil.rmtree(out)
shutil.copytree(src, out)
old = next(out.glob("arc2_fnx_plugins-*.whl"))
old_members = {n: zipfile.ZipFile(old).read(n) for n in zipfile.ZipFile(old).namelist()}
old.unlink()
acc.dp2_bundle.wheel(ROOT / "fnx/plugins", out, extra=["arc2_fnx_plugins/" + m for m in MODS + extra])
new = next(out.glob("arc2_fnx_plugins-*.whl"))
new_members = {n: zipfile.ZipFile(new).read(n) for n in zipfile.ZipFile(new).namelist()}
for n in sorted(set(old_members) | set(new_members)):
    if n.endswith((".py",)) and old_members.get(n) != new_members.get(n):
        print("changed" if n in old_members and n in new_members else "added" if n in new_members else "removed", n)
for name, path in files:
    data = Path(path).read_bytes()
    if name.endswith((".sh", ".py")):
        data = data.replace(b"\r\n", b"\n")
    (out / name).write_bytes(data)
    print("file", name, "<-", path)
manifest = {p.relative_to(out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(out.rglob("*")) if p.is_file() and p.name != "BUNDLE_MANIFEST.json"}
(out / "BUNDLE_MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
print(out.name, len(manifest), "files", round(sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6, 1), "MB")
