#!/usr/bin/env python3
"""arc2-jobs box (4x L4): rehearse the r64 Flash-Next-only entry the way Kaggle runs it, before anything is pushed
(Son, 25-Oct: "rehearse it, and show me the bundle and notebook before anything is pushed to Kaggle").

Every Kaggle input is laid out under ROOT/<its Kaggle name>, and every Kaggle notebook it depends on runs here with
its own script, its output moved into ROOT/<that notebook's name> as Kaggle mounts a kernel output. ROOT is
/tmp/kaggle/input: an arc2-jobs box mounts the job dir read-only at /kaggle/input, so the rehearsal's copies of the
bundle scripts and of the notebook have that one path literal rewritten ("/kaggle/input" -> ROOT, nothing else; the
notebook's inline SHA-256 table is recomputed for the rewritten cells, so its own source check still runs), and
summary.json lists every rewrite:
  layout    the bundle dataset (bundle.tar -> arc2fnx-r64-bundle; one kaggle_fast.py under ROOT, as C26's
            find_bundle insists) and the competition dir (the public evaluation challenges, no solutions)
  hybrid    the public hybrid at fnx_boot's pinned revision (the Kaggle dataset is a copy of it) [internet]
  drafter   fetch_mtp_draft.py, the arc2fnx-mtp-drafter notebook's code [internet]
  venv      kaggle_venv_build.py, the arc2fnx-venv-vllm030 notebook's code [internet]
  build     kaggle_build_s48.py, the arc2fnx-r64-overlay-build notebook's run cell (BUDGET_SECONDS=10800)
  cache     kaggle_cache_s48.py, the arc2fnx-r64-cache notebook's run cell
  entry     the entry notebook itself, executed cell by cell (jupyter nbconvert), a visible run: 4,200 s clock, the
            four-task public panel, the 5-minute 64-lane speed check, the acceptance checks
Before each GPU stage the box is made to look like a fresh Kaggle session: /tmp/arc2 removed, every file under
ROOT evicted from the page cache (posix_fadvise DONTNEED), /kaggle/working emptied. The entry stage runs in
a network namespace with only loopback when the box allows one (unshare -n); otherwise it runs with the entry's own
offline flags and says so. Not reproducible here: Kaggle's network-mounted /kaggle/input (load times) and its 185.8 GB
container memory limit (this box has 188 GB and no such cgroup limit; the peak is measured and reported).
Results: /kaggle/working/rehearsal/ (events.jsonl, summary.json, each stage's small files, the executed notebook).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

JOB = Path(__file__).resolve().parent
INPUT, WORK = Path("/tmp/kaggle/input"), Path("/kaggle/working")  # INPUT: the rehearsal's /kaggle/input (ROOT)
RUNNER = {"rehearsal", "run.log", "s0"}  # /kaggle/working entries of the box runner and this script: never stage output
KAGGLE_INPUT = "/kaggle/input"
REH = WORK / "rehearsal"
NAMES = {"bundle": "arc2fnx-r64-bundle", "hybrid": "qwen3-8-flash-next-w4a16-fp8ple-albucino",
         "venv": "arc2fnx-venv-vllm030", "drafter": "arc2fnx-mtp-drafter", "build": "arc2fnx-r64-overlay-build",
         "cache": "arc2fnx-r64-cache", "comp": "arc-prize-2026-arc-agi-2"}
HYBRID_REPO = "albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE"
HYBRID_REV = "c6af9fee7ad2cb8ef44b534a99b8c1b81fb0f6da"
HYBRID_FILES = ["model-*.safetensors", "model.safetensors.index.json", "config.json", "generation_config.json",
                "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "preprocessor_config.json",
                "video_preprocessor_config.json", "hybrid_sources.json", "SHA256SUMS"]  # fnx_boot's, without runtime/
NOTEBOOK = next(JOB.glob("arc2026-*.ipynb"))  # the box's one notebook: FN-only, NVARC + FN, or a timed NVARC + FN test
# NVARC + FN (Son, 26-Oct): NVARC's cells run on Python 3.11 with the Unsloth utility's packages on Kaggle; here
# nvarc_env.sh builds them (as the NVARC sweep box does) and registers Jupyter kernel "nvarc311" for the notebook
NVARC = "nvarc" in NOTEBOOK.name
# Kaggle's current layout (as /kaggle/input/competitions/): 6 levels deep, below kaggle_fast.locate's reach. The legacy
# qwen3_4b_grids15_sft139/... path (depth 4) let locate take NVARC's model for FN's hybrid (27-Oct a4 / nvreh3 runs)
NVARC_MODEL = "models/sorokin/qwen3_4b_grids15_sft139/transformers/bfloat16/1"
JUPYTER_PREFIX = Path("/tmp/jupyter_nvarc")
T0 = time.time()
SUMMARY: dict = {"notebook": NOTEBOOK.name, "stages": {}}


def event(kind: str, **kw) -> None:
    rec = {"t": round(time.time() - T0, 1), "event": kind, **kw}
    with open(REH / "events.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def run(cmd, log: Path, env=None, cwd=WORK, timeout=None) -> int:
    with open(log, "ab") as out:
        try:
            return subprocess.run([str(c) for c in cmd], stdout=out, stderr=subprocess.STDOUT, cwd=cwd,
                                  env=env, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            return -9


def evict(root: Path) -> float:
    """Drop every file under root from the page cache (what a new Kaggle session finds there)."""
    gb = 0.0
    for p in root.rglob("*"):
        if p.is_file() and not p.is_symlink():
            try:
                fd = os.open(p, os.O_RDONLY)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                os.close(fd)
                gb += p.stat().st_size / 1e9
            except OSError:
                pass
    return round(gb, 1)


def fresh_session(stage: str) -> None:
    shutil.rmtree("/tmp/arc2", ignore_errors=True)
    for p in WORK.iterdir():
        if p.name not in RUNNER:
            shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()
    event("fresh_session", stage=stage, evicted_gb=evict(INPUT),
          mem_available_gb=round(int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1])
                                 / 1e6, 1))


def kernel_output(stage: str, name: str) -> None:
    """/kaggle/working (minus rehearsal/) becomes /kaggle/input/<name>; small files are kept for the download."""
    dst = INPUT / name
    dst.mkdir(parents=True, exist_ok=True)
    keep = REH / stage
    keep.mkdir(parents=True, exist_ok=True)
    for p in list(WORK.iterdir()):
        if p.name in RUNNER:
            continue
        for f in ([p] if p.is_file() else p.rglob("*")):
            if f.is_file() and f.stat().st_size < 5 << 20 and f.suffix not in (".tar", ".safetensors"):
                rel = f.relative_to(WORK)
                (keep / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, keep / rel)
        shutil.move(str(p), str(dst / p.name))
    event("kernel_output", stage=stage, name=name,
          gb=round(sum(f.stat().st_size for f in dst.rglob("*") if f.is_file()) / 1e9, 2))


def stage(name: str, fn) -> bool:
    t = time.time()
    event("stage_start", stage=name)
    try:
        ok, info = fn()
    except Exception as exc:  # noqa: BLE001
        ok, info = False, {"error": repr(exc)[:600]}
    SUMMARY["stages"][name] = {"ok": ok, "seconds": round(time.time() - t), **info}
    (REH / "summary.json").write_text(json.dumps(SUMMARY, indent=1) + "\n")
    event("stage_end", stage=name, ok=ok, seconds=round(time.time() - t), **info)
    return ok


def rewrite(text: str) -> tuple[str, int]:
    return text.replace(KAGGLE_INPUT, INPUT.as_posix()), text.count(KAGGLE_INPUT)


def s_layout():
    b = INPUT / NAMES["bundle"]
    b.mkdir(parents=True, exist_ok=True)
    with tarfile.open(JOB / "bundle.tar") as tf:
        tf.extractall(b)
    rewrites = {}
    for f in sorted(b.glob("*.py")):
        text, n = rewrite(f.read_text(encoding="utf-8"))
        if n:
            f.write_text(text, encoding="utf-8")
            rewrites[f"bundle/{f.name}"] = n
    SUMMARY["path_rewrites"] = rewrites
    comp = INPUT / NAMES["comp"]
    comp.mkdir(parents=True, exist_ok=True)
    shutil.copy2(JOB / "arc-agi_evaluation_challenges.json", comp / "arc-agi_evaluation_challenges.json")
    hits = sorted(str(p.parent) for p in INPUT.rglob("kaggle_fast.py"))
    return len(hits) == 1, {"bundle_files": len(list(b.iterdir())), "kaggle_fast_hits": hits, "rewrites": rewrites}


def s_hybrid():
    dest = INPUT / NAMES["hybrid"]
    code = ("from huggingface_hub import snapshot_download\n"
            f"snapshot_download({HYBRID_REPO!r}, revision={HYBRID_REV!r}, local_dir={str(dest)!r},"
            f" allow_patterns={HYBRID_FILES!r}, max_workers=16)\n")
    env = dict(os.environ, HF_HOME="/tmp/hf_dl")
    try:
        import hf_transfer  # noqa: F401
        env["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    except ImportError:
        pass
    rc = run([sys.executable, "-c", code], REH / "hybrid_download.log", env=env)
    shutil.rmtree(dest / ".cache", ignore_errors=True)
    shutil.rmtree("/tmp/hf_dl", ignore_errors=True)
    idx = json.loads((dest / "model.safetensors.index.json").read_text())["weight_map"] if rc == 0 else {}
    missing = sorted(f for f in set(idx.values()) if not (dest / f).exists())
    gb = round(sum(f.stat().st_size for f in dest.rglob("*") if f.is_file()) / 1e9, 1)
    return rc == 0 and idx and not missing, {"rc": rc, "gb": gb, "missing": missing[:3]}


def s_drafter():
    rc = run([sys.executable, "-u", JOB / "fetch_mtp_draft.py"], REH / "drafter.log")
    marker = WORK / "mtp-int4-g32" / "fnx_mtp_draft.json"
    info = json.loads(marker.read_text()) if marker.exists() else {}
    ok = rc == 0 and bool(info)
    if ok:
        kernel_output("drafter", NAMES["drafter"])
    return ok, {"rc": rc, "gb": info.get("gb"), "seconds_fetch": info.get("seconds")}


def s_venv():
    rc = run([sys.executable, "-u", JOB / "kaggle_venv_build.py"], REH / "venv_build.log", timeout=5400)
    man = WORK / "venv" / "venv_manifest.json"
    info = json.loads(man.read_text()) if man.exists() else {}
    ok = rc == 0 and bool(info)
    if ok:
        kernel_output("venv", NAMES["venv"])
    return ok, {"rc": rc, **{k: info.get(k) for k in ("vllm", "torch", "bytes", "files") if k in info}}


def run_cell(script: str, env: dict, log: Path, timeout: int) -> int:
    """make_kaggle_load.RUN_CELL: os.environ.update(env); the script found under /kaggle/input; its exit code."""
    path = sorted(INPUT.rglob(script))[0]
    return run([sys.executable, "-u", path], log, env=dict(os.environ, **env), timeout=timeout)


def s_build():
    fresh_session("build")
    rc = run_cell("kaggle_build_s48.py", {"BUDGET_SECONDS": "10800"}, REH / "build.log", 4 * 3600)
    verify = WORK / "overlay_verify.json"
    v = json.loads(verify.read_text()) if verify.exists() else {}
    boots = v.get("boots") or {}
    # gate: every weight of the overlay boot hashes equal to the stock boot's (scratch buffers aside); greedy text is
    # reported, not required (25-Oct: A and B diverged at token 5 / 18 on 2 of 4 prompts with identical weights)
    ok = rc == 0 and bool(v.get("lossless")) and (WORK / "overlay" / "fnx_overlay.json").exists()
    info = {"rc": rc, "lossless": v.get("lossless"), "greedy_equal": v.get("greedy_equal"),
            "hashes": {k: (v.get("hashes_A_vs_B") or {}).get(k) for k in ("params", "equal", "differ_count",
                                                                          "scratch_differ_count")},
            "boots": {t: {k: b.get(k) for k in ("ready", "wall_to_ready_s")} | {
                "gen_tok_s": (b.get("workload") or {}).get("gen_tok_s")} for t, b in boots.items()}}
    if (WORK / "overlay").exists():
        kernel_output("build", NAMES["build"])
    return ok, info


def s_cache():
    fresh_session("cache")
    rc = run_cell("kaggle_cache_s48.py", {}, REH / "cache.log", 3 * 3600)
    man = WORK / "cache" / "cache_manifest.json"
    info = {"rc": rc, "manifest": json.loads(man.read_text()) if man.exists() else None}
    ok = rc == 0 and man.exists()
    if (WORK / "cache").exists():
        kernel_output("cache", NAMES["cache"])
    return ok, info


def netns_prefix() -> list[str]:
    for pre in (["unshare", "-n"], ["unshare", "-rn"]):
        r = subprocess.run(pre + ["sh", "-c", "ip link set lo up && python3 -c 'import socket; socket.create_connection((\"8.8.8.8\", 53), 3)'"],
                           capture_output=True, text=True)
        if r.returncode != 0 and ("Network is unreachable" in r.stderr or "OSError" in r.stderr or "timed out" in r.stderr):
            return pre  # the namespace works and has no route out
    return []


def rewritten_notebook() -> dict:
    """The entry notebook with ROOT for /kaggle/input in every cell, and its inline SHA-256 table recomputed for the
    rewritten %%writefile bodies (the hashes are sha256 of each body)."""
    import hashlib
    import re

    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    shas, counts, runtime = {}, {}, {}
    for i, c in enumerate(nb["cells"]):
        text, n = rewrite("".join(c["source"]))
        m = re.match(r"%%writefile\s+(\S+)\n", text)
        if m:  # the box's IPython writes whitespace-only lines of a %%writefile body as empty lines (Kaggle's keeps
            # them): write the bodies that way, so the hash tables below are what lands on disk (27-Oct: arc_solver.py)
            lines = text[m.end():].split("\n")
            text = text[:m.end()] + "\n".join("" if line.strip() == "" else line for line in lines)
        c["source"] = text.splitlines(keepends=True)
        if m:
            shas[m.group(1).split("/bundle/", 1)[-1]] = hashlib.sha256(text[m.end():].encode("utf-8")).hexdigest()
            if "/bundle/" not in m.group(1):  # an NVARC runtime file: its guard accepts body or body + "\n"
                body = text[m.end():].encode("utf-8")
                runtime[m.group(1)] = list(dict.fromkeys((hashlib.sha256(body).hexdigest(), hashlib.sha256(
                    body if body.endswith(b"\n") else body + b"\n").hexdigest())))
        if n:
            counts[f"cell {i}" + (f" ({m.group(1).rsplit('/', 1)[-1]})" if m else "")] = n
    import ast

    for c in nb["cells"]:
        text = "".join(c["source"])
        if "INLINE_SOURCE_SHA256 = " in text:  # a JSON block (FN-only) or a one-line dict (NVARC + FN): either way
            node = next(n for n in ast.parse(text).body if isinstance(n, ast.Assign)
                        and getattr(n.targets[0], "id", "") == "INLINE_SOURCE_SHA256")
            seg = ast.get_source_segment(text, node.value)
            table = ast.literal_eval(seg)
            # a name without a %%writefile cell (NVARC + FN: src/__init__.py, written empty) keeps its hash: nothing
            # in it was rewritten
            new = {k: shas.get(k, v) for k, v in table.items()}
            c["source"] = text.replace(seg, json.dumps(new, indent=1), 1).splitlines(keepends=True)
            counts["inline sha table"] = sum(new[k] != table[k] for k in table)
        text = "".join(c["source"])
        if "expected_runtime_hashes = " in text:  # NVARC's guard on its own written files (settings.py's model paths)
            node = next(n for n in ast.parse(text).body if isinstance(n, ast.Assign)
                        and getattr(n.targets[0], "id", "") == "expected_runtime_hashes")
            seg = ast.get_source_segment(text, node.value)
            table = ast.literal_eval(seg)
            new = {k: runtime.get(k, v) for k, v in table.items()}
            c["source"] = text.replace(seg, repr(new), 1).splitlines(keepends=True)
            counts["nvarc runtime hash table"] = sum(new[k] != table[k] for k in table)
    SUMMARY.setdefault("path_rewrites", {}).update({"notebook " + k: v for k, v in counts.items()})
    return nb


def s_entry():
    fresh_session("entry")
    pre = netns_prefix()
    event("entry_network", isolated=bool(pre), prefix=pre)
    nb_in = WORK / NOTEBOOK.name
    nb_in.write_text(json.dumps(rewritten_notebook(), indent=1) + "\n", encoding="utf-8")
    out = REH / "entry_executed.ipynb"
    cmd = ["jupyter", "nbconvert", "--to", "notebook", "--execute", "--ExecutePreprocessor.timeout=-1",
           f"--ExecutePreprocessor.kernel_name={'nvarc311' if NVARC else 'python3'}", "--output", str(out), str(nb_in)]
    if pre:
        cmd = pre + ["sh", "-c", "ip link set lo up && exec " + " ".join(f"'{c}'" for c in cmd)]
    t = time.time()
    env = dict(os.environ, JUPYTER_PATH=str(JUPYTER_PREFIX / "share" / "jupyter")) if NVARC else None
    rc = run(cmd, REH / "entry_nbconvert.log", env=env, timeout=int(os.environ.get("REHEARSE_ENTRY_TIMEOUT", 3 * 3600)))
    acc = WORK / "INLINE_ACCEPTANCE.json"
    a = json.loads(acc.read_text()) if acc.exists() else {}
    keep = REH / "entry"
    keep.mkdir(exist_ok=True)
    for f in WORK.rglob("*"):  # the run's small files: C27 events, phases, speed check, client records
        if f.is_file() and REH not in f.parents and f.stat().st_size < 20 << 20 and f.suffix not in (".tar", ".safetensors"):
            rel = f.relative_to(WORK)
            (keep / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, keep / rel)
    return rc == 0 and bool(a.get("passed")), {"rc": rc, "wall_s": round(time.time() - t), "network_isolated": bool(pre),
                                                "acceptance": a.get("checks"), "filled_slots": a.get("filled_slots")}


def s_nvarc_env():
    """NVARC's Python 3.11 runtime + the Jupyter kernel the notebook runs on, and NVARC's model at its Kaggle path
    under ROOT (nvarc_env.sh; the model checked against the Kaggle model's sha256)."""
    model = INPUT / NVARC_MODEL
    rc = run(["bash", JOB / "nvarc_env.sh"], REH / "nvarc_env.log", timeout=5400,
             env=dict(os.environ, JUPYTER_PREFIX=str(JUPYTER_PREFIX), NVARC_MODEL_DIR=str(model)))
    log = (REH / "nvarc_env.log").read_text(errors="replace")
    # kaggle_fast.locate's walk (5 levels, model.safetensors.index.json, overlay / drafter dirs skipped) must see only
    # FN's hybrid, never NVARC's model
    hybrids = []
    for d, names, files in os.walk(INPUT):
        if len(Path(d).relative_to(INPUT).parts) > 5:
            names[:] = []
            continue
        if "model.safetensors.index.json" in files and not {"fnx_overlay.json", "fnx_mtp_draft.json"} & set(files):
            hybrids.append(str(d))
    ok = (rc == 0 and "model verified" in log and "nvarc311:" in log
          and str(INPUT / NAMES["hybrid"]) in hybrids and str(model) not in hybrids)
    return ok, {"rc": rc, "hybrid_candidates": hybrids,
                "runtime": next((l for l in log.splitlines() if l.startswith("nvarc311:")), None),
                "model_gb": round(sum(f.stat().st_size for f in model.rglob("*") if f.is_file()) / 1e9, 2)
                if model.exists() else None}


def main():
    REH.mkdir(parents=True, exist_ok=True)
    # a Spot restart restores /kaggle/working from the earlier attempt, but every input lived in /tmp: start over
    restored = [p.name for p in WORK.iterdir() if p.name not in RUNNER]
    for name in restored:
        p = WORK / name
        shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()
    event("start", notebook=NOTEBOOK.name, python=sys.version.split()[0], cleared_restored=restored)
    stages = [("layout", s_layout), ("hybrid", s_hybrid), ("drafter", s_drafter), ("venv", s_venv),
              ("build", s_build), ("cache", s_cache)] + ([("nvarc_env", s_nvarc_env)] if NVARC else []) + [("entry", s_entry)]
    # REHEARSE_STAGES=a,b,...: run only these (a timed test without the overlay build / cache: C27 materializes the
    # checkpoint from the mounted hybrid instead)
    want = [s for s in os.environ.get("REHEARSE_STAGES", "").split(",") if s]
    if want:
        stages = [(n, f) for n, f in stages if n in want]
    event("stages", run=[n for n, _ in stages])
    for name, fn in stages:
        if not stage(name, fn):
            event("stopped", at=name)
            break
    event("end", seconds=round(time.time() - T0))


if __name__ == "__main__":
    main()
