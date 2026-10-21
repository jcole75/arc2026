#!/usr/bin/env python3
"""Box job: build the keep-384 (Jack's prune25) INT4 overlay for Kaggle and prove the fnx_overlay loader is lossless.

  1  env + hybrid download (fnx_boot), prune with keep384_jack.json, requant as the speed thread's "full" config
     (fnx_lanes.config_args: INT4 GDN / QSA / HC up, --clip)
  2  build_overlay.py -> OUT/overlay: fnx_overlay.json + overlay-*.safetensors + config / tokenizer (the private
     Kaggle dataset)
  3  boots of the "full" serving config, all from the same model path /tmp/arc2/models/k384 (so compile caches
     carry over), each followed by the same greedy prompts:
       A  stock loader on the materialized checkpoint, parameter hashes      (cold compile caches)
       B  fnx_overlay loader on hybrid + overlay, parameter hashes
       C  fnx_overlay, timing only
       D  fnx_overlay + deferred PLE fill, timing only
       E  stock loader, timing only
     A vs B: every parameter / buffer hash; A..E: greedy token ids. OUT/overlay_verify.json has the verdict.
  4  the compile caches as OUT/cache/boot_cache_pack.tar + cache_manifest.json (same paths as the Kaggle notebook;
     FNX_OV_JIT_BOOT=<tag> runs a short 16k-prompt workload on that boot first, for the lazily compiled kernels)
Env: FNX_OV_BOOTS (default "ABCDE"), FNX_OV_JIT_BOOT, FNX_OV_WHEELS_INSTALLED (skip the uv wheel install).
Also run on Kaggle by kaggle_build_overlay.py (main(pre_boot=...)).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tarfile
import time
from pathlib import Path

import fnx_boot as fb
import fnx_lanes as fl

MASK = "keep384_jack.json"
KV = os.environ.get("FNX_OV_KV", "int4_per_token_head")   # auto = bf16 KV (accurate, 10-21)
MOE = os.environ.get("FNX_OV_MOE", "marlin")              # humming: ~2x Marlin on the W4A16 experts
INDEXER = os.environ.get("FNX_OV_INDEXER", "fp8")         # bf16 = corruption-safe with INT4 KV

PRUNED = "k384jack"
LINK = fb.MODELS / "k384"  # the one model path every boot (and the Kaggle notebook) uses
PORT = 8043
BASE = f"http://127.0.0.1:{PORT}"
PROMPTS = ["The capital of France is", "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
           "Grid puzzle. Input:\n0 0 1\n0 1 0\n1 0 0\nOutput (mirror left-right):\n",
           "List the first ten prime numbers:"]


def greedy(tag: str) -> dict:
    out = {}
    for i, p in enumerate(PROMPTS):
        try:
            r = fb.post_json(BASE + "/v1/completions", {"model": "fnx", "prompt": p, "max_tokens": 48, "temperature": 0,
                                                       "return_token_ids": True}, timeout=600)
            c = r["choices"][0]
            out[str(i)] = {"ids": c.get("token_ids"), "text": c["text"]}
        except Exception as exc:  # noqa: BLE001
            out[str(i)] = {"error": repr(exc)[:300]}
    (fb.OUT / f"greedy_{tag}.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def load_markers(log: Path) -> list:
    rows = []
    for line in log.read_text(errors="replace").splitlines():
        if "ARC2_FNX_LOAD " in line:
            try:
                rows.append(json.loads(line.split("ARC2_FNX_LOAD ", 1)[1]))
            except ValueError:
                pass
    return rows


def boot(tag: str, overlay: bool, hashes: bool, defer: bool, model_q4: str, env_cfg: dict) -> dict:
    d = fb.OUT / f"boot_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    if LINK.is_symlink() or LINK.is_file():
        LINK.unlink()
    elif LINK.exists():
        shutil.rmtree(LINK)
    if overlay:  # a real dir: small files + manifest + roots, as the Kaggle notebook builds it
        LINK.mkdir(parents=True)
        for f in (fb.OUT / "overlay").iterdir():
            if not f.name.endswith(".safetensors"):
                shutil.copy2(f, LINK / f.name)
        (LINK / "fnx_overlay_roots.json").write_text(json.dumps(
            {"hybrid": str(fb.MODELS / "hybrid"), "overlay": str(fb.OUT / "overlay")}))
    else:
        LINK.symlink_to(fb.MODELS / model_q4, target_is_directory=True)
    extra = ["--attention-config", json.dumps({"indexer_kv_dtype": "fp8"})] if INDEXER == "fp8" else []
    if overlay:
        extra += ["--load-format", "fnx_overlay"]
    # fnxov-002: the INT8-dense + bf16-KV boot OOMed in vLLM's memory profiling at 64 seqs / 8192 batched tokens on L4;
    # the Kaggle entry serves ~12 lanes, so boot (and pack caches) at the entry's shape
    seqs = int(os.environ.get("FNX_OV_SEQS", "64")); batch = int(os.environ.get("FNX_OV_BATCH", "8192"))
    util = float(os.environ.get("FNX_OV_UTIL", "0.96"))
    argv = [str(x) for x in fb.fnx_server_argv(LINK, PORT, seqs, batch, util, fl.graphs(seqs), KV, extra_args=extra)]
    if MOE != "marlin":
        argv[argv.index("--moe-backend") + 1] = MOE
    env = {"VLLM_PLE_CPU_OFFLOAD": "1", "OMP_NUM_THREADS": "4", **env_cfg}
    if MOE == "humming":  # humming's NVRTC JIT needs the venv's CUDA libs (humming-kernels[cu13]) on the loader path
        site = Path(str(fb.PY)).parents[1] / "lib"
        libdirs = sorted(str(p) for p in site.glob("python3*/site-packages/nvidia/*/lib"))
        env["LD_LIBRARY_PATH"] = ":".join(libdirs + [os.environ.get("LD_LIBRARY_PATH", "")]).rstrip(":")
    if hashes:
        env["ARC2_FNX_PARAM_HASHES"] = str(d / "hashes")
    if defer:
        env["ARC2_FNX_PLE_DEFER"] = "1"
    t = time.time()
    ready = fb.start_server(argv, d / "server.log", port=PORT, env_extra=env)
    import fnx_bootlab  # log phase parser (same regexes as the boot lab)

    res = {"tag": tag, "overlay": overlay, "hashes": hashes, "defer": defer, "ready": bool(ready),
           "wall_to_ready_s": round(time.time() - t), **fnx_bootlab.log_phases(d / "server.log"),
           "load_markers": load_markers(d / "server.log")}
    if ready:
        fb.smoke(BASE, d / "smoke.json")
        res["greedy"] = greedy(tag)
        if tag == os.environ.get("FNX_OV_JIT_BOOT"):
            try:  # build_prompts needs the tokenizer: run it in the venv
                fb.run([fb.PY, "-c", "import json, sys, pathlib; sys.path.insert(0, %r); import depth_load; "
                        "json.dump(depth_load.build_prompts(pathlib.Path(%r), pathlib.Path(%r), 6, 16000), open(%r, 'w'))"
                        % (str(fb.JOB), str(fb.JOB / "arc-agi-2_training_challenges.json"), str(LINK),
                           str(fb.TMP / "jit_prompts.json"))], log=d / "jit_prompts.log", check=False)
                import depth_load

                t = time.time()
                depth_load.run_level(BASE, "fnx", json.loads((fb.TMP / "jit_prompts.json").read_text()), 6, 300, 256,
                                     d / "jit_workload.jsonl", once=True)
                res["jit_workload_s"] = round(time.time() - t)
            except Exception as exc:  # noqa: BLE001
                res["jit_workload_error"] = repr(exc)[:300]
    fb.stop_server()
    fb.event("ov_boot", **{k: v for k, v in res.items() if k not in ("greedy", "load_markers")})
    return res


def compare_hashes(a: Path, b: Path) -> dict:
    out = {"ranks": 0, "params": 0, "equal": 0, "differ": [], "only_a": [], "only_b": []}
    for fa in sorted(a.glob("params_rank*.json")):
        fbb = b / fa.name
        if not fbb.exists():
            out["only_a"].append(fa.name)
            continue
        pa, pb = json.loads(fa.read_text())["params"], json.loads(fbb.read_text())["params"]
        out["ranks"] += 1
        for n in sorted(set(pa) | set(pb)):
            if n not in pb:
                out["only_a"].append(n)
            elif n not in pa:
                out["only_b"].append(n)
            else:
                out["params"] += 1
                if pa[n] == pb[n]:
                    out["equal"] += 1
                else:
                    out["differ"].append([fa.name, n, pa[n][:2], pa[n][3][:16], pb[n][3][:16]])
    for k in ("differ", "only_a", "only_b"):
        out[k + "_count"] = len(out[k])
        out[k] = out[k][:40]
    return out


def main(pre_boot=None):
    fb.event("start", budget=fb.BUDGET, job="fnx_kaggle_load/box_overlay", mask=MASK)
    results = {}
    try:
        for name, fn in (("env", fb.phase_env), ("dl", fb.phase_dl)):
            if not fb.done(name):
                fb.event("phase_start", phase=name)
                fn()
                fb.event("phase_end", phase=name)
        if not os.environ.get("FNX_OV_WHEELS_INSTALLED"):  # (the Kaggle wrapper unzips the wheels itself)
            whl = sorted(fb.JOB.glob("arc2_fnx_load-*.whl"))
            fb.run([sys.executable, "-m", "uv", "pip", "install", "--python", fb.PY, "--no-deps", "--reinstall", whl[-1]],
                   log=fb.OUT / "env" / "pip.log")
        if not (fb.MODELS / PRUNED / "PRUNE_RECEIPT.json").exists():
            t = time.time()
            fb.run([sys.executable, fb.JOB / "prune_experts.py", fb.MODELS / "hybrid", fb.JOB / MASK, fb.MODELS / PRUNED],
                   log=fb.OUT / "prune.log")
            fb.event("prune", seconds=round(time.time() - t))
        # 10-21: INT4 dense is accuracy-broken on ARC (0/30); INT8 dense + bf16 KV + humming MoE held 17+/30 (fnxacc-015)
        bits = int(os.environ.get("FNX_OV_DENSE_BITS", "4"))
        model_q4, env_cfg = fl.config_args(384, PRUNED, "full", True, True, KV, bits=bits)
        if not model_q4:
            raise RuntimeError("requant failed")
        if not (fb.OUT / "overlay" / "fnx_overlay.json").exists():
            t = time.time()
            fb.run([sys.executable, fb.JOB / "build_overlay.py", fb.MODELS / "hybrid", fb.MODELS / model_q4, fb.JOB / MASK,
                    fb.OUT / "overlay", "--name", f"k384jack-q{bits}-full"], log=fb.OUT / "build_overlay.log")
            fb.event("overlay_built", seconds=round(time.time() - t),
                     summary=fb.tail(fb.OUT / "build_overlay.log", 1))
        if pre_boot:
            pre_boot()
        for tag in os.environ.get("FNX_OV_BOOTS", "ABCDE"):
            overlay, hashes, defer = {"A": (False, True, False), "B": (True, True, False), "C": (True, False, False),
                                      "D": (True, False, True), "E": (False, False, False)}[tag]
            if fb.left() < 900:
                fb.event("skip_budget", boot=tag, left=round(fb.left()))
                break
            results[tag] = boot(tag, overlay, hashes, defer, model_q4, env_cfg)
        verdict = {}
        if "A" in results and "B" in results:
            verdict["hashes_A_vs_B"] = compare_hashes(fb.OUT / "boot_A" / "hashes", fb.OUT / "boot_B" / "hashes")
        ref = (results.get("A") or {}).get("greedy")
        verdict["greedy_equal_to_A"] = {t: (r.get("greedy") == ref) for t, r in results.items() if ref and t != "A"}
        verdict["boots"] = {t: {k: v for k, v in r.items() if k != "greedy"} for t, r in results.items()}
        (fb.OUT / "overlay_verify.json").write_text(json.dumps(verdict, indent=1) + "\n")
        fb.event("verdict", hashes=(verdict.get("hashes_A_vs_B") or {}).get("equal"),
                 differ=(verdict.get("hashes_A_vs_B") or {}).get("differ_count"),
                 greedy=verdict["greedy_equal_to_A"])
        pack_dir = fb.OUT / "cache"
        pack_dir.mkdir(parents=True, exist_ok=True)
        pack = pack_dir / "boot_cache_pack.tar"  # kaggle_fast.py finds it by cache_manifest.json
        subs = ("vllm", "triton", "inductor", "flashinfer", "nv", "xdg", "humming")
        with tarfile.open(pack, "w") as tf:
            for sub in subs:
                if (fb.TMP / "cache" / sub).exists():
                    tf.add(fb.TMP / "cache" / sub, arcname=sub)
        sizes = {sub: round(sum(f.stat().st_size for f in (fb.TMP / "cache" / sub).rglob("*") if f.is_file()) / 1e6, 1)
                 for sub in subs if (fb.TMP / "cache" / sub).exists()}
        (pack_dir / "cache_manifest.json").write_text(json.dumps({"dirs_mb": sizes, "model_dir": str(LINK),
                                                                  "boots": list(results)}, indent=1) + "\n")
        fb.event("cache_pack", mb=round(pack.stat().st_size / 1e6, 1), dirs_mb=sizes)
    finally:
        fb.stop_server()
        fb.event("end", seconds=round(time.time() - fb.T_START))


if __name__ == "__main__":
    main()
