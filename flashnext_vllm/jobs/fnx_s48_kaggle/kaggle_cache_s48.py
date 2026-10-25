#!/usr/bin/env python3
"""Flash-Next stack48 boot + compile-cache pack on Kaggle 4x L4, without NVARC (~15 min).

The entry notebook's C27 controller restores a cache pack when one is attached (cache_manifest.json +
boot_cache_pack.tar, kaggle_fast.locate / extract_cache). Without one, a stack48 boot spends ~4 min compiling Triton
kernels and capturing graphs (v4 fallback boot, 22-Oct). This builds the pack with the entry's exact launch: the same
inputs and fast-load path (kaggle_fast), the same argv and env (s48_config.server_argv / server_env plus C27's
LOAD_ENV), the same MODEL_DIR. Then:
  1. a 6-lane deep-prompt pass (16k-token prompts: the lazily compiled prefill / conv / gating kernels, as kaggle_fast
     FNX_MODE=cold does), and a 48-lane pass (every decode batch size, mixed prefill + decode)
  2. the server stops; every compile cache dir under TMP/cache goes into /kaggle/working/cache/boot_cache_pack.tar
Also a quick boot check: /kaggle/working/fnx/phases.json has the server's phase times, mem.jsonl the container memory.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kaggle_fast as kf  # noqa: E402
import s48_config  # noqa: E402

LOAD_ENV = getattr(s48_config, "KAGGLE_LOAD_ENV", {"ARC2_FNX_PLE_REGISTER": "1"})  # what the C27 entry serves with


def main():
    kf.event("start", mode="s48_cache", container_age_s=kf.container_age())
    gpus = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
    if gpus.count("L4") != 4:
        raise SystemExit("expected 4x L4, got:\n" + gpus)
    mem = kf.MemSampler()
    mem.start()
    inputs = kf.locate()
    kf.event("located", **{k: str(v) for k, v in inputs.items()})
    for k in ("hybrid", "overlay", "venv", "bundle"):
        if k not in inputs:
            raise SystemExit(f"missing input: {k}")
    hybrid, overlay, bundle = inputs["hybrid"], inputs["overlay"], inputs["bundle"]
    parts = sorted(inputs["venv"].glob("venv-*-of-*.tar"))
    vp = kf.Prefetch([(str(q), 0, q.stat().st_size) for q in parts], 192, chunk=16 << 20)
    vp.run()
    kf.event("venv_cached", gb=round(vp.bytes / 1e9, 2), seconds=round(vp.t_end - vp.t_start, 1))
    pf = kf.Prefetch(kf.prefetch_ranges(overlay, hybrid), kf.STREAMS)
    pf.start()
    kf.event("venv_ready", **kf.extract_venv(inputs["venv"]))
    os.environ["JOB_DIR"] = str(bundle)
    os.environ.setdefault("ARC2_FNX_PARALLEL_SPAWN", "1")
    kf.event("libcuda", target=kf.libcuda_link_dir())
    import fnx_boot as fb  # its ENV_BASE puts every compile cache under TMP/cache

    kf.event("wheels", installed=kf.install_wheels(bundle, fb.PY))
    kf.model_dir(overlay, hybrid)
    argv = s48_config.server_argv(str(fb.PY), kf.MODEL_DIR, kf.PORT, overlay=True)
    if getattr(s48_config, "KAGGLE_ENGRAM", None) is not None:  # the entry's PLE layout (one shared copy)
        argv[argv.index("--engram-config") + 1] = json.dumps(s48_config.KAGGLE_ENGRAM)
    # C27's server env, key for key (prepare(): ENV_BASE + offline flags + LOAD_ENV + s48_config.server_env + libs)
    env = dict(fb.ENV_BASE, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
               ARC2_FNX_PARALLEL_SPAWN="1", PYTHONPATH="", PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1",
               TZ="America/Chicago", **LOAD_ENV, **s48_config.server_env(bundle))
    env.pop("PYTHONHOME", None)
    site = Path(str(fb.PY)).parents[1] / "lib"
    libdirs = sorted(str(p) for p in site.glob("python3*/site-packages/nvidia/*/lib"))
    if libdirs:
        env["LD_LIBRARY_PATH"] = ":".join(libdirs + [env.get("LD_LIBRARY_PATH", "")]).rstrip(":")
    log = kf.OUT / "server.log"
    t_launch = time.time()
    proc = subprocess.Popen(argv, stdout=open(log, "a"), stderr=subprocess.STDOUT, env=env, start_new_session=True)
    kf.event("server_launched", argv=" ".join(argv[1:])[:1500])
    ready = False
    while time.time() - t_launch < 1800:
        if proc.poll() is not None:
            kf.event("server_died", code=proc.returncode, tail=log.read_text(errors="replace").splitlines()[-30:])
            break
        if kf.health():
            ready = True
            break
        time.sleep(0.5)
    kf.event("server_ready" if ready else "server_not_ready", seconds=round(time.time() - t_launch, 1),
             prefetch_gb=round(pf.bytes / 1e9, 1), prefetch_s=round((pf.t_end or time.time()) - (pf.t_start or time.time()), 1))
    if ready:
        fb.smoke(kf.BASE, kf.OUT / "smoke.json")
        import depth_load

        prompts = kf.TMP / "jit_prompts.json"
        code = ("import json, sys, pathlib\nsys.path.insert(0, %r)\nimport depth_load\n"
                "json.dump({'deep': depth_load.build_prompts(pathlib.Path(%r), pathlib.Path(%r), 6, 16000),"
                " 'wide': depth_load.build_prompts(pathlib.Path(%r), pathlib.Path(%r), %d, 3000, seed=1)},"
                " open(%r, 'w'))\n") % (str(bundle), str(bundle / "arc-agi-2_training_challenges.json"),
                                        str(kf.MODEL_DIR), str(bundle / "arc-agi-2_training_challenges.json"),
                                        str(kf.MODEL_DIR), s48_config.LANES, str(prompts))
        subprocess.run([str(fb.PY), "-c", code], check=False)
        p = json.loads(prompts.read_text())
        # wide: every decode batch size of the stack's lane count (48 for stack48, 56 for stack56)
        for name, streams, seconds, gen in (("deep", 6, 240, 256), ("wide", s48_config.LANES, 240, 768)):
            t = time.time()
            depth_load.run_level(kf.BASE, "fnx", p[name], streams, seconds, gen, kf.OUT / f"jit_{name}.jsonl", once=True)
            kf.event("jit_workload", pass_=name, seconds=round(time.time() - t, 1),
                     triton_jit=kf.server_phases(log).get("triton_jit_during_inference"))
    try:
        os.killpg(proc.pid, 2)
        proc.wait(timeout=90)
    except Exception:  # noqa: BLE001
        os.killpg(proc.pid, 9)
    kf.event("memory", **mem.peak, now=mem.read())
    (kf.OUT / "phases.json").write_text(json.dumps({"ready": ready, "events": kf.EVENTS,
                                                   "server": kf.server_phases(log)}, indent=1) + "\n")
    if not ready:
        raise SystemExit("server never became ready: no cache pack")
    dst = Path("/kaggle/working/cache")
    dst.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dst / "boot_cache_pack.tar", "w") as tf:
        for sub in kf.CACHE_DIRS:
            if (kf.TMP / "cache" / sub).exists():
                tf.add(kf.TMP / "cache" / sub, arcname=sub)
    sizes = {s: round(sum(f.stat().st_size for f in (kf.TMP / "cache" / s).rglob("*") if f.is_file()) / 1e6, 1)
             for s in kf.CACHE_DIRS if (kf.TMP / "cache" / s).exists()}
    (dst / "cache_manifest.json").write_text(json.dumps({"dirs_mb": sizes, "model_dir": str(kf.MODEL_DIR),
                                                        "argv": " ".join(argv[1:]), "config": f"stack{s48_config.LANES}"},
                                                       indent=1) + "\n")
    kf.event("cache_packed", mb=round((dst / "boot_cache_pack.tar").stat().st_size / 1e6, 1), dirs_mb=sizes)
    kf.event("end")


if __name__ == "__main__":
    main()
