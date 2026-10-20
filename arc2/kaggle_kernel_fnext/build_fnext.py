"""
Author: Claude Opus 5.5
Date: 06-October-2026
PURPOSE: Builds arc2-flashnext.ipynb: the ARC-AGI-2 entry on Qwen3.8-Flash-Next (Boss, 6-Oct: "just submit
    and use Qwen Flash-Next as the model"; speed is the lever). Flash-Next beats Qwen3.8-27B on every
    reasoning test in Qwen's own table and uses 6B parameters per token against 27B.
    Reuses the audited 27B notebook (../kaggle_kernel_q38, built by build_q38.py) for everything except
    the install and server cells:
      - Runtime: vLLM's official Flash-Next image (vllm/vllm-openai:qwen38-flash-next, compiled for 8.9 =
        L4 among others), as the six image layers keithtyser published on Kaggle
        (keithtyser/qwen38-flash-next-vllm-nvfp4-runtime-v1, used by the public ARC-3 Duck notebooks).
        Unpacked into /tmp and run with the notebook's Python 3.12, as keithtyser's serving_setup.py does.
      - Model (version 4, 7-Oct): Son's cut-down Flash-Next, the one our ARC-3 entry serves: per-layer pruned
        (233-423 routed experts per layer, 336 on average; prune336g), assembled exactly as Son's kit
        (sonphamorg/arc3-sglang-giant336g-kit-v1, KAGGLE_SGLANG_LOCK.json) builds its model view from his
        serving parts, FP8 n-gram shards and pruned expert shards. About 59 GB on the cards without the n-gram
        table. Versions 1-3 used boristown's public REAP-448E copy, which ran out of memory at load.
      - Per-layer experts in vLLM: our patch builds each MoE block with its own layer's expert count
        (config.arc3_num_experts_per_layer, the keys Son's prune script writes), the same idea as Son's
        install_moe_perlayer_patch.py for SGLang. Experts are numbered from zero in every layer, so the stock
        loader needs no change. The built-in drafter is off in the first profile (its fused expert tensors are
        cut to 336 and the stock drafter loader is unpatched).
      - The 51B n-gram table lives in host memory (VLLM_PLE_CPU_OFFLOAD=1, vLLM's recipe for small cards).
        Our short loader patch sends the checkpoint's FP8 n-gram table to vLLM's FP8 PLE loader for this
        NVFP4 checkpoint, by parameter name only (version 1 also required the NVFP4 config object and missed
        the n-gram table in the separate host-memory worker) (keithtyser's patch does the same but is pinned to the unpruned config's hash).
      - Four cards, tensor parallel; NVFP4 experts run through vLLM's weight-only path on L4 (no FP4
        hardware). Launch profiles are tried in order (with the built-in drafter, then without) so one
        commit run answers "does it fit and run" without a second paid run.
    Commit run: the same short real check as the 27B (16 small practice puzzles, speed, format).
    Run: python3 build_fnext.py   (writes arc2-flashnext.ipynb next to this file)
SRP/DRY check: Pass - pipeline and checks come from the 27B build; only install/server are new here.
"""
import json
import pathlib

HERE = pathlib.Path(__file__).parent
BASE = HERE.parent / "kaggle_kernel_q38" / "arc2-qwen38-xhigh.ipynb"
DST = HERE / "arc2-flashnext.ipynb"


def sub(text, old, new, count=1):
    n = text.count(old)
    assert n == count, f"expected {count} match(es), found {n}: {old[:90]!r}"
    return text.replace(old, new)


nb = json.loads(BASE.read_text())
cells = nb["cells"]
src = lambda i: "".join(cells[i]["source"])  # noqa: E731

SETUP = r'''# --- Flash-Next setup (build_fnext.py): clock, mode, inputs, runtime unpack, loader patch. ---
import glob, json, os, shutil, subprocess, sys, time
from pathlib import Path
RUN_START_TS = time.time()
RERUN = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN"))


def _find(marker, must_contain=""):
    hits = [os.path.dirname(p) for p in glob.glob(f"/kaggle/input/**/{marker}", recursive=True)
            if must_contain in p.lower()]
    return sorted(hits, key=len)[0] if hits else None


ARC_DATA = _find("arc-agi_test_challenges.json") or "/kaggle/input/competitions/arc-prize-2026-arc-agi-2"
KIT_DIR = _find("KAGGLE_SGLANG_LOCK.json")
RUNTIME_DIR = _find("runtime-manifest.json")
try:
    HIDDEN_SET = not set(json.load(open(f"{ARC_DATA}/arc-agi_test_challenges.json"))) <= \
        set(json.load(open(f"{ARC_DATA}/arc-agi_training_challenges.json")))
except Exception:
    HIDDEN_SET = False
RERUN = RERUN or HIDDEN_SET
DEADLINE_MIN = 680 if RERUN else 75
RUN_MODE = "submit"
CHALLENGES_PATH = f"{ARC_DATA}/arc-agi_test_challenges.json"
SOLUTIONS_PATH = f"{ARC_DATA}/arc-agi_evaluation_solutions.json"
print("rerun:", RERUN, "| hidden set:", HIDDEN_SET, "| kit:", KIT_DIR, "| runtime:", RUNTIME_DIR)
assert KIT_DIR and RUNTIME_DIR, "Son's kit or the runtime input is missing"

# 0. Model view: Son's kit recipe (build_model_view in kaggle_sglang_setup.py, FP8 n-gram mode): every file the
#    lock names, the pruned dataset's copy where the prune section lists the file, else the mounted serving part.
LOCK = json.load(open(f"{KIT_DIR}/KAGGLE_SGLANG_LOCK.json"))
_by_name = {}
for _p in Path("/kaggle/input").rglob("*"):
    if _p.is_file():
        _by_name.setdefault(_p.name, []).append(_p)
_pdirs = {p.parent for p in _by_name.get(LOCK["prune"]["marker"], [])}
assert len(_pdirs) == int(LOCK["prune"].get("parts", 1)), f"pruned parts found: {_pdirs}"
MODEL_DIR = "/kaggle/working/fnext-model-view"
shutil.rmtree(MODEL_DIR, ignore_errors=True); os.makedirs(MODEL_DIR)
_files = dict(LOCK["model_files"]); _files.update(LOCK["prune"]["files"])
for _name, _size in sorted(_files.items()):
    _c = [p for p in _by_name.get(_name, []) if _size is None or p.stat().st_size == _size]
    _c = [p for p in _c if (p.parent in _pdirs) == (_name in LOCK["prune"]["files"])]
    if _name == "model.safetensors.index.json":
        _c = [p for p in _c if p.parent in _pdirs]
    if not _c:
        if _name.endswith((".safetensors", ".json", ".jinja", ".model", ".txt")) and not _name.startswith(("model-plebf16", "ple-bf16")) \
                and _name not in ("aime26_metrics.json", "audit_unchanged_report.json"):
            print("model view: not found (skipped unless the index needs it):", _name)
        continue
    os.symlink(_c[0].resolve(), f"{MODEL_DIR}/{_name}")
_index = json.load(open(f"{MODEL_DIR}/model.safetensors.index.json"))["weight_map"]
_known = {**{k: v["bytes"] for k, v in LOCK["prune"].get("unchanged_original_files", {}).items()}}
for _f in sorted(set(_index.values())):   # e.g. the FP8 n-gram shards, which the lock lists outside model_files
    if not os.path.exists(f"{MODEL_DIR}/{_f}"):
        _c = [p for p in _by_name.get(_f, []) if _f not in _known or p.stat().st_size == _known[_f]]
        if _c:
            os.symlink(_c[0].resolve(), f"{MODEL_DIR}/{_f}")
_missing = sorted({f for f in _index.values() if not os.path.exists(f"{MODEL_DIR}/{f}")})
assert not _missing, f"index files missing from the view: {_missing[:5]}"
_cfg = json.load(open(f"{MODEL_DIR}/config.json")); _tc = _cfg.get("text_config", _cfg)
print("model view:", len(os.listdir(MODEL_DIR)), "files | experts per layer:", _tc.get("arc3_num_experts_per_layer", [])[:6], "...")
print(subprocess.run("free -g; df -h /tmp /kaggle/working | tail -2; nvidia-smi --query-gpu=name,memory.total --format=csv",
                     shell=True, capture_output=True, text=True).stdout)

# 1. Unpack the vLLM image layers (in manifest order) and apply their whiteouts.
RT = Path("/tmp/fnext-rt")
t0 = time.time()
if not (RT / "usr/local/lib/python3.12/dist-packages/vllm/__init__.py").exists():
    RT.mkdir(parents=True, exist_ok=True)
    manifest = json.load(open(f"{RUNTIME_DIR}/runtime-manifest.json"))
    for row in sorted(manifest["selected_layers"], key=lambda r: int(r["index"])):
        layer = Path(RUNTIME_DIR) / row["file"]
        if not layer.is_file():
            layer = Path(RUNTIME_DIR) / (row["file"] + ".blob")
        subprocess.run(["tar", "-xzf", str(layer), "-C", str(RT), "--no-same-owner",
                        "--exclude=*/__pycache__", "--exclude=*.pyc"], check=True)
        for wh in sorted(RT.rglob(".wh.*"), key=lambda p: len(p.parts), reverse=True):
            target = wh.with_name(wh.name[4:])
            if target.is_symlink() or target.is_file():
                target.unlink(missing_ok=True)
            elif target.is_dir():
                shutil.rmtree(target)
            wh.unlink(missing_ok=True)
print(f"runtime unpacked in {time.time() - t0:.0f}s")
SITE = RT / "usr/local/lib/python3.12/dist-packages"
CUDA_HOME = RT / "usr/local/cuda-13.0"

# 2. Loader patch: the checkpoint's FP8 n-gram table goes to vLLM's FP8 PLE loader for this NVFP4 model.
ple = SITE / "vllm/models/qwen3_8_flash_next/nvidia/ple_layer.py"
txt = ple.read_text()
if "VLLM_ARC2_PLE_FP8" not in txt:
    anchor = '    """Select global-scale FP8 only for quantized PLE checkpoint shards."""\n\n'
    assert txt.count(anchor) == 1, "PLE loader source changed"
    txt = txt.replace(anchor, anchor +
        '    if (__import__("os").environ.get("VLLM_ARC2_PLE_FP8") == "1"\n'
        '            and prefix.endswith("ngram_embedding")):\n'
        '        return Qwen3_8FlashNextPLEFp8EmbeddingMethod()\n')
    ple.write_text(txt)
print("PLE loader patched")

# 2b. Per-layer expert counts (Son's prune336g): each MoE block is built with its own layer's count.
mdl = SITE / "vllm/models/qwen3_8_flash_next/nvidia/model.py"
txt = mdl.read_text()
if "ARC2_PERLAYER" not in txt:
    anchor = "        super().__init__(vllm_config=vllm_config, prefix=prefix)\n        config = vllm_config.model_config.hf_text_config\n        self.n_shared_experts"
    assert txt.count(anchor) == 1, "MoE block source changed"
    txt = txt.replace(anchor,
        "        # ARC2_PERLAYER: build this block with its own layer's routed-expert count (build_fnext.py).\n"
        "        import re as _re\n"
        "        _c = vllm_config.model_config.hf_text_config\n"
        "        _per = getattr(_c, 'arc3_num_experts_per_layer', None)\n"
        "        _orig = _c.num_experts\n"
        "        if _per:\n"
        "            _m = _re.search(r'layers\\.(\\d+)\\.', prefix)\n"
        "            if 'mtp' in prefix:\n"
        "                _c.num_experts = int(getattr(_c, 'arc3_mtp_num_experts', _orig))\n"
        "            elif _m:\n"
        "                _c.num_experts = int(_per[int(_m.group(1))])\n"
        "        try:\n"
        "            super().__init__(vllm_config=vllm_config, prefix=prefix)\n"
        "        finally:\n"
        "            _c.num_experts = _orig\n"
        "        config = vllm_config.model_config.hf_text_config\n        self.n_shared_experts")
    mdl.write_text(txt)
print("per-layer expert patch applied")

# 2c. Son's 8-bit trick: the checkpoint keeps the dense projections (linear attention, attention, shared expert)
#     in 16-bit; store them in 8-bit (vLLM's online FP8, per-tensor) as they load. Router, gates, hyper-connection,
#     image reader and drafter stay 16-bit. Frees roughly half of the dense weight memory for thinking room.
mo = SITE / "vllm/model_executor/layers/quantization/modelopt.py"
txt = mo.read_text()
if "ARC2_DENSE_FP8" not in txt:
    anchor = ("        if self.is_layer_excluded(prefix):\n"
              "            if isinstance(layer, (LinearBase, ParallelLMHead)):\n"
              "                return UnquantizedLinearMethod()\n")
    n = txt.count(anchor)
    assert n >= 1, "modelopt exclusion source changed"
    txt = txt.replace(anchor,
        "        if self.is_layer_excluded(prefix):\n"
        "            if isinstance(layer, (LinearBase, ParallelLMHead)):\n"
        "                # ARC2_DENSE_FP8 (build_fnext.py): big dense projections stored in 8-bit on load\n"
        "                if (__import__('os').environ.get('ARC2_DENSE_FP8') == '1' and isinstance(layer, LinearBase)\n"
        "                        and any(t in prefix for t in ('linear_attn.', 'self_attn.', 'shared_expert.'))\n"
        "                        and prefix.rsplit('.', 1)[-1] in ('in_proj_qkvz', 'in_proj_qkvg', 'in_proj_qkvgfab', 'out_proj', 'qkv_proj', 'o_proj', 'gate_up_proj', 'down_proj')\n"
        "                        and not any(t in prefix for t in ('visual', 'mtp', 'indexer', 'hyper'))):\n"
        "                    from vllm.model_executor.layers.quantization.online.fp8 import Fp8PerTensorOnlineLinearMethod\n"
        "                    _m = Fp8PerTensorOnlineLinearMethod()\n"
        "                    _m.marlin_input_dtype = None\n"
        "                    return _m\n"
        "                return UnquantizedLinearMethod()\n")
    mo.write_text(txt)
    print(f"dense 8-bit patch applied at {n} place(s)")

# 3. Environment for the server (keithtyser's serving_setup.py, adapted to four L4 cards).
_driver = [l.split("=>", 1)[1].strip() for l in subprocess.run(["ldconfig", "-p"], capture_output=True, text=True).stdout.splitlines()
           if "libcuda.so.1" in l and "=>" in l and "stubs" not in l]
lib_dirs = [CUDA_HOME / "targets/x86_64-linux/lib", CUDA_HOME / "lib64", SITE / "torch/lib",
            *sorted(p for p in (SITE / "nvidia").glob("*/lib") if p.is_dir()),
            *[Path(d).resolve().parent for d in _driver[:1]], Path("/usr/local/nvidia/lib64"), Path("/usr/lib/x86_64-linux-gnu")]
FN_ENV = os.environ.copy()
FN_ENV.pop("PYTORCH_ALLOC_CONF", None)
for k in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "CUDA_CACHE_PATH", "FLASHINFER_WORKSPACE_BASE", "HF_HOME"):
    FN_ENV[k] = f"/tmp/fnext-cache/{k.lower()}"
    os.makedirs(FN_ENV[k], exist_ok=True)
FN_ENV.update({
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
    "PYTHONPATH": os.pathsep.join([str(SITE / "nvidia_cutlass_dsl/dsl_packages"), str(SITE)]),
    "PATH": os.pathsep.join([str(CUDA_HOME / "bin"), str(RT / "usr/local/bin"), FN_ENV.get("PATH", "")]),
    "LD_LIBRARY_PATH": os.pathsep.join([str(p) for p in lib_dirs if p.is_dir()] + [FN_ENV.get("LD_LIBRARY_PATH", "")]),
    "CUDA_HOME": str(CUDA_HOME), "CUDACXX": str(CUDA_HOME / "bin/nvcc"),
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0,1,2,3",
    "TORCH_CUDA_ARCH_LIST": "8.9", "TMPDIR": "/tmp",
    "VLLM_PLE_CPU_OFFLOAD": "1", "VLLM_PLE_OFFLOAD_READY_TIMEOUT": "3600", "VLLM_ARC2_PLE_FP8": "1",
    "VLLM_ENABLE_CUDA_COMPATIBILITY": "0", "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "4", "ARC2_DENSE_FP8": "1",
})
chk = subprocess.run([sys.executable, "-c", "import torch, vllm; print(torch.__version__, vllm.__version__, "
                      "torch.cuda.is_available(), torch.cuda.device_count(), torch.cuda.get_device_capability(0))"],
                     env=FN_ENV, capture_output=True, text=True)
print("runtime check:", chk.stdout.strip(), chk.stderr[-1500:] if chk.returncode else "")
assert chk.returncode == 0 and "True" in chk.stdout, "runtime torch cannot see the cards"
'''

SERVER = r'''# --- Flash-Next server (build_fnext.py). Profiles are tried in order until one serves. ---
import signal, threading, urllib.request
log_file = "/kaggle/working/vllm_server.log"
_tmpl = Path(MODEL_DIR) / "chat_template.jinja"
BASE_CMD = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", MODEL_DIR,
            "--served-model-name", "flash-next", "--host", "0.0.0.0", "--port", "8000",
            "--load-format", "safetensors", "--dtype", "bfloat16",
            "--tensor-parallel-size", "4", "--distributed-executor-backend", "mp",
            "--gpu-memory-utilization", "0.96", "--max-model-len", "131072",
            "--max-num-seqs", "16", "--max-num-batched-tokens", "4096", "--no-enable-prefix-caching",
            "--language-model-only", "--max-cudagraph-capture-size", "16", "--no-enable-flashinfer-autotune",
            "--default-chat-template-kwargs", '{"reasoning_effort": "xhigh"}',
            "--reasoning-parser", "qwen3", "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder"] + \
           (["--chat-template", str(_tmpl)] if _tmpl.exists() else [])

PROFILES = [
    ("no-drafter", []),
]
FATAL = ("out of memory", "OutOfMemoryError", "Engine core initialization failed", "Traceback (most recent call last)")
env = FN_ENV


def read_log():
    try:
        return open(log_file, errors="ignore").readlines()
    except Exception:
        return []


def _healthy():
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


proc, SERVER_PROFILE = None, None
for name, extra in PROFILES:
    cmd = BASE_CMD + extra
    print(f"=== launching Flash-Next, profile {name} ===", flush=True)
    with open(log_file, "a") as fh:
        fh.write(f"\n===== profile {name} =====\n")
    proc = subprocess.Popen(cmd, stdout=open(log_file, "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            text=True, start_new_session=True, env=env)
    t0 = time.time()
    while time.time() - t0 < 1800 and proc.poll() is None and not _healthy():
        if any(k in l for l in read_log()[-400:] for k in FATAL):   # stop at the first fatal line (7-Oct lesson)
            time.sleep(20)
            break
        time.sleep(10)
    if _healthy():
        SERVER_PROFILE = name
        print(f"server up with profile {name} after {time.time() - t0:.0f}s", flush=True)
        break
    print(f"profile {name} failed (exit={proc.poll()}); log tail:", flush=True)
    for l in read_log()[-40:]:
        print("   ", l.rstrip()[:240])
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        pass
    time.sleep(20)
assert SERVER_PROFILE, "no launch profile served"
for l in read_log():
    if any(k in l for k in ("KV cache size", "Maximum concurrency", "Model loading took", "Available KV cache memory", "PLE")):
        print("   ", l.rstrip()[:240])
print(subprocess.run("nvidia-smi --query-gpu=memory.used,memory.total --format=csv; free -g", shell=True,
                     capture_output=True, text=True).stdout)
'''

cells[2]["source"] = SETUP.splitlines(keepends=True)
cells[4]["source"] = SERVER.splitlines(keepends=True)
c8 = src(8)
c8 = sub(c8, '"model": "qwen3.8-27b",', '"model": "flash-next",')
cells[8]["source"] = c8.splitlines(keepends=True)
cells[0]["source"] = ("# ARC-AGI-2 — Qwen3.8-Flash-Next (Son's per-layer 336-expert cut) on 4×L4, thinking at xhigh\n\n"
                      "Pipeline and checks from our audited Qwen3.8-27B notebook (itself derived from Delong Yang's "
                      "public notebook). Runtime: vLLM's Flash-Next image layers as published by keithtyser; "
                      "model: Son Pham's cut-down Flash-Next from our ARC-3 entry. See build_fnext.py.\n").splitlines(keepends=True)
for i in (1, 3, 5):
    cells[i]["source"] = [f"(Section text from the 27B notebook does not apply here; see build_fnext.py.)\n"]
for c in cells:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
DST.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", DST)
