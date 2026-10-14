#!/usr/bin/env python3
"""Credential-free C19 public download, source preflight and bounded serving.

Only task-owned server/client groups are controlled. Test labels are absent.
An independent local Vast guard owns spending and rental destruction.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = Path("/root/task_c10")
PORT = 8042
MODEL = "primitive-ai/Qwen3.8-Flash-Next-NVFP4"
REVISION = "e1b0da67618c246d4eccc6dc4cc9f9a1c2f94355"


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def clean_env(offline=True):
    result = dict(os.environ)
    for key in list(result):
        if any(word in key.upper() for word in ("TOKEN", "API_KEY", "CREDENTIAL", "SECRET", "ACCESS_KEY")):
            result.pop(key, None)
    result.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
                  VLLM_NO_USAGE_STATS="1", VLLM_PLE_CPU_OFFLOAD="1",
                  VLLM_PLE_OFFLOAD_READY_TIMEOUT="1800", OMP_NUM_THREADS="4",
                  HF_HOME=str(ROOT / "cache"), TORCH_HOME=str(ROOT / "torch-cache"))
    if offline:
        result.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    return result


def http(path, body=None, timeout=15):
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}" + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def stop(process):
    if process is None or process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=15)


def download():
    os.environ.update(clean_env(False))
    from huggingface_hub import HfApi, snapshot_download
    info = HfApi().model_info(MODEL, revision=REVISION, files_metadata=True, token=False)
    receipt = dict(repo=MODEL, revision=info.sha, token=False, started_unix=time.time(),
        files=[dict(name=x.rfilename, size=x.size,
                    lfs=dict(size=x.lfs.size, sha256=x.lfs.sha256) if x.lfs else None)
               for x in info.siblings])
    save(ROOT / "download_receipt.json", receipt)
    # Metadata first: serving gates must not mistake an incomplete tokenizer
    # for an architecture or hardware failure while large shards download.
    snapshot_download(MODEL, revision=REVISION, token=False, local_dir=ROOT / "model",
        cache_dir=ROOT / "cache", max_workers=4, allow_patterns=["*.json", "*.jinja", "*.txt", "*.model"])
    snapshot_download(MODEL, revision=REVISION, token=False, local_dir=ROOT / "model",
        cache_dir=ROOT / "cache", max_workers=8,
        allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.txt", "*.model"])
    receipt.update(finished_unix=time.time(),
        config_sha256=hashlib.sha256((ROOT / "model/config.json").read_bytes()).hexdigest(),
        files_downloaded=[dict(name=str(p.relative_to(ROOT / "model")), bytes=p.stat().st_size)
                          for p in (ROOT / "model").rglob("*") if p.is_file() and ".cache" not in p.parts])
    save(ROOT / "download_receipt.json", receipt)
    print(json.dumps({k: receipt[k] for k in ("repo", "revision", "started_unix", "finished_unix", "config_sha256")}))


def preflight():
    import vllm
    site = Path(vllm.__file__).parent
    paths = ["v1/ple_offload/connector.py", "v1/ple_offload/worker.py",
             "model_executor/models/qwen4_exp.py", "model_executor/layers/quantization/modelopt.py",
             "model_executor/layers/quantization/utils/nvfp4_moe_support.py"]
    versions = {}
    for name in ("vllm", "torch", "transformers", "flashinfer-python", "huggingface-hub"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    for name in paths:
        source = site / name
        if source.exists():
            target = ROOT / "source" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
    result = dict(unix=time.time(), versions=versions, vllm_site=str(site),
                  files={name: (site / name).exists() for name in paths})
    save(ROOT / "preflight.json", result)
    print(json.dumps(result, indent=2))


def sample(directory, start):
    result = dict(unix=time.time(), elapsed_seconds=time.time() - start)
    try:
        result["metrics"] = http("/metrics").decode()
    except Exception as error:
        result["metrics_error"] = type(error).__name__
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        result["gpu_csv"] = r.stdout
        if r.returncode:
            result["gpu_query_error"] = dict(returncode=r.returncode, stderr=r.stderr)
    except subprocess.TimeoutExpired:
        # Telemetry can wait behind a long CUDA host-registration operation.
        # Missing GPU samples are explicit; the independent lease guard stays live.
        result["gpu_csv"] = ""
        result["gpu_query_error"] = dict(error="nvidia_smi_timeout", timeout_seconds=10)
    result["meminfo"] = Path("/proc/meminfo").read_text()
    try:
        result["cgroup_memory_current"] = Path("/sys/fs/cgroup/memory.current").read_text().strip()
    except OSError:
        pass
    with (directory / "metrics.jsonl").open("a") as stream:
        stream.write(json.dumps(result) + "\n")


def serve(args):
    directory = ROOT / "runs" / args.name
    directory.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(ROOT / "model"), "--tokenizer", str(ROOT / "model"),
        "--served-model-name", MODEL, "--host", "127.0.0.1", "--port", str(PORT),
        "--dtype", "bfloat16", "--tensor-parallel-size", "4", "--enable-expert-parallel",
        "--distributed-executor-backend", "mp", "--language-model-only",
        "--max-model-len", str(args.context), "--max-num-seqs", str(args.streams),
        "--max-num-batched-tokens", "8192", "--gpu-memory-utilization", "0.94",
        "--kv-cache-dtype", args.kv_dtype, "--moe-backend", getattr(args, "moe_backend", "marlin"),
        "--reasoning-parser", "qwen3",
        "--enable-chunked-prefill", "--cpu-offload-gb", str(args.cpu_offload),
        "--engram-config", json.dumps(dict(cpu_offload=True))]
    if args.mtp:
        command += ["--speculative-config", json.dumps(dict(method="mtp", num_speculative_tokens=args.mtp,
                                                            draft_tensor_parallel_size=4))]
    if args.eager:
        command += ["--enforce-eager"]
    if getattr(args, "hf_overrides", None):
        command += ["--hf-overrides", json.dumps(args.hf_overrides)]
    if getattr(args, "small_graphs", False):
        command += ["--compilation-config", json.dumps(dict(cudagraph_capture_sizes=[1, 2, 4, 8, 16, 32, 64]))]
    overrides = {key: value for key, value in clean_env().items()
                 if key.startswith(("HF_", "TRANSFORMERS_", "VLLM_")) or key in ("OMP_NUM_THREADS", "TORCH_HOME")}
    save(directory / "server_command.json", dict(argv=command, environment=overrides, started_unix=time.time()))
    server = client = None
    start = time.time()
    try:
        with (directory / "server.log").open("w") as log:
            server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                      env=clean_env(), start_new_session=True)
        while time.time() - start < 2400:
            sample(directory, start)
            if server.poll() is not None:
                raise RuntimeError(f"server_exit_{server.returncode}")
            try:
                http("/health")
                break
            except Exception:
                time.sleep(15)
        else:
            raise RuntimeError("startup_timeout_2400s")
        (directory / "models.json").write_bytes(http("/v1/models"))
        save(directory / "ready.json", dict(startup_seconds=time.time()-start, unix=time.time()))
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(ROOT / "model", local_files_only=True, trust_remote_code=False)
        ids = tokenizer.encode("Here is a harmless list of integers for a serving test. " + " 1 2 3 4 5 6 7 8 9 0" * 400)
        prompt = tokenizer.decode(ids[:2048]) + "\nPlease reply with OK."
        body = dict(model=MODEL, messages=[dict(role="user", content=prompt)], max_tokens=32,
                    temperature=0, chat_template_kwargs=dict(enable_thinking=False))
        begin=time.time()
        response=json.loads(http("/v1/chat/completions", body=body, timeout=600))
        save(directory / "smoke.json", dict(seconds=time.time()-begin, body=body, response=response,
                                             raw_prompt_tokens=len(tokenizer.encode(prompt))))
        if args.minutes <= 0:
            return
        workload = [sys.executable, str(ROOT / "direct_arm.py"), "--challenges", str(ROOT / "eval120_challenges.json"),
            "--out", str(directory / "workload"), "--base-url", f"http://127.0.0.1:{PORT}", "--model", MODEL,
            "--effort", "xhigh", "--max-tokens", str(args.max_tokens), "--attempts", "1",
            "--concurrency", str(args.streams), "--context-tokens", str(args.context),
            "--template", str(ROOT / "arcprize_system_prompt.txt"), "--deadline-seconds", str(args.minutes*60),
            "--save-traces", "--seed-base", "20260910"]
        if args.dev40:
            workload += ["--targets", str(ROOT / "dev40_targets_20261013.json"), "--chain-tests"]
        save(directory / "workload_command.json", dict(argv=workload, started_unix=time.time()))
        begin=time.time()
        with (directory / "workload.log").open("w") as log:
            client=subprocess.Popen(workload,stdout=log,stderr=subprocess.STDOUT,env=clean_env(),start_new_session=True)
        while client.poll() is None and time.time()-begin < args.minutes*60:
            if server.poll() is not None:
                raise RuntimeError(f"server_died_{server.returncode}")
            if (ROOT / "STOP").exists():
                break
            sample(directory,begin)
            time.sleep(30)
        sample(directory,begin)
        save(directory / "window_end.json",dict(unix=time.time(),seconds=time.time()-begin,client_returncode=client.poll()))
    except Exception as error:
        save(directory / "failure.json",dict(unix=time.time(),error_type=type(error).__name__,error=str(error)))
        raise
    finally:
        stop(client)
        stop(server)
        save(directory / "teardown.json",dict(unix=time.time(), server_returncode=server.poll() if server else None,
                                               client_returncode=client.poll() if client else None))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("download","preflight","serve"))
    p.add_argument("--name",default="A_smoke_mtp0")
    p.add_argument("--streams",type=int,default=8)
    p.add_argument("--context",type=int,default=139264)
    p.add_argument("--cpu-offload",type=float,default=0)
    p.add_argument("--mtp",type=int,default=0)
    p.add_argument("--kv-dtype",choices=("fp8", "bfloat16", "auto"),default="fp8")
    p.add_argument("--eager",action="store_true")
    p.add_argument("--minutes",type=int,default=0)
    p.add_argument("--max-tokens",type=int,default=65536)
    p.add_argument("--dev40",action="store_true")
    args=p.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    if args.action=="download": download()
    elif args.action=="preflight": preflight()
    else: serve(args)


if __name__=="__main__":
    main()
