#!/usr/bin/env python3
"""C19b native-vLLM adapter with a mandatory, resumable checkpoint size gate."""
import argparse
import fnmatch
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time

import task_c19_remote_20261014 as base

EXPECTED_SAFETENSORS_BYTES = 186395827182
PATTERNS = ("*.json", "*.jinja", "*.txt", "*.model", "*.safetensors")
ORIGINAL_SERVE = base.serve
ORIGINAL_SAMPLE = base.sample


def verify_download(model, manifest):
    """Require every serving file, exact lengths, and all index shards."""
    required = [row for row in manifest["files"]
                if any(fnmatch.fnmatch(row["name"], pattern) for pattern in PATTERNS)]
    expected = sum(row["size"] for row in required if row["name"].endswith(".safetensors"))
    if expected != EXPECTED_SAFETENSORS_BYTES:
        raise RuntimeError(f"wrong frozen checkpoint total: {expected}")
    mismatches = []
    for row in required:
        path = model / row["name"]
        actual = path.stat().st_size if path.is_file() else None
        if actual != row["size"]:
            mismatches.append(dict(name=row["name"], expected=row["size"], actual=actual))
    if mismatches:
        raise RuntimeError("incomplete checkpoint: " + json.dumps(mismatches[:12]))
    index = json.loads((model / "model.safetensors.index.json").read_text())
    known = {row["name"] for row in required}
    missing = sorted(set(index["weight_map"].values()) - known)
    if missing:
        raise RuntimeError("unverified index shards: " + repr(missing))
    return dict(verified=True, repo=manifest["repo"], revision=manifest["revision"],
                required_files=len(required), required_bytes=sum(row["size"] for row in required),
                safetensors_bytes=expected, verified_unix=time.time(),
                config_sha256=hashlib.sha256((model / "config.json").read_bytes()).hexdigest())


def download():
    # No token is inherited or consulted; only pinned public files are fetched.
    from huggingface_hub import HfApi, snapshot_download
    manifest = json.loads((base.ROOT / "expected_model_manifest.json").read_text())
    assert manifest["repo"] == base.MODEL and manifest["revision"] == base.REVISION
    info = HfApi().model_info(base.MODEL, revision=base.REVISION, files_metadata=True, token=False)
    remote = {row.rfilename: row.size for row in info.siblings}
    assert info.sha == base.REVISION
    assert all(remote.get(row["name"]) == row["size"] for row in manifest["files"])
    env = base.clean_env(False)
    import os
    for key in list(os.environ):
        if key not in env:
            del os.environ[key]
    os.environ.update(env)
    receipt = dict(repo=base.MODEL, revision=base.REVISION, token=False,
                   started_unix=time.time(), attempts=[])
    base.save(base.ROOT / "download_receipt.json", receipt)
    for attempt in range(1, 4):
        try:
            snapshot_download(base.MODEL, revision=base.REVISION, token=False,
                local_dir=base.ROOT / "model", cache_dir=base.ROOT / "cache",
                max_workers=4, allow_patterns=["*.json", "*.jinja", "*.txt", "*.model"])
            snapshot_download(base.MODEL, revision=base.REVISION, token=False,
                local_dir=base.ROOT / "model", cache_dir=base.ROOT / "cache",
                max_workers=8, allow_patterns=list(PATTERNS))
            verified = verify_download(base.ROOT / "model", manifest)
            receipt.update(finished_unix=time.time(), verification=verified)
            base.save(base.ROOT / "download_receipt.json", receipt)
            base.save(base.ROOT / "verified_download_receipt.json", verified)
            print(json.dumps(verified), flush=True)
            return
        except Exception as error:
            receipt["attempts"].append(dict(attempt=attempt, unix=time.time(),
                                             error_type=type(error).__name__, error=str(error)))
            base.save(base.ROOT / "download_receipt.json", receipt)
            if attempt == 3:
                raise
            time.sleep(10)


def serve(args):
    manifest = json.loads((base.ROOT / "expected_model_manifest.json").read_text())
    verified = verify_download(base.ROOT / "model", manifest)
    base.save(base.ROOT / "verified_download_receipt.json", verified)
    if args.kv_dtype == "fp8":
        raise RuntimeError("stock QSA requires BF16 main KV; use auto or bfloat16")
    ORIGINAL_SERVE(args)


def sample(directory, start):
    ORIGINAL_SAMPLE(directory, start)
    row = dict(unix=time.time())
    for name in ("memory.stat", "memory.peak", "memory.events", "memory.max"):
        path = Path("/sys/fs/cgroup") / name
        if path.exists():
            row[name] = path.read_text()
    with (directory / "host_memory.jsonl").open("a") as stream:
        stream.write(json.dumps(row) + "\n")


def sweep(args):
    """Keep one engine alive for the two frozen 30-minute stream windows."""
    manifest = json.loads((base.ROOT / "expected_model_manifest.json").read_text())
    base.save(base.ROOT / "verified_download_receipt.json", verify_download(base.ROOT / "model", manifest))
    directory = base.ROOT / "runs" / args.name
    directory.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(base.ROOT / "model"), "--tokenizer", str(base.ROOT / "model"),
        "--served-model-name", base.MODEL, "--host", "127.0.0.1", "--port", str(base.PORT),
        "--dtype", "bfloat16", "--tensor-parallel-size", "4", "--enable-expert-parallel",
        "--distributed-executor-backend", "mp", "--language-model-only",
        "--max-model-len", str(args.context), "--max-num-seqs", "16",
        "--max-num-batched-tokens", "8192", "--gpu-memory-utilization", "0.94",
        "--kv-cache-dtype", "auto", "--moe-backend", getattr(args, "moe_backend", "marlin"),
        "--reasoning-parser", "qwen3",
        "--enable-chunked-prefill", "--cpu-offload-gb", str(args.cpu_offload),
        "--engram-config", json.dumps(dict(cpu_offload=True)),
        "--compilation-config", json.dumps(dict(cudagraph_capture_sizes=[1, 2, 4, 8, 16, 32, 64]))]
    if args.mtp:
        command += ["--speculative-config", json.dumps(dict(method="mtp", num_speculative_tokens=args.mtp,
                                                           draft_tensor_parallel_size=4))]
    if args.eager:
        command += ["--enforce-eager"]
    if getattr(args, "hf_overrides", None):
        command += ["--hf-overrides", json.dumps(args.hf_overrides)]
    env = base.clean_env()
    base.save(directory / "server_command.json", dict(argv=command, started_unix=time.time(),
        environment={k: v for k, v in env.items() if k.startswith(("HF_", "VLLM_", "TRANSFORMERS_"))}))
    server = client = None
    start = time.time()
    try:
        with (directory / "server.log").open("w") as log:
            server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                      env=env, start_new_session=True)
        while time.time() - start < 2400:
            sample(directory, start)
            if server.poll() is not None:
                raise RuntimeError(f"server_exit_{server.returncode}")
            if (base.ROOT / "STOP").exists():
                raise RuntimeError("explicit_stop_during_startup")
            try:
                base.http("/health")
                break
            except Exception:
                time.sleep(15)
        else:
            raise RuntimeError("startup_timeout_2400s")
        base.save(directory / "ready.json", dict(unix=time.time(), startup_seconds=time.time()-start))
        (directory / "models.json").write_bytes(base.http("/v1/models"))
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(base.ROOT / "model", local_files_only=True, trust_remote_code=False)
        ids = tokenizer.encode("Please check this list and reply OK. " + " 1 2 3 4 5 6 7 8 9 0" * 400)
        prompt = tokenizer.decode(ids[:2048])
        body = dict(model=base.MODEL, messages=[dict(role="user", content=prompt)], max_tokens=32,
                    temperature=0, chat_template_kwargs=dict(enable_thinking=False))
        begin = time.time()
        response = json.loads(base.http("/v1/chat/completions", body, timeout=600))
        base.save(directory / "smoke.json", dict(seconds=time.time()-begin, raw_prompt_tokens=len(ids[:2048]),
                                                   body=body, response=response))
        if not response.get("choices"):
            raise RuntimeError("empty_smoke_response")
        for streams in (8, 16):
            window = directory / f"c{streams}"
            window.mkdir(exist_ok=True)
            workload = [sys.executable, str(base.ROOT / "direct_arm.py"),
                "--challenges", str(base.ROOT / "eval120_challenges.json"),
                "--out", str(window / "workload"), "--base-url", f"http://127.0.0.1:{base.PORT}",
                "--model", base.MODEL, "--effort", "xhigh", "--max-tokens", "65536",
                "--attempts", "1", "--concurrency", str(streams), "--context-tokens", str(args.context),
                "--template", str(base.ROOT / "arcprize_system_prompt.txt"),
                "--deadline-seconds", "1800", "--save-traces", "--seed-base", "20260910"]
            base.save(window / "workload_command.json", dict(argv=workload, started_unix=time.time()))
            begin = time.time()
            sample(window, begin)
            with (window / "workload.log").open("w") as log:
                client = subprocess.Popen(workload, stdout=log, stderr=subprocess.STDOUT,
                                          env=env, start_new_session=True)
            while client.poll() is None and time.time()-begin < 1800:
                if server.poll() is not None:
                    raise RuntimeError(f"server_died_{server.returncode}")
                if (base.ROOT / "STOP").exists():
                    raise RuntimeError("explicit_stop_during_window")
                time.sleep(min(30, max(.01, 1800-(time.time()-begin))))
                sample(window, begin)
            sample(window, begin)
            base.save(window / "window_end.json", dict(unix=time.time(), seconds=time.time()-begin,
                                                        client_returncode=client.poll()))
            base.stop(client)
            client = None
            # Killing the client closes HTTP sockets. Wait for every aborted
            # request to drain so the next stream count has a clean baseline.
            import re
            for _ in range(12):
                metrics = base.http("/metrics").decode()
                active = sum(float(m.group(1)) for m in re.finditer(
                    r"^vllm:num_requests_(?:running|waiting)(?:\{[^}]*\})?\s+(\S+)", metrics, re.M))
                if active == 0:
                    break
                time.sleep(5)
            else:
                raise RuntimeError("previous_window_requests_did_not_drain")
        base.save(directory / "sweep_complete.json", dict(unix=time.time(), streams=[8, 16], mtp=args.mtp))
    except Exception as error:
        base.save(directory / "failure.json", dict(unix=time.time(), error_type=type(error).__name__, error=str(error)))
        raise
    finally:
        base.stop(client)
        base.stop(server)
        base.save(directory / "teardown.json", dict(unix=time.time(),
            server_returncode=server.poll() if server else None, client_returncode=client.poll() if client else None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("download", "preflight", "serve", "sweep", "status", "archive"))
    parser.add_argument("--name", default="A_native_bf16_mtp0")
    parser.add_argument("--streams", type=int, default=8)
    parser.add_argument("--context", type=int, default=139264)
    parser.add_argument("--cpu-offload", type=float, default=0)
    parser.add_argument("--mtp", type=int, choices=(0, 3), default=0)
    parser.add_argument("--kv-dtype", choices=("auto", "bfloat16"), default="auto")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--minutes", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=65536)
    parser.add_argument("--dev40", action="store_true")
    args = parser.parse_args()
    base.ROOT.mkdir(parents=True, exist_ok=True)
    base.sample = sample
    if args.action == "download": download()
    elif args.action == "preflight": base.preflight()
    elif args.action == "status":
        model = base.ROOT / "model"
        result = dict(unix=time.time(),
            complete_bytes=sum(p.stat().st_size for p in model.rglob("*") if p.is_file() and ".cache" not in p.parts),
            partial_bytes=sum(p.stat().st_size for p in (model / ".cache").rglob("*.incomplete")),
            complete_safetensors=len(list(model.glob("*.safetensors"))),
            verified=(base.ROOT / "verified_download_receipt.json").exists(),
            runs={})
        for path in (base.ROOT / "runs").iterdir():
            if not path.is_dir(): continue
            row = {}
            for name in ("ready.json", "smoke.json", "failure.json", "sweep_complete.json", "teardown.json"):
                if (path / name).exists():
                    value = json.loads((path / name).read_text())
                    if name == "smoke.json":
                        value = dict(seconds=value["seconds"], usage=value["response"].get("usage"),
                                     choices=value["response"].get("choices"))
                    row[name] = value
            if (path / "server.log").exists(): row["server_tail"] = (path / "server.log").read_text(errors="replace")[-2400:]
            for window in path.glob("c*"):
                if window.is_dir():
                    metrics=window/"metrics.jsonl"
                    row[window.name] = dict(samples=sum(1 for _ in metrics.open()) if metrics.exists() else 0,
                                           completed=(window/"window_end.json").exists())
            result["runs"][path.name] = row
        if (base.ROOT / "download_receipt.json").exists():
            result["download_receipt"] = json.loads((base.ROOT / "download_receipt.json").read_text())
        for name in ("memory.current", "memory.stat", "memory.events"):
            path = Path("/sys/fs/cgroup") / name
            if path.exists(): result[name] = path.read_text()
        try:
            result["gpu_csv"] = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                                                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        except subprocess.TimeoutExpired:
            result["gpu_csv"] = ""
            result["gpu_query_error"] = "nvidia_smi_timeout_10s"
        base.save(base.ROOT / "live_status.json", result)
        print(json.dumps(result))
    elif args.action == "archive":
        # Explicit allowlist excludes all checkpoint, HF and JIT cache trees.
        paths = [p for name in ("runs", "source") for p in (base.ROOT / name).rglob("*") if p.is_file()]
        paths += [p for p in base.ROOT.iterdir() if p.is_file() and p.suffix in (".json", ".log", ".py", ".sh")]
        output = base.ROOT / "artifacts.tgz"
        with tarfile.open(output, "w:gz") as archive:
            for path in sorted(set(paths)):
                if path.suffix not in (".safetensors", ".pt", ".ckpt", ".gguf"):
                    archive.add(path, arcname=str(path.relative_to(base.ROOT)), recursive=False)
        print(json.dumps(dict(unix=time.time(), files=len(paths), bytes=output.stat().st_size)))
    elif args.action == "sweep": sweep(args)
    else: serve(args)


if __name__ == "__main__":
    main()
