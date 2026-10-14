#!/usr/bin/env python3
"""Stock SGLang C21: anonymous download, prompt-only timing, raw metrics export."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import time
import urllib.request

ROOT = Path("/root/task_c10")
MODEL = "Qwen/Qwen3.8-27B-FP8"
REVISION = "017b9c7af6b5689d5dd426a76e0bc077eb5ca20a"
BASE = "http://127.0.0.1:8042"


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(data, indent=2)+"\n")
    temp.replace(path)


def http(path, body=None, timeout=10):
    req = urllib.request.Request(BASE+path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def terminate(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=20)


def download():
    manifest = json.loads((ROOT / "model_manifest.json").read_text())
    start = time.time()
    def fetch(row):
        relative = Path(row["name"])
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError("invalid checkpoint path")
        dest = ROOT / "model" / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{row['name']}"
        argv = ["curl", "--fail", "--location", "--retry", "2", "--connect-timeout", "20",
                "--max-time", "720", "--speed-limit", "10000", "--speed-time", "90",
                "--output", str(dest), url]
        reused = dest.exists() and dest.stat().st_size == row["size"]
        returncode = 0
        if not reused:
            with (ROOT / "evidence" / (dest.name+".download.log")).open("w") as out:
                result = subprocess.run(argv, stdout=out, stderr=subprocess.STDOUT, timeout=760)
            returncode = result.returncode
        digest = None
        if returncode == 0 and dest.stat().st_size == row["size"]:
            h = hashlib.sha256()
            with dest.open("rb") as f:
                for chunk in iter(lambda:f.read(8*1024*1024), b""):
                    h.update(chunk)
            digest = h.hexdigest()
        receipt = dict(**row, returncode=returncode, bytes=dest.stat().st_size if dest.exists() else 0,
                       actual_sha256=digest, reused_existing_file=reused)
        save(ROOT / "evidence" / (dest.name+".download.json"), receipt)
        if digest is None or (row.get("sha256") and digest != row["sha256"]):
            raise RuntimeError("checkpoint size/hash gate failed: "+row["name"])
        return receipt
    (ROOT / "evidence").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(fetch, sorted(manifest["files"], key=lambda r:-r["size"])))
    total = sum(r["bytes"] for r in rows)
    save(ROOT / "evidence/download_complete.json", dict(started_unix=start, finished_unix=time.time(),
         seconds=time.time()-start, bytes=total, mbps=total*8/(time.time()-start)/1e6, files=rows))


def server_command(spec, max_requests=24):
    cmd = [sys.executable, "-m", "sglang.launch_server", "--model-path", str(ROOT / "model"),
           "--served-model-name", MODEL, "--host", "127.0.0.1", "--port", "8042", "--tp", "4",
           "--kv-cache-dtype", "fp8_e4m3", "--mamba-ssm-dtype", "float32",
           "--mamba-radix-cache-strategy", "extra_buffer", "--max-mamba-cache-size", str(5*max_requests),
           "--chunked-prefill-size", "2048",
           "--max-prefill-tokens", "4096", "--context-length", "139264", "--max-running-requests", str(max_requests),
           "--reasoning-parser", "qwen3", "--attention-backend", "flashinfer", "--enable-metrics",
           "--mem-fraction-static", "0.90", "--disable-prefill-cuda-graph"]
    if spec:
        cmd += ["--speculative-algorithm", "EAGLE", "--speculative-num-steps", "3",
                "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", "4"]
    return cmd


def sample(directory):
    row = dict(unix=time.time())
    try:
        row["metrics"] = http("/metrics").decode()
    except Exception as e:
        row["error"] = str(e)
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu,power.draw,temperature.gpu",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=5)
        row["gpu_csv"] = r.stdout
    except subprocess.TimeoutExpired:
        row["gpu_query_error"] = "timeout"
    with (directory / "metrics.jsonl").open("a") as out:
        out.write(json.dumps(row)+"\n")


def window(name, streams, seconds, deadline):
    directory = ROOT / "runs" / name
    directory.mkdir(parents=True, exist_ok=True)
    available = deadline-time.time()-90
    duration = min(seconds, available)
    if duration < 60:
        save(directory / "skipped.json", dict(reason="hard_budget_deadline", remaining=available))
        return False
    cmd = [sys.executable, str(ROOT / "direct_arm.py"), "--challenges", str(ROOT / "eval120_challenges.json"),
           "--out", str(directory / "client"), "--base-url", BASE, "--model", MODEL, "--effort", "xhigh",
           "--concurrency", str(streams), "--max-tokens", "65536", "--chain-max-tokens", "65536",
           "--chain-tests", "--context-tokens", "139264", "--template", str(ROOT / "arcprize_system_prompt.txt"),
           "--seed-base", "20260910", "--temperature", "0.6", "--save-traces"]
    start = time.time()
    save(directory / "command.json", dict(argv=cmd, started_unix=start, requested_seconds=seconds,
                                         planned_seconds=duration, concurrency=streams))
    try:
        save(directory / "server_info_before.json", json.loads(http("/get_server_info")))
    except Exception:
        pass
    sample(directory)
    with (directory / "client.log").open("w") as out:
        client = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            consecutive_errors = 0
            while time.time()-start < duration and client.poll() is None:
                time.sleep(min(15, max(.1, duration-(time.time()-start))))
                sample(directory)
                try:
                    http("/v1/models", timeout=5)
                    consecutive_errors = 0
                except Exception:
                    consecutive_errors += 1
                    if consecutive_errors >= 3:
                        break
        finally:
            # Abort all outstanding generations before the next fresh-depth window.
            try:
                save(directory / "abort_response.json", dict(response=http("/abort_request", {"abort_all":True}).decode()))
            except Exception as e:
                save(directory / "abort_error.json", dict(error=str(e)))
            terminate(client)
    sample(directory)
    try:
        save(directory / "server_info_after.json", json.loads(http("/get_server_info")))
    except Exception:
        pass
    elapsed = time.time()-start
    save(directory / "finished.json", dict(started_unix=start, finished_unix=time.time(),
         elapsed_seconds=elapsed, requested_seconds=seconds, complete_duration=duration>=seconds and elapsed>=seconds,
         client_returncode=client.returncode))
    return duration>=seconds and elapsed>=seconds


def serve(spec, windows, deadline):
    name = ("eagle" if spec else "nospec")+"_"+str(int(time.time()))
    directory = ROOT / "servers" / name
    directory.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(HF_HOME=str(ROOT/"hf"), HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", OMP_NUM_THREADS="4",
               SGLANG_CACHE_DIR=str(ROOT/"cache"/name), CUDA_CACHE_PATH=str(ROOT/"cache"/name/"nv"))
    env.pop("HF_TOKEN", None)
    env.pop("HUGGING_FACE_HUB_TOKEN", None)
    cmd = server_command(spec, max(streams for _,streams,_ in windows))
    start = time.time()
    save(directory / "command.json", dict(argv=cmd, started_unix=start,
         environment={k:env[k] for k in ("HF_HOME", "HF_HUB_DISABLE_IMPLICIT_TOKEN", "HF_HUB_OFFLINE",
                      "TRANSFORMERS_OFFLINE", "OMP_NUM_THREADS", "SGLANG_CACHE_DIR", "CUDA_CACHE_PATH")}))
    with (directory / "server.log").open("w") as out:
        proc = subprocess.Popen(cmd, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            ready = False
            while time.time()-start < 720 and time.time()<deadline-180 and proc.poll() is None:
                try:
                    if json.loads(http("/v1/models")).get("data"):
                        ready = True
                        break
                except Exception:
                    pass
                time.sleep(5)
            if not ready:
                save(directory / "failed.json", dict(seconds=time.time()-start, returncode=proc.poll(), reason="startup_failed_or_timed_out"))
                return False
            save(directory / "ready.json", dict(seconds=time.time()-start, ready_unix=time.time()))
            try:
                save(directory / "server_info.json", json.loads(http("/get_server_info")))
            except Exception as e:
                save(directory / "server_info_error.json", dict(error=str(e)))
            complete = True
            for label, streams, duration in windows:
                complete = window(label, streams, duration, deadline) and complete
                time.sleep(3)
                try:
                    http("/flush_cache", {})
                except Exception:
                    pass
            return complete
        finally:
            terminate(proc)
            save(directory / "exit.json", dict(finished_unix=time.time(), returncode=proc.returncode))


def run(deadline, nospec_first=False):
    ROOT.mkdir(exist_ok=True)
    (ROOT / "evidence").mkdir(exist_ok=True)
    versions = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, timeout=40)
    (ROOT / "evidence/pip_freeze.txt").write_text(versions.stdout)
    hardware = subprocess.run(["nvidia-smi", "-q"], capture_output=True, text=True, timeout=15)
    (ROOT / "evidence/nvidia_smi.txt").write_text(hardware.stdout)
    success = False
    try:
        download()
        if nospec_first:
            serve(False, [("nospec_n24",24,600)], deadline)
        # C21b: preserve the primary EAGLE comparison and the no-spec control.
        success = serve(True, [("eagle_n24",24,1800)], deadline)
        if not nospec_first and time.time() < deadline-180:
            serve(False, [("nospec_n24",24,600)], deadline)
        if success and time.time() < deadline-900:
            serve(True, [("eagle_n16",16,1800)], deadline)
        save(ROOT / "evidence/finished.json", dict(unix=time.time(), eagle_startup_passed=success))
    except Exception as e:
        save(ROOT / "evidence/failure.json", dict(unix=time.time(), type=type(e).__name__, error=str(e)))
        raise
    finally:
        archive()


def archive():
    temporary = ROOT / f"artifacts.{os.getpid()}.tmp.tgz"
    with tarfile.open(temporary, "w:gz") as out:
        for child in ("evidence", "servers", "runs"):
            for path in sorted((ROOT / child).rglob("*")):
                if path.is_file() and not path.is_symlink():
                    out.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
    temporary.replace(ROOT / "artifacts.tgz")


def owned_groups(parent, proc_root=Path("/proc")):
    """Only exact task argv with the given direct parent may be signalled."""
    owned = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            argv = (entry / "cmdline").read_bytes().split(b"\0")
            ppid = int(next(line.split()[1] for line in (entry / "status").read_text().splitlines() if line.startswith("PPid:")))
            pid = int(entry.name)
            server = b"sglang.launch_server" in argv and str(ROOT / "model").encode() in argv
            client = str(ROOT / "direct_arm.py").encode() in argv
            if ppid == parent and (server or client) and os.getpgid(pid) == pid:
                owned.append(pid)
        except (OSError, StopIteration, ValueError):
            continue
    return owned


def follow_n16(parent, deadline):
    """After the complete n24 window, give the n16 engine its own 80 slots."""
    if parent <= 1:
        raise RuntimeError("invalid controller PID")
    finish = ROOT / "runs/eagle_n24/finished.json"
    while not finish.exists() and time.time() < deadline-900:
        if not Path(f"/proc/{parent}/cmdline").exists():
            raise RuntimeError("owning controller disappeared before n24 completion")
        time.sleep(1)
    if not finish.exists() or not json.loads(finish.read_text()).get("complete_duration") or time.time()>=deadline-900:
        save(ROOT / "evidence/n16_handoff_skipped.json", dict(unix=time.time(), reason="n24_incomplete_or_budget"))
        return
    argv = Path(f"/proc/{parent}/cmdline").read_bytes().split(b"\0")
    if str(ROOT / Path(__file__).name).encode() not in argv or b"run" not in argv:
        raise RuntimeError("controller identity changed; do not signal")
    os.kill(parent, signal.SIGSTOP)
    groups = owned_groups(parent)
    for pid in groups:
        try:
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    time.sleep(8)
    for pid in groups:
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    os.kill(parent, signal.SIGKILL)
    save(ROOT / "evidence/n16_handoff.json", dict(unix=time.time(), stopped_controller=parent,
         stopped_groups=groups, requested_streams=16, mamba_slots=80, deadline_unix=deadline))
    try:
        complete = serve(True, [("eagle_n16",16,1800)], deadline)
        save(ROOT / "evidence/finished.json", dict(unix=time.time(), eagle_n24_complete=True,
             eagle_n16_complete=complete, n16_max_requests=16, n16_mamba_slots=80))
    finally:
        archive()


def status():
    result = dict(unix=time.time(), model_bytes=sum(p.stat().st_size for p in
                  (ROOT / "model").rglob("*") if p.is_file()), servers={}, runs={})
    for child in ("servers", "runs"):
        for directory in sorted((ROOT / child).glob("*")):
            item = {}
            for name in ("command.json", "ready.json", "failed.json", "finished.json", "exit.json", "skipped.json"):
                if (directory / name).exists():
                    item[name] = json.loads((directory / name).read_text())
            metric = directory / "metrics.jsonl"
            if metric.exists():
                lines = metric.read_text().splitlines()
                if lines:
                    try:
                        item["last_metrics"] = json.loads(lines[-1])
                    except ValueError:
                        pass
            log = directory / "server.log"
            if log.exists():
                with log.open("rb") as stream:
                    stream.seek(0, 2)
                    stream.seek(max(0, stream.tell()-2400))
                    item["server_tail"] = stream.read().decode(errors="replace")
            result[child][directory.name] = item
    for name in ("download_complete.json", "finished.json", "failure.json"):
        path = ROOT / "evidence" / name
        if path.exists():
            value = json.loads(path.read_text())
            result[name] = {k:v for k,v in value.items() if k != "files"}
    print(json.dumps(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "archive", "status", "follow-n16"))
    p.add_argument("--deadline", type=float)
    p.add_argument("--nospec-first", action="store_true", help="Measure the no-spec fallback before retrying EAGLE.")
    p.add_argument("--controller-pid",type=int)
    args = p.parse_args()
    if args.action == "run":
        if args.deadline is None:
            p.error("run requires a hard deadline")
        run(args.deadline, args.nospec_first)
    elif args.action == "follow-n16":
        if args.controller_pid is None or args.deadline is None:
            p.error("follow-n16 requires --controller-pid and --deadline")
        follow_n16(args.controller_pid,args.deadline)
    elif args.action == "archive":
        archive()
    else:
        status()
