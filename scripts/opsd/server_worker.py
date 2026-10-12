#!/usr/bin/env python3
"""One explicit C1 serving stage under gpu_guard.py; no queue or automatic progression."""
import argparse
import gzip
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.opsd.common import SCHEMA, SOURCE_HASHES, file_hash, load_panel, now, output_path, read_json, write_json
from scripts.opsd.gpu_guard import OWNER, OWNER_LABEL, cleanup_container

SCRIPTS = Path(__file__).resolve().parents[1]
IMAGE = "vllm/vllm-openai:v0.30.0"
NV = "/lambda/nfs/east-3/arc2026-drm/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4"


def early_gates(manifest, audit_path, proof_path):
    audit, proof = read_json(audit_path), read_json(proof_path)
    if (audit.get("passed") is not True or audit.get("targets_audited") != 20
            or proof.get("passed") is not True or proof.get("purpose") != "overfit"
            or len(proof.get("rows", [])) != 2
            or any(x.get("panel_task_ids_sha256") != manifest["task_ids_sha256"] for x in (audit, proof))):
        raise ValueError("The 20-target audit and overfit-two NVFP4+MTP proof must pass before corpus work")


def server_args(port, adapter=None, model=NV, max_lora_rank=32):
    args = ["vllm", "serve", model, "--served-model-name", "qwen38-nvfp4", "--host", "127.0.0.1",
            "--port", str(port), "--max-model-len", "262144", "--kv-cache-memory-bytes", "42949672960",
            "--max-num-batched-tokens", "32768", "--max-num-seqs", "16", "--reasoning-parser", "qwen3",
            "--quantization", "compressed-tensors", "--no-enable-prefix-caching", "--mamba-ssm-cache-dtype", "float32",
            "--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": 2})]
    if adapter:
        args += ["--enable-lora", "--max-lora-rank", str(max_lora_rank), "--lora-modules", "opsd=" + str(adapter)]
    return args


def deployment_gate(manifest, proof_path, adapter):
    proof = read_json(proof_path)
    if (proof.get("passed") is not True or proof.get("purpose") != "deployment"
            or proof["adapter_sha256"] != file_hash(adapter / "adapter_model.safetensors")
            or proof["panel_task_ids_sha256"] != manifest["task_ids_sha256"]):
        raise ValueError("Current corpus adapter lacks its own application/likelihood check")
    return proof


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=["first", "feedback", "proof", "pilot-base", "pilot-adapter", "eval", "c1b-eval", "hinted-traces"], required=True)
    for arg in ("panel", "out", "container", "template"):
        ap.add_argument("--" + arg, required=True)
    ap.add_argument("--port", type=int, default=18083)
    ap.add_argument("--patch-root", default="/home/ubuntu/arc2026-staged/memhole")
    ap.add_argument("--model-path", default=NV, help="Existing offline NVFP4 checkpoint on this host")
    ap.add_argument("--bootstrap", action="store_true")
    ap.add_argument("--targets", help="First-attempt shard JSON; at most 16 official [task,index] pairs")
    ap.add_argument("--hint-file", help="Frozen verified teacher task->rule JSON for hinted-traces")
    ap.add_argument("--trainer-logprobs", help="BF16 base target vectors for the served raw-logprob parity check")
    ap.add_argument("--length-precheck-reference", help="C1c first-24-output length screen: frozen arm (e) records.jsonl")
    ap.add_argument("--max-lora-rank", type=int, choices=[16, 32], default=32)
    ap.add_argument("--half-panel-reference-run", help="C1e CPU host scoring only: frozen arm (e) run")
    ap.add_argument("--half-panel-solutions", help="C1e CPU host scoring only: eval120 solutions; never sent to the server")
    ap.add_argument("--stop-at-half-panel", action="store_true", help="C1f: stop at 86 terminal records regardless of score")
    ap.add_argument("--half-panel-label", default="C1e", choices=["C1e", "C1f"])
    ap.add_argument("--control-allow-no-loss-gain", action="store_true", help="C1f deployment proof: waive only held-out gain")
    for arg in ("audit", "proof", "first-traces", "adapter", "training-dir", "rows", "source-adapter",
                "deployment-proof", "pilot-result", "eval-challenges"):
        ap.add_argument("--" + arg)
    ap.add_argument("--purpose", choices=["overfit", "deployment"], default="overfit")
    a = ap.parse_args()
    if bool(a.half_panel_reference_run) != bool(a.half_panel_solutions):
        ap.error("The half-panel check requires both reference run and host solutions")
    if a.half_panel_reference_run and (a.phase != "c1b-eval" or not a.length_precheck_reference):
        ap.error("The half-panel check is only for the C1e eval120 gate with its first-24 length screen")
    if a.stop_at_half_panel and not a.half_panel_reference_run:
        ap.error("Stopping at the half panel requires its frozen reference and host solutions")
    if a.control_allow_no_loss_gain and (a.phase != "proof" or a.purpose != "deployment"):
        ap.error("The control loss-gain waiver is only for the deployment proof")
    if os.environ.get("OPSD_GPU_GUARD_PID") != str(os.getppid()):
        ap.error("Invoke through gpu_guard.py for the shared lock and claim watchdog")
    if a.container != os.environ.get("OPSD_GPU_GUARD_CONTAINER"):
        ap.error("Worker container must match the lock-owning parent's cleanup target")
    if not re.fullmatch(r"opsd-c1-[a-z0-9-]+", a.container):
        ap.error("Require a fresh opsd-c1-* container name")
    if a.bootstrap and a.phase not in ("first", "feedback"):
        ap.error("--bootstrap only applies to first attempts and feedback")
    out = output_path(a.out)
    if out.exists():
        raise ValueError("Use a fresh stage output directory")
    manifest, tasks, solutions = load_panel(a.panel)
    if a.phase == "hinted-traces":
        if not a.hint_file or a.adapter or set(read_json(a.hint_file)) != set(tasks) or manifest["roles"]["pilot"]:
            ap.error("Hinted generation requires exactly the frozen teacher panel, external rules, and no adapter/pilot")
    if a.phase == "first":
        if not a.targets:
            ap.error("--targets required: explicitly bound each first-attempt shard")
        targets = read_json(a.targets)
        allowed = set(manifest["bootstrap_ids"] if a.bootstrap else manifest["roles"]["train"] + manifest["roles"]["validation"])
        if (not 0 < len(targets) <= 16 or len({tuple(x) for x in targets}) != len(targets)
                or any(len(x) != 2 or x[0] not in allowed or type(x[1]) is not int
                       or not 0 <= x[1] < len(tasks[x[0]]["test"]) for x in targets)):
            raise ValueError("First-attempt shard is invalid or crosses the pilot boundary")
    if a.phase in ("first", "feedback") and not a.bootstrap:
        early_gates(manifest, a.audit, a.proof)
    adapter = Path(a.adapter).resolve() if a.adapter else None
    if a.phase in ("proof", "pilot-adapter", "eval", "c1b-eval") and adapter is None:
        ap.error("This phase requires a renamed adapter")
    if a.phase in ("pilot-adapter", "eval", "c1b-eval") or (a.phase == "pilot-base" and adapter):
        deployment_gate(manifest, a.deployment_proof, adapter)
    if a.phase == "eval":
        pilot = read_json(a.pilot_result)
        if (pilot.get("scope") != "pilot" or pilot.get("passed_pilot_gate") is not True
                or pilot.get("panel_task_ids_sha256") != manifest["task_ids_sha256"]
                or pilot.get("adapter_sha256") != file_hash(adapter / "adapter_model.safetensors")):
            raise ValueError("Task-disjoint capped exact-solve pilot has not passed")
    if a.phase in ("eval", "c1b-eval"):
        if a.phase == "c1b-eval" and manifest["roles"]["pilot"]:
            raise ValueError("C1b eval requires the frozen teacher panel with no C1 pilot role")
        if file_hash(a.eval_challenges) != SOURCE_HASHES["eval_challenges"]:
            raise ValueError("Eval120 scoring challenge hash mismatch")
    if file_hash(a.template) != "065e42f724bcfe3a735ded38d92b34a6a942604e653a0584cc08b1de9bdf70cc":
        raise ValueError("Student template mismatch")
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", a.port)) == 0:
            raise ValueError("C1 port already occupied")
    out.mkdir(parents=True)
    if a.phase == "feedback":
        from scripts.direct_arm import parse_grid
        selected = set(manifest["bootstrap_ids"] if a.bootstrap else manifest["roles"]["train"] + manifest["roles"]["validation"])
        selected_dir = out / "first_traces"; selected_dir.mkdir()
        for p in sorted(Path(a.first_traces).glob("*_a1.json.gz")):
            if p.name.split("_")[0] not in selected:
                continue
            trace = json.loads(gzip.open(p, "rt").read()); t, j = trace["task"], trace["test_index"]
            if t not in selected or type(j) is not int or not 0 <= j < len(solutions[t]):
                raise ValueError("Trace identity mismatch")
            if trace.get("finish") == "stop" and parse_grid(trace.get("content") or "") != solutions[t][j]:
                shutil.copyfile(p, selected_dir / p.name)
        if not any(selected_dir.iterdir()):
            raise ValueError("No replayable wrong training first attempts")
        if len(list(selected_dir.iterdir())) > 16:
            raise ValueError("Feedback shard exceeds 16 outputs; select one first-attempt shard")
    serve = server_args(a.port, adapter, a.model_path, a.max_lora_rank)
    patchers = ["scripts/speed3090/patch_vllm030.py", "scripts/lab/patch_rswa_head.py"]
    entry = " && ".join(shlex.join(["python3", "/arc/" + p, "--site", "/usr/local/lib/python3.12/dist-packages"]) for p in patchers)
    entry += " && exec " + shlex.join(serve)
    docker = ["sudo", "-n", "docker", "create", "--name", a.container, "--label", OWNER_LABEL + "=" + OWNER,
              "--gpus", "all", "--ipc=host", "--network", "host", "-e", "HF_HUB_OFFLINE=1",
              "-e", "ARC_RSWA_HEAD=0", "-e", "ARC_RSWA_PREFIX_CAP=16384", "-v", a.patch_root + ":/arc:ro",
              "-v", a.model_path + ":" + a.model_path + ":ro", "-v", "/var/cache/arc-qwen38-vllm030:/root/.cache/vllm"]
    if adapter:
        docker += ["-v", str(adapter) + ":" + str(adapter) + ":ro"]
    docker += ["--entrypoint", "bash", IMAGE, "-c", entry]
    url = f"http://127.0.0.1:{a.port}"
    receipt = {"schema": SCHEMA, "created_ct": now(), "phase": a.phase, "image": IMAGE, "base_url": url, "model": a.model_path,
               "adapter": str(adapter) if adapter else None, "enable_lora": bool(adapter),
               "quantization": "compressed-tensors", "mtp_tokens": 2, "attention_backend": "default",
               "kv_cache_dtype": "auto", "server_argv": serve, "docker_argv": docker,
               "patch_sha256": {p: file_hash(Path(a.patch_root) / p) for p in patchers}}
    write_json(out / "server_receipt.json", receipt)
    with open(out / "worker.log", "w") as log:
        try:
            subprocess.run(docker, check=True, stdout=log, stderr=subprocess.STDOUT)
            subprocess.run(["sudo", "-n", "docker", "start", a.container], check=True, stdout=log, stderr=subprocess.STDOUT)
            started = time.monotonic()
            while True:
                try:
                    with urllib.request.urlopen(url + "/health", timeout=5):
                        break
                except OSError:
                    state = subprocess.run(["sudo", "-n", "docker", "inspect", "--format", "{{.State.Running}}", a.container],
                                           capture_output=True, text=True, timeout=15)
                    if state.returncode or state.stdout.strip() != "true":
                        raise RuntimeError("Serving container exited before readiness")
                    if time.monotonic() - started > 1200:
                        raise RuntimeError("Server readiness timeout")
                    time.sleep(5)
            if a.phase == "proof":
                command = [sys.executable, str(Path(__file__).with_name("check_adapter.py")), "--panel", a.panel,
                           "--base-url", url, "--adapter", str(adapter), "--rows", a.rows,
                           "--training-dir", a.training_dir, "--server-receipt", str(out / "server_receipt.json"),
                           "--purpose", a.purpose, "--out", str(out / "adapter_check.json")]
                if a.source_adapter:
                    command += ["--source-adapter", a.source_adapter]
                if a.trainer_logprobs:
                    command += ["--trainer-logprobs", a.trainer_logprobs]
                if a.control_allow_no_loss_gain:
                    command += ["--control-allow-no-loss-gain"]
            elif a.phase == "feedback":
                command = [sys.executable, str(SCRIPTS / "second_guess/replay_second_guess.py"), str(selected_dir),
                           str(out / "replay"), "--base-url", url, "--model", "qwen38-nvfp4", "--prompt", "feedback",
                           "--solutions", str(Path(a.panel) / "host/solutions.json"), "--max-tokens", "65536",
                           "--context-tokens", "262144", "--concurrency", "16", "--save-traces"]
            else:
                if a.phase == "first":
                    challenge = Path(a.panel) / ("bootstrap_challenges.json" if a.bootstrap else "corpus_challenges.json")
                elif a.phase.startswith("pilot"):
                    challenge = Path(a.panel) / "pilot_challenges.json"
                elif a.phase == "hinted-traces":
                    challenge = Path(a.panel) / "challenges.json"
                else:
                    challenge = Path(a.eval_challenges)
                command = [sys.executable, str(SCRIPTS / "direct_arm.py"), "--challenges", str(challenge),
                           "--out", str(out / "direct"), "--base-url", url, "--model",
                           "opsd" if a.phase in ("pilot-adapter", "eval", "c1b-eval") else "qwen38-nvfp4", "--effort", "xhigh",
                           "--max-tokens", "102400" if a.phase.startswith("pilot") else "245760", "--attempts", "1",
                           "--concurrency", "16", "--seed-base", "20260910", "--template", a.template,
                           "--deadline-seconds", "30000", "--save-traces"]
                if a.phase == "first":
                    command += ["--targets", a.targets]
                if a.phase == "hinted-traces":
                    # The guard's four-hour budget includes server startup. Stop launches at 3.5 hours.
                    launch_left = max(1, 12600 - int(time.monotonic() - started))
                    for flag, value in (("--max-tokens", "65536"), ("--attempts", "2"),
                                        ("--deadline-seconds", str(launch_left))):
                        command[command.index(flag) + 1] = value
                    command += ["--hint-file", a.hint_file]
            write_json(out / "client_command.json", command)
            write_json(out / "server_readiness.json", {"created_ct": now(), "startup_seconds": round(time.monotonic() - started, 3)})
            if a.length_precheck_reference:
                if a.phase != "c1b-eval":
                    raise ValueError("Length screen is only for the requested C1c eval120 gate")
                from scripts.opsd.length_precheck import check_lengths
                reference = [json.loads(l) for l in Path(a.length_precheck_reference).read_text().splitlines() if l.strip()]
                client = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                checked = False
                half_checked = False
                half_stopped = False
                try:
                    while client.poll() is None:
                        path = out / "direct/records.jsonl"
                        records = []
                        if path.exists():
                            # A writer may be midway through its last line; use complete lines only.
                            for line in path.read_text().splitlines(keepends=True):
                                if line.endswith("\n") and line.strip():
                                    records.append(json.loads(line))
                        if not checked:
                            value = check_lengths(records, reference)
                            if value is not None:
                                value.update(created_ct=now(), reference_sha256=file_hash(a.length_precheck_reference))
                                write_json(out / "length_precheck.json", value)
                                checked = True
                                if not value["passed"]:
                                    raise RuntimeError("C1c gate 4 format failure: " + value["reason"])
                        if a.half_panel_reference_run and not half_checked and len(records) >= 86:
                            from scripts.opsd.half_panel import checkpoint
                            value = checkpoint(records, out / "direct/submission.json", a.half_panel_reference_run,
                                               a.eval_challenges, a.half_panel_solutions, out / "half_panel",
                                               adapter_sha256=file_hash(adapter / "adapter_model.safetensors"),
                                               stop_at_half=a.stop_at_half_panel, candidate_label=a.half_panel_label)
                            if value is not None:
                                write_json(out / "checkpoint_half_panel.json", value)
                                half_checked = True
                                if value["stop_requested"]:
                                    half_stopped = True
                                    print(json.dumps({"created_ct": now(), "state": "half_panel_stop",
                                                      "paired": value["paired"]}), flush=True)
                                    break
                        time.sleep(1)
                    if not half_stopped and client.returncode:
                        raise subprocess.CalledProcessError(client.returncode, command)
                finally:
                    if client.poll() is None:
                        client.terminate()
                        try:
                            client.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            client.kill(); client.wait()
            else:
                subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
        finally:
            subprocess.run(["sudo", "-n", "docker", "logs", a.container], stdout=log, stderr=subprocess.STDOUT, timeout=20)
            cleanup_container(a.container)


if __name__ == "__main__":
    main()
