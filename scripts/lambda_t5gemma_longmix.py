#!/usr/bin/env python3
"""Launch and manage Lambda Cloud T5Gemma long-mix pretraining runs.

This helper intentionally keeps API and service tokens out of stdout. It reads
the local .env file, writes a reduced remote secrets file, syncs the repo, and
starts the existing long-mix launcher in a remote tmux session.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
API_BASE = "https://cloud.lambda.ai/api/v1"
STATE_DIR = ROOT / "work" / "lambda"
STATE_PATH = STATE_DIR / "lambda_t5gemma_last.json"
DEFAULT_INSTANCE_TYPE = "gpu_1x_gh200"
DEFAULT_REGION = "us-east-3"
DEFAULT_FILE_SYSTEM = "east-3"
DEFAULT_REMOTE_BASE = f"/lambda/nfs/{DEFAULT_FILE_SYSTEM}/arc2026-t5gemma-longmix"
DEFAULT_SSH_KEY = "Jack Cole"
DEFAULT_SSH_PRIVATE_KEY = Path.home() / ".ssh" / "tpu_key"

SECRET_KEYS = {
    "WANDB_API_KEY",
    "WANDB_ENTITY",
    "WANDB_PROJECT",
    "WANDB_BASE_URL",
    "HF_TOKEN",
    "HF_HUB_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HUGGINGFACE_TOKEN",
}

RSYNC_INCLUDES = [
    "/src/***",
    "/scripts/***",
    "/data/",
    "/data/*.json",
    "/data/*.csv",
    "/data/pretrain_samples/***",
    "/data/raw/***",
    "/docs/***",
    "/external/***",
    "/configs/***",
    "/requirements.txt",
    "/pyproject.toml",
    "/README.md",
    "/entry_points.md",
    "/Makefile",
]

PIP_PACKAGES = [
    "transformers==5.5.0",
    "accelerate==1.10.1",
    "peft==0.18.1",
    "datasets==4.1.1",
    "huggingface-hub==1.13.0",
    "safetensors==0.6.2",
    "tokenizers==0.22.1",
    "sentencepiece==0.2.1",
    "numpy==1.24.4",
    "pandas==2.2.3",
    "scikit-learn==1.7.2",
    "pyarrow==21.0.0",
    "psutil==7.1.0",
    "protobuf==6.32.1",
    "matplotlib==3.10.6",
    "pillow==11.3.0",
    "tqdm==4.67.1",
    "wandb",
]


def _load_dotenv(path: Path = ROOT / ".env") -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#") or "=" not in text:
            continue
        key, value = text.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key:
            values[key] = value
    return values


def _lambda_api_key() -> str:
    value = os.environ.get("LAMBDA_API_KEY") or _load_dotenv().get("LAMBDA_API_KEY")
    if not value:
        raise RuntimeError("LAMBDA_API_KEY is not set in the environment or .env")
    return value


def _request(method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        f"{API_BASE}{path}",
        data=payload,
        method=method,
        headers={"Content-Type": "application/json", "User-Agent": "curl/8.5.0"},
    )
    token = base64.b64encode(f"{_lambda_api_key()}:".encode("utf-8")).decode("ascii")
    request.add_header("Authorization", f"Basic {token}")
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Lambda API {method} {path} failed with {exc.code}: {detail}") from exc


def _save_state(state: dict[str, Any], path: Path | None = None) -> None:
    state_path = path or STATE_PATH
    state_path = state_path.expanduser()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")


def _load_state(path: Path | None = None) -> dict[str, Any]:
    state_path = path or STATE_PATH
    if not state_path.is_file():
        raise FileNotFoundError(f"No Lambda state file found at {state_path}")
    return json.loads(state_path.read_text(encoding="utf-8"))


def _run(cmd: list[str], *, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(ROOT),
        check=check,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
    )


def _ssh_base(state: dict[str, Any]) -> list[str]:
    key_path = Path(state["ssh_private_key"]).expanduser()
    return [
        "ssh",
        "-i",
        str(key_path),
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=6",
        f"{state.get('ssh_user', 'ubuntu')}@{state['ip']}",
    ]


def _ssh(state: dict[str, Any], command: str, *, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess[str]:
    return _run([*_ssh_base(state), command], check=check, capture=capture)


def _scp_to(state: dict[str, Any], local: Path, remote: str) -> None:
    _run(
        [
            "scp",
            "-i",
            str(Path(state["ssh_private_key"]).expanduser()),
            "-o",
            "StrictHostKeyChecking=accept-new",
            str(local),
            f"{state.get('ssh_user', 'ubuntu')}@{state['ip']}:{remote}",
        ]
    )


def _instance_id_list(response: dict[str, Any]) -> list[str]:
    data = response.get("data", response)
    ids = data.get("instance_ids") if isinstance(data, dict) else None
    if ids is None and isinstance(data, dict):
        instances = data.get("instances")
        if isinstance(instances, list):
            ids = [item.get("id") for item in instances if isinstance(item, dict)]
    if not ids:
        raise RuntimeError(f"Could not find launched instance id in response keys: {sorted(response)}")
    return [str(item) for item in ids]


def _instances() -> list[dict[str, Any]]:
    data = _request("GET", "/instances").get("data", [])
    return data if isinstance(data, list) else []


def _find_instance(instance_id: str) -> dict[str, Any] | None:
    for instance in _instances():
        if str(instance.get("id")) == str(instance_id):
            return instance
    return None


def _instance_ip(instance: dict[str, Any]) -> str | None:
    for key in ("ip", "public_ip", "hostname"):
        value = instance.get(key)
        if value:
            return str(value)
    return None


def cmd_inventory(_: argparse.Namespace) -> None:
    types = _request("GET", "/instance-types").get("data", {})
    file_systems = _request("GET", "/file-systems").get("data", [])
    instances = _instances()
    available: list[tuple[str, str]] = []
    for name, spec in sorted(types.items()):
        regions = spec.get("regions_with_capacity_available") or []
        for region in regions:
            available.append((name, region.get("name", "")))
    print("Available GPU capacity:")
    for name, region in available:
        print(f"  {name} @ {region}")
    print("File systems:")
    for fs in file_systems:
        print(f"  {fs.get('name')} @ {fs.get('region', {}).get('name')} mounted {fs.get('mount_point')}")
    print(f"Running instances: {len(instances)}")
    for inst in instances:
        print(f"  {inst.get('id')} {inst.get('name')} {inst.get('status')} {inst.get('ip')}")


def cmd_launch(args: argparse.Namespace) -> None:
    body: dict[str, Any] = {
        "region_name": args.region,
        "instance_type_name": args.instance_type,
        "ssh_key_names": [args.ssh_key_name],
        "quantity": 1,
        "name": args.name,
    }
    if args.file_system:
        body["file_system_names"] = [args.file_system]
    response = _request("POST", "/instance-operations/launch", body)
    instance_id = _instance_id_list(response)[0]
    state = {
        "instance_id": instance_id,
        "name": args.name,
        "region": args.region,
        "instance_type": args.instance_type,
        "file_system": args.file_system,
        "remote_base": args.remote_base,
        "ssh_key_name": args.ssh_key_name,
        "ssh_private_key": str(Path(args.ssh_private_key).expanduser()),
        "ssh_user": args.ssh_user,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    _save_state(state, args.state)
    print(f"Launched {instance_id}; state={args.state}")


def cmd_wait(args: argparse.Namespace) -> None:
    state = _load_state(args.state)
    deadline = time.time() + args.timeout
    instance: dict[str, Any] | None = None
    while time.time() < deadline:
        instance = _find_instance(state["instance_id"])
        if instance:
            ip = _instance_ip(instance)
            status = instance.get("status")
            if ip:
                state["ip"] = ip
                state["status"] = status
                _save_state(state, args.state)
                break
            print(f"Waiting for IP: status={status}")
        else:
            print("Waiting for instance to appear in /instances")
        time.sleep(args.poll_seconds)
    else:
        raise TimeoutError("Timed out waiting for Lambda instance IP")

    print(f"Instance {state['instance_id']} status={state.get('status')} ip={state['ip']}")
    ssh_deadline = time.time() + args.ssh_timeout
    while time.time() < ssh_deadline:
        proc = _ssh(state, "echo ssh-ready", check=False, capture=True)
        if proc.returncode == 0 and "ssh-ready" in (proc.stdout or ""):
            print("SSH ready")
            return
        time.sleep(args.poll_seconds)
    raise TimeoutError("Timed out waiting for SSH")


def _write_remote_secrets(state: dict[str, Any]) -> None:
    env = _load_dotenv()
    lines: list[str] = []
    for key in sorted(SECRET_KEYS):
        value = os.environ.get(key) or env.get(key)
        if value:
            lines.append(f"export {key}={shlex.quote(value)}")
    lines.append("export WANDB_MODE=${WANDB_MODE:-online}")
    text = "\n".join(lines) + "\n"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as handle:
        path = Path(handle.name)
        handle.write(text)
    try:
        remote = shlex.quote(f"{state['remote_base']}/secrets.env")
        _ssh(state, f"mkdir -p {shlex.quote(state['remote_base'])}")
        _scp_to(state, path, remote)
        _ssh(state, f"chmod 600 {remote}")
    finally:
        path.unlink(missing_ok=True)


def cmd_deploy(args: argparse.Namespace) -> None:
    state = _load_state(args.state)
    if "ip" not in state:
        raise RuntimeError("State does not contain an IP yet; run wait first")
    remote_base = state["remote_base"]
    repo_remote = f"{remote_base}/repo"
    venv_remote = f"{remote_base}/venv"
    holdout_remote = f"{remote_base}/arc_agi2_eval_holdout30"

    _ssh(state, f"mkdir -p {shlex.quote(repo_remote)} {shlex.quote(remote_base + '/runs')} {shlex.quote(remote_base + '/models/pretrained')}")

    rsync_cmd = [
        "rsync",
        "-az",
        "--delete",
        "--delete-excluded",
        *[f"--include={pattern}" for pattern in RSYNC_INCLUDES],
        "--exclude=*",
        f"{ROOT}/",
        f"{state.get('ssh_user', 'ubuntu')}@{state['ip']}:{repo_remote}/",
        "-e",
        f"ssh -i {shlex.quote(str(Path(state['ssh_private_key']).expanduser()))} -o StrictHostKeyChecking=accept-new",
    ]
    _run(rsync_cmd)

    local_holdout = Path(args.holdout_dir).expanduser()
    if local_holdout.is_dir():
        _ssh(state, f"mkdir -p {shlex.quote(holdout_remote)}")
        _run(
            [
                "rsync",
                "-az",
                f"{local_holdout}/",
                f"{state.get('ssh_user', 'ubuntu')}@{state['ip']}:{holdout_remote}/",
                "-e",
                f"ssh -i {shlex.quote(str(Path(state['ssh_private_key']).expanduser()))} -o StrictHostKeyChecking=accept-new",
            ]
        )

    _write_remote_secrets(state)

    packages = " ".join(shlex.quote(pkg) for pkg in PIP_PACKAGES)
    setup_cmd = f"""
set -euo pipefail
python3 - <<'PY'
import importlib.util
import sys
if importlib.util.find_spec("torch") is None:
    sys.exit(2)
import torch
print("system_torch", torch.__version__, "cuda", torch.version.cuda, "cuda_available", torch.cuda.is_available())
PY
python3 -m venv --system-site-packages {shlex.quote(venv_remote)}
{shlex.quote(venv_remote)}/bin/python -m pip install --upgrade pip setuptools wheel
{shlex.quote(venv_remote)}/bin/python -m pip install --upgrade --no-cache-dir {packages}
{shlex.quote(venv_remote)}/bin/python -m pip uninstall -y bitsandbytes >/dev/null 2>&1 || true
{shlex.quote(venv_remote)}/bin/python - <<'PY'
import torch, transformers, datasets, peft, wandb
print("venv_torch", torch.__version__, "cuda_available", torch.cuda.is_available())
print("transformers", transformers.__version__)
print("datasets", datasets.__version__)
print("peft", peft.__version__)
print("wandb", wandb.__version__)
PY
"""
    _ssh(state, setup_cmd)
    print(f"Deployed repo to {repo_remote}")


def _remote_run_command(
    state: dict[str, Any],
    *,
    session: str,
    stamp: str,
    steps: int,
    examples: int,
    batch_size: int,
    grad_acc: int,
    learning_rate: float,
    save_steps: int,
    run_evals: bool,
    target_examples: int | None,
) -> str:
    remote_base = state["remote_base"]
    repo = f"{remote_base}/repo"
    venv = f"{remote_base}/venv"
    holdout = f"{remote_base}/arc_agi2_eval_holdout30"
    run_evals_value = "true" if run_evals else "false"
    target_env = ""
    if target_examples:
        target_env = f"export LONG_PRETRAIN_TARGET_EXAMPLES={int(target_examples)}; unset LONG_PRETRAIN_STEPS; "
    else:
        target_env = f"export LONG_PRETRAIN_STEPS={int(steps)}; "
    return f"""
set -euo pipefail
tmux has-session -t {shlex.quote(session)} 2>/dev/null && tmux kill-session -t {shlex.quote(session)}
tmux new-session -d -s {shlex.quote(session)} bash -lc {shlex.quote(f'''
set -euo pipefail
cd {shlex.quote(repo)}
set -a
source {shlex.quote(remote_base)}/secrets.env
set +a
export ROOT_DIR={shlex.quote(repo)}
export PYTHON_BIN={shlex.quote(venv)}/bin/python
export STAMP={shlex.quote(stamp)}
export RUN_BASE={shlex.quote(remote_base)}/runs
export MODEL_BASE={shlex.quote(remote_base)}/models/pretrained
export HF_HOME={shlex.quote(remote_base)}/hf_cache
export HF_DATASETS_CACHE={shlex.quote(remote_base)}/hf_datasets_cache
export TRANSFORMERS_CACHE={shlex.quote(remote_base)}/hf_cache
export WAIT_SESSION=none
export RUN_INITIAL_EVAL=false
export RUN_CHECKPOINT_EVALS={run_evals_value}
export ARC2_DATA={shlex.quote(holdout)}/arc-agi-2_evaluation_holdout30_challenges.json
export ARC2_SOLUTIONS={shlex.quote(holdout)}/arc-agi-2_evaluation_holdout30_solutions.json
export HOLDOUT_IDS_FILE={shlex.quote(holdout)}/holdout_ids.txt
export LONG_PRETRAIN_BATCH_SIZE={int(batch_size)}
export LONG_PRETRAIN_GRAD_ACC={int(grad_acc)}
export LONG_PRETRAIN_MAX_INPUT_LENGTH=2048
export LONG_EVAL_MAX_INPUT_LENGTH=2048
export LONG_SAVE_STEPS={int(save_steps)}
export LONG_PRETRAIN_EXAMPLES={int(examples)}
export LONG_PRETRAIN_LR={learning_rate:g}
export WANDB_PROJECT=${{WANDB_PROJECT:-arc2026-t5gemma}}
{target_env}bash scripts/queue_t5gemma2_1b_longmix_pretrain_evals_20260621.sh
''')}
tmux capture-pane -pt {shlex.quote(session)} -S -80
"""


def cmd_start(args: argparse.Namespace) -> None:
    state = _load_state(args.state)
    command = _remote_run_command(
        state,
        session=args.session,
        stamp=args.stamp,
        steps=args.steps,
        examples=args.examples,
        batch_size=args.batch_size,
        grad_acc=args.grad_acc,
        learning_rate=args.learning_rate,
        save_steps=args.save_steps,
        run_evals=args.run_evals,
        target_examples=args.target_examples,
    )
    _ssh(state, command)
    print(f"Started remote tmux session: {args.session}")


def cmd_start_chunked(args: argparse.Namespace) -> None:
    state = _load_state(args.state)
    remote_base = state["remote_base"]
    repo = f"{remote_base}/repo"
    venv = f"{remote_base}/venv"
    command = f"""
set -euo pipefail
tmux has-session -t {shlex.quote(args.session)} 2>/dev/null && tmux kill-session -t {shlex.quote(args.session)}
tmux new-session -d -s {shlex.quote(args.session)} bash -lc {shlex.quote(f'''
set -euo pipefail
cd {shlex.quote(repo)}
set -a
source {shlex.quote(remote_base)}/secrets.env
set +a
export ROOT_DIR={shlex.quote(repo)}
export PYTHON_BIN={shlex.quote(venv)}/bin/python
export RUN_BASE={shlex.quote(remote_base)}/runs
export MODEL_BASE={shlex.quote(remote_base)}/models/pretrained
export HF_HOME={shlex.quote(remote_base)}/hf_cache
export HF_DATASETS_CACHE={shlex.quote(remote_base)}/hf_datasets_cache
export TRANSFORMERS_CACHE={shlex.quote(remote_base)}/hf_cache
export STAMP={shlex.quote(args.stamp)}
export RUN_ID={shlex.quote(args.run_id)}
export TOTAL_EXAMPLES={int(args.total_examples)}
export CHUNK_EXAMPLES={int(args.chunk_examples)}
export BASE_MODEL_INITIAL={shlex.quote(args.base_model_initial)}
export INITIAL_COMPLETED_EXAMPLES={int(args.initial_completed_examples)}
export INITIAL_COMPLETED_STEPS={int(args.initial_completed_steps)}
export CHUNK_INDEX_OFFSET={int(args.chunk_index_offset)}
export TRAIN_BATCH_SIZE={int(args.batch_size)}
export GRAD_ACC={int(args.grad_acc)}
export NUM_PROCESSES=1
export MAX_INPUT_LENGTH={int(args.max_input_length)}
export SAVE_STEPS={int(args.save_steps) if args.save_steps else ""}
export SAVE_TOTAL_LIMIT={int(args.save_total_limit)}
export LONG_PRETRAIN_LR={float(args.learning_rate):g}
export WANDB_PROJECT=${{WANDB_PROJECT:-arc2026-t5gemma}}
bash scripts/run_t5gemma2_1b_longmix_chunked_pretrain.sh
''')}
tmux capture-pane -pt {shlex.quote(args.session)} -S -80
"""
    _ssh(state, command)
    print(f"Started remote chunked tmux session: {args.session}")


def cmd_start_illada(args: argparse.Namespace) -> None:
    state = _load_state(args.state)
    remote_base = state["remote_base"]
    repo = f"{remote_base}/repo"
    venv = f"{remote_base}/venv"
    run_base = f"{remote_base}/runs"
    model_base = f"{remote_base}/models"
    command = f"""
set -euo pipefail
tmux has-session -t {shlex.quote(args.session)} 2>/dev/null && tmux kill-session -t {shlex.quote(args.session)}
tmux new-session -d -s {shlex.quote(args.session)} bash -lc {shlex.quote(f'''
set -euo pipefail
cd {shlex.quote(repo)}
set -a
source {shlex.quote(remote_base)}/secrets.env
set +a
export ROOT_DIR={shlex.quote(repo)}
export PYTHON_BIN={shlex.quote(venv)}/bin/python
export RUN_BASE={shlex.quote(run_base)}
export MODEL_BASE={shlex.quote(model_base)}
export HF_HOME={shlex.quote(remote_base)}/hf_cache
export HF_HUB_CACHE={shlex.quote(remote_base)}/hf_cache/hub
export HF_DATASETS_CACHE={shlex.quote(remote_base)}/hf_cache/datasets
export TRANSFORMERS_CACHE={shlex.quote(remote_base)}/hf_cache/transformers
export HF_XET_CACHE={shlex.quote(remote_base)}/hf_cache/xet
export STAMP={shlex.quote(args.stamp)}
export RUN_STAMP={shlex.quote(args.stamp)}
export PRETRAIN_EXAMPLES_SEEN_TARGET={int(args.pretrain_examples)}
export PRETRAINING_STEPS={int(args.pretrain_steps)}
export ILLADA_COMPARE_TTT_ITEMS={int(args.ttt_items)}
export ILLADA_COMPARE_INFERENCE_ITEMS={int(args.inference_items)}
export ILLADA_COMPARE_TASK_GROUP_SIZE={int(args.task_group_size)}
export ILLADA_COMPARE_MAX_GENERATION_LENGTH={int(args.max_generation_length)}
export ILLADA_COMPARE_DIFFUSION_STEPS={int(args.diffusion_steps)}
export ILLADA_COMPARE_BLOCK_LENGTH={int(args.block_length)}
export ILLADA_COMPARE_TRAIN_BATCH_SIZE={int(args.batch_size)}
export ILLADA_COMPARE_GRAD_ACC={int(args.grad_acc)}
export ILLADA_COMPARE_EVAL_BATCH_SIZE={int(args.eval_batch_size)}
export ARC_PRETRAIN_ONLY={str(bool(args.pretrain_only)).lower()}
export WANDB_PROJECT=${{WANDB_PROJECT:-arc2026-illada}}
{shlex.quote(venv)}/bin/python -m pip install --upgrade --no-cache-dir bitsandbytes==0.48.1 'networkx>=3.3'
bash scripts/run_illada_8b_numericchars_a100_hard10_compare.sh
''')}
tmux capture-pane -pt {shlex.quote(args.session)} -S -80
"""
    _ssh(state, command)
    print(f"Started remote iLLaDA tmux session: {args.session}")


def cmd_status(args: argparse.Namespace) -> None:
    state = _load_state(args.state)
    command = f"tmux ls 2>/dev/null || true; tmux capture-pane -pt {shlex.quote(args.session)} -S -{args.lines} 2>/dev/null || true"
    proc = _ssh(state, command, capture=True, check=False)
    print(proc.stdout or "")


def cmd_terminate(args: argparse.Namespace) -> None:
    state = _load_state(args.state)
    body = {"instance_ids": [state["instance_id"]]}
    response = _request("POST", "/instance-operations/terminate", body)
    print(json.dumps(response, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("inventory").set_defaults(func=cmd_inventory)

    launch = sub.add_parser("launch")
    launch.add_argument("--state", type=Path, default=STATE_PATH)
    launch.add_argument("--instance-type", default=DEFAULT_INSTANCE_TYPE)
    launch.add_argument("--region", default=DEFAULT_REGION)
    launch.add_argument("--file-system", default=DEFAULT_FILE_SYSTEM)
    launch.add_argument("--ssh-key-name", default=DEFAULT_SSH_KEY)
    launch.add_argument("--ssh-private-key", default=str(DEFAULT_SSH_PRIVATE_KEY))
    launch.add_argument("--ssh-user", default="ubuntu")
    launch.add_argument("--remote-base", default=DEFAULT_REMOTE_BASE)
    launch.add_argument("--name", default=f"arc-t5gemma-longmix-{time.strftime('%Y%m%d-%H%M%S')}")
    launch.set_defaults(func=cmd_launch)

    wait = sub.add_parser("wait")
    wait.add_argument("--state", type=Path, default=STATE_PATH)
    wait.add_argument("--timeout", type=int, default=1800)
    wait.add_argument("--ssh-timeout", type=int, default=1800)
    wait.add_argument("--poll-seconds", type=int, default=20)
    wait.set_defaults(func=cmd_wait)

    deploy = sub.add_parser("deploy")
    deploy.add_argument("--state", type=Path, default=STATE_PATH)
    deploy.add_argument(
        "--holdout-dir",
        default="/media/jcole75/8T/1aaa-2026-arc-data/work/arc_agi2_eval_holdout30",
    )
    deploy.set_defaults(func=cmd_deploy)

    start = sub.add_parser("start")
    start.add_argument("--state", type=Path, default=STATE_PATH)
    start.add_argument("--session", default="arc_t5gemma_longmix")
    start.add_argument("--stamp", default=time.strftime("%Y%m%d_%H%M%S"))
    start.add_argument("--steps", type=int, default=200)
    start.add_argument("--examples", type=int, default=10000)
    start.add_argument("--target-examples", type=int)
    start.add_argument("--batch-size", type=int, default=16)
    start.add_argument("--grad-acc", type=int, default=1)
    start.add_argument("--learning-rate", type=float, default=8e-6)
    start.add_argument("--save-steps", type=int, default=100)
    start.add_argument("--run-evals", action="store_true")
    start.set_defaults(func=cmd_start)

    chunked = sub.add_parser("start-chunked")
    chunked.add_argument("--state", type=Path, default=STATE_PATH)
    chunked.add_argument("--session", default="arc_t5gemma_longmix_5m")
    chunked.add_argument("--stamp", default=time.strftime("%Y%m%d_%H%M%S"))
    chunked.add_argument("--run-id", default=f"t5gemma2_1b_longmix_5m_{time.strftime('%Y%m%d_%H%M%S')}")
    chunked.add_argument("--total-examples", type=int, default=5_000_000)
    chunked.add_argument("--chunk-examples", type=int, default=100_000)
    chunked.add_argument("--base-model-initial", default="mindware/t5gemma2-1b-1b-custom-numericchars-dropvision")
    chunked.add_argument("--initial-completed-examples", type=int, default=0)
    chunked.add_argument("--initial-completed-steps", type=int, default=0)
    chunked.add_argument("--chunk-index-offset", type=int, default=0)
    chunked.add_argument("--batch-size", type=int, default=8)
    chunked.add_argument("--grad-acc", type=int, default=1)
    chunked.add_argument("--learning-rate", type=float, default=8e-6)
    chunked.add_argument("--max-input-length", type=int, default=2048)
    chunked.add_argument("--save-steps", type=int, default=0)
    chunked.add_argument("--save-total-limit", type=int, default=2)
    chunked.set_defaults(func=cmd_start_chunked)

    illada = sub.add_parser("start-illada")
    illada.add_argument("--state", type=Path, default=STATE_PATH)
    illada.add_argument("--session", default="illada_a100_hard10_compare")
    illada.add_argument("--stamp", default=time.strftime("%Y%m%d_%H%M%S"))
    illada.add_argument("--pretrain-examples", type=int, default=2000)
    illada.add_argument("--pretrain-steps", type=int, default=500)
    illada.add_argument("--ttt-items", type=int, default=256)
    illada.add_argument("--inference-items", type=int, default=50)
    illada.add_argument("--task-group-size", type=int, default=10)
    illada.add_argument("--max-generation-length", type=int, default=768)
    illada.add_argument("--diffusion-steps", type=int, default=128)
    illada.add_argument("--block-length", type=int, default=32)
    illada.add_argument("--batch-size", type=int, default=1)
    illada.add_argument("--grad-acc", type=int, default=4)
    illada.add_argument("--eval-batch-size", type=int, default=1)
    illada.add_argument("--pretrain-only", action="store_true")
    illada.set_defaults(func=cmd_start_illada)

    status = sub.add_parser("status")
    status.add_argument("--state", type=Path, default=STATE_PATH)
    status.add_argument("--session", default="arc_t5gemma_longmix")
    status.add_argument("--lines", type=int, default=120)
    status.set_defaults(func=cmd_status)

    terminate = sub.add_parser("terminate")
    terminate.add_argument("--state", type=Path, default=STATE_PATH)
    terminate.set_defaults(func=cmd_terminate)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
