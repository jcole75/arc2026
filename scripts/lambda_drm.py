#!/usr/bin/env python3
"""Deploy and operate the ARC 2026 DRM pretraining run on an idle Lambda GH200.

This intentionally adopts an existing instance instead of allocating or
terminating cloud resources. Every mutating command targets the isolated DRM
NFS root recorded in the state file.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "drm" / "DenoisingRecursionModels"
DEFAULT_STATE = ROOT / "work" / "lambda" / "lambda_drm_last.json"
SOURCE_STATE = ROOT / "work" / "lambda" / "lambda_t5gemma_last.json"
DEFAULT_REMOTE_BASE = "/lambda/nfs/east-3/arc2026-drm"
DEFAULT_SESSION = "arc_drm_pretrain_80_15_5"

SECRET_KEYS = {
    "HF_TOKEN",
    "HF_HUB_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HUGGINGFACE_TOKEN",
    "WANDB_API_KEY",
    "WANDB_ENTITY",
    "WANDB_PROJECT",
    "WANDB_BASE_URL",
}


def _load_dotenv(path: Path = ROOT / ".env") -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip("'\"")
    return values


def _save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(state, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _load_state(path: Path, *, adopt: bool = True) -> dict[str, Any]:
    path = path.expanduser().resolve()
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    if not adopt:
        raise FileNotFoundError(path)
    source = json.loads(SOURCE_STATE.read_text(encoding="utf-8"))
    state = {
        key: source[key]
        for key in (
            "instance_id",
            "instance_type",
            "ip",
            "name",
            "region",
            "file_system",
            "ssh_key_name",
            "ssh_private_key",
            "ssh_user",
        )
        if key in source
    }
    state.update(
        {
            "remote_base": DEFAULT_REMOTE_BASE,
            "adopted_from": str(SOURCE_STATE),
            "adopted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
    )
    _save_state(path, state)
    return state


def _run(
    command: list[str],
    *,
    check: bool = True,
    capture: bool = False,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=ROOT,
        check=check,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
    )


def _ssh_base(state: dict[str, Any]) -> list[str]:
    return [
        "ssh",
        "-i",
        str(Path(state["ssh_private_key"]).expanduser()),
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=6",
        f"{state.get('ssh_user', 'ubuntu')}@{state['ip']}",
    ]


def _ssh(
    state: dict[str, Any],
    command: str,
    *,
    check: bool = True,
    capture: bool = False,
) -> subprocess.CompletedProcess[str]:
    return _run([*_ssh_base(state), command], check=check, capture=capture)


def _remote_snapshot(state: dict[str, Any]) -> str:
    command = """
set -e
echo GPU
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits
echo COMPUTE
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null || true
echo TMUX
tmux ls 2>/dev/null || true
"""
    result = _ssh(state, command, capture=True, check=False)
    return result.stdout or ""


def _ensure_gpu_idle(state: dict[str, Any]) -> None:
    command = """
set -e
pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' || true)
if [ -n "$pids" ]; then
  echo "GPU_BUSY pids=$pids"
  exit 42
fi
echo GPU_IDLE
"""
    result = _ssh(state, command, capture=True, check=False)
    if result.returncode != 0 or "GPU_IDLE" not in (result.stdout or ""):
        raise RuntimeError(
            "Refusing to launch because the adopted GH200 is no longer idle:\n"
            + (result.stdout or "")
        )


def _write_remote_secrets(state: dict[str, Any]) -> None:
    local_env = _load_dotenv()
    lines = []
    for key in sorted(SECRET_KEYS):
        value = os.environ.get(key) or local_env.get(key)
        if value:
            lines.append(f"export {key}={shlex.quote(value)}")
    lines.append("export WANDB_MODE=${WANDB_MODE:-online}")
    text = "\n".join(lines) + "\n"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as handle:
        local_path = Path(handle.name)
        handle.write(text)
    try:
        remote_path = f"{state['remote_base']}/secrets.env"
        _ssh(state, f"mkdir -p {shlex.quote(state['remote_base'])}")
        _run(
            [
                "scp",
                "-i",
                str(Path(state["ssh_private_key"]).expanduser()),
                "-o",
                "StrictHostKeyChecking=accept-new",
                str(local_path),
                f"{state.get('ssh_user', 'ubuntu')}@{state['ip']}:{remote_path}",
            ]
        )
        _ssh(state, f"chmod 600 {shlex.quote(remote_path)}")
    finally:
        local_path.unlink(missing_ok=True)


def cmd_inventory(args: argparse.Namespace) -> None:
    state = _load_state(args.state)
    print(_remote_snapshot(state))


def cmd_deploy(args: argparse.Namespace) -> None:
    state = _load_state(args.state)
    remote_base = state["remote_base"]
    remote_repo = f"{remote_base}/repo"
    remote_venv = f"{remote_base}/venv"
    _ssh(
        state,
        "mkdir -p "
        + " ".join(
            shlex.quote(path)
            for path in (
                remote_repo,
                f"{remote_base}/runs",
                f"{remote_base}/checkpoints",
                f"{remote_base}/data",
                f"{remote_base}/hf_cache",
            )
        ),
    )
    _run(
        [
            "rsync",
            "-az",
            "--delete",
            "--exclude=__pycache__/",
            "--exclude=.pytest_cache/",
            "--exclude=checkpoints/",
            "--exclude=results/",
            "--exclude=logs/",
            "--exclude=wandb/",
            "--exclude=compile_cache/",
            f"{PROJECT}/",
            f"{state.get('ssh_user', 'ubuntu')}@{state['ip']}:{remote_repo}/",
            "-e",
            (
                "ssh -i "
                + shlex.quote(str(Path(state["ssh_private_key"]).expanduser()))
                + " -o StrictHostKeyChecking=accept-new"
            ),
        ]
    )
    _write_remote_secrets(state)

    setup_command = f"""
set -euo pipefail
if [ ! -x {shlex.quote(remote_venv)}/bin/python ]; then
  python3 -m venv --system-site-packages {shlex.quote(remote_venv)}
fi
{shlex.quote(remote_venv)}/bin/python -m pip install --upgrade pip setuptools wheel
{shlex.quote(remote_venv)}/bin/python -m pip install --upgrade --no-cache-dir -r {shlex.quote(remote_repo)}/requirements-gh200.txt
if ! {shlex.quote(remote_venv)}/bin/python -c 'import adam_atan2' >/dev/null 2>&1; then
  export PATH={shlex.quote(remote_venv)}/bin:$PATH
  PYBIND11_INCLUDE=$({shlex.quote(remote_venv)}/bin/python -c 'import pybind11; print(pybind11.get_include())')
  export CPATH="$PYBIND11_INCLUDE${{CPATH:+:$CPATH}}"
  export CPLUS_INCLUDE_PATH="$PYBIND11_INCLUDE${{CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}}"
  SETUPTOOLS_SCM_PRETEND_VERSION=0.0.3 \
  SETUPTOOLS_SCM_PRETEND_VERSION_FOR_ADAM_ATAN2=0.0.3 \
  TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=8 \
    {shlex.quote(remote_venv)}/bin/python -m pip install --verbose --no-cache-dir \
    --no-build-isolation \
    'https://files.pythonhosted.org/packages/06/a2/8ef8f0bb022f39d87edda9e04e77458195eb0011d13561c4e7a85e6c1c22/adam_atan2-0.0.3.tar.gz#sha256=f07faef4a6d7476ad3be6096155a35a5ecf6a3932282367f05d45158b81ff5a8'
fi
{shlex.quote(remote_venv)}/bin/python - <<'PY'
import torch
from adam_atan2 import AdamATan2
import datasets, diffusers, hydra, networkx, pydantic, wandb
assert torch.__version__.startswith("2.7."), torch.__version__
assert torch.cuda.is_available()
parameter = torch.nn.Parameter(torch.ones(8, device="cuda"))
optimizer = AdamATan2([parameter], lr=1e-3)
(parameter.square().sum()).backward()
optimizer.step()
@torch.compile
def compiled_square(value):
    return value.square()
probe = torch.ones(8, device="cuda", requires_grad=True)
compiled_square(probe).sum().backward()
print("DRM_RUNTIME_OK", torch.__version__, torch.version.cuda, torch.cuda.get_device_name())
print(
    "datasets", datasets.__version__, "diffusers", diffusers.__version__,
    "networkx", networkx.__version__, "compile", float(probe.grad.sum()),
)
PY
"""
    _ssh(state, setup_command)
    state["remote_base"] = remote_base
    state["deployed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    state["project_revision"] = (
        PROJECT / "UPSTREAM_REVISION"
    ).read_text(encoding="utf-8").strip()
    _save_state(args.state, state)
    print(f"Deployed DRM to {state['ip']}:{remote_repo}")


def _remote_environment(state: dict[str, Any]) -> str:
    remote_base = state["remote_base"]
    return f"""
cd {shlex.quote(remote_base + '/repo')}
set -a
source {shlex.quote(remote_base + '/secrets.env')}
set +a
export ROOT_DIR={shlex.quote(remote_base + '/repo')}
export PYTHON_BIN={shlex.quote(remote_base + '/venv/bin/python')}
export DRM_REMOTE_BASE={shlex.quote(remote_base)}
export HF_HOME={shlex.quote(remote_base + '/hf_cache')}
export HF_DATASETS_CACHE={shlex.quote(remote_base + '/hf_cache/datasets')}
export HF_HUB_CACHE={shlex.quote(remote_base + '/hf_cache/hub')}
"""


def cmd_smoke(args: argparse.Namespace) -> None:
    state = _load_state(args.state)
    _ensure_gpu_idle(state)
    command = (
        "set -euo pipefail\n"
        + _remote_environment(state)
        + f"export DRM_SMOKE_BATCH_SIZE={int(args.batch_size)}\n"
        + f"export DRM_SMOKE_COMPILE={1 if args.compile else 0}\n"
        + "bash scripts/smoke_gh200.sh"
    )
    _ssh(state, command)
    print(f"GH200 smoke passed at batch size {args.batch_size}")


def cmd_start(args: argparse.Namespace) -> None:
    state = _load_state(args.state)
    _ensure_gpu_idle(state)
    existing = _ssh(
        state,
        f"tmux has-session -t {shlex.quote(args.session)} 2>/dev/null",
        capture=True,
        check=False,
    )
    if existing.returncode == 0:
        raise RuntimeError(f"tmux session already exists: {args.session}")

    if args.resume and args.run_id is None:
        run_id = state.get("drm_run_id")
        if not run_id:
            raise RuntimeError("--resume requires a prior DRM run in the state file")
    else:
        run_id = args.run_id or (
            "drm_w1024_nvarcv2_80_arcmega15_arcgen2_5_"
            + time.strftime("%Y%m%d_%H%M%S")
        )

    load_checkpoint = args.load_checkpoint
    if args.resume:
        checkpoint_dir = f"{state['remote_base']}/checkpoints/{run_id}"
        resolver = (
            "import json, pathlib; "
            f"p=pathlib.Path({checkpoint_dir!r})/'latest_checkpoint.json'; "
            "d=json.loads(p.read_text()); print(p.parent/d['checkpoint'])"
        )
        resolved = _ssh(
            state,
            f"{shlex.quote(state['remote_base'] + '/venv/bin/python')} "
            f"-c {shlex.quote(resolver)}",
            capture=True,
        )
        load_checkpoint = (resolved.stdout or "").strip()
        if not load_checkpoint:
            raise RuntimeError(f"could not resolve the latest checkpoint for {run_id}")
    inner = (
        "set -euo pipefail\n"
        + _remote_environment(state)
        + f"export DRM_GLOBAL_BATCH_SIZE={int(args.batch_size)}\n"
        + f"export DRM_MAX_STEPS={int(args.max_steps)}\n"
        + f"export DRM_TOTAL_FAMILIES={int(args.total_families)}\n"
        + f"export DRM_CHECKPOINT_INTERVAL={int(args.checkpoint_interval)}\n"
        + f"export DRM_CONFIG_NAME={shlex.quote(args.config_name)}\n"
        + f"export DRM_RUN_ID={shlex.quote(run_id)}\n"
        + (
            f"export DRM_LOAD_CHECKPOINT={shlex.quote(load_checkpoint)}\n"
            if load_checkpoint
            else ""
        )
        + "bash scripts/run_pretrain_80_15_5.sh"
    )
    command = (
        f"tmux new-session -d -s {shlex.quote(args.session)} "
        f"bash -lc {shlex.quote(inner)}; "
        f"tmux capture-pane -pt {shlex.quote(args.session)} -S -80"
    )
    _ssh(state, command)
    state["drm_session"] = args.session
    state["drm_run_id"] = run_id
    state["drm_batch_size"] = args.batch_size
    state["drm_max_steps"] = args.max_steps
    state["drm_load_checkpoint"] = load_checkpoint
    state["drm_config_name"] = args.config_name
    state["drm_started_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    _save_state(args.state, state)
    print(f"Started {run_id} in tmux session {args.session}")


def cmd_status(args: argparse.Namespace) -> None:
    state = _load_state(args.state, adopt=False)
    session = args.session or state.get("drm_session") or DEFAULT_SESSION
    command = f"""
echo GPU
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader
echo COMPUTE
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null || true
echo TMUX
tmux ls 2>/dev/null || true
echo LOG
tmux capture-pane -pt {shlex.quote(session)} -S -{int(args.lines)} 2>/dev/null || true
"""
    result = _ssh(state, command, capture=True, check=False)
    print(result.stdout or "")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    inventory = subparsers.add_parser("inventory")
    inventory.add_argument("--state", type=Path, default=DEFAULT_STATE)
    inventory.set_defaults(func=cmd_inventory)

    deploy = subparsers.add_parser("deploy")
    deploy.add_argument("--state", type=Path, default=DEFAULT_STATE)
    deploy.set_defaults(func=cmd_deploy)

    smoke = subparsers.add_parser("smoke")
    smoke.add_argument("--state", type=Path, default=DEFAULT_STATE)
    smoke.add_argument("--batch-size", type=int, default=8)
    smoke.add_argument(
        "--compile",
        action="store_true",
        help="Exercise the production torch.compile path during the smoke step",
    )
    smoke.set_defaults(func=cmd_smoke)

    start = subparsers.add_parser("start")
    start.add_argument("--state", type=Path, default=DEFAULT_STATE)
    start.add_argument("--session", default=DEFAULT_SESSION)
    start.add_argument("--run-id")
    start.add_argument("--batch-size", type=int, default=32)
    start.add_argument("--max-steps", type=int, default=100_000)
    start.add_argument("--total-families", type=int, default=50_000)
    start.add_argument("--checkpoint-interval", type=int, default=5_000)
    start.add_argument("--config-name", default="cfg_pretrain_80_15_5")
    resume_group = start.add_mutually_exclusive_group()
    resume_group.add_argument(
        "--resume",
        action="store_true",
        help="Resume the last checkpoint for this run ID (or the prior state-file run)",
    )
    resume_group.add_argument(
        "--load-checkpoint",
        help="Remote checkpoint file to load before starting",
    )
    start.set_defaults(func=cmd_start)

    status = subparsers.add_parser("status")
    status.add_argument("--state", type=Path, default=DEFAULT_STATE)
    status.add_argument("--session")
    status.add_argument("--lines", type=int, default=120)
    status.set_defaults(func=cmd_status)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
