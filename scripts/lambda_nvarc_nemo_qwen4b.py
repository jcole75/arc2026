#!/usr/bin/env python3
"""Launch and manage NVARC Qwen3 4B NeMo-RL SFT on Lambda GH200."""

from __future__ import annotations

import argparse
import importlib.util
import shlex
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[1]
_BASE_PATH = ROOT / "scripts" / "lambda_t5gemma_longmix.py"
_BASE_SPEC = importlib.util.spec_from_file_location("lambda_t5gemma_longmix_base", _BASE_PATH)
if _BASE_SPEC is None or _BASE_SPEC.loader is None:
    raise ImportError(f"Could not load Lambda helper from {_BASE_PATH}")
base = importlib.util.module_from_spec(_BASE_SPEC)
_BASE_SPEC.loader.exec_module(base)

DATA_ROOT = Path("/media/jcole75/8T/1aaa-2026-arc-data")
MODEL_ROOT = Path("/media/jcole75/Acer/arc2026-models/nvarc/qwen3_4b_grids15_sft139")
STATE_PATH = ROOT / "work" / "lambda" / "lambda_nvarc_nemo_qwen4b_last.json"
DEFAULT_REMOTE_BASE = "/lambda/nfs/east-3/arc2026-nvarc-nemo-qwen4b"
DEFAULT_SESSION = "nvarc_nemo_qwen4b"
DEFAULT_MIX_NAME = "nvarc_qwen4b_70orig_20rebuilt_5arcmega_5arcgen"
KAGGLE_MODEL_REF = "sorokin/qwen3_4b_grids15_sft139/transformers/bfloat16/1"
MODEL_SHARD_SIZES = {
    "model-00001-of-00002.safetensors": 4_996_836_472,
    "model-00002-of-00002.safetensors": 2_270_397_024,
}
REMOTE_CUDNN_ENV = """
export CPATH="/usr/lib/python3/dist-packages/torch/include:${CPATH:-}"
export CPLUS_INCLUDE_PATH="/usr/lib/python3/dist-packages/torch/include:${CPLUS_INCLUDE_PATH:-}"
cudnn_include_dir="$(find "$HOME/.cache/uv/environments-v2" "$HOME/.cache/uv/archive-v0" -path '*/nvidia/cudnn/include' -type d 2>/dev/null | head -n 1 || true)"
cudnn_lib_dir="$(find "$HOME/.cache/uv/environments-v2" "$HOME/.cache/uv/archive-v0" -path '*/nvidia/cudnn/lib' -type d 2>/dev/null | head -n 1 || true)"
if [[ -n "$cudnn_include_dir" ]]; then
  export CUDNN_INCLUDE_DIR="$cudnn_include_dir"
  export CPATH="$cudnn_include_dir:${CPATH:-}"
  export CPLUS_INCLUDE_PATH="$cudnn_include_dir:${CPLUS_INCLUDE_PATH:-}"
else
  export CUDNN_INCLUDE_DIR=/usr/lib/python3/dist-packages/torch/include
fi
if [[ -n "$cudnn_lib_dir" ]]; then
  export CUDNN_LIB_DIR="$cudnn_lib_dir"
  export LIBRARY_PATH="$cudnn_lib_dir:${LIBRARY_PATH:-}"
  export LD_LIBRARY_PATH="$cudnn_lib_dir:${LD_LIBRARY_PATH:-}"
fi
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
export MAX_JOBS="${MAX_JOBS:-8}"
"""

REPO_INCLUDES = [
    "/src/***",
    "/scripts/",
    "/scripts/prepare_nvarc_nemo_t5mix.py",
    "/scripts/run_nvarc_nemo_qwen4b_gh200.py",
    "/scripts/lambda_nvarc_nemo_qwen4b.py",
    "/pyproject.toml",
    "/requirements.txt",
    "/README.md",
]


def _rsync_to(state: dict, local: Path, remote: str, *, delete: bool = False, extra: list[str] | None = None) -> None:
    cmd = [
        "rsync",
        "-a",
        "--partial",
        "--inplace",
        "--whole-file",
        "--info=progress2",
        *(["--delete"] if delete else []),
        *(extra or []),
        f"{local}/" if local.is_dir() else str(local),
        f"{state.get('ssh_user', 'ubuntu')}@{state['ip']}:{remote}",
        "-e",
        f"ssh -i {shlex.quote(str(Path(state['ssh_private_key']).expanduser()))} -o StrictHostKeyChecking=accept-new",
    ]
    base._run(cmd)


def _remote_paths(state: dict) -> dict[str, str]:
    rb = state["remote_base"]
    return {
        "base": rb,
        "repo": f"{rb}/repo",
        "data": f"{rb}/datarepo",
        "model": f"{rb}/models/qwen3_4b_grids15_sft139",
        "nemo": f"{rb}/NeMo-RL",
        "mix": f"{rb}/datarepo/work/{DEFAULT_MIX_NAME}",
        "run": f"{rb}/runs/nvarc_qwen3_4b_70orig_20rebuilt_5arcmega_5arcgen",
    }


def _append_remote_kaggle_secrets(state: dict) -> None:
    env = base._load_dotenv()
    lines: list[str] = []
    for key in ("KAGGLE_USERNAME", "KAGGLE_KEY"):
        value = env.get(key)
        if value:
            lines.append(f"export {key}={shlex.quote(value)}")
    if not lines:
        return
    remote = f"{state['remote_base']}/secrets.env"
    payload = "\n".join(lines) + "\n"
    base._ssh(
        state,
        "cat >> "
        + shlex.quote(remote)
        + " <<'EOF'\n"
        + payload
        + "EOF\nchmod 600 "
        + shlex.quote(remote),
    )


def _download_remote_model(state: dict, paths: dict[str, str]) -> None:
    checks = " && ".join(
        f'[[ "$(stat -c%s {shlex.quote(paths["model"] + "/" + name)} 2>/dev/null || echo 0)" == "{size}" ]]'
        for name, size in MODEL_SHARD_SIZES.items()
    )
    script = f"""
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
source {shlex.quote(paths['base'])}/secrets.env
if ! ({checks}); then
  rm -rf {shlex.quote(paths['model'])}
  mkdir -p {shlex.quote(paths['model'])} {shlex.quote(paths['base'])}/tmp
  python3 -m pip install --user --upgrade kaggle >/dev/null
  tmpdir="$(mktemp -d {shlex.quote(paths['base'])}/tmp/kaggle-qwen4b.XXXXXX)"
  kaggle models instances versions download {shlex.quote(KAGGLE_MODEL_REF)} -p "$tmpdir" --untar -q
  model_src="$(find "$tmpdir" -type f -name config.json -printf '%h\\n' | head -n 1)"
  if [[ -z "$model_src" ]]; then
    echo "Could not locate extracted Kaggle model under $tmpdir" >&2
    find "$tmpdir" -maxdepth 4 -type f >&2
    exit 1
  fi
  cp -a "$model_src"/. {shlex.quote(paths['model'])}/
  rm -rf "$tmpdir"
fi
du -sh {shlex.quote(paths['model'])}
"""
    base._ssh(state, script)


def cmd_inventory(args: argparse.Namespace) -> None:
    base.cmd_inventory(args)


def cmd_launch(args: argparse.Namespace) -> None:
    base.cmd_launch(args)


def cmd_wait(args: argparse.Namespace) -> None:
    base.cmd_wait(args)


def cmd_status(args: argparse.Namespace) -> None:
    base.cmd_status(args)


def cmd_terminate(args: argparse.Namespace) -> None:
    base.cmd_terminate(args)


def cmd_deploy(args: argparse.Namespace) -> None:
    state = base._load_state(args.state)
    if "ip" not in state:
        raise RuntimeError("State does not contain an IP yet; run wait first")
    paths = _remote_paths(state)

    base._ssh(
        state,
        "mkdir -p "
        + " ".join(
            shlex.quote(path)
            for path in [
                paths["repo"],
                paths["data"],
                paths["model"],
                paths["run"],
                f"{paths['base']}/tmp",
                f"{paths['base']}/hf_cache",
            ]
        ),
    )

    repo_extra = [f"--include={pattern}" for pattern in REPO_INCLUDES] + ["--exclude=*"]
    _rsync_to(state, ROOT, f"{paths['repo']}/", delete=True, extra=repo_extra)

    for rel in [
        "configs",
        "scripts",
        "sources/extracted/nvarc-augmented-puzzles",
    ]:
        local = DATA_ROOT / rel
        if not local.exists():
            raise FileNotFoundError(local)
        remote = f"{paths['data']}/{rel}"
        base._ssh(state, f"mkdir -p {shlex.quote(str(Path(remote).parent))}")
        _rsync_to(state, local, f"{remote}/" if local.is_dir() else remote, delete=True)

    local_mix = DATA_ROOT / "work" / DEFAULT_MIX_NAME
    if (local_mix / "train.parquet").is_file() and (local_mix / "manifest.json").is_file():
        remote_mix = f"{paths['data']}/work/{DEFAULT_MIX_NAME}"
        base._ssh(state, f"mkdir -p {shlex.quote(str(Path(remote_mix).parent))}")
        _rsync_to(state, local_mix, f"{remote_mix}/", delete=True)

    base._write_remote_secrets(state)
    _append_remote_kaggle_secrets(state)
    _download_remote_model(state, paths)

    setup = f"""
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
{REMOTE_CUDNN_ENV}
if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --user --upgrade uv
fi
if [[ ! -d {shlex.quote(paths['nemo'])}/.git ]]; then
  git clone --recursive --branch v0.5.0 https://github.com/NVIDIA-NeMo/RL.git {shlex.quote(paths['nemo'])}
else
  git -C {shlex.quote(paths['nemo'])} fetch --tags
  git -C {shlex.quote(paths['nemo'])} checkout v0.5.0
  git -C {shlex.quote(paths['nemo'])} submodule update --init --recursive
fi
cd {shlex.quote(paths['nemo'])}
uv python install 3.12 || true
uv venv --python 3.12 .venv || uv venv --python python3 .venv
uv pip install --python .venv/bin/python wandb
uv run --extra mcore python - <<'PY'
import torch
import nemo_rl
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("nemo_rl", nemo_rl.__file__)
PY
"""
    base._ssh(state, setup)
    print(f"Deployed NVARC NeMo assets to {paths['base']}")


def _start_script(args: argparse.Namespace, mode: str) -> str:
    mix_rows_arg = f" --rows {int(args.mix_rows)}" if getattr(args, "mix_rows", 0) and args.mix_rows > 0 else ""
    return f"""
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd {shlex.quote(args.repo)}
set -a
source {shlex.quote(args.remote_base)}/secrets.env
set +a
export HF_HOME={shlex.quote(args.remote_base)}/hf_cache
export HF_DATASETS_CACHE={shlex.quote(args.remote_base)}/hf_cache/datasets
export HF_HUB_CACHE={shlex.quote(args.remote_base)}/hf_cache/hub
export NVARC_DATA_ROOT={shlex.quote(args.data)}
export PYTHONPATH={shlex.quote(args.repo)}:${{PYTHONPATH:-}}
{REMOTE_CUDNN_ENV}
NEMO_PY={shlex.quote(args.nemo)}/.venv/bin/python
if [[ ! -x "$NEMO_PY" ]]; then
  NEMO_PY="uv run --extra mcore python"
fi
    if [[ ! -f {shlex.quote(args.mix)}/train.parquet || ! -f {shlex.quote(args.mix)}/manifest.json ]]; then
  cd {shlex.quote(args.nemo)}
  NVARC_DATA_ROOT= PYTHONPATH={shlex.quote(args.repo)}:${{PYTHONPATH:-}} $NEMO_PY \\
    {shlex.quote(args.repo)}/scripts/prepare_nvarc_nemo_t5mix.py \\
    --preset qwen4b_70_20_5_5 \\
    --final-mix-fraction 0.30 \\
    --out-dir {shlex.quote(args.mix)}{mix_rows_arg}
fi
cd {shlex.quote(args.nemo)}
PYTHONPATH={shlex.quote(args.repo)}:${{PYTHONPATH:-}} $NEMO_PY \\
  {shlex.quote(args.repo)}/scripts/run_nvarc_nemo_qwen4b_gh200.py \\
  --remote-base {shlex.quote(args.remote_base)} \\
  --data-root {shlex.quote(args.data)} \\
  --nemo-dir {shlex.quote(args.nemo)} \\
  --model-path {shlex.quote(args.model)} \\
  --mix-dir {shlex.quote(args.mix)} \\
  --run-root {shlex.quote(args.run)} \\
  --wandb --wandb-project arc2 --wandb-name {shlex.quote(args.wandb_name)} \\
  --max-seq-length {args.max_seq_length} \\
  --train-global-batch-size {args.train_global_batch_size} \\
  --train-mb-tokens {args.train_mb_tokens} \\
  --lr {args.lr} \\
  --min-lr {args.min_lr} \\
  --warmup-init-lr {args.warmup_init_lr} \\
  --warmup-steps {args.warmup_steps} \\
  --lr-decay-style {shlex.quote(args.lr_decay_style)} \\
  --weight-decay {args.weight_decay} \\
  --clip-grad {args.clip_grad} \\
  --max-steps {args.max_steps} \\
  --save-period {args.save_period} \\
  --val-period {args.val_period} \\
  --val-batches {args.val_batches} \\
  --train-max-rows {shlex.quote(args.train_max_rows)} \\
  --val-max-rows {shlex.quote(args.val_max_rows)} \\
  {"--check-data" if mode == "check" else ""}
"""


def cmd_start(args: argparse.Namespace) -> None:
    state = base._load_state(args.state)
    paths = _remote_paths(state)
    for key, value in paths.items():
        setattr(args, key if key != "base" else "remote_base", value)
    if getattr(args, "run_name", None):
        args.run = f"{paths['base']}/runs/{args.run_name}"
    if getattr(args, "mix_rows", 0) and args.mix_rows > 0:
        args.mix = f"{paths['data']}/work/nvarc_t5mix_rows{args.mix_rows}"
        if not getattr(args, "run_name", None):
            args.run = f"{paths['base']}/runs/nvarc_qwen3_4b_smoke_rows{args.mix_rows}"
    script = _start_script(args, "check" if args.check_data else "train")
    log_path = f"{args.run}/logs/{args.session}.log"
    wrapped_script = f"""
mkdir -p {shlex.quote(str(Path(log_path).parent))}
(
{script}
) 2>&1 | tee -a {shlex.quote(log_path)}
exit ${{PIPESTATUS[0]}}
"""
    command = f"""
set -euo pipefail
tmux has-session -t {shlex.quote(args.session)} 2>/dev/null && tmux kill-session -t {shlex.quote(args.session)}
tmux new-session -d -s {shlex.quote(args.session)} bash -lc {shlex.quote(wrapped_script)}
tmux capture-pane -pt {shlex.quote(args.session)} -S -80
"""
    base._ssh(state, command)
    print(f"Started remote tmux session: {args.session}")
    print(f"Remote log: {log_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    inv = sub.add_parser("inventory")
    inv.set_defaults(func=cmd_inventory)

    launch = sub.add_parser("launch")
    launch.add_argument("--state", type=Path, default=STATE_PATH)
    launch.add_argument("--instance-type", default="gpu_1x_gh200")
    launch.add_argument("--region", default="us-east-3")
    launch.add_argument("--file-system", default="east-3")
    launch.add_argument("--ssh-key-name", default=base.DEFAULT_SSH_KEY)
    launch.add_argument("--ssh-private-key", default=str(base.DEFAULT_SSH_PRIVATE_KEY))
    launch.add_argument("--ssh-user", default="ubuntu")
    launch.add_argument("--remote-base", default=DEFAULT_REMOTE_BASE)
    launch.add_argument("--name", default=f"arc-nvarc-nemo-qwen4b-{time.strftime('%Y%m%d-%H%M%S')}")
    launch.set_defaults(func=cmd_launch)

    wait = sub.add_parser("wait")
    wait.add_argument("--state", type=Path, default=STATE_PATH)
    wait.add_argument("--timeout", type=int, default=1800)
    wait.add_argument("--ssh-timeout", type=int, default=1800)
    wait.add_argument("--poll-seconds", type=int, default=20)
    wait.set_defaults(func=cmd_wait)

    deploy = sub.add_parser("deploy")
    deploy.add_argument("--state", type=Path, default=STATE_PATH)
    deploy.set_defaults(func=cmd_deploy)

    start = sub.add_parser("start")
    start.add_argument("--state", type=Path, default=STATE_PATH)
    start.add_argument("--session", default=DEFAULT_SESSION)
    start.add_argument("--check-data", action="store_true")
    start.add_argument("--max-seq-length", type=int, default=8192)
    start.add_argument("--train-global-batch-size", type=int, default=32)
    start.add_argument("--train-mb-tokens", type=int, default=32_000)
    start.add_argument("--lr", type=float, default=1e-4)
    start.add_argument("--min-lr", type=float, default=1e-7)
    start.add_argument("--warmup-init-lr", type=float, default=1e-6)
    start.add_argument("--warmup-steps", type=int, default=1)
    start.add_argument("--lr-decay-style", default="linear", choices=["linear", "cosine", "constant"])
    start.add_argument("--weight-decay", type=float, default=0.1)
    start.add_argument("--clip-grad", type=float, default=0.5)
    start.add_argument("--max-steps", type=int, default=2)
    start.add_argument("--save-period", type=int, default=100)
    start.add_argument("--val-period", type=int, default=1)
    start.add_argument("--val-batches", type=int, default=4)
    start.add_argument("--train-max-rows", default="4096")
    start.add_argument("--val-max-rows", default="128")
    start.add_argument("--mix-rows", type=int, default=4096)
    start.add_argument("--run-name", default=None)
    start.add_argument("--wandb-name", default="nvarc_qwen4b_nemo_smoke")
    start.set_defaults(func=cmd_start)

    full = sub.add_parser("start-full")
    full.add_argument("--state", type=Path, default=STATE_PATH)
    full.add_argument("--session", default=DEFAULT_SESSION)
    full.add_argument("--max-seq-length", type=int, default=8192)
    full.add_argument("--train-global-batch-size", type=int, default=32)
    full.add_argument("--train-mb-tokens", type=int, default=32_000)
    full.add_argument("--lr", type=float, default=1e-4)
    full.add_argument("--min-lr", type=float, default=1e-7)
    full.add_argument("--warmup-init-lr", type=float, default=1e-6)
    full.add_argument("--warmup-steps", type=int, default=200)
    full.add_argument("--lr-decay-style", default="linear", choices=["linear", "cosine", "constant"])
    full.add_argument("--weight-decay", type=float, default=0.1)
    full.add_argument("--clip-grad", type=float, default=0.5)
    full.add_argument("--max-steps", type=int, default=100_000)
    full.add_argument("--save-period", type=int, default=500)
    full.add_argument("--val-period", type=int, default=200)
    full.add_argument("--val-batches", type=int, default=200)
    full.add_argument("--train-max-rows", default="null")
    full.add_argument("--val-max-rows", default="null")
    full.add_argument("--mix-rows", type=int, default=0)
    full.add_argument("--run-name", default=None)
    full.add_argument("--wandb-name", default="nvarc_qwen4b_brokenorig_t5mix10_full")
    full.set_defaults(func=cmd_start, check_data=False)

    status = sub.add_parser("status")
    status.add_argument("--state", type=Path, default=STATE_PATH)
    status.add_argument("--session", default=DEFAULT_SESSION)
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
