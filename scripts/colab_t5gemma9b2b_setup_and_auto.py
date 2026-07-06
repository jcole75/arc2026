#!/usr/bin/env python3
"""Colab setup, checkpoint copy, probe, and eval launcher for T5Gemma 9B/2B."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path


BUNDLE = Path("/content/arc2026_colab_eval_bundle.tgz")
REPO = Path("/content/arc2026")
DATA_DIR = Path("/content/arc_agi2_eval_holdout30")
KEY = Path("/content/tpu_key")
MODEL_DIR = Path(
    "/content/models/"
    "t5gemma_9b2b_ul2_preserved_longmix_fullft_15m_20260629_lambda/"
    "chunk_0001"
)
REMOTE = (
    "ubuntu@192.222.56.189:/lambda/nfs/east-3/arc2026-t5gemma9b2b-ul2/"
    "pretrained/t5gemma_9b2b_ul2_preserved_longmix_fullft_15m_20260629_lambda/"
    "chunk_0001/"
)
LOG = Path("/content/colab_t5gemma9b2b_setup_auto.log")


def log(message: str) -> None:
    print(message, flush=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(message + "\n")


def run(cmd: list[str] | str, *, shell: bool = False, timeout: int | None = None) -> None:
    rendered = cmd if isinstance(cmd, str) else " ".join(cmd)
    log(f"\n$ {rendered}")
    with LOG.open("a", encoding="utf-8") as fh:
        proc = subprocess.Popen(
            cmd,
            shell=shell,
            executable="/bin/bash" if shell else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            fh.write(line)
        status = proc.wait(timeout=timeout)
    if status != 0:
        raise SystemExit(status)


def du(path: Path) -> str:
    try:
        return subprocess.check_output(["du", "-sh", str(path)], text=True).strip()
    except Exception as exc:
        return f"du failed: {exc}"


def copy_model() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        "rsync",
        "-a",
        "--partial",
        "--inplace",
        "--whole-file",
        "--no-compress",
        "--info=stats2",
        "--exclude",
        "checkpoint-*",
        "-e",
        (
            "ssh -i /content/tpu_key -o StrictHostKeyChecking=accept-new "
            "-o ServerAliveInterval=30 -o ServerAliveCountMax=6"
        ),
        REMOTE,
        f"{MODEL_DIR}/",
    ]
    log(f"\n$ {' '.join(cmd)}")
    with LOG.open("a", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        start = time.monotonic()
        last = 0.0
        while proc.poll() is None:
            now = time.monotonic()
            if now - last >= 60:
                last = now
                log(f"[copy] elapsed={now - start:.0f}s size={du(MODEL_DIR)}")
            if proc.stdout is not None:
                line = proc.stdout.readline()
                if line:
                    print(line, end="", flush=True)
                    fh.write(line)
                    continue
            time.sleep(5)
        if proc.stdout is not None:
            for line in proc.stdout:
                print(line, end="", flush=True)
                fh.write(line)
        status = proc.returncode
    if status != 0:
        raise SystemExit(status)
    log(f"[copy] complete size={du(MODEL_DIR)}")


def main() -> None:
    if not BUNDLE.exists():
        raise SystemExit(f"missing bundle: {BUNDLE}")
    if not KEY.exists():
        raise SystemExit(f"missing ssh key: {KEY}")
    run("rm -rf /content/arc2026 /content/arc_agi2_eval_holdout30 && mkdir -p /content", shell=True)
    run(["tar", "-C", "/content", "-xzf", str(BUNDLE)])
    run(["chmod", "600", str(KEY)])
    run("apt-get update -qq && apt-get install -y -qq rsync", shell=True)
    run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "pip", "setuptools<82", "wheel"])
    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--upgrade",
            "--no-cache-dir",
            "transformers==5.5.0",
            "accelerate==1.10.1",
            "peft==0.18.1",
            "datasets==4.1.1",
            "huggingface-hub==1.13.0",
            "safetensors==0.6.2",
            "tokenizers==0.22.1",
            "sentencepiece==0.2.1",
            "numpy==1.26.4",
            "pandas==2.2.3",
            "scikit-learn==1.7.2",
            "pyarrow==21.0.0",
            "psutil==7.1.0",
            "protobuf==6.32.1",
            "matplotlib==3.10.6",
            "pillow==11.3.0",
            "tqdm==4.67.1",
            "wandb",
            "bitsandbytes==0.48.1",
        ]
    )
    run(
        "python - <<'PY'\n"
        "import torch, transformers, datasets, peft\n"
        "print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)\n"
        "print('transformers', transformers.__version__)\n"
        "print('datasets', datasets.__version__)\n"
        "print('peft', peft.__version__)\n"
        "PY",
        shell=True,
    )
    if not DATA_DIR.exists():
        raise SystemExit(f"missing holdout data after extract: {DATA_DIR}")
    copy_model()
    run(
        [
            sys.executable,
            str(REPO / "scripts" / "colab_t5gemma9b2b_eval_runner.py"),
            "--mode",
            "auto",
            "--probe-timeout-seconds",
            "3600",
        ],
        timeout=None,
    )


if __name__ == "__main__":
    main()
