#!/usr/bin/env python3
"""Remote Colab entrypoint for T5Gemma2 Giotto larger-pool cross-validation."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path


CONTENT = Path("/content")
REPO_DIR = CONTENT / "arc2026"
SOURCE_TARBALL = CONTENT / "arc2026_source.tgz"
ASSET_TARBALL = CONTENT / "t5gemma2_giotto_cv_assets.tgz"
ASSET_ROOT = CONTENT / "giotto_cv_assets"
TOKEN_FILE = CONTENT / "hf_token.txt"

DEFAULT_TASK_IDS = (
    "7666fa5d,7b0280bc,b6f77b65,78332cb0,"
    "16b78196,16de56c4,221dfab4,247ef758,36a08778,53fb4810"
)
DEFAULT_RUN_CASES = "baseline_current,ttt192_scoring_identity,baseline_self2_current"

ASSET_REQUIRED_FILES = (
    ASSET_ROOT / "chunk_0050" / "adapter_config.json",
    ASSET_ROOT / "chunk_0050" / "adapter_model.safetensors",
    ASSET_ROOT / "arc_agi2_eval_holdout30" / "arc-agi-2_evaluation_holdout30_challenges.json",
    ASSET_ROOT / "arc_agi2_eval_holdout30" / "arc-agi-2_evaluation_holdout30_solutions.json",
)


def run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    heartbeat_seconds: int | None = None,
) -> None:
    printable = " ".join(cmd)
    print(f"\n$ {printable}", flush=True)
    if not heartbeat_seconds:
        subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)
        return

    start = time.monotonic()
    proc = subprocess.Popen(cmd, cwd=str(cwd) if cwd else None, env=env)
    while True:
        return_code = proc.poll()
        if return_code is not None:
            if return_code != 0:
                raise subprocess.CalledProcessError(return_code, cmd)
            return
        elapsed = int(time.monotonic() - start)
        print(f"[heartbeat] still running after {elapsed}s: {printable}", flush=True)
        time.sleep(heartbeat_seconds)


def missing_paths(paths: tuple[Path, ...] | list[Path]) -> list[Path]:
    return [path for path in paths if not path.exists()]


def extract_tarball(
    tarball: Path,
    target_root: Path,
    expected: Path,
    *,
    required_files: tuple[Path, ...] | None = None,
) -> None:
    required_files = required_files or ()
    missing_required = missing_paths(required_files)
    if expected.exists() and not missing_required:
        print(f"Using existing {expected}", flush=True)
        return
    if not tarball.exists():
        raise FileNotFoundError(f"Missing required tarball: {tarball}")
    if expected.exists() and missing_required:
        print(
            "Existing extraction is incomplete; re-extracting because these files are missing: "
            + ", ".join(str(path) for path in missing_required),
            flush=True,
        )
        shutil.rmtree(expected)
    print(f"Extracting {tarball} -> {target_root}", flush=True)
    with tarfile.open(tarball, "r:gz") as tf:
        tf.extractall(target_root)
    if not expected.exists():
        raise FileNotFoundError(f"Tarball did not create expected path: {expected}")
    missing_required = missing_paths(required_files)
    if missing_required:
        raise FileNotFoundError(
            "Tarball extraction is missing required files: "
            + ", ".join(str(path) for path in missing_required)
        )


def install_dependencies() -> None:
    packages = [
        "transformers==5.5.0",
        "accelerate==1.10.1",
        "peft==0.18.1",
        "datasets==4.1.1",
        "huggingface-hub==1.13.0",
        "safetensors==0.6.2",
        "tokenizers==0.22.1",
        "sentencepiece==0.2.1",
        "bitsandbytes==0.48.1",
        "numpy==2.2.6",
        "scipy==1.16.2",
        "scikit-learn==1.7.2",
        "pandas==2.3.3",
        "pyarrow==21.0.0",
        "psutil==7.1.0",
        "protobuf==6.32.1",
        "matplotlib==3.10.6",
        "tqdm==4.67.1",
    ]
    run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", *packages])
    run(
        [
            sys.executable,
            "-c",
            (
                "import transformers; "
                "print('transformers=' + transformers.__version__, flush=True); "
                "from transformers.models.t5gemma2.modeling_t5gemma2 "
                "import T5Gemma2ForConditionalGeneration; "
                "print('T5Gemma2 import ok', flush=True)"
            ),
        ]
    )


def collect_report_summaries(stamp: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in sorted((REPO_DIR / "test_reports").glob(f"*{stamp}*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            rows.append({"report": path.name, "error": repr(exc)})
            continue
        for combo in payload.get("combinations", []):
            score = combo.get("score") or {}
            rows.append(
                {
                    "report": path.name,
                    "status": combo.get("status"),
                    "duration_sec": combo.get("duration_sec"),
                    "top1": score.get("top1_score"),
                    "top2": score.get("top2_score"),
                    "topmax": score.get("top_max_score"),
                    "pixel1": score.get("pixel_acc_top1"),
                    "pixel2": score.get("pixel_acc_top2"),
                    "num_test_cases": score.get("num_test_cases"),
                    "loaded_tasks": score.get("loaded_tasks"),
                    "top2_solved_task_ids": score.get("top2_solved_task_ids"),
                    "incorrect_task_ids": score.get("incorrect_task_ids"),
                    "run_id": combo.get("run_id"),
                }
            )
    return rows


def archive_results(stamp: str) -> Path:
    out = CONTENT / f"t5gemma2_giotto_colab_crossval_{stamp}.tgz"
    paths = [p for p in ["logs", "run_logs", "test_reports"] if (REPO_DIR / p).exists()]
    if not paths:
        raise FileNotFoundError("No result directories were created.")
    run(["tar", "-C", str(REPO_DIR), "-czf", str(out), *paths])
    print(f"RESULT_ARCHIVE={out}", flush=True)
    return out


def main() -> None:
    print("Colab Giotto cross-validation starting", flush=True)
    run(["nvidia-smi"])

    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    extract_tarball(SOURCE_TARBALL, CONTENT, REPO_DIR)
    extract_tarball(ASSET_TARBALL, CONTENT, ASSET_ROOT, required_files=ASSET_REQUIRED_FILES)

    install_dependencies()

    env = os.environ.copy()
    if TOKEN_FILE.exists():
        token = TOKEN_FILE.read_text(encoding="utf-8").strip()
        if token:
            env["HF_TOKEN"] = token
            env["HUGGING_FACE_HUB_TOKEN"] = token
        TOKEN_FILE.unlink(missing_ok=True)

    stamp = env.get("COLAB_GIOTTO_STAMP") or time.strftime("colab_cv10_%Y%m%d_%H%M%S")
    task_ids = env.get("COLAB_GIOTTO_TASK_IDS", DEFAULT_TASK_IDS)
    run_cases = env.get("COLAB_GIOTTO_RUN_CASES", DEFAULT_RUN_CASES)

    env.update(
        {
            "ROOT_DIR": str(REPO_DIR),
            "PYTHON_BIN": sys.executable,
            "HOLDOUT_DIR": str(ASSET_ROOT / "arc_agi2_eval_holdout30"),
            "T5GEMMA2_GIOTTO_CHECKPOINT_ROOT": str(ASSET_ROOT),
            "T5GEMMA2_GIOTTO_CHECKPOINTS": "chunk_0050",
            "GIOTTO_CV_TASK_IDS": task_ids,
            "GIOTTO_CV_NUM_TASKS": str(len([x for x in task_ids.split(",") if x.strip()])),
            "GIOTTO_CV_RUN_CASES": run_cases,
            "T5GEMMA2_GIOTTO_TUNE_STAMP": stamp,
            "ARC_SKIP_GIT_CHANGES_ARCHIVE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "WANDB_DISABLED": "true",
        }
    )

    run(
        ["bash", "scripts/run_t5gemma2_giotto_crossval_pool.sh"],
        cwd=REPO_DIR,
        env=env,
        heartbeat_seconds=60,
    )

    rows = collect_report_summaries(stamp)
    summary_path = CONTENT / f"t5gemma2_giotto_colab_crossval_{stamp}.json"
    summary_path.write_text(json.dumps({"stamp": stamp, "rows": rows}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"stamp": stamp, "rows": rows}, indent=2), flush=True)
    archive_results(stamp)
    print(f"SUMMARY_JSON={summary_path}", flush=True)


if __name__ == "__main__":
    main()
