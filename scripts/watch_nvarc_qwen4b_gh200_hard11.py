#!/usr/bin/env python3
"""Watch GH200 NeMo Qwen checkpoints, convert selected steps, and eval ARC 1.5 hard11."""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATE = ROOT / "work" / "lambda" / "lambda_nvarc_nemo_qwen4b_last.json"
DEFAULT_BASE_QWEN = Path("/media/jcole75/Acer/arc2026-models/nvarc/qwen3_4b_grids15_sft139")
DEFAULT_CONVERTER = Path("/media/jcole75/8T/1aaa-2026-arc-data/scripts/convert_nemo_qwen3_dcp_to_hf.py")
DEFAULT_MODEL_ROOT = Path("/media/jcole75/8T/arc2026-models/nvarc")
DEFAULT_RAW_ROOT = DEFAULT_MODEL_ROOT / "nemo_dcp_downloads"
DEFAULT_RUN_BASE = Path("/media/jcole75/8T/arc2026-runs")
DEFAULT_WATCH_STATE = ROOT / "work" / "lambda" / "nvarc_qwen4b_hard11_watch_state.json"
DEFAULT_CHALLENGES = ROOT / "artifacts" / "kaggle_datasets" / "arc-1-5-hard-11" / "challenges.json"
DEFAULT_SOLUTIONS = ROOT / "artifacts" / "kaggle_datasets" / "arc-1-5-hard-11" / "solutions.json"
CHECKPOINT_RE = re.compile(
    r"/runs/(?P<run>[^/]+)/checkpoints/step_(?P<step>\d+)/policy/weights/(?P<iter>iter_[^/]+)$"
)


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _safe_slug(value: str, max_len: int = 80) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._-")
    if len(slug) <= max_len:
        return slug
    return slug[:max_len].rstrip("._-")


def _load_json(path: Path, default: dict[str, Any] | None = None) -> dict[str, Any]:
    if not path.is_file():
        return {} if default is None else dict(default)
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _run_capture(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(ROOT),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=check,
    )


def _run_stream(cmd: list[str], log_path: Path, *, env: dict[str, str] | None = None) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        line = f"[{_now()}] $ {' '.join(shlex.quote(part) for part in cmd)}\n"
        print(line, end="", flush=True)
        log.write(line)
        log.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for output in proc.stdout:
            print(output, end="", flush=True)
            log.write(output)
        return proc.wait()


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _latest_grid_report(report_prefix: str) -> Path | None:
    report_dir = ROOT / "test_reports"
    matches = sorted(
        report_dir.glob(f"{report_prefix}_*.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return matches[0] if matches else None


def _assert_grid_report_success(report_prefix: str) -> Path:
    report_path = _latest_grid_report(report_prefix)
    if report_path is None:
        raise RuntimeError(f"eval completed but no JSON report was written for prefix {report_prefix}")
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"eval report is unreadable: {report_path}: {exc!r}") from exc

    combinations = report.get("combinations")
    if not isinstance(combinations, list) or not combinations:
        raise RuntimeError(f"eval report has no combinations: {report_path}")
    failed = [combo for combo in combinations if str(combo.get("status", "")).lower() == "failed"]
    if failed:
        errors = [str(combo.get("error", "")).strip() for combo in failed if str(combo.get("error", "")).strip()]
        detail = f": {'; '.join(errors[:2])}" if errors else ""
        raise RuntimeError(f"eval report marked {len(failed)} combination(s) failed in {report_path}{detail}")

    scores = [combo.get("score") for combo in combinations if isinstance(combo.get("score"), dict)]
    if not scores:
        raise RuntimeError(f"eval report has no score objects: {report_path}")
    attempted = max(int(score.get("attempted_tasks") or 0) for score in scores)
    test_cases = max(int(score.get("num_test_cases") or 0) for score in scores)
    total = max(int(score.get("total_tasks") or 0) for score in scores)
    if total > 0 and attempted == 0 and test_cases == 0:
        raise RuntimeError(f"eval produced zero model outputs in {report_path}")
    return report_path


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


def _ssh_capture(state: dict[str, Any], command: str) -> str:
    result = _run_capture([*_ssh_base(state), command])
    return result.stdout


def _rsync_from(state: dict[str, Any], remote: str, local: Path, log_path: Path) -> int:
    local.mkdir(parents=True, exist_ok=True)
    source = f"{state.get('ssh_user', 'ubuntu')}@{state['ip']}:{remote.rstrip('/')}/"
    cmd = [
        "rsync",
        "-a",
        "--partial",
        "--inplace",
        "--append-verify",
        "--info=progress2",
        "-e",
        " ".join(
            shlex.quote(part)
            for part in [
                "ssh",
                "-i",
                str(Path(state["ssh_private_key"]).expanduser()),
                "-o",
                "StrictHostKeyChecking=accept-new",
                "-o",
                "ServerAliveInterval=30",
                "-o",
                "ServerAliveCountMax=6",
            ]
        ),
        source,
        str(local) + "/",
    ]
    return _run_stream(cmd, log_path)


def _remote_default(args: argparse.Namespace, state: dict[str, Any], suffix: str) -> str:
    remote_base = args.remote_base or state["remote_base"]
    return f"{remote_base.rstrip('/')}/{suffix.lstrip('/')}"


def _candidate_paths(args: argparse.Namespace, state: dict[str, Any]) -> list[dict[str, Any]]:
    remote_base = args.remote_base or state["remote_base"]
    command = (
        "find "
        + shlex.quote(f"{remote_base}/runs")
        + " -path '*/checkpoints/step_*/policy/weights/iter_*' -type d 2>/dev/null | sort"
    )
    output = _ssh_capture(state, command)
    candidates: list[dict[str, Any]] = []
    for line in output.splitlines():
        path = line.strip()
        match = CHECKPOINT_RE.search(path)
        if not match:
            continue
        run_name = match.group("run")
        step = int(match.group("step"))
        if args.remote_run_glob and not any(fnmatch.fnmatch(run_name, pat) for pat in args.remote_run_glob):
            continue
        if step < args.min_step:
            continue
        if args.step_interval > 0 and (step - args.step_offset) % args.step_interval != 0:
            continue
        candidates.append(
            {
                "remote_path": path,
                "run_name": run_name,
                "run_slug": _safe_slug(run_name),
                "step": step,
                "iter_name": match.group("iter"),
            }
        )
    candidates.sort(key=lambda item: (int(item["step"]), str(item["run_name"])))
    return candidates


def _remote_checkpoint_ready(args: argparse.Namespace, state: dict[str, Any], remote_path: str) -> tuple[bool, str]:
    command = f"""
set -euo pipefail
path={shlex.quote(remote_path)}
if [[ ! -f "$path/.metadata" || ! -f "$path/__0_0.distcp" ]]; then
  echo missing_files
  exit 0
fi
latest="$(find "$path" -maxdepth 1 -type f -printf '%T@\\n' | sort -nr | head -n 1)"
now="$(date +%s)"
latest_int="${{latest%%.*}}"
age=$(( now - latest_int ))
if (( age < {int(args.min_remote_age_seconds)} )); then
  echo "too_new:$age"
  exit 0
fi
echo ready
"""
    output = _ssh_capture(state, command).strip()
    return output == "ready", output


def _hf_checkpoint_complete(path: Path) -> bool:
    if not (path / "config.json").is_file():
        return False
    if (path / "model.safetensors").is_file():
        return True
    index = path / "model.safetensors.index.json"
    if not index.is_file():
        return False
    try:
        data = json.loads(index.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    shards = set(data.get("weight_map", {}).values())
    return bool(shards) and all((path / shard).is_file() for shard in shards)


def _remote_hf_checkpoint_complete(state: dict[str, Any], remote_dir: str) -> bool:
    command = f"""
set -euo pipefail
path={shlex.quote(remote_dir)}
if [[ ! -f "$path/config.json" ]]; then
  echo no
  exit 0
fi
if [[ -f "$path/model.safetensors" ]]; then
  echo yes
  exit 0
fi
if [[ ! -f "$path/model.safetensors.index.json" ]]; then
  echo no
  exit 0
fi
python3 - "$path" <<'PY'
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
try:
    data = json.loads((path / "model.safetensors.index.json").read_text())
except Exception:
    print("no")
    raise SystemExit
shards = set(data.get("weight_map", {{}}).values())
print("yes" if shards and all((path / shard).is_file() for shard in shards) else "no")
PY
"""
    return _ssh_capture(state, command).strip().splitlines()[-1:] == ["yes"]


def _raw_checkpoint_complete(path: Path) -> bool:
    return (path / ".metadata").is_file() and (path / "__0_0.distcp").is_file()


def _gpu_memory_used_mib() -> list[int]:
    try:
        result = _run_capture(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            check=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []
    values = []
    for line in result.stdout.splitlines():
        text = line.strip()
        if text:
            values.append(int(text))
    return values


def _wait_for_gpu(args: argparse.Namespace) -> None:
    if args.eval_hold_file:
        hold_file = Path(args.eval_hold_file)
        while hold_file.exists():
            print(f"[{_now()}] Eval hold file exists ({hold_file}); waiting before eval.", flush=True)
            time.sleep(args.gpu_poll_seconds)
    if args.skip_gpu_wait:
        return
    while True:
        used = _gpu_memory_used_mib()
        if not used or max(used) <= args.max_gpu_used_mib:
            return
        print(
            f"[{_now()}] GPUs busy; max memory used={max(used)} MiB "
            f"(threshold={args.max_gpu_used_mib}). Waiting before eval.",
            flush=True,
        )
        time.sleep(args.gpu_poll_seconds)


def _default_python() -> str:
    venv_python = ROOT / ".venv" / "bin" / "python"
    if venv_python.is_file():
        return str(venv_python)
    return sys.executable


def _download_checkpoint(
    args: argparse.Namespace,
    state: dict[str, Any],
    candidate: dict[str, Any],
    raw_dir: Path,
    log_path: Path,
) -> None:
    if _raw_checkpoint_complete(raw_dir):
        print(f"[{_now()}] Raw checkpoint already present: {raw_dir}", flush=True)
        return
    print(f"[{_now()}] Downloading {candidate['remote_path']} -> {raw_dir}", flush=True)
    status = _rsync_from(state, str(candidate["remote_path"]), raw_dir, log_path)
    if status != 0:
        raise RuntimeError(f"rsync failed with status {status}")
    if not _raw_checkpoint_complete(raw_dir):
        raise FileNotFoundError(f"Downloaded checkpoint is incomplete: {raw_dir}")


def _convert_checkpoint(args: argparse.Namespace, raw_dir: Path, hf_dir: Path, log_path: Path) -> None:
    if _hf_checkpoint_complete(hf_dir):
        print(f"[{_now()}] HF checkpoint already present: {hf_dir}", flush=True)
        return
    cmd = [
        args.python,
        str(args.converter),
        "--weights-dir",
        str(raw_dir),
        "--base-model",
        str(args.base_model),
        "--output-dir",
        str(hf_dir),
        "--overwrite",
    ]
    status = _run_stream(cmd, log_path)
    if status != 0:
        raise RuntimeError(f"conversion failed with status {status}")
    if not _hf_checkpoint_complete(hf_dir):
        raise FileNotFoundError(f"Converted checkpoint is incomplete: {hf_dir}")


def _remote_convert_checkpoint(
    args: argparse.Namespace,
    state: dict[str, Any],
    candidate: dict[str, Any],
    remote_hf_dir: str,
    log_path: Path,
) -> None:
    if _remote_hf_checkpoint_complete(state, remote_hf_dir):
        print(f"[{_now()}] Remote HF checkpoint already present: {remote_hf_dir}", flush=True)
        return
    remote_base_model = args.remote_base_model or _remote_default(args, state, "models/qwen3_4b_grids15_sft139")
    remote_converter = args.remote_converter or _remote_default(
        args,
        state,
        "datarepo/scripts/convert_nemo_qwen3_dcp_to_hf.py",
    )
    remote_python = args.remote_python or _remote_default(args, state, "NeMo-RL/.venv/bin/python")
    command = f"""
set -euo pipefail
weights={shlex.quote(str(candidate["remote_path"]))}
out={shlex.quote(remote_hf_dir)}
base_model={shlex.quote(remote_base_model)}
converter={shlex.quote(remote_converter)}
py={shlex.quote(remote_python)}
if [[ ! -x "$py" ]]; then
  py=python3
fi
rm -rf "$out.tmp"
mkdir -p "$(dirname "$out")"
"$py" "$converter" --weights-dir "$weights" --base-model "$base_model" --output-dir "$out.tmp" --overwrite
rm -rf "$out"
mv "$out.tmp" "$out"
du -sh "$out"
"""
    cmd = [*_ssh_base(state), command]
    status = _run_stream(cmd, log_path)
    if status != 0:
        raise RuntimeError(f"remote conversion failed with status {status}")
    if not _remote_hf_checkpoint_complete(state, remote_hf_dir):
        raise FileNotFoundError(f"Remote converted checkpoint is incomplete: {remote_hf_dir}")


def _download_hf_checkpoint(
    args: argparse.Namespace,
    state: dict[str, Any],
    remote_hf_dir: str,
    hf_dir: Path,
    log_path: Path,
) -> None:
    if _hf_checkpoint_complete(hf_dir):
        print(f"[{_now()}] Local HF checkpoint already present: {hf_dir}", flush=True)
        return
    status = _rsync_from(state, remote_hf_dir, hf_dir, log_path)
    if status != 0:
        raise RuntimeError(f"HF rsync failed with status {status}")
    if not _hf_checkpoint_complete(hf_dir):
        raise FileNotFoundError(f"Downloaded HF checkpoint is incomplete: {hf_dir}")


def _eval_checkpoint(args: argparse.Namespace, candidate: dict[str, Any], hf_dir: Path, run_root: Path) -> Path:
    _wait_for_gpu(args)
    report_prefix = f"nvarc_qwen4b_{candidate['run_slug']}_step{candidate['step']}_arc15_hard11_{_stamp()}"
    log_path = run_root / "eval.log"
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": f"{ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":"),
            "PYTHONUNBUFFERED": "1",
            "PYTORCH_CUDA_ALLOC_CONF": env.get(
                "PYTORCH_CUDA_ALLOC_CONF",
                "expandable_segments:True,roundup_power2_divisions:[32:256,64:128,256:64,>:32]",
            ),
            "ARC_SKIP_GIT_CHANGES_ARCHIVE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HOME": env.get("HF_HOME", "/media/jcole75/8T/hf_cache"),
            "HF_DATASETS_CACHE": env.get("HF_DATASETS_CACHE", "/media/jcole75/8T/hf_datasets_cache"),
            "DATA_PATH": str(args.challenges),
            "ARC_DATA_PATH": str(args.challenges),
            "SOLUTIONS_PATH": str(args.solutions),
            "NVARC_DATA_PATH": str(args.challenges),
            "TEST_MODE": "true",
            "TEST_MODE_NUM_TASKS": "11",
            "TEST_MODE_TASK_IDS": "",
            "TEST_MODE_SAMPLE_SEED": "42",
            "TEST_MODE_TTT_ITEMS": str(args.qwen_ttt_items),
            "TEST_MODE_INFERENCE_ITEMS": str(args.qwen_inference_items),
            "MODEL_CONFIG_MODULES": "nvarc_qwen3_4b",
            "MODEL_PATHS": str(hf_dir),
            "NVARC_MODEL_PATH": str(hf_dir),
            "ARC_LOG_DIR": str(run_root / "logs"),
            "ARC_TRAINING_LOG_DIR": str(run_root / "training_logs"),
            "RELOAD_PATH": str(run_root / "reload"),
            "PRESERVE_FINETUNED_MODEL": "false",
            "NVARC_MAX_SEQ_LENGTH": str(args.qwen_max_seq_length),
            "NVARC_MAX_GENERATION_LENGTH": str(args.qwen_max_generation_length),
            "NVARC_TRAIN_AUGS": str(args.qwen_train_augs),
            "NVARC_EVAL_AUGS": str(args.qwen_eval_augs),
            "RESCORE_AUG_PERMUTE_N": str(args.qwen_rescore_aug_permute_n),
            "RESCORE_CANDIDATE_LIMIT": str(args.qwen_rescore_candidate_limit),
            "NVARC_NOTEBOOK_RERANK_AUG_LIMIT": str(args.qwen_rerank_aug_limit),
            "RESCORE_AUG_EXACT_COUNT": args.qwen_rescore_aug_exact_count,
            "NVARC_TRAIN_NUM_PROCESSES": str(args.qwen_num_processes),
            "NVARC_NOTEBOOK_NUM_PROCESSES": str(args.qwen_num_processes),
            "NVARC_NUM_PROCS": str(args.qwen_num_processes),
            "NVARC_NOTEBOOK_USE_STARTER_SUBPROCESS": "1",
            "NVARC_TRAIN_BATCH_SIZE": str(args.qwen_train_batch_size),
            "NVARC_GRADIENT_ACCUMULATION_STEPS": str(args.qwen_grad_acc),
            "NVARC_EVAL_BATCH_SIZE": str(args.qwen_eval_batch_size),
            "NVARC_NOTEBOOK_DFS_BATCH_SIZE": str(args.qwen_dfs_batch_size),
            "NVARC_LORA_R": str(args.qwen_lora_r),
            "NVARC_LORA_ALPHA": str(args.qwen_lora_alpha),
            "NVARC_LEARNING_RATE": str(args.qwen_learning_rate),
            "NVARC_OPTIM": args.qwen_optim,
            "NVARC_LOAD_IN_4BIT": str(int(args.qwen_load_in_4bit)),
            "NVARC_INFERENCE_LOAD_IN_4BIT": str(int(args.qwen_inference_load_in_4bit)),
            "NVARC_INFERENCE_TORCH_DTYPE": args.qwen_inference_torch_dtype,
            "NVARC_LEFT_TRUNCATION": str(args.qwen_left_truncation).lower(),
            "NVARC_MAX_SUPPORT_PAIRS": args.qwen_max_support_pairs,
            "NVARC_MAX_TTT_SUPPORT_PAIRS": args.qwen_max_ttt_support_pairs,
            "NVARC_MAX_INFERENCE_SUPPORT_PAIRS": args.qwen_max_inference_support_pairs,
            "NVARC_USE_MIXED_PRECISION": str(int(args.qwen_use_mixed_precision)),
            "NVARC_ENABLE_EMBED_LORA": str(args.qwen_enable_embed_lora).lower(),
            "NVARC_TRAINABLE_FP32": str(int(args.qwen_trainable_fp32)),
            "NVARC_USE_GRADIENT_CHECKPOINTING": str(int(args.qwen_use_gradient_checkpointing)),
            "NVARC_ATTN_IMPLEMENTATION": args.qwen_attn_implementation,
            "NVARC_MAX_TTT_PROMPT_TOKENS": args.qwen_max_ttt_prompt_tokens,
            "NVARC_MAX_INFERENCE_PROMPT_TOKENS": args.qwen_max_inference_prompt_tokens,
        }
    )
    if args.cuda_visible_devices:
        env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices

    cmd = [
        args.python,
        "scripts/nvarc_qwen_grid_search.py",
        "--num-tasks",
        "11",
        "--ttt-items",
        str(args.qwen_ttt_items),
        "--inference-items",
        str(args.qwen_inference_items),
        "--train-augs",
        str(args.qwen_train_augs),
        "--eval-augs",
        str(args.qwen_eval_augs),
        "--rerank-candidates",
        str(args.qwen_rerank_candidates),
        "--group-sizes",
        args.qwen_group_sizes,
        "--internal-aug-modes",
        args.qwen_internal_aug_modes,
        "--max-seq-length",
        str(args.qwen_max_seq_length),
        "--max-combinations",
        "1",
        "--report-prefix",
        report_prefix,
        "--title",
        f"NVARC Qwen4B {candidate['run_slug']} step{candidate['step']} ARC 1.5 hard11",
        "--run-title",
        f"nvarc_qwen4b_{candidate['run_slug']}_step{candidate['step']}_hard11_combo{{combo_id}}",
    ]
    status = _run_stream(cmd, log_path, env=env)
    if status != 0:
        raise RuntimeError(f"eval failed with status {status}")
    report_path = _assert_grid_report_success(report_prefix)
    print(f"[{_now()}] Eval report validated: {report_path}", flush=True)
    return log_path


def _process_candidate(args: argparse.Namespace, state: dict[str, Any], watch_state: dict[str, Any], candidate: dict[str, Any]) -> None:
    key = f"{candidate['run_name']}:step_{candidate['step']}"
    processed = watch_state.setdefault("processed", {})
    if key in processed and processed[key].get("status") == "evaluated" and not args.retry_evaluated:
        return
    if key in processed and processed[key].get("status", "").startswith("failed") and not args.retry_failed:
        return

    ready, reason = _remote_checkpoint_ready(args, state, str(candidate["remote_path"]))
    if not ready:
        print(f"[{_now()}] Skipping {key}: remote checkpoint not ready ({reason})", flush=True)
        return

    label = f"{candidate['run_slug']}_step{candidate['step']}"
    raw_dir = args.raw_root / label / "policy" / "weights" / str(candidate["iter_name"])
    hf_dir = args.model_root / f"qwen3_4b_nemo_{label}_hf"
    remote_hf_dir = _remote_default(args, state, f"hf_exports/qwen3_4b_nemo_{label}_hf")
    run_root = args.run_base / f"nvarc_qwen4b_{label}_arc15_hard11_{_stamp()}"
    run_root.mkdir(parents=True, exist_ok=True)
    log_path = run_root / "watch.log"

    record = {
        "run_name": candidate["run_name"],
        "step": candidate["step"],
        "remote_path": candidate["remote_path"],
        "raw_dir": str(raw_dir),
        "hf_dir": str(hf_dir),
        "remote_hf_dir": remote_hf_dir,
        "run_root": str(run_root),
        "updated_at": _now(),
        "status": "started",
    }
    processed[key] = record
    _save_json(args.watch_state, watch_state)

    try:
        if args.remote_convert:
            _remote_convert_checkpoint(args, state, candidate, remote_hf_dir, log_path)
            record["status"] = "remote_converted"
            record["updated_at"] = _now()
            _save_json(args.watch_state, watch_state)

            _download_hf_checkpoint(args, state, remote_hf_dir, hf_dir, log_path)
            record["status"] = "downloaded_hf"
            record["updated_at"] = _now()
            _save_json(args.watch_state, watch_state)
        else:
            _download_checkpoint(args, state, candidate, raw_dir, log_path)
            record["status"] = "downloaded"
            record["updated_at"] = _now()
            _save_json(args.watch_state, watch_state)

            _convert_checkpoint(args, raw_dir, hf_dir, log_path)
            record["status"] = "converted"
            record["updated_at"] = _now()
            _save_json(args.watch_state, watch_state)

            if args.delete_local_dcp:
                import shutil

                shutil.rmtree(raw_dir.parents[2], ignore_errors=True)
                record["raw_deleted"] = True
                _save_json(args.watch_state, watch_state)

        if args.skip_eval:
            record["status"] = "converted_eval_skipped"
            record["updated_at"] = _now()
            _save_json(args.watch_state, watch_state)
            return

        eval_log = _eval_checkpoint(args, candidate, hf_dir, run_root)
        record["status"] = "evaluated"
        record["eval_log"] = str(eval_log)
        record["updated_at"] = _now()
        _save_json(args.watch_state, watch_state)
    except Exception as exc:
        record["status"] = f"failed_{record.get('status', 'unknown')}"
        record["error"] = repr(exc)
        record["updated_at"] = _now()
        _save_json(args.watch_state, watch_state)
        raise


def _loop(args: argparse.Namespace) -> None:
    state = _load_json(args.state)
    watch_state = _load_json(args.watch_state, {"processed": {}})
    args.raw_root.mkdir(parents=True, exist_ok=True)
    args.model_root.mkdir(parents=True, exist_ok=True)
    args.run_base.mkdir(parents=True, exist_ok=True)

    while True:
        try:
            candidates = _candidate_paths(args, state)
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"[{_now()}] Remote checkpoint scan failed: {exc!r}", flush=True)
            if args.stop_on_error or args.once:
                raise
            print(f"[{_now()}] Retrying remote checkpoint scan in {args.poll_seconds}s.", flush=True)
            time.sleep(args.poll_seconds)
            continue
        if args.newest_first:
            candidates.reverse()
        print(f"[{_now()}] Found {len(candidates)} eligible remote checkpoint(s).", flush=True)
        if args.dry_run:
            for candidate in candidates:
                print(
                    f"  step={candidate['step']} run={candidate['run_name']} path={candidate['remote_path']}",
                    flush=True,
                )
            return
        processed_this_cycle = 0
        for candidate in candidates:
            try:
                before = json.dumps(watch_state.get("processed", {}), sort_keys=True)
                _process_candidate(args, state, watch_state, candidate)
                after = json.dumps(watch_state.get("processed", {}), sort_keys=True)
                if before != after:
                    processed_this_cycle += 1
            except Exception as exc:
                print(f"[{_now()}] ERROR processing {candidate}: {exc!r}", flush=True)
                if args.stop_on_error:
                    raise
            if processed_this_cycle >= args.max_per_cycle:
                break
        if args.once:
            return
        time.sleep(args.poll_seconds)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--watch-state", type=Path, default=DEFAULT_WATCH_STATE)
    parser.add_argument("--remote-base", default="")
    parser.add_argument(
        "--remote-run-glob",
        action="append",
        default=[],
        help="Remote run-name glob. Repeatable. Empty means all runs.",
    )
    parser.add_argument("--min-step", type=int, default=0)
    parser.add_argument("--step-interval", type=int, default=2000)
    parser.add_argument("--step-offset", type=int, default=0)
    parser.add_argument("--min-remote-age-seconds", type=int, default=300)
    parser.add_argument("--poll-seconds", type=int, default=600)
    parser.add_argument("--max-per-cycle", type=int, default=1)
    parser.add_argument("--newest-first", action="store_true", help="Evaluate the newest eligible checkpoint before backfilling.")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--retry-evaluated", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-gpu-wait", action="store_true")
    parser.add_argument("--eval-hold-file", default="")
    parser.add_argument("--max-gpu-used-mib", type=int, default=2048)
    parser.add_argument("--gpu-poll-seconds", type=int, default=120)
    parser.add_argument("--delete-local-dcp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--remote-convert", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--remote-base-model", default="")
    parser.add_argument("--remote-converter", default="")
    parser.add_argument("--remote-python", default="")
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--run-base", type=Path, default=DEFAULT_RUN_BASE)
    parser.add_argument("--base-model", type=Path, default=DEFAULT_BASE_QWEN)
    parser.add_argument("--converter", type=Path, default=DEFAULT_CONVERTER)
    parser.add_argument("--python", default=_default_python())
    parser.add_argument("--challenges", type=Path, default=DEFAULT_CHALLENGES)
    parser.add_argument("--solutions", type=Path, default=DEFAULT_SOLUTIONS)
    parser.add_argument("--cuda-visible-devices", default=os.getenv("CUDA_VISIBLE_DEVICES", "0"))

    parser.add_argument("--qwen-num-processes", type=int, default=int(os.getenv("QWEN_NOTEBOOK_NUM_PROCESSES", "1")))
    parser.add_argument("--qwen-ttt-items", type=int, default=int(os.getenv("QWEN_TTT_ITEMS", "200")))
    parser.add_argument("--qwen-inference-items", type=int, default=int(os.getenv("QWEN_INFERENCE_ITEMS", "200")))
    parser.add_argument("--qwen-train-augs", type=int, default=int(os.getenv("QWEN_TRAIN_AUGS", "16")))
    parser.add_argument("--qwen-eval-augs", type=int, default=int(os.getenv("QWEN_EVAL_AUGS", "2")))
    parser.add_argument("--qwen-rerank-candidates", type=int, default=int(os.getenv("QWEN_RERANK_CANDIDATES", "4")))
    parser.add_argument("--qwen-group-sizes", default=os.getenv("QWEN_GROUP_SIZES", "all"))
    parser.add_argument("--qwen-internal-aug-modes", default=os.getenv("QWEN_INTERNAL_AUG_MODES", "nvarc"))
    parser.add_argument("--qwen-max-seq-length", type=int, default=int(os.getenv("QWEN_MAX_SEQ_LENGTH", "8192")))
    parser.add_argument(
        "--qwen-max-generation-length",
        type=int,
        default=int(os.getenv("QWEN_MAX_GENERATION_LENGTH", "931")),
    )
    parser.add_argument(
        "--qwen-rescore-aug-permute-n",
        type=int,
        default=int(os.getenv("QWEN_RESCORE_AUG_PERMUTE_N", "1")),
    )
    parser.add_argument(
        "--qwen-rescore-candidate-limit",
        type=int,
        default=int(os.getenv("QWEN_RESCORE_CANDIDATE_LIMIT", "32")),
    )
    parser.add_argument("--qwen-rerank-aug-limit", type=int, default=int(os.getenv("QWEN_RERANK_AUG_LIMIT", "1")))
    parser.add_argument("--qwen-rescore-aug-exact-count", default=os.getenv("QWEN_RESCORE_AUG_EXACT_COUNT", "none"))
    parser.add_argument("--qwen-train-batch-size", type=int, default=int(os.getenv("QWEN_TRAIN_BATCH_SIZE", "1")))
    parser.add_argument("--qwen-grad-acc", type=int, default=int(os.getenv("QWEN_GRAD_ACC", "1")))
    parser.add_argument("--qwen-eval-batch-size", type=int, default=int(os.getenv("QWEN_EVAL_BATCH_SIZE", "4")))
    parser.add_argument("--qwen-dfs-batch-size", type=int, default=int(os.getenv("QWEN_DFS_BATCH_SIZE", "4")))
    parser.add_argument("--qwen-lora-r", type=int, default=int(os.getenv("QWEN_LORA_R", "256")))
    parser.add_argument("--qwen-lora-alpha", type=int, default=int(os.getenv("QWEN_LORA_ALPHA", "32")))
    parser.add_argument("--qwen-learning-rate", default=os.getenv("QWEN_LEARNING_RATE", "5e-5"))
    parser.add_argument("--qwen-optim", default=os.getenv("QWEN_OPTIM", "adamw_torch_fused"))
    parser.add_argument("--qwen-load-in-4bit", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--qwen-inference-load-in-4bit", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--qwen-inference-torch-dtype", default=os.getenv("QWEN_INFERENCE_TORCH_DTYPE", "bfloat16"))
    parser.add_argument("--qwen-left-truncation", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--qwen-max-support-pairs", default=os.getenv("QWEN_MAX_SUPPORT_PAIRS", ""))
    parser.add_argument("--qwen-max-ttt-support-pairs", default=os.getenv("QWEN_MAX_TTT_SUPPORT_PAIRS", ""))
    parser.add_argument(
        "--qwen-max-inference-support-pairs",
        default=os.getenv("QWEN_MAX_INFERENCE_SUPPORT_PAIRS", "1"),
    )
    parser.add_argument("--qwen-use-mixed-precision", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--qwen-enable-embed-lora", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--qwen-trainable-fp32", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--qwen-use-gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("QWEN_USE_GRADIENT_CHECKPOINTING", True),
    )
    parser.add_argument("--qwen-attn-implementation", default=os.getenv("QWEN_ATTN_IMPLEMENTATION", "sdpa"))
    parser.add_argument("--qwen-max-ttt-prompt-tokens", default=os.getenv("QWEN_MAX_TTT_PROMPT_TOKENS", ""))
    parser.add_argument(
        "--qwen-max-inference-prompt-tokens",
        default=os.getenv("QWEN_MAX_INFERENCE_PROMPT_TOKENS", ""),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    _loop(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
