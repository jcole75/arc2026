#!/usr/bin/env python3
"""Watch the T5Gemma longmix GH200 and eval new local checkpoints between Qwen evals."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import signal
import shlex
import subprocess
import sys
import time
from datetime import datetime
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATE = ROOT / "work" / "lambda" / "lambda_t5gemma_9b2b_ul2_gh200.json"
DEFAULT_WATCH_STATE = ROOT / "work" / "lambda" / "t5gemma2_longmix_arc2_watch_state.json"
DEFAULT_REMOTE_BASE = "/lambda/nfs/east-3/arc2026-t5gemma-longmix"
DEFAULT_RUN_ID = "t5gemma2_1b_longmix_2048_from_3072chunk13_20260624"
DEFAULT_LOCAL_MODEL_ROOT = (
    Path("/media/jcole75/8T/arc2026-models/pretrained")
    / DEFAULT_RUN_ID
)
DEFAULT_RUN_BASE = Path("/media/jcole75/8T/arc2026-runs")
DEFAULT_HOLD_FILE = DEFAULT_RUN_BASE / "holds" / "nvarc_qwen_hard11_eval.hold"
REPORT_RE = re.compile(r"t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step(\d+)_.*\.json$")
CHUNK_RE = re.compile(r"^chunk_(\d+)$")
_ACTIVE_HOLD: tuple[Path, str] | None = None


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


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
    return _run_capture([*_ssh_base(state), command]).stdout


def _remote_model_root(args: argparse.Namespace) -> str:
    return f"{args.remote_base.rstrip('/')}/models/pretrained/{args.run_id}"


def _local_chunk_complete(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "adapter_config.json").is_file()
        and (path / "adapter_model.safetensors").is_file()
        and (path / "tokenizer.json").is_file()
        and (path / "tokenizer_config.json").is_file()
        and (path / "adapter_model.safetensors").stat().st_size > 1024 * 1024
    )


def _gpu_memory_used_mib() -> list[int]:
    try:
        result = _run_capture(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return []
    values: list[int] = []
    for line in result.stdout.splitlines():
        text = line.strip()
        if text:
            values.append(int(text))
    return values


def _wait_for_gpu(args: argparse.Namespace) -> None:
    while True:
        used = _gpu_memory_used_mib()
        if not used or max(used) <= args.max_gpu_used_mib:
            return
        print(
            f"[{_now()}] GPUs busy; max memory used={max(used)} MiB "
            f"(threshold={args.max_gpu_used_mib}). Waiting.",
            flush=True,
        )
        time.sleep(args.gpu_poll_seconds)


def _create_hold_file(args: argparse.Namespace, chunk_name: str) -> str:
    global _ACTIVE_HOLD
    token = f"watch_t5gemma2_longmix:{chunk_name}:{_stamp()}:{os.getpid()}"
    args.eval_hold_file.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(
        [
            "Held for T5Gemma eval between NVARC Qwen evals.",
            f"token={token}",
            f"chunk={chunk_name}",
            f"created={datetime.now().isoformat()}",
            "",
        ]
    )
    while True:
        try:
            descriptor = os.open(
                args.eval_hold_file,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o664,
            )
        except FileExistsError:
            print(
                f"[{_now()}] Existing eval hold; waiting before {chunk_name}: "
                f"{args.eval_hold_file}",
                flush=True,
            )
            time.sleep(args.gpu_poll_seconds)
            continue
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(payload)
        break
    print(f"[{_now()}] Hold file active for {chunk_name}: {args.eval_hold_file}", flush=True)
    _ACTIVE_HOLD = (args.eval_hold_file, token)
    return token


def _remove_hold_file(args: argparse.Namespace, token: str) -> None:
    global _ACTIVE_HOLD
    path = args.eval_hold_file
    if not path.is_file():
        return
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return
    if token in text:
        path.unlink(missing_ok=True)
        print(f"[{_now()}] Removed hold file: {path}", flush=True)
    if _ACTIVE_HOLD == (path, token):
        _ACTIVE_HOLD = None


def _cleanup_active_hold() -> None:
    global _ACTIVE_HOLD
    active = _ACTIVE_HOLD
    if active is None:
        return
    path, token = active
    if path.is_file():
        try:
            if token in path.read_text(encoding="utf-8"):
                path.unlink(missing_ok=True)
                print(f"[{_now()}] Removed hold file after signal: {path}", flush=True)
        except OSError:
            pass
    _ACTIVE_HOLD = None


def _install_signal_handlers() -> None:
    def _handle(signum: int, _frame: object) -> None:
        _cleanup_active_hold()
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, _handle)
    signal.signal(signal.SIGHUP, _handle)


def _remote_chunks(args: argparse.Namespace, state: dict[str, Any]) -> list[dict[str, Any]]:
    root = _remote_model_root(args)
    command = f"""
set -euo pipefail
root={shlex.quote(root)}
if [[ ! -d "$root" ]]; then
  exit 0
fi
now="$(date +%s)"
for d in "$root"/chunk_*; do
  [[ -d "$d" ]] || continue
  [[ -f "$d/adapter_model.safetensors" ]] || continue
  base="$(basename "$d")"
  mtime="$(stat -c '%Y' "$d/adapter_model.safetensors")"
  size="$(stat -c '%s' "$d/adapter_model.safetensors")"
  age=$(( now - mtime ))
  printf '%s\t%s\t%s\t%s\t%s\n' "$base" "$mtime" "$age" "$size" "$d"
done
"""
    output = _ssh_capture(state, command)
    chunks: list[dict[str, Any]] = []
    for line in output.splitlines():
        parts = line.split("\t", 4)
        if len(parts) != 5:
            continue
        name, mtime, age, size, path = parts
        match = CHUNK_RE.match(name)
        if not match:
            continue
        chunks.append(
            {
                "chunk_index": int(match.group(1)),
                "chunk_name": name,
                "mtime": int(mtime),
                "age": int(age),
                "size": int(size),
                "remote_path": path,
            }
        )
    chunks.sort(key=lambda item: int(item["chunk_index"]))
    return chunks


def _successful_report_chunks() -> set[int]:
    chunks: set[int] = set()
    for report_path in (ROOT / "test_reports").glob("t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step*.json"):
        match = REPORT_RE.match(report_path.name)
        if not match:
            continue
        try:
            step = int(match.group(1))
        except ValueError:
            continue
        if step % 12500 != 0:
            continue
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        combinations = report.get("combinations")
        if not isinstance(combinations, list) or not combinations:
            continue
        if any(str(row.get("status", "")).lower() == "success" for row in combinations if isinstance(row, dict)):
            chunks.add(step // 12500)
    return chunks


def _latest_report_for_chunk(chunk_index: int, start_time: float) -> Path | None:
    step = chunk_index * 12500
    candidates = [
        path
        for path in (ROOT / "test_reports").glob(f"t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step{step:07d}_*.json")
        if path.stat().st_mtime >= start_time - 1.0
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _validate_report(path: Path) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    combinations = report.get("combinations")
    if not isinstance(combinations, list) or not combinations:
        raise RuntimeError(f"report has no combinations: {path}")
    successful = [
        row for row in combinations
        if isinstance(row, dict) and str(row.get("status", "")).lower() == "success" and isinstance(row.get("score"), dict)
    ]
    if not successful:
        raise RuntimeError(f"report has no successful scored combinations: {path}")
    return max(
        successful,
        key=lambda row: (
            float(row["score"].get("top2_score") or 0.0),
            float(row["score"].get("top1_score") or 0.0),
            float(row["score"].get("pixel_acc_top2") or 0.0),
        ),
    )


def _download_chunk(args: argparse.Namespace, state: dict[str, Any], candidate: dict[str, Any], log_path: Path) -> Path:
    local_dir = args.local_model_root / str(candidate["chunk_name"])
    if _local_chunk_complete(local_dir):
        print(f"[{_now()}] Local chunk already present: {local_dir}", flush=True)
        return local_dir
    local_dir.mkdir(parents=True, exist_ok=True)
    source = f"{state.get('ssh_user', 'ubuntu')}@{state['ip']}:{str(candidate['remote_path']).rstrip('/')}/"
    cmd = [
        "rsync",
        "-a",
        "--partial",
        "--inplace",
        "--info=progress2",
        "--exclude",
        "checkpoint-*",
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
        str(local_dir) + "/",
    ]
    status = _run_stream(cmd, log_path)
    if status != 0:
        raise RuntimeError(f"rsync failed with status {status}")
    if not _local_chunk_complete(local_dir):
        raise RuntimeError(f"downloaded chunk is incomplete: {local_dir}")
    return local_dir


def _eval_chunk(args: argparse.Namespace, candidate: dict[str, Any], log_path: Path) -> dict[str, Any]:
    chunk_index = int(candidate["chunk_index"])
    stamp = f"chunk{chunk_index}_ttt{args.ttt_items}_airv{args.airv_items}_watch_{_stamp()}"
    env = os.environ.copy()
    env.update(
        {
            "MODEL_ROOT": str(args.local_model_root),
            "RUN_BASE": str(args.run_base),
            "ARC_SKIP_DOTENV": "1",
            "LONG_EVAL_TTT_ITEMS": str(args.ttt_items),
            "LONG_EVAL_AIRV_ITEMS": str(args.airv_items),
            "LONG_EVAL_TRAIN_BATCH_SIZE": str(args.train_batch_size),
            "LONG_EVAL_GRAD_ACC": str(args.grad_acc),
            "LONG_EVAL_BATCH_SIZE": str(args.eval_batch_size),
            "LONG_LOSS_EVAL_BATCH_SIZE": str(args.loss_eval_batch_size),
            "LONG_EVAL_MAX_INPUT_LENGTH": str(args.max_input_length),
            "LONG_EVAL_MAX_TARGET_LENGTH": str(args.max_target_length),
            "LONG_EVAL_MAX_GENERATION_LENGTH": str(args.max_generation_length),
            "LONG_EVAL_SUPPORT_PACK_POLICY": args.support_pack_policy,
            "LONG_EVAL_SUPPORT_PAIR_MODE": args.support_pair_mode,
            "LONG_EVAL_WANDB_GROUP": args.wandb_group,
            "WANDB_MODE": args.wandb_mode,
            "ARC_SAFE_UNIFORM_CROP": str(int(args.safe_uniform_crop)),
            "T5GEMMA2_1B_SAFE_UNIFORM_CROP": str(int(args.safe_uniform_crop)),
            "T5GEMMA2_1B_GIOTTO_SAFE_UNIFORM_CROP": str(int(args.safe_uniform_crop)),
            "ARC_FINAL_SCORING_VISUALS": str(int(args.final_scoring_visuals)),
            "ARC_INTERMEDIATE_SCORING_VISUALS": "0",
        }
    )
    start_time = time.time()
    cmd = ["bash", "scripts/run_t5gemma2_longmix_chunk_eval_once.sh", str(chunk_index), "none", stamp]
    status = _run_stream(cmd, log_path, env=env)
    if status != 0:
        raise RuntimeError(f"T5Gemma eval failed with status {status}")
    report_path = _latest_report_for_chunk(chunk_index, start_time)
    if report_path is None:
        raise RuntimeError(f"T5Gemma eval completed but no report was found for chunk {chunk_index}")
    row = _validate_report(report_path)
    return {"report_path": str(report_path), "score": row["score"], "duration_sec": row.get("duration_sec")}


def _next_candidate(args: argparse.Namespace, state: dict[str, Any], watch_state: dict[str, Any]) -> dict[str, Any] | None:
    remote = _remote_chunks(args, state)
    successful_reports = _successful_report_chunks()
    processed = watch_state.setdefault("processed", {})
    evaluated = {
        int(key)
        for key, value in processed.items()
        if isinstance(value, dict) and value.get("status") == "evaluated" and str(key).isdigit()
    }
    max_done = max(successful_reports | evaluated | {args.min_chunk - 1})
    candidates: list[dict[str, Any]] = []
    for item in remote:
        idx = int(item["chunk_index"])
        if idx <= max_done:
            continue
        if int(item["age"]) < args.min_remote_age_seconds:
            continue
        record = processed.get(str(idx), {})
        status = str(record.get("status", "")) if isinstance(record, dict) else ""
        if status == "evaluated":
            continue
        if status.startswith("failed") and not args.retry_failed:
            continue
        candidates.append(item)
    if not candidates:
        print(
            f"[{_now()}] No T5Gemma chunk ready. remote_latest="
            f"{remote[-1]['chunk_name'] if remote else 'none'} max_done=chunk_{max_done:04d}",
            flush=True,
        )
        return None
    return candidates[0]


def _process_candidate(args: argparse.Namespace, state: dict[str, Any], watch_state: dict[str, Any], candidate: dict[str, Any]) -> None:
    idx = int(candidate["chunk_index"])
    chunk_name = str(candidate["chunk_name"])
    run_root = args.run_base / "watchers" / "t5gemma2_longmix_arc2" / f"{chunk_name}_{_stamp()}"
    run_root.mkdir(parents=True, exist_ok=True)
    log_path = run_root / "watch.log"
    processed = watch_state.setdefault("processed", {})
    record = {
        "chunk_index": idx,
        "chunk_name": chunk_name,
        "remote_path": candidate["remote_path"],
        "run_root": str(run_root),
        "updated_at": _now(),
        "status": "started",
    }
    processed[str(idx)] = record
    _save_json(args.watch_state, watch_state)

    hold_token = _create_hold_file(args, chunk_name)
    try:
        _download_chunk(args, state, candidate, log_path)
        record["status"] = "downloaded"
        record["updated_at"] = _now()
        _save_json(args.watch_state, watch_state)

        _wait_for_gpu(args)
        eval_result = _eval_chunk(args, candidate, log_path)
        record.update(eval_result)
        record["status"] = "evaluated"
        record["updated_at"] = _now()
        _save_json(args.watch_state, watch_state)
        score = eval_result.get("score", {})
        print(
            f"[{_now()}] Evaluated {chunk_name}: "
            f"top2={score.get('top2_score')} pixel_top2={score.get('pixel_acc_top2')}",
            flush=True,
        )
    except Exception as exc:
        record["status"] = f"failed_{record.get('status', 'unknown')}"
        record["error"] = repr(exc)
        record["updated_at"] = _now()
        _save_json(args.watch_state, watch_state)
        raise
    finally:
        _remove_hold_file(args, hold_token)


def _loop(args: argparse.Namespace) -> None:
    state = _load_json(args.state)
    watch_state = _load_json(args.watch_state, {"processed": {}})
    args.local_model_root.mkdir(parents=True, exist_ok=True)
    args.run_base.mkdir(parents=True, exist_ok=True)
    while True:
        candidate = _next_candidate(args, state, watch_state)
        if candidate is not None:
            try:
                _process_candidate(args, state, watch_state, candidate)
            except Exception as exc:
                print(f"[{_now()}] ERROR processing {candidate}: {exc!r}", flush=True)
                if args.stop_on_error:
                    raise
            if args.once:
                return
            print(
                f"[{_now()}] Yielding for {args.post_eval_yield_seconds}s so the Qwen watcher can take the next slot.",
                flush=True,
            )
            time.sleep(args.post_eval_yield_seconds)
        elif args.once:
            return
        else:
            time.sleep(args.poll_seconds)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--watch-state", type=Path, default=DEFAULT_WATCH_STATE)
    parser.add_argument("--remote-base", default=DEFAULT_REMOTE_BASE)
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--local-model-root", type=Path, default=DEFAULT_LOCAL_MODEL_ROOT)
    parser.add_argument("--run-base", type=Path, default=DEFAULT_RUN_BASE)
    parser.add_argument("--eval-hold-file", type=Path, default=DEFAULT_HOLD_FILE)
    parser.add_argument("--min-chunk", type=int, default=0)
    parser.add_argument("--min-remote-age-seconds", type=int, default=300)
    parser.add_argument("--poll-seconds", type=int, default=600)
    parser.add_argument("--post-eval-yield-seconds", type=int, default=900)
    parser.add_argument("--max-gpu-used-mib", type=int, default=2048)
    parser.add_argument("--gpu-poll-seconds", type=int, default=120)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")

    parser.add_argument("--ttt-items", type=int, default=256)
    parser.add_argument("--airv-items", type=int, default=50)
    parser.add_argument("--train-batch-size", type=int, default=1)
    parser.add_argument("--grad-acc", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=50)
    parser.add_argument("--loss-eval-batch-size", type=int, default=4)
    parser.add_argument("--max-input-length", type=int, default=2048)
    parser.add_argument("--max-target-length", type=int, default=1024)
    parser.add_argument("--max-generation-length", type=int, default=1024)
    parser.add_argument("--support-pack-policy", default="anchor_then_left_trunc")
    parser.add_argument("--support-pair-mode", default="original")
    parser.add_argument("--wandb-group", default="t5gemma2-1b-longmix-checkpoint-evals")
    parser.add_argument("--wandb-mode", default="online")
    parser.add_argument("--safe-uniform-crop", action=argparse.BooleanOptionalAction, default=True)
    # Final reports contain the current run's group/self-ensemble rows and task details.
    # Intermediate scoring remains disabled above to avoid repeated report generation.
    parser.add_argument("--final-scoring-visuals", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> int:
    _install_signal_handlers()
    args = parse_args()
    try:
        _loop(args)
    except KeyboardInterrupt:
        print(f"[{_now()}] interrupted", flush=True)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
