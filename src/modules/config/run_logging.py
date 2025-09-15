from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import env as env_mod


def _run_logs_dir() -> str:
    base = os.environ.get('ARC_LOG_DIR') or os.environ.get('RUN_LOGS_DIR')
    if base:
        d = Path(base) / 'run_logs'
    else:
        d = Path('run_logs')
    d.mkdir(parents=True, exist_ok=True)
    return str(d)


def get_run_logs_dir() -> str:
    return _run_logs_dir()


def get_all_run_logs(max_file_size_mb: int = 50) -> List[Dict[str, Any]]:
    logs_dir = _run_logs_dir()
    run_logs: List[Dict[str, Any]] = []
    max_file_size_bytes = max_file_size_mb * 1024 * 1024
    for p in sorted(Path(logs_dir).glob('run_*.json'), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            if p.stat().st_size > max_file_size_bytes:
                continue
            with p.open('r') as f:
                run_logs.append(json.load(f))
        except Exception:
            continue
    return run_logs


def _new_run_id() -> str:
    import uuid
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"run_{ts}_{str(uuid.uuid4())[:8]}"


class RunLogger:
    def __init__(self, run_id: Optional[str] = None):
        self.run_id = run_id or _new_run_id()
        self.logs_dir = _run_logs_dir()
        self.file = Path(self.logs_dir) / f"{self.run_id}.json"
        self.run_log_file = str(self.file)
        self.start_time = time.time()
        self.data: Dict[str, Any] = {
            "run_id": self.run_id,
            "run_title": None,  # set by caller via config
            "start_time": self.start_time,
            "start_time_formatted": datetime.fromtimestamp(self.start_time).isoformat(),
            "environment": "kaggle",
            "test_mode": env_mod.TEST_MODE,
            "config": {
                "test_mode_num_tasks": env_mod.TEST_MODE_NUM_TASKS,
                "test_mode_ttt_items": env_mod.TEST_MODE_TTT_ITEMS,
                "test_mode_inference_items": env_mod.TEST_MODE_INFERENCE_ITEMS,
                "global_ttt_enabled": env_mod.GLOBAL_TTT_ENABLED,
                "expand_factor": env_mod.EXPAND_FACTOR,
                "prune_factor": env_mod.PRUNE_FACTOR,
                "total_time": env_mod.TOTAL_TIME,
                "buffer_time": env_mod.BUFFER_TIME,
                "debug_mode": env_mod.DEBUG_MODE,
                "verbose_logging": env_mod.VERBOSE_LOGGING,
            },
            "models": [],
            "task_stats": {},
            "overall_stats": {},
            "scoring_results": {},
            "end_time": None,
            "end_time_formatted": None,
            "total_duration": None,
            "status": "running",
        }
        self._save()

    def _save(self):
        try:
            with self.file.open('w') as f:
                json.dump(self.data, f, indent=2, default=str)
        except Exception as e:
            print(f"Warning: Failed to save run log: {e}")

    def log_model_start(self, model_path: str, model_settings: Dict[str, Any]) -> int:
        self.data["models"].append({
            "model_path": model_path,
            "model_basename": Path(model_path).name,
            "start_time": time.time(),
            "settings": model_settings,
            "runs": [],
            "status": "running",
        })
        self._save()
        return len(self.data["models"]) - 1

    def log_model_run(self, model_idx: int, run_num: int, run_stats: Dict[str, Any]):
        if model_idx < len(self.data["models"]):
            entry = {
                "run_number": run_num,
                **{k: run_stats.get(k) for k in (
                    "start_time", "duration", "ttt_items", "inference_items",
                    "active_tasks_before", "active_tasks_after",
                    "raw_outputs", "parsed_outputs", "valid_outputs",
                ) if run_stats.get(k) is not None},
            }

            # Persist scoring metrics when available so downstream reports capture progress accurately
            for extra_key in ("score", "solved_tasks", "total_tasks", "final_score", "final_solved"):
                if run_stats.get(extra_key) is not None:
                    entry[extra_key] = run_stats.get(extra_key)

            self.data["models"][model_idx]["runs"].append(entry)
            self._save()

    def log_model_end(self, model_idx: int):
        if model_idx < len(self.data["models"]):
            self.data["models"][model_idx]["end_time"] = time.time()
            self.data["models"][model_idx]["status"] = "completed"
            self._save()

    def log_task_stats(self, task_stats: Dict[str, Any]):
        self.data["task_stats"] = task_stats
        self._save()

    def log_overall_stats(self, overall_stats: Dict[str, Any]):
        self.data["overall_stats"] = overall_stats
        self._save()

    def log_scoring_results(self, scoring_results: Dict[str, Any]):
        self.data["scoring_results"] = scoring_results
        self._save()

    def finalize_run(self, status: str = "completed"):
        self.data["end_time"] = time.time()
        self.data["end_time_formatted"] = datetime.fromtimestamp(self.data["end_time"]).isoformat()
        self.data["total_duration"] = self.data["end_time"] - self.data["start_time"]
        self.data["status"] = status
        self._save()

    # Backward-compat shim for older callsites expecting `run_data`
    @property
    def run_data(self) -> Dict[str, Any]:
        return self.data


current_run_logger: Optional[RunLogger] = None
