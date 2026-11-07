"""Configuration loader for Kaggle Competition Starter."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "competition.yaml"
ENV_PATH = PROJECT_ROOT / ".env"


def load_env_file(env_path: Path | None = None) -> None:
    """Populate os.environ from .env if present without overriding existing env vars."""
    path = env_path or ENV_PATH
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip("'\"")
        if k and k not in os.environ:
            os.environ[k] = v


# Auto-load .env at module import
load_env_file()


def load_raw_config() -> dict[str, Any]:
    """Load raw yaml/json config."""
    if not CONFIG_PATH.exists():
        return {}
    try:
        import yaml
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except ImportError:
        # Fallback if pyyaml is not installed: simple parser or json
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            # Basic fallback yaml parser for key-values
            return _simple_yaml_parse(CONFIG_PATH.read_text(encoding="utf-8"))


def _simple_yaml_parse(text: str) -> dict[str, Any]:
    """Minimal nested YAML parser fallback when PyYAML is unavailable."""
    result: dict[str, Any] = {}
    current_section: dict[str, Any] | None = None
    section_name: str | None = None

    for line in text.splitlines():
        line = line.rstrip()
        if not line or line.startswith("#"):
            continue
        if not line.startswith(" ") and ":" in line:
            parts = line.split(":", 1)
            k = parts[0].strip()
            v = parts[1].strip()
            if not v:
                section_name = k
                current_section = {}
                result[section_name] = current_section
            else:
                result[k] = _clean_value(v)
                current_section = None
        elif line.startswith("  ") and ":" in line and current_section is not None:
            parts = line.strip().split(":", 1)
            k = parts[0].strip()
            v = parts[1].strip()
            current_section[k] = _clean_value(v)
    return result


def _clean_value(v: str) -> Any:
    v = v.strip().strip("'\"")
    if v.lower() == "true":
        return True
    if v.lower() == "false":
        return False
    try:
        if "." in v:
            return float(v)
        return int(v)
    except ValueError:
        return v


class Config:
    def __init__(self, raw: dict[str, Any] | None = None):
        self.raw = raw or load_raw_config()

        # Competition
        comp = self.raw.get("competition", {})
        self.competition_name: str = os.getenv("COMPETITION_NAME") or comp.get("name", "competition-slug")
        self.competition_desc: str = comp.get("description", "")

        # Kaggle
        k = self.raw.get("kaggle", {})
        self.kaggle_username: str = os.getenv("KAGGLE_USERNAME") or k.get("username", "jcole75")

        code_ds = k.get("code_dataset", {})
        default_ds_id = f"{self.kaggle_username}/{self.competition_name}-code"
        self.code_dataset_id: str = os.getenv("KAGGLE_DATASET_ID") or code_ds.get("id", default_ds_id)
        self.code_dataset_title: str = code_ds.get("title", f"{self.competition_name.title()} Code")
        self.code_dataset_private: bool = code_ds.get("is_private", True)

        kern = k.get("kernel", {})
        default_kern_id = f"{self.kaggle_username}/{self.competition_name}-solution"
        self.kernel_id: str = os.getenv("KAGGLE_KERNEL_ID") or kern.get("id", default_kern_id)
        self.kernel_title: str = kern.get("title", f"{self.competition_name.title()} Submission")
        self.kernel_notebook: str = kern.get("notebook", "notebooks/baseline_submission.ipynb")
        self.kernel_language: str = kern.get("language", "python")
        self.kernel_type: str = kern.get("kernel_type", "notebook")
        self.kernel_private: bool = kern.get("is_private", True)
        self.kernel_enable_gpu: bool = kern.get("enable_gpu", True)
        self.kernel_enable_internet: bool = kern.get("enable_internet", False)
        self.kernel_accelerator: str = kern.get("accelerator", "l4x4")

        self.dataset_sources: list[str] = list(k.get("dataset_sources", [self.code_dataset_id]))
        self.model_sources: list[str] = list(k.get("model_sources", []))

        # Team GCP
        gcp = self.raw.get("team_gcp", {})
        self.gcp_api_url: str = os.getenv("ARC2JOBS_URL") or gcp.get("api_url", "https://arc2-jobs-api-rjpdrh53ia-uc.a.run.app")
        self.gcp_key_path: str = os.getenv("ARC2JOBS_KEY_FILE") or gcp.get("key_path", "~/.arc2jobs/key")
        self.gcp_default_machine: str = gcp.get("default_machine", "l4x4")
        self.gcp_prefer_us: bool = gcp.get("prefer_us", True)
        self.gcp_on_demand: bool = gcp.get("on_demand", False)
        self.gcp_default_hours: float = float(gcp.get("default_hours", 2.0))


_CONFIG_INSTANCE: Config | None = None


def get_config() -> Config:
    global _CONFIG_INSTANCE
    if _CONFIG_INSTANCE is None:
        _CONFIG_INSTANCE = Config()
    return _CONFIG_INSTANCE
