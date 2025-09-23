#!/usr/bin/env python3
"""Generate an HTML sample of pretraining data based on a model config."""

from __future__ import annotations

import argparse
import csv
import html
import importlib
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import matplotlib

# Use a non-interactive backend so we can render images in headless environments.
matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modules.rearc_pretraining import build_rearc_pretrain_records  # type: ignore
from src.modules.visuals import (
    convert_arc_board_string_to_array,
    convert_nlp_arc_string_to_arc_arrays,
    plot_riddle_two_rows,
)
from src.modules.grid_utils import decode_symbols_in_text

# Keys that map directly from the rearc_pretraining config to build_rearc_pretrain_records
REARC_CONFIG_KEYS = {
    "include",
    "exclude",
    "repo_path",
    "shuffle",
    "use_generators",
    "augment",
    "seed",
    "limit",
    "max_examples_per_puzzle",
    "min_examples_per_puzzle",
    "train_only",
    "epochs",
}


class ConfigLoadError(RuntimeError):
    """Raised when a config module cannot be imported or is missing MODEL_CONFIG."""


class PretrainingSampleError(RuntimeError):
    """Raised when pretraining data cannot be produced for the given config."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create an HTML preview of pretraining data using a model config",
    )
    parser.add_argument(
        "--config",
        required=True,
        help=(
            "Path to a model config file or dotted module path. Examples: "
            "'src/modules/config/model_configs/t5gemma_2b.py' or 't5gemma_2b'."
        ),
    )
    parser.add_argument(
        "--records",
        type=int,
        default=10,
        help="Number of pretraining records to include in the HTML (default: 10)",
    )
    parser.add_argument(
        "--puzzle-limit",
        type=int,
        default=8,
        help=(
            "Upper bound on RE-ARC puzzles to load when rearc_pretraining is enabled. "
            "This keeps sampling fast regardless of the config defaults (default: 8)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="pretraining_visualizations",
        help="Directory where the HTML file will be written (default: pretraining_visualizations)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing HTML file",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print additional debug output while sampling",
    )
    return parser.parse_args()


def resolve_module_name(spec: str) -> str:
    """Turn the user-supplied config spec into an importable module path."""
    if spec.endswith(".py"):
        path = Path(spec)
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
        else:
            path = path.resolve()
        try:
            rel = path.relative_to(PROJECT_ROOT)
        except ValueError as exc:
            raise ConfigLoadError(
                f"Config file {path} is outside the repository root ({PROJECT_ROOT})."
            ) from exc
        module = ".".join(rel.with_suffix("").parts)
        return module

    # Allow short-hand module names like "t5gemma_2b"
    if "." not in spec:
        return f"src.modules.config.model_configs.{spec}"

    return spec


def load_model_config(module_name: str) -> Tuple[str, Dict[str, Any]]:
    """Import the config module and return (module_name, MODEL_CONFIG)."""
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise ConfigLoadError(f"Unable to import config module '{module_name}': {exc}") from exc

    model_config = getattr(module, "MODEL_CONFIG", None)
    if not isinstance(model_config, dict):
        raise ConfigLoadError(
            f"Config module '{module_name}' does not define a MODEL_CONFIG dict."
        )
    return module.__name__, model_config


def _resolve_path(path_like: str) -> Optional[Path]:
    """Resolve a filesystem path, checking common roots (cwd, repo root)."""
    if not path_like:
        return None
    candidate = Path(path_like)
    search_roots = [Path.cwd(), PROJECT_ROOT]
    if candidate.is_absolute() and candidate.exists():
        return candidate
    for root in search_roots:
        cand = (root / candidate).expanduser().resolve()
        if cand.exists():
            return cand
    return None


def _normalise_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Ensure a record has prompt/correct_answer keys and drop Null entries."""
    prompt = record.get("prompt") or record.get("input") or record.get("question")
    answer = record.get("correct_answer") or record.get("target") or record.get("answer")
    if prompt is None or answer is None:
        return None
    cleaned = {
        "prompt": str(prompt),
        "correct_answer": str(answer),
    }
    for key, value in record.items():
        if key in ("prompt", "correct_answer"):
            continue
        cleaned[key] = value
    return cleaned


def _read_records_from_csv(path: Path, limit: int) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            norm = _normalise_record(row)
            if norm is None:
                continue
            norm.setdefault("source_path", str(path))
            records.append(norm)
            if len(records) >= limit:
                break
    return records


def _read_records_from_json(path: Path, limit: int) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict):
        data_iter: Iterable[Any] = data.get("records") or data.values()
    else:
        data_iter = data
    for item in data_iter:
        if not isinstance(item, dict):
            continue
        norm = _normalise_record(item)
        if norm is None:
            continue
        norm.setdefault("source_path", str(path))
        records.append(norm)
        if len(records) >= limit:
            break
    return records


def _read_records_from_jsonl(path: Path, limit: int) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            norm = _normalise_record(obj)
            if norm is None:
                continue
            norm.setdefault("source_path", str(path))
            records.append(norm)
            if len(records) >= limit:
                break
    return records


def read_records_from_path(path: Path, limit: int) -> List[Dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return _read_records_from_csv(path, limit)
    if suffix == ".json":
        return _read_records_from_json(path, limit)
    if suffix in {".jsonl", ".ndjson"}:
        return _read_records_from_jsonl(path, limit)
    raise PretrainingSampleError(f"Unsupported pretraining file format: {path.suffix}")


def sample_from_directory(directory: Path, limit: int, verbose: bool = False) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    files_used: List[str] = []
    for file_path in sorted(directory.iterdir()):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in {".csv", ".json", ".jsonl", ".ndjson"}:
            continue
        needed = limit - len(records)
        if needed <= 0:
            break
        if verbose:
            print(f"   → Reading {file_path} (need {needed} records)")
        chunk = read_records_from_path(file_path, needed)
        if not chunk:
            continue
        files_used.append(str(file_path))
        records.extend(chunk)
        if len(records) >= limit:
            break
    if not records:
        raise PretrainingSampleError(
            f"No usable pretraining records found in directory: {directory}"
        )
    return records, {"directory": str(directory), "files_used": files_used}


def sample_pretraining_records(
    config: Dict[str, Any],
    *,
    records_limit: int,
    puzzle_limit: int,
    verbose: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    training_cfg = config.get("training", {})

    rearc_cfg = training_cfg.get("rearc_pretraining")
    if isinstance(rearc_cfg, dict) and rearc_cfg.get("enabled"):
        kwargs: Dict[str, Any] = {}
        for key in REARC_CONFIG_KEYS:
            if key in rearc_cfg and rearc_cfg[key] is not None:
                kwargs[key] = rearc_cfg[key]
        if puzzle_limit and puzzle_limit > 0:
            kwargs["limit"] = min(puzzle_limit, int(kwargs.get("limit", puzzle_limit) or puzzle_limit))
        if verbose:
            print("Using rearc_pretraining with arguments:")
            for k, v in kwargs.items():
                print(f"  - {k}: {v}")
        try:
            all_records = build_rearc_pretrain_records(**kwargs)
        except FileNotFoundError as exc:
            raise PretrainingSampleError(
                "RE-ARC dataset not found. Set RE_ARC_REPO_PATH or init external/re-arc-2."
            ) from exc
        if not all_records:
            raise PretrainingSampleError("RE-ARC pretraining produced no records.")
        records = all_records[:records_limit]
        meta = {
            "source": "rearc_pretraining",
            "requested_records": records_limit,
            "puzzles_loaded": kwargs.get("limit"),
            "records_generated": len(all_records),
            "sampling_kwargs": {k: v for k, v in kwargs.items() if k != "limit"},
        }
        return records, meta

    pretrain_dir = training_cfg.get("pretrain_dir") or os.environ.get("PRETRAINING_DATA_DIR")
    if pretrain_dir:
        directory = _resolve_path(pretrain_dir)
        if not directory or not directory.is_dir():
            raise PretrainingSampleError(
                f"Configured pretrain_dir does not exist or is not a directory: {pretrain_dir}"
            )
        records, detail = sample_from_directory(directory, records_limit, verbose=verbose)
        meta = {
            "source": "pretrain_dir",
            "requested_records": records_limit,
            "records_generated": len(records),
        }
        meta.update(detail)
        return records, meta

    pretrain_file = (
        training_cfg.get("pretrain_file")
        or training_cfg.get("pretraining_file")
        or os.environ.get("PRETRAINING_DATA_FILE")
    )
    if pretrain_file:
        file_path = _resolve_path(pretrain_file)
        if not file_path or not file_path.is_file():
            raise PretrainingSampleError(
                f"Configured pretraining file not found: {pretrain_file}"
            )
        records = read_records_from_path(file_path, records_limit)
        if not records:
            raise PretrainingSampleError(
                f"No usable pretraining records found in file: {file_path}"
            )
        meta = {
            "source": "pretrain_file",
            "requested_records": records_limit,
            "records_generated": len(records),
            "file": str(file_path),
        }
        return records, meta

    raise PretrainingSampleError("Config does not specify a pretraining source.")


def _escape_text(value: Any) -> str:
    escaped = html.escape(str(value), quote=False)
    return escaped.replace("\n", "<br>")


_GRID_TOKEN_RE = re.compile(r"\b[0-9a-jA-J]+\b")


def _decode_grid_tokens(text: str) -> str:
    """Decode symbol-encoded grid tokens without touching control words."""
    if not isinstance(text, str) or not text:
        return ""

    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        return decode_symbols_in_text(token)

    return _GRID_TOKEN_RE.sub(_replace, text)


def _decode_correct_answer_grid(answer: Any) -> Optional[List[List[int]]]:
    """Convert the encoded correct_answer string back into a grid."""
    if not answer:
        return None

    text = _decode_grid_tokens(str(answer)).strip()
    if not text:
        return None

    if text.endswith('.'):
        text = text[:-1].strip()
        if not text:
            return None

    parts = text.split()
    if len(parts) < 4:
        return None

    try:
        _total = int(parts[0])
        height = int(parts[1])
        width = int(parts[2])
    except ValueError:
        return None

    # Skip the encoded symbol palette (parts[3])
    row_tokens = parts[4:]
    if not row_tokens:
        return None

    if len(row_tokens) < height:
        combined = ''.join(row_tokens)
        if len(combined) < height * width:
            return None
        row_tokens = [combined[i * width : (i + 1) * width] for i in range(height)]
    else:
        row_tokens = row_tokens[:height]

    grid: List[List[int]] = []
    for token in row_tokens:
        row_values = convert_arc_board_string_to_array(token)
        if not isinstance(row_values, list):
            return None
        # convert_arc_board_string_to_array returns a flat list of ints for string input.
        cleaned = [val for val in row_values if isinstance(val, int)]
        if not cleaned:
            cleaned = [0] * width
        if len(cleaned) < width:
            cleaned = cleaned + [cleaned[-1]] * (width - len(cleaned))
        grid.append(cleaned[:width])

    if len(grid) < height:
        filler = grid[-1] if grid else [0] * width
        while len(grid) < height:
            grid.append(list(filler))

    return grid


def _render_arc_visual(record: Dict[str, Any]) -> str:
    """Build an HTML snippet containing an ARC grid visualization for a record."""
    prompt_text = record.get("prompt")
    answer_text = record.get("correct_answer")

    if not isinstance(prompt_text, str) or not prompt_text.strip():
        return ""

    combined_text = prompt_text
    if isinstance(answer_text, str):
        combined_text += answer_text

    combined_clean = _decode_grid_tokens(combined_text)
    try:
        train_inputs, train_outputs, test_inputs, test_outputs = convert_nlp_arc_string_to_arc_arrays(
            combined_clean
        )
    except Exception:
        return ""

    if not test_outputs and isinstance(answer_text, str):
        predicted = _decode_correct_answer_grid(answer_text)
        if predicted is not None:
            if test_inputs:
                test_outputs = [predicted]
            else:
                test_inputs = [predicted]
                test_outputs = [predicted]

    if not (train_inputs or train_outputs or test_inputs or test_outputs):
        return ""

    try:
        image_b64 = plot_riddle_two_rows(
            train_inputs,
            train_outputs,
            test_inputs,
            test_outputs,
            gridlines=True,
            return_base64=True,
            max_train_pairs=6,
        )
    except Exception:
        return ""

    if not image_b64:
        return ""

    return (
        "<div class=\"field\">"
        "  <div class=\"field-label\">ARC Visualization</div>"
        f"  <img class=\"arc-image\" src=\"data:image/png;base64,{image_b64}\" "
        "alt=\"ARC puzzle visualization\">"
        "</div>"
    )


def render_html(
    records: List[Dict[str, Any]],
    metadata: Dict[str, Any],
    *,
    module_name: str,
    output_dir: Path,
    overwrite: bool = False,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"pretraining_sample_{module_name.split('.')[-1]}.html"
    output_path = output_dir / filename
    if output_path.exists() and not overwrite:
        raise PretrainingSampleError(
            f"Refusing to overwrite existing file without --overwrite: {output_path}"
        )

    timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    meta_json = html.escape(json.dumps(metadata, indent=2, sort_keys=True, ensure_ascii=True))

    record_sections = []
    for idx, record in enumerate(records, start=1):
        prompt = _escape_text(record.get("prompt", ""))
        answer = _escape_text(record.get("correct_answer", ""))
        extras = {
            k: v for k, v in record.items() if k not in {"prompt", "correct_answer"}
        }
        extras_html = ""
        if extras:
            try:
                extras_json = json.dumps(
                    extras, indent=2, sort_keys=True, ensure_ascii=True, default=str
                )
            except TypeError:
                extras_json = json.dumps(
                    {k: str(v) for k, v in extras.items()},
                    indent=2,
                    sort_keys=True,
                    ensure_ascii=True,
                )
            extras_html = (
                "<div class=\"field\">"
                "<div class=\"field-label\">Metadata</div>"
                f"<pre>{html.escape(extras_json)}</pre>"
                "</div>"
            )
        arc_html = _render_arc_visual(record)
        record_sections.append(
            (
                f"<div class=\"record\">"
                f"  <div class=\"record-header\">Record #{idx}</div>"
                f"  <div class=\"field\">"
                f"    <div class=\"field-label\">Prompt</div>"
                f"    <pre>{prompt}</pre>"
                f"  </div>"
                f"  {arc_html}"
                f"  <div class=\"field\">"
                f"    <div class=\"field-label\">Correct Answer</div>"
                f"    <pre>{answer}</pre>"
                f"  </div>"
                f"  {extras_html}"
                f"</div>"
            )
        )

    html_content = f"""
<!DOCTYPE html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\">
  <title>Pretraining Sample – {html.escape(module_name)}</title>
  <style>
    body {{
      font-family: Arial, sans-serif;
      background: #f7f7f9;
      margin: 0;
      padding: 24px;
      color: #222;
    }}
    .container {{
      max-width: 1100px;
      margin: 0 auto;
    }}
    h1 {{
      margin-bottom: 0.2rem;
    }}
    .meta {{
      background: #ffffff;
      border-radius: 8px;
      padding: 16px;
      border: 1px solid #e0e0e0;
      margin-bottom: 24px;
    }}
    .record {{
      background: #ffffff;
      border-radius: 8px;
      padding: 16px;
      border: 1px solid #e0e0e0;
      margin-bottom: 18px;
      box-shadow: 0 1px 3px rgba(15, 15, 15, 0.05);
    }}
    .record-header {{
      font-weight: 600;
      margin-bottom: 10px;
      color: #444;
    }}
    .field {{
      margin-bottom: 12px;
    }}
    .field-label {{
      font-size: 0.9rem;
      font-weight: 600;
      color: #555;
      margin-bottom: 6px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }}
    pre {{
      background: #f0f0f2;
      padding: 12px;
      border-radius: 6px;
      overflow-x: auto;
      font-size: 0.9rem;
      line-height: 1.5;
      white-space: pre-wrap;
    }}
    .arc-image {{
      display: block;
      max-width: 100%;
      border-radius: 6px;
      border: 1px solid #d4d4d8;
      background: #ffffff;
      margin-top: 8px;
    }}
  </style>
</head>
<body>
  <div class=\"container\">
    <h1>Pretraining Sample</h1>
    <div class=\"meta\">
      <p><strong>Config module:</strong> {html.escape(module_name)}</p>
      <p><strong>Generated:</strong> {html.escape(timestamp)}</p>
      <p><strong>Records:</strong> {len(records)}</p>
      <pre>{meta_json}</pre>
    </div>
    {''.join(record_sections)}
  </div>
</body>
</html>
"""

    output_path.write_text(html_content, encoding="utf-8")
    return output_path


def main() -> None:
    args = parse_args()
    module_name = resolve_module_name(args.config)
    module_name, model_config = load_model_config(module_name)

    records, metadata = sample_pretraining_records(
        model_config,
        records_limit=max(1, args.records),
        puzzle_limit=max(1, args.puzzle_limit),
        verbose=args.verbose,
    )
    metadata.update(
        {
            "config_module": module_name,
            "records_included": len(records),
        }
    )
    output_dir = Path(args.output_dir)
    output_path = render_html(
        records,
        metadata,
        module_name=module_name,
        output_dir=output_dir,
        overwrite=args.overwrite,
    )
    print(f"✅ Pretraining sample written to: {output_path}")
    print("   Open this file in a browser to view the visualization.")


if __name__ == "__main__":
    try:
        main()
    except (ConfigLoadError, PretrainingSampleError) as exc:
        print(f"❌ {exc}", file=sys.stderr)
        sys.exit(1)
