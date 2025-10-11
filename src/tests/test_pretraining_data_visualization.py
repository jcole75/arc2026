#!/usr/bin/env python3
"""Generate an HTML sample of pretraining data based on a model config."""

from __future__ import annotations

import argparse
from datetime import datetime
import html
import importlib
import json
from pathlib import Path
import random
import re
import sys
from typing import Any

import matplotlib


# Use a non-interactive backend so we can render images in headless environments.
matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parents[2]

try:
    from src.modules.grid_utils import decode_symbols_in_text
    from src.modules.pretraining_loader import (
        PretrainingLoadError,
        load_pretraining_records,
    )
    from src.modules.visuals import (
        convert_arc_board_string_to_array,
        convert_nlp_arc_string_to_arc_arrays,
        plot_riddle_two_rows,
    )
except ModuleNotFoundError:  # pragma: no cover - path fallback for direct invocation
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from src.modules.grid_utils import decode_symbols_in_text
    from src.modules.pretraining_loader import (  # type: ignore
        PretrainingLoadError,
        load_pretraining_records,
    )
    from src.modules.visuals import (
        convert_arc_board_string_to_array,
        convert_nlp_arc_string_to_arc_arrays,
        plot_riddle_two_rows,
    )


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
        path = (Path.cwd() / path).resolve() if not path.is_absolute() else path.resolve()
        try:
            rel = path.relative_to(PROJECT_ROOT)
        except ValueError as exc:
            raise ConfigLoadError(f"Config file {path} is outside the repository root ({PROJECT_ROOT}).") from exc
        module = ".".join(rel.with_suffix("").parts)
        return module

    # Allow short-hand module names like "t5gemma_2b"
    if "." not in spec:
        return f"src.modules.config.model_configs.{spec}"

    return spec


def load_model_config(module_name: str) -> tuple[str, dict[str, Any]]:
    """Import the config module and return (module_name, MODEL_CONFIG)."""
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise ConfigLoadError(f"Unable to import config module '{module_name}': {exc}") from exc

    model_config = getattr(module, "MODEL_CONFIG", None)
    if not isinstance(model_config, dict):
        raise ConfigLoadError(f"Config module '{module_name}' does not define a MODEL_CONFIG dict.")
    return module.__name__, model_config


def sample_pretraining_records(
    config: dict[str, Any],
    *,
    records_limit: int,
    puzzle_limit: int,
    verbose: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    training_cfg = config.get("training", {})
    try:
        records, meta = load_pretraining_records(
            training_cfg,
            limit=records_limit,
            puzzle_limit=puzzle_limit,
            rng=random.Random(42),
            verbose=verbose,
        )
    except PretrainingLoadError as exc:
        raise PretrainingSampleError(str(exc)) from exc
    return records, meta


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


def _decode_correct_answer_grid(answer: Any) -> list[list[int]] | None:
    """Convert the encoded correct_answer string back into a grid."""
    if not answer:
        return None

    text = _decode_grid_tokens(str(answer)).strip()
    if not text:
        return None

    if text.endswith("."):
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
        combined = "".join(row_tokens)
        if len(combined) < height * width:
            return None
        row_tokens = [combined[i * width : (i + 1) * width] for i in range(height)]
    else:
        row_tokens = row_tokens[:height]

    grid: list[list[int]] = []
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


def _render_arc_visual(record: dict[str, Any]) -> str:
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
        train_inputs, train_outputs, test_inputs, test_outputs = convert_nlp_arc_string_to_arc_arrays(combined_clean)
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
        '<div class="field">'
        '  <div class="field-label">ARC Visualization</div>'
        f'  <img class="arc-image" src="data:image/png;base64,{image_b64}" '
        'alt="ARC puzzle visualization">'
        "</div>"
    )


def render_html(
    records: list[dict[str, Any]],
    metadata: dict[str, Any],
    *,
    module_name: str,
    output_dir: Path,
    overwrite: bool = False,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"pretraining_sample_{module_name.split('.')[-1]}.html"
    output_path = output_dir / filename
    if output_path.exists() and not overwrite:
        raise PretrainingSampleError(f"Refusing to overwrite existing file without --overwrite: {output_path}")

    timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    meta_json = html.escape(json.dumps(metadata, indent=2, sort_keys=True, ensure_ascii=True))

    record_sections = []
    for idx, record in enumerate(records, start=1):
        prompt = _escape_text(record.get("prompt", ""))
        answer = _escape_text(record.get("correct_answer", ""))
        extras = {k: v for k, v in record.items() if k not in {"prompt", "correct_answer"}}
        extras_html = ""
        if extras:
            try:
                extras_json = json.dumps(extras, indent=2, sort_keys=True, ensure_ascii=True, default=str)
            except TypeError:
                extras_json = json.dumps(
                    {k: str(v) for k, v in extras.items()},
                    indent=2,
                    sort_keys=True,
                    ensure_ascii=True,
                )
            extras_html = (
                f'<div class="field"><div class="field-label">Metadata</div><pre>{html.escape(extras_json)}</pre></div>'
            )
        arc_html = _render_arc_visual(record)
        record_sections.append(
            f'<div class="record">'
            f'  <div class="record-header">Record #{idx}</div>'
            f'  <div class="field">'
            f'    <div class="field-label">Prompt</div>'
            f"    <pre>{prompt}</pre>"
            f"  </div>"
            f"  {arc_html}"
            f'  <div class="field">'
            f'    <div class="field-label">Correct Answer</div>'
            f"    <pre>{answer}</pre>"
            f"  </div>"
            f"  {extras_html}"
            f"</div>"
        )

    html_content = f"""
<!DOCTYPE html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\">
  <title>Pretraining Sample - {html.escape(module_name)}</title>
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
    {"".join(record_sections)}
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
