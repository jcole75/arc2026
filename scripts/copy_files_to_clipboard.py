#!/usr/bin/env python3
"""CLI helper to bundle file contents and copy them to the clipboard."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, List, Tuple

try:
    import pyperclip  # type: ignore
except Exception as exc:  # pragma: no cover - import guard
    sys.stderr.write(
        "pyperclip is required. Install it with `pip install pyperclip` before running this tool.\n"
    )
    raise

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    yaml = None


def extract_notebook_content(path: Path) -> str:
    """Extract markdown and code cells from a Jupyter notebook."""
    with path.open("r", encoding="utf-8") as f:
        notebook = json.load(f)

    chunks: List[str] = []
    for cell in notebook.get("cells", []):
        cell_type = cell.get("cell_type", "").lower()
        if cell_type in {"markdown", "code"}:
            chunks.append(f"\n### {cell_type.upper()} CELL ###")
            chunks.append("".join(cell.get("source", [])))
    return "\n".join(chunks)


def extract_yaml_content(path: Path) -> str:
    """Dump YAML content in canonical block style."""
    if yaml is None:
        raise RuntimeError("pyyaml is required to read YAML files")
    with path.open("r", encoding="utf-8") as f:
        parsed = yaml.safe_load(f)
    return yaml.dump(parsed, default_flow_style=False)


def read_text_for_clipboard(path: Path) -> str:
    """Read file text while handling a few special formats."""
    suffix = path.suffix.lower()
    if suffix == ".ipynb":
        return extract_notebook_content(path)
    if suffix in {".yaml", ".yml"}:
        return extract_yaml_content(path)

    try:
        with path.open("r", encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError:
        with path.open("rb") as f:
            raw = f.read()
        return raw.decode("utf-8", errors="replace")


def file_stats(text: str) -> Tuple[int, int, int]:
    lines = len(text.splitlines())
    chars = len(text)
    tokens = round(chars / 4)
    return lines, chars, tokens


def normalize_paths(values: Iterable[str]) -> List[Path]:
    result: List[Path] = []
    for raw in values:
        candidate = Path(raw).expanduser()
        if not candidate.exists():
            raise FileNotFoundError(f"File not found: {raw}")
        if candidate.is_dir():
            raise IsADirectoryError(f"Expected a file but got directory: {raw}")
        result.append(candidate)
    return result


def build_clipboard_payload(paths: Iterable[Path]) -> Tuple[str, List[Tuple[str, int, int, int]]]:
    combined_chunks: List[str] = []
    report: List[Tuple[str, int, int, int]] = []

    for path in paths:
        text = read_text_for_clipboard(path)
        lines, chars, tokens = file_stats(text)
        banner = f"\n\n===== {path} =====\n"
        combined_chunks.append(banner + text)
        report.append((str(path), lines, chars, tokens))
    return "".join(combined_chunks), report


def copy_to_clipboard(text: str) -> None:
    pyperclip.copy(text)


def print_report(rows: Iterable[Tuple[str, int, int, int]]) -> None:
    rows = list(rows)
    if not rows:
        print("No files processed.")
        return

    headers = ("File", "Lines", "Chars", "Token≈(chars/4)")
    widths = [len(h) for h in headers]

    for file_path, lines, chars, tokens in rows:
        widths[0] = max(widths[0], len(file_path))
        widths[1] = max(widths[1], len(str(lines)))
        widths[2] = max(widths[2], len(str(chars)))
        widths[3] = max(widths[3], len(str(tokens)))

    fmt = f"{{:<{widths[0]}}}  {{:>{widths[1]}}}  {{:>{widths[2]}}}  {{:>{widths[3]}}}"
    print(fmt.format(*headers))
    print("-" * (sum(widths) + 6))

    total_lines = total_chars = total_tokens = 0
    for file_path, lines, chars, tokens in rows:
        print(fmt.format(file_path, lines, chars, tokens))
        total_lines += lines
        total_chars += chars
        total_tokens += tokens

    print("-" * (sum(widths) + 6))
    print(fmt.format("TOTAL", total_lines, total_chars, total_tokens))


def parse_args(argv: Iterable[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy one or more file contents to the clipboard with banners."
    )
    parser.add_argument(
        "files",
        nargs="+",
        help="List of file paths to include in the clipboard payload",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Print the combined payload to stdout (in addition to copying).",
    )
    parser.add_argument(
        "--no-copy",
        action="store_true",
        help="Do not touch the clipboard; only print the stats report.",
    )
    return parser.parse_args(list(argv))


def main(argv: Iterable[str]) -> int:
    args = parse_args(argv)

    try:
        paths = normalize_paths(args.files)
    except (FileNotFoundError, IsADirectoryError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 1

    try:
        payload, report_rows = build_clipboard_payload(paths)
    except Exception as exc:  # unexpected read/parsing issues
        sys.stderr.write(f"Error while reading files: {exc}\n")
        return 1

    if args.preview:
        print("\n" + "=" * 80 + "\nPayload Preview\n" + "=" * 80 + "\n")
        print(payload)
        print("\n" + "=" * 80 + "\nEnd Preview\n" + "=" * 80 + "\n")

    if not args.no_copy:
        try:
            copy_to_clipboard(payload)
            print("Copied combined content to clipboard.")
        except Exception as exc:
            sys.stderr.write(f"Failed to copy to clipboard: {exc}\n")
            return 1
    else:
        print("Clipboard copy skipped (per --no-copy).")

    print_report(report_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
