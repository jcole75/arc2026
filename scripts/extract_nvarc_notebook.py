#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def extract_notebook_sources(notebook_path: Path, output_dir: Path) -> list[Path]:
    nb = json.loads(notebook_path.read_text())
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        lines = source.splitlines()
        if not lines or not lines[0].startswith("%%writefile "):
            continue
        rel_name = lines[0].split(None, 1)[1].strip()
        if not rel_name:
            continue
        target = output_dir / rel_name
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = "\n".join(lines[1:]) + ("\n" if lines[1:] else "")
        target.write_text(payload)
        written.append(target)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract %%writefile cells from the NVARC notebook.")
    parser.add_argument(
        "--notebook",
        type=Path,
        default=Path("notebooks/nvarc-kaggle.ipynb"),
        help="Path to the source notebook.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("external/nvarc_notebook"),
        help="Directory to write the extracted files into.",
    )
    args = parser.parse_args()

    written = extract_notebook_sources(args.notebook, args.output_dir)
    if not written:
        raise SystemExit(f"No %%writefile cells found in {args.notebook}")
    print(f"Extracted {len(written)} file(s) from {args.notebook}:")
    for path in written:
        print(f" - {path}")


if __name__ == "__main__":
    main()
