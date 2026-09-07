#!/usr/bin/env python3
"""Measure reversible ARC board encodings with a frozen tokenizer."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Callable

from tokenizers import Tokenizer


Encoding = Callable[[list[list[int]]], str]


def encode_rows(grid: list[list[int]], alphabet: str, separator: str = "") -> str:
    if len(alphabet) != 10 or len(set(alphabet)) != 10:
        raise ValueError("alphabet must contain ten distinct characters")
    return "\n".join(separator.join(alphabet[cell] for cell in row) for row in grid)


def encode_border_case(grid: list[list[int]]) -> str:
    return '\n'.join(''.join(
        ('ABCDEFGHIJ' if y in (0, len(grid) - 1) or x in (0, len(row) - 1) else 'abcdefghij')[cell]
        for x, cell in enumerate(row)) for y, row in enumerate(grid))


ENCODINGS: dict[str, Encoding] = {
    "digits": lambda grid: encode_rows(grid, "0123456789"),
    "lowercase": lambda grid: encode_rows(grid, "abcdefghij"),
    "uppercase": lambda grid: encode_rows(grid, "ABCDEFGHIJ"),
    "border_case": encode_border_case,
    "punctuation": lambda grid: encode_rows(grid, ".,:;!?@#$%"),
    "lowercase_spaced": lambda grid: encode_rows(grid, "abcdefghij", " "),
    "lowercase_piped": lambda grid: encode_rows(grid, "abcdefghij", "|"),
}


def iter_visible_boards(tasks: dict) -> list[list[list[int]]]:
    boards = []
    for task in tasks.values():
        for pair in task["train"]:
            boards.extend((pair["input"], pair["output"]))
        for pair in task["test"]:
            boards.append(pair["input"])
    return boards


def percentile(values: list[float], fraction: float) -> float:
    values = sorted(values)
    return values[round((len(values) - 1) * fraction)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tasks = json.loads(args.challenges.read_text())
    boards = iter_visible_boards(tasks)
    counts = {
        name: [len(tokenizer.encode(fn(board), add_special_tokens=False).ids) for board in boards]
        for name, fn in ENCODINGS.items()
    }
    baseline = counts["digits"]
    for board in boards:
        assert [[ord(c.lower()) - ord('a') for c in row] for row in encode_border_case(board).splitlines()] == board
        assert [[".,:;!?@#$%".index(c) for c in row] for row in ENCODINGS['punctuation'](board).splitlines()] == board
    results = {}
    for name, values in counts.items():
        reductions = [100 * (before - after) / before for before, after in zip(baseline, values)]
        results[name] = {
            "tokens": sum(values),
            "relative_to_digits_percent": 100 * sum(values) / sum(baseline),
            "saved_percent": 100 * (sum(baseline) - sum(values)) / sum(baseline),
            "median_board_saved_percent": statistics.median(reductions),
            "p10_board_saved_percent": percentile(reductions, 0.1),
            "p90_board_saved_percent": percentile(reductions, 0.9),
        }
    report = {
        "schema": "opencode-board-encoding-token-screen-v1",
        "tasks": len(tasks),
        "boards": len(boards),
        "mapping": {
            "digits": "0-9",
            "lowercase": "0=a,...,9=j",
            "uppercase": "0=A,...,9=J",
            "border_case": "0=a/A,...,9=j/J; uppercase outermost rows/columns, lowercase interior; case does not change color",
            "punctuation": "0=.,1=,,2=:,3=;,4=!,5=?,6=@,7=#,8=$,9=%",
            "lowercase_spaced": "lowercase with spaces between cells",
            "lowercase_piped": "lowercase with | between cells",
        },
        "row_boundaries": "newline",
        "border_case_and_punctuation_roundtrip_verified": True,
        "results": results,
    }
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered)
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
