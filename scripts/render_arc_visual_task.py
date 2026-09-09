#!/usr/bin/env python3
"""Deterministic ARC image inputs, with an explicit query-label exclusion gate."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw

PALETTE = ('#000000', '#0074D9', '#FF4136', '#2ECC40', '#FFDC00',
           '#AAAAAA', '#F012BE', '#FF851B', '#7FDBFF', '#870C25')


def validate_grid(grid):
    if not isinstance(grid, list) or not 1 <= len(grid) <= 30:
        raise ValueError('Grid height must be 1..30')
    width = len(grid[0]) if isinstance(grid[0], list) else 0
    if not 1 <= width <= 30 or any(not isinstance(row, list) or len(row) != width for row in grid):
        raise ValueError('Grid must be rectangular with width 1..30')
    if any(type(cell) is not int or not 0 <= cell <= 9 for row in grid for cell in row):
        raise ValueError('Grid cells must be integer colors 0..9')


def render_task(task: dict, cell_size: int = 16, separate_boards: bool = False) -> list[dict]:
    if not task.get('train') or not task.get('test'):
        raise ValueError('Task requires training pairs and query inputs')
    if any(set(pair) != {'input'} for pair in task['test']):
        raise ValueError('Query records must contain input only; query labels are forbidden')
    if any(set(pair) != {'input', 'output'} for pair in task['train']):
        raise ValueError('Training records must contain input and output only')
    if type(cell_size) is not int or cell_size < 8:
        raise ValueError('Cell size must be an integer at least 8')
    panels = []
    for split in ('train', 'test'):
        for index, pair in enumerate(task[split]):
            boards = [('input', pair['input'])]
            if split == 'train':
                boards.append(('output', pair['output']))
            for _, grid in boards:
                validate_grid(grid)
            widths = [max(140, len(grid[0]) * cell_size) for _, grid in boards]
            height = 48 + max(len(grid) * cell_size for _, grid in boards) + 12
            canvas = Image.new('RGB', (sum(widths) + 24 * len(boards), height), '#FFFFFF')
            draw = ImageDraw.Draw(canvas)
            layout = []
            x = 12
            for (role, grid), width in zip(boards, widths):
                label = f'{"Train" if split == "train" else "Query"} {index + 1} {role}'
                draw.text((x, 8), label, fill='#000000')
                draw.text((x, 24), f'{len(grid)} rows x {len(grid[0])} cols', fill='#000000')
                for row, cells in enumerate(grid):
                    for col, color in enumerate(cells):
                        left, top = x + col * cell_size, 48 + row * cell_size
                        draw.rectangle((left, top, left + cell_size - 1, top + cell_size - 1),
                                       fill=PALETTE[color], outline='#444444', width=1)
                layout.append(dict(role=role, x=x, y=48, rows=len(grid), columns=len(grid[0])))
                x += width + 24
            buffer = io.BytesIO()
            canvas.save(buffer, format='PNG', optimize=False)
            png = buffer.getvalue()
            panels.append(dict(name=f'{split}_{index:02d}.png', split=split, index=index,
                               png=png, sha256=hashlib.sha256(png).hexdigest(),
                               width=canvas.width, height=canvas.height, boards=layout))
    if not separate_boards:
        return panels
    individual = []
    for panel in panels:
        canvas = Image.open(io.BytesIO(panel['png']))
        for board in panel['boards']:
            width = max(140, board['columns'] * cell_size) + 24
            height = board['rows'] * cell_size + 60
            cropped = canvas.crop((board['x'] - 12, 0, board['x'] - 12 + width, height))
            buffer = io.BytesIO(); cropped.save(buffer, format='PNG', optimize=False)
            png = buffer.getvalue()
            individual.append(dict(name=panel['name'].replace('.png', '_' + board['role'] + '.png'),
                split=panel['split'], index=panel['index'], png=png,
                sha256=hashlib.sha256(png).hexdigest(), width=width, height=height,
                boards=[{**board, 'x':12}]))
    return individual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--challenges', type=Path, required=True)
    parser.add_argument('--task-id', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cell-size', type=int, default=16)
    parser.add_argument('--separate-boards', action='store_true')
    args = parser.parse_args()
    task = json.loads(args.challenges.read_text())[args.task_id]
    panels = render_task(task, args.cell_size, args.separate_boards)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = dict(renderer='arc-board-panels-v2', palette=PALETTE, cell_size=args.cell_size,
                    separate_boards=args.separate_boards,
                    query_outputs_present=False, task_id=args.task_id, panels=[])
    for panel in panels:
        (args.output / panel['name']).write_bytes(panel['png'])
        manifest['panels'].append({k: v for k, v in panel.items() if k != 'png'})
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
