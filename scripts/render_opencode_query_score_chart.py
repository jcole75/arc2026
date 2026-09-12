#!/usr/bin/env python3
"""Render a host-scored, output-weighted top-2 timeline for an ARC run email."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load(path: Path) -> dict:
    data = json.loads(path.read_text())
    if data.get('schema') != 'opencode-kaggle-query-weighted-host-score-v1':
        raise ValueError(f'not a host query-score receipt: {path}')
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--current', required=True, type=Path)
    parser.add_argument('--control', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--current-label', default='RLM c15')
    parser.add_argument('--control-label', default='Original c15')
    args = parser.parse_args()
    current, control = load(args.current), load(args.control)
    if current['query_count'] != control['query_count'] or current['task_count'] != control['task_count']:
        raise ValueError('panel size differs')
    count = current['query_count']
    fig, ax = plt.subplots(figsize=(10.5, 4.7), dpi=140)
    fig.patch.set_facecolor('#102033')
    ax.set_facecolor('#17293d')
    for receipt, label, color, width in ((control, args.control_label, '#a9b9ca', 2.2),
                                         (current, args.current_label, '#49d5a0', 3.2)):
        points = receipt['curve']
        xs = [0.0] + [float(p['elapsed_seconds']) / 60 for p in points]
        ys = [0.0] + [100 * int(p['top2_query_hits']) / count for p in points]
        if points:
            ax.step(xs, ys, where='post', color=color, linewidth=width, label=f'{label}: {ys[-1]:.1f}% ({points[-1]["top2_query_hits"]}/{count})')
            ax.scatter(xs[-1], ys[-1], color=color, s=45, zorder=4)
    ax.set_xlim(left=0)
    ax.set_ylim(0, max(10, ax.get_ylim()[1]))
    ax.set_xlabel('Minutes since model launch, including startup', color='#dce6ef')
    ax.set_ylabel('Correct test outputs, top 2 (%)', color='#dce6ef')
    ax.tick_params(colors='#c4d4e3')
    ax.grid(color='#37516a', alpha=.6)
    for spine in ax.spines.values(): spine.set_color('#5c7590')
    ax.legend(facecolor='#17293d', edgecolor='#5c7590', labelcolor='#f0f6fb')
    ax.set_title('ARC-AGI-2 public-evaluation diagnostic · output-weighted top-2',
                 color='#f0f6fb', fontsize=13, pad=12)
    fig.subplots_adjust(bottom=.23, top=.88)
    fig.text(.13, .045, 'Host-only score on a fixed local panel; not a Kaggle leaderboard result.',
             color='#a9b9ca', fontsize=8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(args.output)


if __name__ == '__main__':
    main()
