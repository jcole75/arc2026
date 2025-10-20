#!/usr/bin/env python3
"""
Implicit Grid Search Examples for ARC Prize 2025 Solution

This file demonstrates how to use the implicit (list-based) grid search.
Define lists in MODEL_SETTINGS or AUGMENTATION_CONFIG and run:

  - make implicit-grid
  - or: python -m src.main_implicit_grid_search --max-combinations 4
  - add --repeat N (or REPEAT=N make implicit-grid) to rerun combinations N times
  - use --run-title 'Sweep {combo_id} (repeat {repeat_number})' (or RUN_TITLE=...) for custom RUN_TITLE per run

You can also call the runner programmatically from Python (see below).
"""

import sys
from typing import Any, Dict

from src.modules import config as CFG


def detect_implicit_params() -> Dict[str, Any]:
    """Return detected list-valued params in models and augmentations."""
    model_lists = CFG.detect_list_parameters(CFG.MODEL_SETTINGS)
    aug_lists = CFG.detect_list_parameters_in_augmentations(CFG.AUGMENTATION_CONFIG)
    return {"model": model_lists, "augmentation": aug_lists}


def ensure_minimal_lists():
    """If no lists are present, add a small sweep for learning_rate and num_beams."""
    changed = False
    # Add a small learning_rate sweep to first model found
    for model_key, settings in CFG.MODEL_SETTINGS.items():
        tr = settings.get('training', {})
        if isinstance(tr.get('learning_rate'), (int, float)):
            tr['learning_rate'] = [tr['learning_rate'], max(tr['learning_rate'] / 2, 1e-6)]
            settings['training'] = tr
            CFG.MODEL_SETTINGS[model_key] = settings
            changed = True
            break
    # Add a small num_beams sweep to first model found
    for model_key, settings in CFG.MODEL_SETTINGS.items():
        inf = settings.get('inference', {})
        if isinstance(inf.get('num_beams'), int):
            val = inf['num_beams']
            inf['num_beams'] = [val, max(1, val - 1)]
            settings['inference'] = inf
            CFG.MODEL_SETTINGS[model_key] = settings
            changed = True
            break
    return changed


def run_programmatically(max_combinations: int = 4, report_prefix: str = 'implicit_grid_examples'):
    """Invoke the implicit-grid runner from Python by simulating CLI args."""
    import importlib
    from src import main_implicit_grid_search as runner

    argv_backup = list(sys.argv)
    try:
        sys.argv = [
            argv_backup[0],
            '--max-combinations', str(max_combinations),
            '--report-prefix', report_prefix,
        ]
        runner.main()
    finally:
        sys.argv = argv_backup


def main():
    print("🚀 Implicit Grid Search Examples")
    print("=" * 70)

    detected = detect_implicit_params()
    num_model = sum(len(v) for v in detected['model'].values()) if detected['model'] else 0
    num_aug = sum(len(v) for v in detected['augmentation'].values()) if detected['augmentation'] else 0
    print(f"📊 Detected list-valued params — model: {num_model}, augmentation: {num_aug}")

    if num_model + num_aug == 0:
        print("ℹ️  No list-valued params found. Adding a minimal sweep...")
        if ensure_minimal_lists():
            post = detect_implicit_params()
            num_model = sum(len(v) for v in post['model'].values()) if post['model'] else 0
            num_aug = sum(len(v) for v in post['augmentation'].values()) if post['augmentation'] else 0
            print(f"✅ Added lists. Now detected — model: {num_model}, augmentation: {num_aug}")
        else:
            print("⚠️  Could not add minimal lists automatically.")

    print("\n▶ Running programmatic implicit grid (up to 4 combinations)...")
    run_programmatically(max_combinations=4, report_prefix='implicit_grid_examples')
    print("\nDone. For CLI usage, run: make implicit-grid")


if __name__ == '__main__':
    main()
