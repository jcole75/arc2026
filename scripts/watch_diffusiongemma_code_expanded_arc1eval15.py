#!/usr/bin/env python3
"""Host-only incremental scoring for the expanded verified-code run."""

from pathlib import Path

import watch_diffusiongemma_code_clean_arc1eval15 as monitor


monitor.LOCAL = Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-code-expanded-arc1eval15-20260913')
monitor.REMOTE = '/lambda/nfs/east-3/arc2026-drm/runs/opencode_diffusiongemma_code_expanded_arc1eval15_20260913'
monitor.JOB_KEY = 'code_expanded_arc1_eval'


if __name__ == '__main__':
    monitor.main()
