#!/usr/bin/env python3
"""Mirror and host-score the Arcgentica nonthinking 12-round diagnostic."""
from __future__ import annotations
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import observe_arcgentica_qwen38_pilot_20260914 as base
base.RUN_ID='arcgentica_qwen38_nvfp4_80a900e0_nonthinking_r12_20260915_v8'
base.REMOTE=f'/tmp/{base.RUN_ID}'
base.LOCAL=base.ROOT/'eval_out'/base.RUN_ID
base.BUNDLE=Path('/media/jcole75/8T/arc2026-runs')/f'{base.RUN_ID}_prepared'/'bundle'
base.WATCHER='arcgentica-qwen38-nonthinking-r12-v8.service'
base.ACTUAL='arcgentica-qwen38-nonthinking-r12-v8.service'
base.AGENT_CONTAINER='arcgentica-qwen38-agent-v8'
if __name__=='__main__': base.main()
