#!/usr/bin/env python3
"""Read only label-free progress from the encoding study on GH200."""
import json
import hashlib
import re
import sys
import subprocess
import time
from datetime import datetime
from pathlib import Path

BASE = Path('/lambda/nfs/east-3/arc2026-drm/runs')
STAGED = Path('/home/ubuntu/arc2026-staged')
SEEDED_EVAL_BATCHES = {f'seededeval{i}': i for i in range(2, 7)}
SEEDED_HOLDOUT_BATCHES = {f'seededholdout{i}': i for i in range(1, 3)}


def read(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def service(panel):
    if panel == 'airveval15':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-qwen38-27b-outer-airv-eval15-v2-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'joint27eval15':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-27b-v3-original-joint-eval15-v2-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'grpoeval':
        p = subprocess.run(['systemctl', 'show', 'arc-qwen35-9b-arc-grpo-eval-validation16-v1-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'originaleval15':
        unit = 'arc-opencode-original-fullconcurrency-eval15-20260906.service'
        p = subprocess.run(['systemctl', 'show', unit, '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        current = dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
        jobs = subprocess.run(['systemctl', 'list-jobs', '--no-legend'], capture_output=True, text=True)
        if unit in jobs.stdout and current.get('ActiveState') == 'inactive':
            current['ActiveState'] = 'activating'
            current['Result'] = 'queued'
        return current
    if panel == 'tripleeval15':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-v3-tripleseed-consensus-eval15-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'thirdseeddev':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-v3-thirdseed-evalmatched-train16-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'dualeval15':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-v3-dualseed-punctuation-airv-eval15-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        current = dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
        # Generation was sealed before a post-publication observer timeout.  A
        # recovery receipt preserves the exact original mtime and hash, so the
        # dashboard should report the recovered run rather than a live failure.
        recovered = BASE / 'opencode_v3_dualseed_punctuation_airv_eval15_20260906/candidate-r0/FROZEN_PUBLICATION_RECEIPT.json'
        if recovered.exists():
            return {'ActiveState': 'inactive', 'MainPID': '0', 'Result': 'recovered'}
        return current
    if panel == 'residualdev':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-original-residual6-evalmatched-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'dualairvdev':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-v3-dualseed-airv-evalmatched-train16-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'evalmatcheddev':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-pseudocode-v3-evalmatched-train16-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'distilldpo':
        p = subprocess.run(['systemctl', '--user', 'show', 'arc-qwen35-9b-pseudocode-dpo-eval-v1-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'distillepoch1':
        p = subprocess.run(['systemctl', '--user', 'show', 'arc-qwen35-9b-pseudocode-distill-epoch1-eval-v1-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'distilldirect':
        p = subprocess.run(['systemctl', '--user', 'show', 'arc-qwen35-9b-pseudocode-distill-direct-v1-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'distilllong':
        p = subprocess.run(['systemctl', '--user', 'show', 'arc-qwen35-9b-pseudocode-distill-eval-long-v1-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'distill32':
        p = subprocess.run(['systemctl', '--user', 'show', 'arc-qwen35-9b-pseudocode-distill-eval-c32-v2-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'distilleval':
        p = subprocess.run(['systemctl', '--user', 'show', 'arc-qwen35-9b-pseudocode-distill-eval-v1-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'distillteacher':
        p = subprocess.run(['systemctl', '--user', 'show', 'arc-qwen38-27b-pseudocode-distill-teacher-v1-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'qwen27bairv':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-qwen38-27b-outer-airv-v44-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'qwen9bairv':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-qwen35-9b-outer-airv-v43-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'qwen9bdirect':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-qwen35-9b-direct-ensemble-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'qwen9bthroughput':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-qwen35-9b-throughput-ensemble-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'qwen9bdev':
        units = (
            'arc-opencode-qwen35-9b-direct-seed-27b-repair-20260906.service',
            'arc-opencode-qwen35-9b-comparison-20260906.service',
        )
        fallback = None
        for unit in units:
            p = subprocess.run(['systemctl', 'show', unit, '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
            current = dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
            fallback = fallback or current
            if current.get('ActiveState') in ('active', 'activating') and int(current.get('MainPID', 0) or 0) > 0:
                return current
        return fallback or {'ActiveState': 'inactive', 'MainPID': '0', 'Result': 'success'}
    if panel == 'rewritedev':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-pseudocode-to-opencode-v34-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'headroomdev':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-pseudocode-to-opencode-v32-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel in SEEDED_HOLDOUT_BATCHES:
        batch = SEEDED_HOLDOUT_BATCHES[panel]
        unit = f'arc-opencode-pseudocode-to-opencode-v31-holdout15-batch{batch}-20260906.service'
        p = subprocess.run(['systemctl', 'show', unit, '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'parserdev':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-pseudocode-to-opencode-v31-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel in SEEDED_EVAL_BATCHES:
        batch = SEEDED_EVAL_BATCHES[panel]
        unit = f'arc-opencode-pseudocode-to-opencode-v3-eval15-batch{batch}-20260906.service'
        p = subprocess.run(['systemctl', 'show', unit, '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'seededeval':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-pseudocode-to-opencode-v3-eval15-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'seededconfirm':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-pseudocode-to-opencode-v3-confirm16-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'inventorydev':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-pseudocode-to-opencode-v4-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'seededdev':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-pseudocode-to-opencode-v3-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'guideddev':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-pseudocode-to-opencode-v2-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'hybriddev':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-pseudocode-to-opencode-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'fullcodedev':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-original-full-concurrency-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'generaldev':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-pseudocode-generalization-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'iterativedev':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-pseudocode-iterative-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'twopassdev':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-pseudocode-two-pass-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'compileddev':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-pseudocode-compiled-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'revalidateddev':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-arclang-revalidated-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'arclangdev':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-arclangdev-retry1-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'airvdev':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-airvdev-retry1-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'portfoliodev':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-portfoliodev-retry1-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'strategydev':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-strategydev-retry1-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'relaxeddev':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-relaxeddev-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'singledev':
        p = subprocess.run(['systemctl', 'show', 'arc-opencode-singledev-20260906.service', '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel in ('fastdev', 'fasteval'):
        unit = f'arc-opencode-board-encoding-{panel}-retry1-20260905.service'
        p = subprocess.run(['systemctl', 'show', unit, '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel in ('pseudodev', 'pseudoeval'):
        unit = f'arc-opencode-board-encoding-{panel}-retry3-20260905.service'
        p = subprocess.run(['systemctl', 'show', unit, '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    unit = 'arc-opencode-board-encoding-eval15-20260905.service' if panel == 'eval15' else f'arc-opencode-board-encoding-{panel}-retry1-20260905.service'
    if panel in ('wave2dev', 'wave2eval', 'pseudodev', 'pseudoeval', 'fastdev', 'fasteval'):
        unit = f'arc-opencode-board-encoding-{panel}-20260905.service'
    p = subprocess.run(['systemctl', 'show', unit, '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
    return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)


def locations(panel):
    if panel == 'airveval15':
        return (BASE / 'opencode_qwen38_27b_outer_airv_eval15_v2_20260906',
                STAGED / 'opencode-qwen38-27b-outer-airv-eval15-v2-20260906')
    if panel == 'joint27eval15':
        return (BASE / 'opencode_27b_v3_original_joint_eval15_v2_20260906',
                STAGED / 'opencode-27b-v3-original-joint-eval15-v2-20260906')
    if panel == 'grpoeval':
        return (BASE / 'qwen35_9b_arc_grpo_eval_validation16_v1_20260906',
                STAGED / 'qwen35-9b-arc-grpo-eval-validation16-v1-20260906/data')
    if panel == 'originaleval15':
        return BASE / 'opencode_original_fullconcurrency_eval15_20260906', STAGED / 'opencode-original-fullconcurrency-eval15-20260906'
    if panel == 'tripleeval15':
        return BASE / 'opencode_v3_tripleseed_consensus_eval15_20260906', STAGED / 'opencode-v3-tripleseed-consensus-eval15-20260906'
    if panel == 'thirdseeddev':
        return BASE / 'opencode_v3_thirdseed_evalmatched_train16_20260906', STAGED / 'opencode-v3-thirdseed-evalmatched-train16-20260906'
    if panel == 'dualeval15':
        return BASE / 'opencode_v3_dualseed_punctuation_airv_eval15_20260906', STAGED / 'opencode-v3-dualseed-punctuation-airv-eval15-20260906'
    if panel == 'residualdev':
        return BASE / 'opencode_original_residual6_evalmatched_20260906', STAGED / 'opencode-original-residual6-evalmatched-20260906'
    if panel == 'dualairvdev':
        return BASE / 'opencode_v3_dualseed_airv_evalmatched_train16_20260906', STAGED / 'opencode-v3-dualseed-airv-evalmatched-train16-20260906'
    if panel == 'evalmatcheddev':
        return BASE / 'opencode_pseudocode_v3_evalmatched_train16_20260906', STAGED / 'opencode-pseudocode-v3-evalmatched-train16-20260906'
    if panel == 'distilldpo':
        return (BASE / 'qwen35_9b_pseudocode_dpo_eval_v1_20260906',
                STAGED / 'qwen35-9b-pseudocode-dpo-eval-v1-20260906/data')
    if panel == 'distillepoch1':
        return (BASE / 'qwen35_9b_pseudocode_distill_epoch1_eval_v1_20260906',
                STAGED / 'qwen35-9b-pseudocode-distill-epoch1-eval-v1-20260906/data')
    if panel == 'distilldirect':
        return (BASE / 'qwen35_9b_pseudocode_distill_direct_v1_20260906',
                STAGED / 'qwen35-9b-pseudocode-distill-direct-v1-20260906/data')
    if panel == 'distilllong':
        return (BASE / 'qwen35_9b_pseudocode_distill_eval_long_v1_20260906',
                STAGED / 'qwen35-9b-pseudocode-distill-eval-long-v1-20260906/data')
    if panel == 'distill32':
        return BASE / 'qwen35_9b_pseudocode_distill_eval_c32_v2_20260906', STAGED / 'qwen35-9b-pseudocode-distill-eval-c32-v2-20260906'
    if panel == 'distilleval':
        return BASE / 'qwen35_9b_pseudocode_distill_eval_v1_20260906', STAGED / 'qwen35-9b-pseudocode-distill-eval-v1-20260906'
    if panel == 'distillteacher':
        return BASE / 'qwen38_27b_pseudocode_distillation_teacher_v1_20260906', STAGED / 'qwen38-27b-pseudocode-distillation-teacher-v1-20260906'
    if panel == 'qwen27bairv':
        return BASE / 'opencode_qwen38_27b_outer_airv_v44_20260906', STAGED / 'opencode-qwen38-27b-outer-airv-v44-20260906'
    if panel == 'qwen9bairv':
        return BASE / 'opencode_qwen35_9b_outer_airv_v43_20260906', STAGED / 'opencode-qwen35-9b-outer-airv-v43-20260906'
    if panel == 'qwen9bdirect':
        return BASE / 'opencode_qwen35_9b_direct_ensemble_20260906', STAGED / 'opencode-qwen35-9b-direct-ensemble-20260906'
    if panel == 'qwen9bthroughput':
        return BASE / 'opencode_qwen35_9b_throughput_ensemble_20260906', STAGED / 'opencode-qwen35-9b-throughput-ensemble-20260906'
    if panel == 'qwen9bdev':
        return BASE / 'opencode_qwen35_9b_comparison_20260906', STAGED / 'opencode-qwen35-9b-comparison-20260906'
    if panel == 'rewritedev':
        return BASE / 'opencode_pseudocode_to_opencode_v34_20260906', STAGED / 'opencode-pseudocode-to-opencode-v34-20260906'
    if panel == 'headroomdev':
        return BASE / 'opencode_pseudocode_to_opencode_v32_20260906', STAGED / 'opencode-pseudocode-to-opencode-v32-20260906'
    if panel in SEEDED_HOLDOUT_BATCHES:
        batch = SEEDED_HOLDOUT_BATCHES[panel]
        return (BASE / f'opencode_pseudocode_to_opencode_v31_holdout15_batch{batch}_20260906',
                STAGED / f'opencode-pseudocode-to-opencode-v31-holdout15-batch{batch}-20260906')
    if panel == 'parserdev':
        return BASE / 'opencode_pseudocode_to_opencode_v31_20260906', STAGED / 'opencode-pseudocode-to-opencode-v31-20260906'
    if panel in SEEDED_EVAL_BATCHES:
        batch = SEEDED_EVAL_BATCHES[panel]
        return (BASE / f'opencode_pseudocode_to_opencode_v3_eval15_batch{batch}_20260906',
                STAGED / f'opencode-pseudocode-to-opencode-v3-eval15-batch{batch}-20260906')
    if panel == 'seededeval':
        return BASE / 'opencode_pseudocode_to_opencode_v3_eval15_20260906', STAGED / 'opencode-pseudocode-to-opencode-v3-eval15-20260906'
    if panel == 'seededconfirm':
        return BASE / 'opencode_pseudocode_to_opencode_v3_confirm16_20260906', STAGED / 'opencode-pseudocode-to-opencode-v3-confirm16-20260906'
    if panel == 'inventorydev':
        return BASE / 'opencode_pseudocode_to_opencode_v4_20260906', STAGED / 'opencode-pseudocode-to-opencode-v4-20260906'
    if panel == 'seededdev':
        return BASE / 'opencode_pseudocode_to_opencode_v3_20260906', STAGED / 'opencode-pseudocode-to-opencode-v3-20260906'
    if panel == 'guideddev':
        return BASE / 'opencode_pseudocode_to_opencode_v2_20260906', STAGED / 'opencode-pseudocode-to-opencode-v2-20260906'
    if panel == 'hybriddev':
        return BASE / 'opencode_pseudocode_to_opencode_20260906', STAGED / 'opencode-pseudocode-to-opencode-20260906'
    if panel == 'fullcodedev':
        return BASE / 'opencode_original_full_concurrency_20260906', STAGED / 'opencode-original-full-concurrency-20260906'
    if panel == 'generaldev':
        return BASE / 'opencode_pseudocode_generalization_20260906', STAGED / 'opencode-pseudocode-generalization-20260906'
    if panel == 'iterativedev':
        return BASE / 'opencode_pseudocode_iterative_20260906', STAGED / 'opencode-pseudocode-iterative-20260906'
    if panel == 'twopassdev':
        return BASE / 'opencode_pseudocode_two_pass_20260906', STAGED / 'opencode-pseudocode-two-pass-20260906'
    if panel == 'compileddev':
        return BASE / 'opencode_pseudocode_compiled_20260906', STAGED / 'opencode-pseudocode-compiled-20260906'
    if panel == 'revalidateddev':
        return BASE / 'opencode_arclang_revalidated_20260906', STAGED / 'opencode-arclang-revalidated-20260906'
    if panel == 'arclangdev':
        return BASE / 'opencode_arclangdev_retry1_20260906', STAGED / 'opencode-arclangdev-retry1-20260906'
    if panel == 'airvdev':
        return BASE / 'opencode_airvdev_retry1_20260906', STAGED / 'opencode-airvdev-retry1-20260906'
    if panel == 'portfoliodev':
        return BASE / 'opencode_portfoliodev_retry1_20260906', STAGED / 'opencode-portfoliodev-retry1-20260906'
    if panel == 'strategydev':
        return BASE / 'opencode_strategydev_retry1_20260906', STAGED / 'opencode-strategydev-retry1-20260906'
    if panel == 'relaxeddev':
        return BASE / 'opencode_relaxeddev_20260906', STAGED / 'opencode-relaxeddev-20260906'
    if panel == 'singledev':
        return BASE / 'opencode_singledev_20260906', STAGED / 'opencode-singledev-20260906'
    if panel in ('fastdev', 'fasteval'):
        return BASE / f'opencode_board_encoding_{panel}_retry1_20260905', STAGED / f'opencode-board-encoding-{panel}-retry1-20260905'
    if panel in ('pseudodev', 'pseudoeval'):
        return BASE / f'opencode_board_encoding_{panel}_retry3_20260905', STAGED / f'opencode-board-encoding-{panel}-retry3-20260905'
    if panel in ('wave2dev', 'wave2eval', 'pseudodev', 'pseudoeval', 'fastdev', 'fasteval'):
        return BASE / f'opencode_board_encoding_{panel}_20260905', STAGED / f'opencode-board-encoding-{panel}-20260905'
    if panel == 'eval15':
        return BASE / 'opencode_board_encoding_eval15_20260905', STAGED / 'opencode-board-encoding-eval15-20260905'
    return BASE / f'opencode_board_encoding_{panel}_retry1_20260905', STAGED / f'opencode-board-encoding-{panel}-retry1-20260905'


def frozen_snapshot(arm, started):
    if not (arm / 'GENERATION_FROZEN').exists():
        return None
    candidates = []
    for receipt in sorted((arm / 'publication_observations').glob('*.receipt.json')):
        item = read(receipt)
        if item['observed_unix'] <= started + 3600:
            candidates.append((item['observed_unix'], receipt, item))
    if not candidates:
        return {'submission': {}, 'observed_unix': None}
    _, receipt, item = sorted(candidates, key=lambda x: x[0])[-1]
    path = receipt.with_name(receipt.name.replace('.receipt.json', '.submission.json'))
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != item['submission_sha256']:
        raise ValueError('Frozen publication hash mismatch')
    return {'submission': json.loads(raw), 'observed_unix': item['observed_unix'],
            'submission_sha256': item['submission_sha256'], 'receipt_path': str(receipt),
            'receipt_sha256': hashlib.sha256(receipt.read_bytes()).hexdigest()}


def recorded_tokens(records):
    if not records:
        return None
    # Group records repeat the shared stages for each query: use one task copy.
    stages = records[0].get('stages', [])
    usages = [s.get('model_result', {}).get('usage', {}) for s in stages]
    known = []
    for usage in usages:
        if 'input_tokens' in usage and 'output_tokens' in usage:
            known.append((usage['input_tokens'], usage['output_tokens']))
        elif 'prompt_tokens' in usage and 'completion_tokens' in usage:
            known.append((usage['prompt_tokens'], usage['completion_tokens']))
    if not known:
        return None
    inp = sum(u[0] for u in known)
    out = sum(u[1] for u in known)
    return {'input': inp, 'output': out, 'total': inp + out,
            'reported_stages': len(known), 'stages': len(stages)}


def outer_airv_stats(payload, concurrency, running=False):
    metadata = payload.get('metadata') or {}
    attempts = metadata.get('outer_airv_attempts') or []
    completion = metadata.get('outer_airv_completion') or {}
    if not attempts and not completion and not running:
        return None
    token_rows = [recorded_tokens(attempt.get('raw_records') or []) for attempt in attempts]
    token_rows = [row for row in token_rows if row]
    tokens = {key: sum(row[key] for row in token_rows) for key in ('input', 'output', 'total')}
    tokens['reported_attempts'] = len(token_rows)
    tokens['per_reported_attempt'] = tokens['total'] / len(token_rows) if token_rows else None
    high = int(completion.get('high_priority_queued') or 0)
    low = int(completion.get('diversity_queued') or 0)
    active_before_refill = int(completion.get('active_workers', concurrency if running else 0) or 0)
    # The runner checkpoints immediately before submitting the replacement job.
    # During a live run, one queued replacement therefore occupies the freed slot.
    refill = 1 if running and high + low > 0 and active_before_refill < concurrency else 0
    return {
        'attempt_count': len(attempts),
        'training_verified_attempt_count': sum(attempt.get('training_verified') is True for attempt in attempts),
        'tasks_with_verified_candidate': completion.get('tasks_with_verified_candidate') or [],
        'high_priority_queued': high,
        'diversity_queued': low,
        'active_workers_checkpoint': active_before_refill,
        'active_workers_after_refill': min(concurrency, active_before_refill + refill),
        'tokens': tokens,
    }


def collect():
    now = time.time()
    result = {'observed_unix': now, 'panels': {}, 'query_labels_read': False}
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True)
    result['gpu'] = gpu.stdout.strip()
    def unit_state(unit):
        proc = subprocess.run(
            ['systemctl', 'show', unit, '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'],
            capture_output=True,
            text=True,
        )
        return dict(line.split('=', 1) for line in proc.stdout.splitlines() if '=' in line)
    qwen_model = Path('/lambda/nfs/east-3/arc2026-drm/models/Qwen-Qwen3.5-9B-c2022362')
    qwen_provision = STAGED / 'qwen35-9b-provision-20260906'
    result['qwen9b_setup'] = {
        'current_queue_complete': (BASE / 'opencode_pseudocode_to_opencode_v34_20260906/ALL_ARMS_FROZEN').exists(),
        'download': unit_state('arc-qwen35-9b-download-20260906.service'),
        'download_started': qwen_model.exists(),
        'download_receipt': read(qwen_model / 'DOWNLOAD_COMPLETE.json'),
        'provision': unit_state('arc-qwen35-9b-provision-smoke-20260906.service'),
        'provision_receipt': read(qwen_provision / 'PROVISION_SMOKE_COMPLETE.json'),
    }
    def user_unit_state(unit):
        proc = subprocess.run(
            ['systemctl', '--user', 'show', unit, '-p', 'ActiveState', '-p', 'SubState', '-p', 'MainPID', '-p', 'Result'],
            capture_output=True,
            text=True,
        )
        return dict(line.split('=', 1) for line in proc.stdout.splitlines() if '=' in line)
    distill_train_root = BASE / 'qwen35_9b_pseudocode_distill_train_v1_20260906'
    distill_epoch1_root = BASE / 'qwen35_9b_pseudocode_distill_train_epoch1_v2_20260906'
    distill_dpo_root = BASE / 'qwen35_9b_pseudocode_dpo_v1_20260906'
    distill_grpo_root = BASE / 'qwen35_9b_arc_grpo_train_v3_20260906'
    qwen38_grpo_root = BASE / 'qwen38_27b_arc_grpo_v8_20260907'
    distill_epoch1_progress = None
    try:
        for line in reversed((distill_epoch1_root / 'training.log').read_text().splitlines()):
            candidate = json.loads(line)
            if isinstance(candidate, dict) and 'update' in candidate:
                distill_epoch1_progress = candidate
                break
    except (OSError, ValueError, json.JSONDecodeError):
        pass
    result['qwen9b_distillation'] = {
        'teacher': user_unit_state('arc-qwen38-27b-pseudocode-distill-teacher-v1-20260906.service'),
        'training': user_unit_state('arc-qwen35-9b-pseudocode-distill-train-v1-20260906.service'),
        'corpus_receipt': read(distill_train_root / 'corpus/receipt.json'),
        'training_receipt': read(distill_train_root / 'training/TRAINING_COMPLETE.json'),
        'training_frozen': (distill_train_root / 'TRAINING_FROZEN').exists(),
        'evaluation': user_unit_state('arc-qwen35-9b-pseudocode-distill-eval-v1-20260906.service'),
        'evaluation_c32': user_unit_state('arc-qwen35-9b-pseudocode-distill-eval-c32-v2-20260906.service'),
        'training_epoch1': user_unit_state('arc-qwen35-9b-pseudocode-distill-train-epoch1-v2-20260906.service'),
        'training_epoch1_progress': distill_epoch1_progress,
        'training_epoch1_receipt': read(distill_epoch1_root / 'training/TRAINING_COMPLETE.json'),
        'training_dpo': user_unit_state('arc-qwen35-9b-pseudocode-dpo-v1-20260906.service'),
        'training_dpo_progress': read(distill_dpo_root / 'progress.json'),
        'training_dpo_corpus_receipt': read(distill_dpo_root / 'corpus/receipt.json'),
        'training_dpo_receipt': read(distill_dpo_root / 'training/TRAINING_COMPLETE.json'),
        'training_grpo': unit_state('arc-qwen35-9b-arc-grpo-train-v3-20260906.service'),
        'training_grpo_progress': read(distill_grpo_root / 'training/PROGRESS.json'),
        'training_grpo_split_receipt': read(distill_grpo_root / 'training/SPLIT_RECEIPT.json'),
        'training_grpo_rollout_receipt': read(distill_grpo_root / 'ROLLOUTS_COMPLETE.json'),
        'training_grpo_receipt': read(distill_grpo_root / 'training/TRAINING_COMPLETE.json'),
        'training_grpo27': unit_state('arc-qwen38-27b-arc-grpo-train-smoke-v8-20260907.service'),
        'training_grpo27_progress': read(qwen38_grpo_root / 'training/PROGRESS.json') or read(qwen38_grpo_root / 'rollouts/PROGRESS.json'),
        'training_grpo27_rollout_receipt': read(BASE / 'qwen38_27b_arc_grpo_v4_20260907/rescore/RESCORE_COMPLETE.json'),
    }
    for panel in ('development', 'confirmation', 'eval15', 'wave2dev', 'wave2eval', 'pseudodev', 'pseudoeval', 'fastdev', 'fasteval', 'singledev', 'relaxeddev', 'strategydev', 'arclangdev', 'revalidateddev', 'compileddev', 'twopassdev', 'iterativedev', 'generaldev', 'fullcodedev', 'hybriddev', 'guideddev', 'seededdev', 'inventorydev', 'seededconfirm', 'seededeval', *SEEDED_EVAL_BATCHES, 'parserdev', *SEEDED_HOLDOUT_BATCHES, 'headroomdev', 'rewritedev', 'qwen9bdev', 'qwen9bthroughput', 'qwen9bdirect', 'qwen9bairv', 'qwen27bairv', 'distillteacher', 'distilleval', 'distill32', 'distilllong', 'distilldirect', 'distillepoch1', 'distilldpo', 'grpoeval', 'joint27eval15', 'airveval15', 'evalmatcheddev', 'dualairvdev', 'residualdev', 'dualeval15', 'thirdseeddev', 'tripleeval15', 'originaleval15'):
        root, bundle = locations(panel)
        tasks = read(bundle / 'challenges.json', {})
        state = service(panel)
        encodings = ['digits', 'lowercase', 'uppercase']
        if panel in ('wave2dev', 'wave2eval'):
            encodings = ['digits', 'border_case', 'punctuation']
        if panel in ('pseudodev', 'pseudoeval'):
            encodings = ['pseudocode']
        if panel in ('fastdev', 'fasteval'):
            encodings = ['fast', 'screened']
        if panel in ('singledev', 'relaxeddev'):
            encodings = ['single', 'integrated']
        if panel == 'strategydev':
            encodings = ['review', 'punctuation', 'lowercase']
        if panel == 'portfoliodev':
            encodings = ['portfolio']
        if panel == 'airvdev':
            encodings = ['rot90', 'flip_h', 'transpose']
        if panel == 'arclangdev':
            encodings = ['arclang']
        if panel == 'revalidateddev':
            encodings = ['revalidated']
        if panel == 'compileddev':
            encodings = ['compiled']
        if panel == 'twopassdev':
            encodings = ['two_pass']
        if panel == 'iterativedev':
            encodings = ['iterative']
        if panel == 'generaldev':
            encodings = ['general']
        if panel == 'fullcodedev':
            encodings = ['original']
        if panel == 'hybriddev':
            encodings = ['hybrid']
        if panel == 'guideddev':
            encodings = ['guided']
        if panel == 'seededdev':
            encodings = ['seeded']
        if panel == 'evalmatcheddev':
            encodings = ['evalmatched']
        if panel == 'dualairvdev':
            encodings = ['candidate']
        if panel == 'dualeval15':
            encodings = ['candidate']
        if panel == 'thirdseeddev':
            encodings = ['candidate']
        if panel == 'tripleeval15':
            encodings = ['candidate']
        if panel == 'originaleval15':
            encodings = ['original']
        if panel == 'residualdev':
            encodings = ['residual']
        if panel == 'inventorydev':
            encodings = ['inventory']
        if panel == 'seededconfirm':
            encodings = ['seededc']
        if panel == 'seededeval':
            encodings = ['seedede']
        if panel in SEEDED_EVAL_BATCHES:
            encodings = [f'seedede{SEEDED_EVAL_BATCHES[panel]}']
        if panel == 'parserdev':
            encodings = ['parser']
        if panel in SEEDED_HOLDOUT_BATCHES:
            encodings = [f'holdout{SEEDED_HOLDOUT_BATCHES[panel]}']
        if panel == 'headroomdev':
            encodings = ['headroom']
        if panel == 'rewritedev':
            encodings = ['rewrite']
        if panel == 'qwen9bdev':
            encodings = ['original9b', 'best9b', 'mixed27to9', 'direct9to27']
        if panel in ('qwen9bthroughput', 'qwen9bdirect', 'qwen9bairv'):
            encodings = ['digits9b', 'punctuation9b', 'lowercase9b', 'uppercase9b']
        if panel == 'qwen27bairv':
            encodings = ['digits27b']
        if panel == 'distillteacher':
            encodings = ['teacher27b']
        if panel in ('distilleval', 'distill32'):
            encodings = ['base9b', 'distill5', 'distill10']
        if panel == 'distilllong':
            encodings = ['distill5']
        if panel == 'distilldirect':
            encodings = ['distill5']
        if panel == 'distillepoch1':
            encodings = ['epoch1think', 'epoch1direct']
        if panel == 'distilldpo':
            encodings = ['dpo']
        if panel == 'grpoeval':
            encodings = ['grpo12']
        if panel == 'joint27eval15':
            encodings = ['candidate']
        if panel == 'airveval15':
            encodings = ['airv27b']
        if panel in ('confirmation', 'eval15'):
            selected = root / 'SELECTED_ENCODING'
            encodings = ['digits', selected.read_text().strip()] if selected.exists() else []
        arms = []
        panel_cancellation = read(root / 'CANCELLED.json')
        one_seed_panels = (*SEEDED_HOLDOUT_BATCHES, 'qwen9bdev', 'qwen9bthroughput', 'qwen9bdirect', 'qwen9bairv', 'qwen27bairv', 'distillteacher', 'distilleval', 'distill32', 'distilllong', 'distilldirect', 'distillepoch1', 'distilldpo', 'grpoeval', 'joint27eval15', 'airveval15', 'evalmatcheddev', 'dualairvdev', 'residualdev', 'dualeval15', 'thirdseeddev', 'tripleeval15', 'originaleval15')
        for rep in ((0,) if panel in one_seed_panels else (0, 1)):
            for encoding in encodings:
                name = f'{encoding}-r{rep}'; arm = root / name
                frozen = (arm / 'GENERATION_FROZEN').exists()
                status = 'queued'
                if ((arm / 'SKIPPED.json').exists() or (arm / 'CANCELLED.json').exists()
                        or (panel_cancellation and not frozen)):
                    status = 'cancelled'
                elif frozen:
                    status = 'frozen'
                elif (arm / 'FAILED').exists() or (arm / 'FAILED.json').exists():
                    status = 'failed'
                elif state.get('ActiveState') == 'failed':
                    # A downstream unit can fail its predecessor gate before it
                    # creates an arm directory.  Showing that as queued hides a
                    # dead queue and leaves the dashboard looking healthy.
                    status = 'failed'
                elif arm.exists():
                    status = 'running' if state.get('ActiveState') in ('active', 'activating') and int(state.get('MainPID', 0)) > 0 else 'stopped'
                started_path = arm / 'GLOBAL_STARTED_UNIX'
                try:
                    started = float(started_path.read_text()) if started_path.exists() else None
                except (OSError, ValueError):
                    started = started_path.stat().st_mtime if started_path.exists() else None
                end = now
                if frozen:
                    frozen_path = arm / 'GENERATION_FROZEN'
                    recovered_publication = read(arm / 'FROZEN_PUBLICATION_RECEIPT.json', {})
                    if recovered_publication.get('published_unix') is not None:
                        end = float(recovered_publication['published_unix'])
                    else:
                        try:
                            end = datetime.fromisoformat(frozen_path.read_text().strip()).timestamp()
                        except (OSError, ValueError):
                            end = frozen_path.stat().st_mtime
                cancellation = read(arm / 'CANCELLED.json')
                if cancellation:
                    end = cancellation['cancelled_unix']
                payload = read(arm / 'pilot/records.json', {})
                records = payload.get('records', [])
                outer_attempts = (payload.get('metadata') or {}).get('outer_airv_attempts') or []
                rows = []
                for tid, task in tasks.items():
                    recs = [r for r in records if r.get('task_id') == tid]
                    task_outer_attempts = [attempt for attempt in outer_attempts if attempt.get('task_id') == tid]
                    scratch = arm / 'pilot/scratch' / ('scratch_' + tid)
                    phase = 'queued'
                    if status == 'cancelled':
                        phase = 'cancelled'
                    if len(recs) == len(task['test']):
                        phase = 'complete'
                    elif task_outer_attempts:
                        phase = 'AIRV sampling'
                    elif scratch.exists():
                        if encoding in ('hybrid', 'guided') and not (scratch / '.sandbox/opencode.raw.stdout').exists():
                            phase = 'pseudocode'
                        elif (encoding in ('seeded', 'inventory', 'seededc', 'seedede', 'parser', 'headroom', 'rewrite', 'best9b', 'mixed27to9', 'direct9to27', 'digits9b', 'punctuation9b', 'lowercase9b', 'uppercase9b', 'base9b', 'distill5', 'distill10') or encoding.startswith(('seedede', 'holdout'))) and not (scratch / '.sandbox/opencode.raw.stdout').exists():
                            if (scratch / 'PSEUDOCODE_REASONING_CODE_REWRITE_PROMPT.txt').exists():
                                phase = 'reasoning code rewrite'
                            elif (scratch / 'PSEUDOCODE_CODE_SEED_PROMPT.txt').exists():
                                phase = 'code seed'
                            else:
                                phase = 'pseudocode'
                        else:
                            phase = 'finalizing' if (scratch / 'solver_done.json').exists() else 'code'
                        if encoding in ('pseudocode', 'fast', 'screened', 'single', 'integrated', 'review', 'punctuation', 'lowercase', 'portfolio', 'rot90', 'flip_h', 'transpose', 'arclang', 'revalidated', 'compiled', 'two_pass', 'iterative', 'general'):
                            committed = (scratch / 'PSEUDOCODE_COMMITTED.json').exists() or (scratch / 'PROGRAM_COMMITTED.json').exists()
                            phase = ('sandboxed execution' if encoding in ('compiled', 'two_pass', 'iterative', 'general') else 'direct grids') if committed else 'pseudocode'
                    if status in ('failed', 'stopped') and phase not in ('complete', 'queued'):
                        phase = 'interrupted'
                    if status == 'cancelled' and phase != 'complete':
                        phase = 'cancelled'
                    events = scratch / '.sandbox/opencode.raw.stdout'
                    def reconstruction(record):
                        if record.get('training_reconstruction_score') is not None:
                            return (record['training_reconstruction_score'],
                                    record.get('training_reconstruction_exact_pairs'))
                        try:
                            evaluation = json.loads(record.get('content', '{}'))['evaluations'][0]
                            return evaluation['mean_score'], sum(score == 1 for score in evaluation['scores'])
                        except (IndexError, KeyError, TypeError, ValueError, json.JSONDecodeError):
                            return None
                    reconstructions = [value for value in map(reconstruction, recs) if value]
                    training_scores = [value[0] for value in reconstructions]
                    training_exact = [value[1] for value in reconstructions if value[1] is not None]
                    rows.append({'task_id': tid, 'phase': phase, 'queries': len(task['test']),
                        'airv_samples': len(task_outer_attempts),
                        'airv_verified_samples': sum(attempt.get('training_verified') is True for attempt in task_outer_attempts),
                        'tokens': recorded_tokens(recs),
                        'committed_predictions': [{'attempt_1': r.get('attempt_1'), 'attempt_2': r.get('attempt_2')} for r in sorted(recs, key=lambda r: r['test_index'])] if phase == 'complete' else None,
                        'completed_queries': len(recs), 'training_ok': all(r.get('training_ok_final') is True for r in recs) if recs and any(r.get('training_ok_final') is not None for r in recs) else None,
                        'training_reconstruction_score': min(training_scores) if training_scores else None,
                        'training_reconstruction_exact_pairs': min(training_exact) if training_exact else None,
                        'training_reconstruction_pairs': len(task['train']) if training_scores else None,
                        'protocol_clean': all(r.get('audit', {}).get('protocol_clean') is True for r in recs) if recs else None,
                        'seconds': max((r.get('seconds', 0) for r in recs), default=None),
                        'last_activity_unix': events.stat().st_mtime if events.exists() else None})
                known_tokens = [r['tokens'] for r in rows if r['tokens'] is not None]
                token_totals = {k: sum(t[k] for t in known_tokens) for k in ('input', 'output', 'total')}
                if panel in ('dualairvdev', 'dualeval15'):
                    airv_token_rows = [recorded_tokens(attempt.get('raw_records') or []) for attempt in outer_attempts]
                    airv_token_rows = [row for row in airv_token_rows if row]
                    for key in ('input', 'output', 'total'):
                        token_totals[key] += sum(row[key] for row in airv_token_rows)
                token_totals['reported_tasks'] = len(known_tokens)
                token_totals['per_reported_task'] = token_totals['total'] / len(known_tokens) if known_tokens else None
                default_concurrency = (45 if panel == 'joint27eval15' else 6 if panel == 'residualdev' else 30 if panel in ('airveval15', 'dualairvdev', 'dualeval15', 'tripleeval15') else 120 if panel == 'distilleval' else 64 if panel == 'distilldirect' else 32 if panel in ('distill32', 'distillepoch1', 'distilldpo', 'grpoeval') else 15 if panel == 'originaleval15' else 16 if panel in ('distilllong', 'thirdseeddev') else (len(tasks) if panel in ('pseudodev', 'pseudoeval', 'fastdev', 'fasteval', 'singledev', 'relaxeddev', 'strategydev', 'portfoliodev', 'airvdev', 'arclangdev', 'revalidateddev', 'compileddev', 'twopassdev', 'iterativedev', 'generaldev', 'fullcodedev', 'hybriddev', 'guideddev', 'seededdev', 'inventorydev', 'seededconfirm', 'seededeval', *SEEDED_EVAL_BATCHES, 'parserdev', *SEEDED_HOLDOUT_BATCHES, 'headroomdev', 'rewritedev', 'qwen9bdev', 'qwen9bthroughput', 'qwen9bdirect', 'qwen9bairv', 'qwen27bairv', 'distillteacher', 'evalmatcheddev', 'dualairvdev', 'dualeval15') else 4))
                concurrency = read(arm / 'EXECUTION_SETTINGS.json', {}).get('concurrency', default_concurrency)
                arms.append({'name': name, 'encoding': encoding, 'replicate': rep, 'status': status,
                    'concurrency': concurrency,
                    'tokens': token_totals,
                    'outer_airv': outer_airv_stats(payload, concurrency, status == 'running') if panel in ('qwen9bairv', 'qwen27bairv', 'distillteacher', 'distilleval', 'distill32', 'distilllong', 'distilldirect', 'distillepoch1', 'distilldpo', 'airveval15', 'dualairvdev', 'dualeval15') else None,
                    'final_submission': read(arm / 'pilot/submission.json') if frozen else None,
                    'frozen_snapshot': frozen_snapshot(arm, started) if frozen else None,
                    'elapsed_seconds': end - started if started else 0, 'started_unix': started,
                    'tasks': rows, 'total_tasks': len(tasks), 'completed_tasks': sum(t['phase'] == 'complete' for t in rows),
                    'completed_queries': len(records), 'total_queries': sum(len(t['test']) for t in tasks.values())})
        result['panels'][panel] = {'service': state, 'all_frozen': (root / 'ALL_ARMS_FROZEN').exists(), 'arms': arms}
    return result


def detail(panel, name, tid):
    if panel not in ('development', 'confirmation', 'eval15', 'wave2dev', 'wave2eval', 'pseudodev', 'pseudoeval', 'fastdev', 'fasteval', 'singledev', 'relaxeddev', 'strategydev', 'arclangdev', 'revalidateddev', 'compileddev', 'twopassdev', 'iterativedev', 'generaldev', 'fullcodedev', 'hybriddev', 'guideddev', 'seededdev', 'inventorydev', 'seededconfirm', 'seededeval', *SEEDED_EVAL_BATCHES, 'parserdev', *SEEDED_HOLDOUT_BATCHES, 'headroomdev', 'rewritedev', 'qwen9bdev', 'qwen9bthroughput', 'qwen9bdirect', 'qwen9bairv', 'qwen27bairv', 'distillteacher', 'distilleval', 'distill32', 'distilllong', 'distilldirect', 'distillepoch1', 'distilldpo', 'grpoeval', 'joint27eval15', 'airveval15', 'evalmatcheddev', 'dualairvdev', 'residualdev', 'dualeval15', 'thirdseeddev', 'tripleeval15', 'originaleval15', 'portfoliodev', 'airvdev') or not re.fullmatch(r'(digits|lowercase|uppercase|border_case|punctuation|pseudocode|fast|screened|single|integrated|review|portfolio|rot90|flip_h|transpose|arclang|revalidated|compiled|two_pass|iterative|general|original|hybrid|guided|seeded|inventory|seededc|seedede[2-6]?|parser|holdout[12]|headroom|rewrite|original9b|best9b|mixed27to9|direct9to27|digits9b|punctuation9b|lowercase9b|uppercase9b|digits27b|teacher27b|base9b|distill5|distill10|epoch1think|epoch1direct|dpo|grpo12|evalmatched|candidate|airv27b|residual)-r[01]', name) or not re.fullmatch(r'[0-9a-f]{8}', tid):
        raise ValueError('Invalid task selection')
    root, bundle = locations(panel)
    tasks = read(bundle / 'challenges.json', {})
    if tid not in tasks:
        raise ValueError('Task is outside this panel')
    arm = root / name
    scratch = arm / 'pilot/scratch' / ('scratch_' + tid)
    payload = read(arm / 'pilot/records.json', {})
    records = [r for r in payload.get('records', []) if r.get('task_id') == tid]
    outer_attempts = [attempt for attempt in (payload.get('metadata') or {}).get('outer_airv_attempts', [])
                      if attempt.get('task_id') == tid]
    def text_file(path, limit=100000):
        try:
            with path.open() as f:
                f.seek(0, 2)
                size = f.tell()
                f.seek(max(0, size - limit))
                return ('[Earlier text omitted]\n' if size > limit else '') + f.read()
        except (OSError, UnicodeError):
            return ''
    return {'task_id': tid, 'panel': panel, 'arm': name, 'task': tasks[tid],
            'generation_frozen': (arm / 'GENERATION_FROZEN').exists(),
            'records': records, 'outer_airv_attempts': outer_attempts,
            'readme': text_file(scratch / 'README.md'),
            'pseudocode_committed': (read(scratch / 'PSEUDOCODE_COMMITTED.json')
                                     or read(scratch / 'PROGRAM_COMMITTED.json')),
            'pseudocode_stages': read(scratch / 'stages.json'),
            'live_output': text_file(scratch / '.sandbox/opencode.raw.stdout'),
            'live_solver': text_file(scratch / 'solver.py'),
            'observed_unix': time.time()}


if __name__ == '__main__':
    print(json.dumps(detail(*sys.argv[1:]) if len(sys.argv) > 1 else collect()))
