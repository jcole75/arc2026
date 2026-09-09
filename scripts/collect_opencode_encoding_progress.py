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


def read_jsonl(path):
    """Return complete JSON rows while tolerating a concurrently written tail."""
    rows = []
    try:
        with path.open() as handle:
            for line in handle:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        pass
    return rows


def completed_grpo_summaries(path):
    """Summarize groups already committed to an offline GRPO training journal."""
    grouped = {}
    for row in read_jsonl(path):
        task_id = row.get('task_id')
        if not task_id:
            continue
        grouped.setdefault(task_id, []).append(row)
    summaries = []
    for task_id, rows in grouped.items():
        scores = [row.get('score') or {} for row in rows]
        summaries.append({
            'task_id': task_id,
            'group': rows[0].get('group'),
            'rewards': [float(score.get('reward', 0)) for score in scores],
            'exact_demo_samples': sum(score.get('all_demonstrations_exact') is True for score in scores),
            'exact_query_samples': sum(score.get('all_heldout_exact') is True for score in scores),
            'skipped_zero_reward_variance': False,
        })
    return summaries


def grpo_optimizer_view(progress, rollout_rows):
    """Compact, label-safe optimizer evidence for the live dashboard card."""
    summaries = progress.get('task_summaries') or []
    last = progress.get('last_group') or (summaries[-1] if summaries else {})
    groups_complete = progress.get('groups_complete')
    if groups_complete is None:
        groups_complete = (progress.get('groups', len(summaries))
                           if progress.get('status') == 'complete' else len(summaries))
    rewards = [float(value) for value in last.get('rewards', [])]
    completion_tokens = [int(value) for value in last.get('completion_tokens', [])]
    return {
        'groups_complete': int(groups_complete or 0),
        'groups_planned': int(progress.get('groups_planned', progress.get('groups', 0)) or 0),
        'updates': int(progress.get('updates', progress.get('optimizer_updates', 0)) or 0),
        'elapsed_seconds': progress.get('elapsed_seconds'),
        'samples_committed': len(rollout_rows),
        'last_group': ({
            'group': last.get('group'),
            'task_id': last.get('task_id'),
            'rewards': rewards,
            'reward_min': min(rewards) if rewards else None,
            'reward_max': max(rewards) if rewards else None,
            'completion_tokens': completion_tokens,
            'completion_tokens_total': sum(completion_tokens) if completion_tokens else None,
            'exact_demo_samples': last.get('exact_demo_samples'),
            'exact_query_samples': last.get('exact_query_samples'),
        } if last else None),
    }


def service(panel):
    if panel == 'evalsupporthard15stageonly27':
        unit = 'arc2-eval-support-fold-hard15-stagealigned-stageonly-adapter27-v1-20260907.service'
        p = subprocess.run(['systemctl', 'show', unit, '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'evalsupporthard15matchedbase27':
        unit = 'arc2-eval-support-fold-hard15-stagealigned-matched-base27-v1-20260907.service'
        p = subprocess.run(['systemctl', 'show', unit, '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'evalsupporthard15stagealignedbalancedgrpo27':
        unit = 'arc2-eval-support-fold-hard15-stagealigned-balanced-grpo27-v1-20260907.service'
        p = subprocess.run(['systemctl', 'show', unit, '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'evalsupporthard15stagealignedgrpo27':
        unit = 'arc2-eval-support-fold-hard15-stagealigned-grpo27-v1-20260907.service'
        p = subprocess.run(['systemctl', 'show', unit, '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'evalsupportstagealigned':
        unit = 'arc-qwen38-27b-stage-aligned-grpo-rollouts-v1-20260907.service'
        p = subprocess.run(['systemctl', 'show', unit, '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'evalsupporthard15grpo27':
        unit = 'arc2-eval-support-fold-hard15-evalsupport-grpo27-v1-20260907.service'
        p = subprocess.run(['systemctl', 'show', unit, '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'evalsupporthard15base27rewrite':
        unit = 'arc2-eval-support-fold-hard15-base27-rewrite-v1-20260907.service'
        p = subprocess.run(['systemctl', 'show', unit, '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'evalsupporthard15base27':
        unit = 'arc2-eval-support-fold-hard15-base27-v1-20260907.service'
        p = subprocess.run(['systemctl', 'show', unit, '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        return dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if panel == 'evalsupporthard15':
        unit = 'arc2-eval-support-fold-hard15-v1-20260907.service'
        p = subprocess.run(['systemctl', 'show', unit, '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        current = dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
        jobs = subprocess.run(['systemctl', 'list-jobs', '--no-legend'], capture_output=True, text=True)
        if unit in jobs.stdout and current.get('ActiveState') == 'inactive':
            current.update(ActiveState='activating', Result='queued')
        return current
    if panel == 'hardmixeddev':
        unit = 'arc-qwen35-9b-reasoning-distill-hard-mixed16-v1-20260907.service'
        p = subprocess.run(['systemctl', 'show', unit, '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        current = dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
        jobs = subprocess.run(['systemctl', 'list-jobs', '--no-legend'], capture_output=True, text=True)
        if unit in jobs.stdout and current.get('ActiveState') == 'inactive':
            current.update(ActiveState='activating', Result='queued')
        return current
    if panel == 'distillfrontiereval15':
        unit='arc-qwen-distilled-frontier-eval-stratified15-v1-20260907.service'
        p=subprocess.run(['systemctl','show',unit,'-p','ActiveState','-p','MainPID','-p','Result'],capture_output=True,text=True);current=dict(line.split('=',1) for line in p.stdout.splitlines() if '=' in line);jobs=subprocess.run(['systemctl','list-jobs','--no-legend'],capture_output=True,text=True)
        if unit in jobs.stdout and current.get('ActiveState')=='inactive':current.update(ActiveState='activating',Result='queued')
        return current
    if panel == 'concise9beval':
        unit='arc-qwen35-9b-concise-reasoning-distill-eval-v1-20260907.service'
        p=subprocess.run(['systemctl','show',unit,'-p','ActiveState','-p','MainPID','-p','Result'],capture_output=True,text=True);current=dict(line.split('=',1) for line in p.stdout.splitlines() if '=' in line);jobs=subprocess.run(['systemctl','list-jobs','--no-legend'],capture_output=True,text=True)
        if unit in jobs.stdout and current.get('ActiveState')=='inactive':current.update(ActiveState='activating',Result='queued')
        return current
    if panel == 'direct27eval':
        unit = 'arc-qwen38-27b-pseudocode-direct-self-distill-eval-v1-20260907.service'
        p = subprocess.run(['systemctl','show',unit,'-p','ActiveState','-p','MainPID','-p','Result'],capture_output=True,text=True)
        current = dict(line.split('=',1) for line in p.stdout.splitlines() if '=' in line)
        jobs=subprocess.run(['systemctl','list-jobs','--no-legend'],capture_output=True,text=True)
        if unit in jobs.stdout and current.get('ActiveState')=='inactive': current.update(ActiveState='activating',Result='queued')
        return current
    if panel == 'reasondistilleval15':
        unit = 'arc-qwen35-9b-reasoning-distill-eval-stratified15-v1-20260907.service'
        p = subprocess.run(['systemctl', 'show', unit, '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        current = dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
        jobs = subprocess.run(['systemctl', 'list-jobs', '--no-legend'], capture_output=True, text=True)
        if unit in jobs.stdout and current.get('ActiveState') == 'inactive':
            current['ActiveState'] = 'activating'
            current['Result'] = 'queued'
        return current
    if panel == 'reasondistilleval':
        unit = 'arc-qwen35-9b-grpo-teacher-reasoning-distill-eval-v1-20260907.service'
        p = subprocess.run(['systemctl', 'show', unit, '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        current = dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
        jobs = subprocess.run(['systemctl', 'list-jobs', '--no-legend'], capture_output=True, text=True)
        if unit in jobs.stdout and current.get('ActiveState') == 'inactive':
            current['ActiveState'] = 'activating'
            current['Result'] = 'queued'
        return current
    if panel == 'distillteachergrpo':
        unit = 'arc-qwen38-27b-grpo-distillation-teacher-v1-20260907.service'
        p = subprocess.run(['systemctl', 'show', unit, '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        current = dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
        jobs = subprocess.run(['systemctl', 'list-jobs', '--no-legend'], capture_output=True, text=True)
        if unit in jobs.stdout and current.get('ActiveState') == 'inactive':
            current['ActiveState'] = 'activating'
            current['Result'] = 'queued'
        return current
    if panel == 'grpo27eval':
        unit = 'arc-qwen38-27b-arc-grpo-eval-validation16-v1-20260907.service'
        p = subprocess.run(['systemctl', 'show', unit, '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Result'], capture_output=True, text=True)
        current = dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
        jobs = subprocess.run(['systemctl', 'list-jobs', '--no-legend'], capture_output=True, text=True)
        if unit in jobs.stdout and current.get('ActiveState') == 'inactive':
            current['ActiveState'] = 'activating'
            current['Result'] = 'queued'
        return current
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
    if panel == 'evalsupporthard15stageonly27':
        return (BASE / 'arc2_eval_support_fold_hard15_stagealigned_stageonly_adapter27_v1_20260907',
                STAGED / 'arc2-eval-support-fold-hard15-stagealigned-stageonly-adapter27-v1-20260907/data')
    if panel == 'evalsupporthard15matchedbase27':
        return (BASE / 'arc2_eval_support_fold_hard15_stagealigned_matched_base27_v1_20260907',
                STAGED / 'arc2-eval-support-fold-hard15-stagealigned-matched-base27-v1-20260907/data')
    if panel == 'evalsupporthard15stagealignedbalancedgrpo27':
        return (BASE / 'arc2_eval_support_fold_hard15_stagealigned_balanced_grpo27_v1_20260907',
                STAGED / 'arc2-eval-support-fold-hard15-stagealigned-balanced-grpo27-v1-20260907/data')
    if panel == 'evalsupporthard15stagealignedgrpo27':
        return (BASE / 'arc2_eval_support_fold_hard15_stagealigned_grpo27_v1_20260907',
                STAGED / 'arc2-eval-support-fold-hard15-stagealigned-grpo27-v1-20260907/data')
    if panel == 'evalsupportstagealigned':
        return (BASE / 'qwen38_27b_stage_aligned_grpo_rollouts_v1_20260907',
                STAGED / 'qwen38-27b-stage-aligned-grpo-rollouts-v1-20260907/data')
    if panel == 'evalsupporthard15grpo27':
        return (BASE / 'arc2_eval_support_fold_hard15_evalsupport_grpo27_v1_20260907',
                STAGED / 'arc2-eval-support-fold-hard15-evalsupport-grpo27-v1-20260907/data')
    if panel == 'evalsupporthard15base27rewrite':
        return (BASE / 'arc2_eval_support_fold_hard15_base27_rewrite_v1_20260907',
                STAGED / 'arc2-eval-support-fold-hard15-base27-rewrite-v1-20260907/data')
    if panel == 'evalsupporthard15base27':
        return (BASE / 'arc2_eval_support_fold_hard15_base27_v1_20260907',
                STAGED / 'arc2-eval-support-fold-hard15-base27-v1-20260907/data')
    if panel == 'evalsupporthard15':
        return (BASE / 'arc2_eval_support_fold_hard15_v1_20260907',
                STAGED / 'arc2-eval-support-fold-hard15-v1-20260907/data')
    if panel == 'hardmixeddev':
        return (BASE / 'qwen35_9b_reasoning_distill_hard_mixed16_v1_20260907',
                STAGED / 'qwen35-9b-reasoning-distill-hard-mixed16-v1-20260907/data')
    if panel == 'distillfrontiereval15':
        return (BASE/'qwen_distilled_frontier_eval_stratified15_v1_20260907',STAGED/'qwen-distilled-frontier-eval-stratified15-v1-20260907/data')
    if panel == 'concise9beval':
        return (BASE/'qwen35_9b_concise_reasoning_distill_eval_v1_20260907',STAGED/'qwen35-9b-concise-reasoning-distill-eval-v1-20260907/data')
    if panel == 'direct27eval':
        return (BASE / 'qwen38_27b_pseudocode_direct_self_distill_eval_v1_20260907', STAGED / 'qwen38-27b-pseudocode-direct-self-distill-eval-v1-20260907/data')
    if panel == 'reasondistilleval15':
        return (BASE / 'qwen35_9b_reasoning_distill_eval_stratified15_v1_20260907',
                STAGED / 'qwen35-9b-reasoning-distill-eval-stratified15-v1-20260907/data')
    if panel == 'reasondistilleval':
        return (BASE / 'qwen35_9b_grpo_teacher_reasoning_distill_eval_v1_20260907',
                STAGED / 'qwen35-9b-grpo-teacher-reasoning-distill-eval-v1-20260907/data')
    if panel == 'distillteachergrpo':
        return (BASE / 'qwen38_27b_grpo_pseudocode_distillation_teacher_v1_20260907',
                STAGED / 'qwen38-27b-grpo-distillation-teacher-v1-20260907')
    if panel == 'grpo27eval':
        return (BASE / 'qwen38_27b_arc_grpo_eval_validation16_v1_20260907',
                STAGED / 'qwen38-27b-arc-grpo-eval-validation16-v1-20260907/data')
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
    qwen38_grpo_root = BASE / 'qwen38_27b_arc_grpo_v10_20260907'
    reasoning_distill_root = BASE / 'qwen35_9b_grpo_teacher_reasoning_distill_train_v1_20260907'
    direct27_distill_root = BASE / 'qwen38_27b_pseudocode_direct_self_distill_train_v1_20260907'
    concise9b_distill_root = BASE / 'qwen35_9b_concise_reasoning_distill_train_v1_20260907'
    def last_training_progress(root):
        progress = read(root / 'training/PROGRESS.json') or read(root / 'smoke/PROGRESS.json')
        if progress:
            return progress
        try:
            for line in reversed((root / 'training.log').read_text().splitlines()):
                candidate = json.loads(line)
                if isinstance(candidate, dict) and 'update' in candidate:
                    return candidate
        except (OSError, ValueError, json.JSONDecodeError):
            pass
        return None
    distill_epoch1_progress = last_training_progress(distill_epoch1_root)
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
        'training_grpo27': unit_state('arc-qwen38-27b-arc-grpo-train-full-v10-20260907.service'),
        'training_grpo27_progress': read(qwen38_grpo_root / 'training/PROGRESS.json') or read(qwen38_grpo_root / 'rollouts/PROGRESS.json'),
        'training_grpo27_rollout_receipt': read(BASE / 'qwen38_27b_arc_grpo_v4_20260907/rescore/RESCORE_COMPLETE.json'),
        'training_reasoning_distill': unit_state('arc-qwen35-9b-grpo-teacher-reasoning-distill-train-v1-20260907.service'),
        'training_reasoning_distill_progress': last_training_progress(reasoning_distill_root),
        'training_reasoning_distill_corpus': read(reasoning_distill_root / 'corpus/receipt.json'),
        'training_reasoning_distill_receipt': read(reasoning_distill_root / 'training/TRAINING_COMPLETE.json'),
        'reasoning_distill_selection': read(BASE / 'qwen35_9b_grpo_teacher_reasoning_distill_eval_v1_20260907/SELECTION.json'),
        'training_direct27_distill': unit_state('arc-qwen38-27b-pseudocode-direct-self-distill-train-v1-20260907.service'),
        'training_direct27_distill_progress': last_training_progress(direct27_distill_root),
        'training_direct27_distill_corpus': read(direct27_distill_root / 'corpus/receipt.json'),
        'training_direct27_distill_receipt': read(direct27_distill_root / 'training/TRAINING_COMPLETE.json'),
        'training_concise9b_distill': unit_state('arc-qwen35-9b-concise-reasoning-distill-train-v1-20260907.service'),
        'training_concise9b_distill_progress': last_training_progress(concise9b_distill_root),
        'training_concise9b_distill_corpus': read(concise9b_distill_root / 'corpus/receipt.json'),
        'training_concise9b_distill_receipt': read(concise9b_distill_root / 'training/TRAINING_COMPLETE.json'),
    }
    for panel in ('development', 'confirmation', 'eval15', 'wave2dev', 'wave2eval', 'pseudodev', 'pseudoeval', 'fastdev', 'fasteval', 'singledev', 'relaxeddev', 'strategydev', 'arclangdev', 'revalidateddev', 'compileddev', 'twopassdev', 'iterativedev', 'generaldev', 'fullcodedev', 'hybriddev', 'guideddev', 'seededdev', 'inventorydev', 'seededconfirm', 'seededeval', *SEEDED_EVAL_BATCHES, 'parserdev', *SEEDED_HOLDOUT_BATCHES, 'headroomdev', 'rewritedev', 'qwen9bdev', 'qwen9bthroughput', 'qwen9bdirect', 'qwen9bairv', 'qwen27bairv', 'distillteacher', 'distillteachergrpo', 'reasondistilleval', 'reasondistilleval15', 'hardmixeddev', 'evalsupporthard15', 'evalsupporthard15base27', 'evalsupporthard15base27rewrite', 'evalsupporthard15grpo27', 'evalsupporthard15stagealignedgrpo27', 'evalsupporthard15matchedbase27', 'evalsupporthard15stageonly27', 'evalsupporthard15stagealignedbalancedgrpo27', 'evalsupportstagealigned', 'direct27eval', 'concise9beval', 'distillfrontiereval15', 'distilleval', 'distill32', 'distilllong', 'distilldirect', 'distillepoch1', 'distilldpo', 'grpoeval', 'grpo27eval', 'joint27eval15', 'airveval15', 'evalmatcheddev', 'dualairvdev', 'residualdev', 'dualeval15', 'thirdseeddev', 'tripleeval15', 'originaleval15'):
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
        if panel == 'distillteachergrpo':
            encodings = ['teachergrpo27']
        if panel == 'reasondistilleval':
            encodings = ['distill10', 'reasondistill']
        if panel == 'hardmixeddev':
            encodings = ['reasoning64_8k', 'reasoning64_4k']
        if panel == 'evalsupporthard15':
            encodings = ['concise9b']
        if panel == 'evalsupporthard15base27':
            encodings = ['base27']
        if panel == 'evalsupporthard15base27rewrite':
            encodings = ['base27rewrite']
        if panel == 'evalsupporthard15grpo27':
            encodings = ['evalsupport-grpo27']
        if panel == 'evalsupporthard15matchedbase27':
            encodings = ['stagealignedmatchedbase27']
        if panel == 'evalsupporthard15stageonly27':
            encodings = ['stagealignedstageonly27']
        if panel == 'evalsupporthard15stagealignedgrpo27':
            encodings = ['stagealigned-grpo27']
        if panel == 'evalsupporthard15stagealignedbalancedgrpo27':
            encodings = ['stagealigned-balanced-grpo27-g008', 'stagealigned-balanced-grpo27-g016',
                         'stagealigned-balanced-grpo27-g024', 'stagealigned-balanced-grpo27-g032']
        if panel == 'evalsupportstagealigned':
            encodings = ['stagealigned-base27']
        if panel == 'reasondistilleval15':
            encodings = ['step5', 'reasondistill']
        if panel == 'direct27eval':
            encodings = ['direct27u16', 'direct27u32']
        if panel == 'concise9beval':
            encodings = ['concise9b']
        if panel == 'distillfrontiereval15':
            encodings = ['direct27u16', 'direct27u32', 'reasoning9bu64', 'concise9b']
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
        if panel == 'grpo27eval':
            encodings = ['grpo27']
        if panel == 'joint27eval15':
            encodings = ['candidate']
        if panel == 'airveval15':
            encodings = ['airv27b']
        if panel in ('confirmation', 'eval15'):
            selected = root / 'SELECTED_ENCODING'
            encodings = ['digits', selected.read_text().strip()] if selected.exists() else []
        arms = []
        panel_cancellation = read(root / 'CANCELLED.json')
        one_seed_panels = (*SEEDED_HOLDOUT_BATCHES, 'qwen9bdev', 'qwen9bthroughput', 'qwen9bdirect', 'qwen9bairv', 'qwen27bairv', 'distillteacher', 'distillteachergrpo', 'reasondistilleval', 'reasondistilleval15', 'hardmixeddev', 'evalsupporthard15', 'evalsupporthard15base27', 'evalsupporthard15base27rewrite', 'evalsupporthard15grpo27', 'evalsupporthard15stagealignedgrpo27', 'evalsupporthard15matchedbase27', 'evalsupporthard15stageonly27', 'evalsupporthard15stagealignedbalancedgrpo27', 'evalsupportstagealigned', 'direct27eval', 'distillfrontiereval15', 'distilleval', 'distill32', 'distilllong', 'distilldirect', 'distillepoch1', 'distilldpo', 'grpoeval', 'joint27eval15', 'airveval15', 'evalmatcheddev', 'dualairvdev', 'residualdev', 'dualeval15', 'thirdseeddev', 'tripleeval15', 'originaleval15')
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
                        elif (encoding in ('seeded', 'inventory', 'seededc', 'seedede', 'parser', 'headroom', 'rewrite', 'best9b', 'mixed27to9', 'direct9to27', 'digits9b', 'punctuation9b', 'lowercase9b', 'uppercase9b', 'base9b', 'distill5', 'distill10', 'teacher27b', 'teachergrpo27', 'reasoning9bu64') or encoding.startswith(('seedede', 'holdout'))) and not (scratch / '.sandbox/opencode.raw.stdout').exists():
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
                default_concurrency = (30 if panel == 'distillfrontiereval15' and encoding.startswith('direct27') else 32 if panel == 'distillfrontiereval15' else 45 if panel == 'joint27eval15' else 6 if panel == 'residualdev' else 30 if panel in ('airveval15', 'dualairvdev', 'dualeval15', 'tripleeval15', 'direct27eval', 'evalsupporthard15base27', 'evalsupporthard15grpo27', 'evalsupporthard15stagealignedgrpo27', 'evalsupporthard15matchedbase27', 'evalsupporthard15stageonly27', 'evalsupporthard15stagealignedbalancedgrpo27', 'evalsupportstagealigned') else 120 if panel == 'distilleval' else 64 if panel == 'distilldirect' else 32 if panel in ('reasondistilleval', 'reasondistilleval15', 'hardmixeddev', 'evalsupporthard15', 'concise9beval', 'distill32', 'distillepoch1', 'distilldpo', 'grpoeval') else 16 if panel in ('grpo27eval', 'distillteachergrpo') else 15 if panel in ('originaleval15', 'evalsupporthard15base27rewrite') else 16 if panel in ('distilllong', 'thirdseeddev') else (len(tasks) if panel in ('pseudodev', 'pseudoeval', 'fastdev', 'fasteval', 'singledev', 'relaxeddev', 'strategydev', 'portfoliodev', 'airvdev', 'arclangdev', 'revalidateddev', 'compileddev', 'twopassdev', 'iterativedev', 'generaldev', 'fullcodedev', 'hybriddev', 'guideddev', 'seededdev', 'inventorydev', 'seededconfirm', 'seededeval', *SEEDED_EVAL_BATCHES, 'parserdev', *SEEDED_HOLDOUT_BATCHES, 'headroomdev', 'rewritedev', 'qwen9bdev', 'qwen9bthroughput', 'qwen9bdirect', 'qwen9bairv', 'qwen27bairv', 'distillteacher', 'evalmatcheddev', 'dualairvdev', 'dualeval15') else 4))
                concurrency = read(arm / 'EXECUTION_SETTINGS.json', {}).get('concurrency', default_concurrency)
                arms.append({'name': name, 'encoding': encoding, 'replicate': rep, 'status': status,
                    'concurrency': concurrency,
                    'tokens': token_totals,
                    'outer_airv': outer_airv_stats(payload, concurrency, status == 'running') if panel in ('qwen9bairv', 'qwen27bairv', 'distillteacher', 'distillteachergrpo', 'reasondistilleval', 'reasondistilleval15', 'hardmixeddev', 'evalsupporthard15', 'evalsupporthard15base27', 'evalsupporthard15base27rewrite', 'evalsupporthard15grpo27', 'evalsupporthard15stagealignedgrpo27', 'evalsupporthard15matchedbase27', 'evalsupporthard15stageonly27', 'evalsupporthard15stagealignedbalancedgrpo27', 'evalsupportstagealigned', 'direct27eval', 'concise9beval', 'distillfrontiereval15', 'distilleval', 'distill32', 'distilllong', 'distilldirect', 'distillepoch1', 'distilldpo', 'grpo27eval', 'airveval15', 'dualairvdev', 'dualeval15') else None,
                    'final_submission': read(arm / 'pilot/submission.json') if frozen else None,
                    'frozen_snapshot': frozen_snapshot(arm, started) if frozen else None,
                    'elapsed_seconds': end - started if started else 0, 'started_unix': started,
                    'tasks': rows, 'total_tasks': len(tasks), 'completed_tasks': sum(t['phase'] == 'complete' for t in rows),
                    'completed_queries': len(records), 'total_queries': sum(len(t['test']) for t in tasks.values())})
        result['panels'][panel] = {'service': state, 'all_frozen': (root / 'ALL_ARMS_FROZEN').exists(), 'arms': arms}

    # GRPO rollout collection has one row per sample rather than the ordinary
    # OpenCode records schema.  Expose it as a synthetic arm so the active-run
    # table still reports every task, reward result, token count, and worker pool.
    rollout_root = BASE / 'qwen38_27b_eval_support_grpo_v1_20260907'
    rollout_bundle = STAGED / 'qwen38-27b-eval-support-grpo-v1-20260907/data'
    rollout_tasks = read(rollout_bundle / 'evaluation_support_challenges.json', {})
    rollout_state = unit_state('arc-qwen38-27b-eval-support-grpo-rollouts-v1-20260907.service')
    rollout_rows = []
    rollout_file = rollout_root / 'rollouts/rollouts.jsonl'
    if not rollout_file.exists():
        rollout_file = rollout_root / 'rollouts/rollouts.partial.jsonl'
    try:
        samples = [json.loads(line) for line in rollout_file.read_text().splitlines() if line.strip()]
    except (OSError, ValueError, json.JSONDecodeError):
        samples = []
    frozen = (rollout_root / 'ROLLOUTS_FROZEN').exists()
    failed = (rollout_root / 'FAILED').exists()
    rollout_status = ('frozen' if frozen else 'failed' if failed else 'running'
                      if rollout_state.get('ActiveState') in ('active', 'activating') else
                      'stopped' if rollout_root.exists() else 'queued')
    task_solves = 0
    token_totals = {'input': 0, 'output': 0, 'total': 0, 'reported_tasks': 0, 'per_reported_task': None}
    for task_id, task in rollout_tasks.items():
        rows = [row for row in samples if row.get('task_id') == task_id]
        exact = any((row.get('score') or {}).get('all_queries_exact') is True for row in rows)
        task_solves += int(exact)
        usage_rows = [row.get('usage') or {} for row in rows]
        inp = sum(int(u.get('prompt_tokens', u.get('input_tokens', 0)) or 0) for u in usage_rows)
        out = sum(int(u.get('completion_tokens', u.get('output_tokens', 0)) or 0) for u in usage_rows)
        if rows:
            token_totals['reported_tasks'] += 1
        token_totals['input'] += inp; token_totals['output'] += out; token_totals['total'] += inp + out
        rollout_rows.append({
            'task_id': task_id,
            'phase': 'complete' if len(rows) == 4 else 'sampling' if rows or rollout_status == 'running' else rollout_status,
            'queries': 4,
            'completed_queries': len(rows),
            'airv_samples': len(rows),
            'airv_verified_samples': sum((row.get('score') or {}).get('all_queries_exact') is True for row in rows),
            'tokens': {'input': inp, 'output': out, 'total': inp + out} if rows else None,
            'training_ok': exact if rows else None,
            'training_reconstruction_score': max(((row.get('score') or {}).get('demo_cell_accuracy', 0) for row in rows), default=None),
            'training_reconstruction_exact_pairs': max(((row.get('score') or {}).get('demo_exact', 0) for row in rows), default=None),
            'training_reconstruction_pairs': len(task['train']),
            'protocol_clean': all(row.get('query_labels_in_prompt') is False for row in rows) if rows else None,
            'seconds': max((row.get('request_seconds', 0) for row in rows), default=None),
            'last_activity_unix': max((row.get('finished_unix', 0) for row in rows), default=None),
            'test_top1': float(exact) if rows else None,
            'test_top2': float(exact) if rows else None,
            'committed_predictions': None,
        })
    if token_totals['reported_tasks']:
        token_totals['per_reported_task'] = token_totals['total'] / token_totals['reported_tasks']
    started = (rollout_root / 'PLAN.json').stat().st_mtime if (rollout_root / 'PLAN.json').exists() else None
    end = (rollout_root / 'ROLLOUTS_FROZEN').stat().st_mtime if frozen else now
    total = len(rollout_tasks) or 32
    result['panels']['evalsupportgrpo'] = {
        'service': rollout_state,
        'all_frozen': frozen,
        'arms': [{
            'name': 'evalsupportgrpo-r0', 'encoding': 'eval-support GRPO rollouts', 'replicate': 0,
            'status': rollout_status, 'concurrency': 30, 'tokens': token_totals, 'outer_airv': None,
            'elapsed_seconds': end - started if started else 0, 'started_unix': started,
            'tasks': rollout_rows, 'total_tasks': total,
            'completed_tasks': sum(row['phase'] == 'complete' for row in rollout_rows),
            'completed_queries': len(samples), 'total_queries': 4 * total,
            'live_scores': {'top1': task_solves / total, 'top2': task_solves / total,
                            'top1_points': task_solves, 'top2_points': task_solves, 'tasks': total},
        }],
    }

    train_root = BASE / 'qwen38_27b_eval_support_grpo_train_v1_20260907'
    train_state = unit_state('arc-qwen38-27b-eval-support-grpo-train-v1-20260907.service')
    train_progress = read(train_root / 'training/PROGRESS.json', {})
    train_receipt = read(train_root / 'training/TRAINING_COMPLETE.json', {})
    summaries = train_receipt.get('task_summaries') or train_progress.get('task_summaries') or []
    by_task = {row.get('task_id'): row for row in summaries if row.get('task_id')}
    train_frozen = (train_root / 'TRAINING_FROZEN').exists()
    train_failed = (train_root / 'FAILED').exists() or train_state.get('ActiveState') == 'failed'
    train_status = ('frozen' if train_frozen else 'failed' if train_failed else 'running'
                    if train_state.get('ActiveState') in ('active', 'activating') and int(train_state.get('MainPID', 0) or 0) > 0
                    else 'queued' if not train_root.exists() else 'stopped')
    train_started = (train_root / 'TRAIN_PLAN.json').stat().st_mtime if (train_root / 'TRAIN_PLAN.json').exists() else None
    train_end = (train_root / 'TRAINING_FROZEN').stat().st_mtime if train_frozen else now
    train_rows = []
    for task_id, task in rollout_tasks.items():
        summary = by_task.get(task_id)
        train_rows.append({
            'task_id': task_id,
            'phase': 'optimized' if summary and not summary.get('skipped_zero_reward_variance') else
                     'zero-variance skipped' if summary else 'optimizing' if train_status == 'running' else train_status,
            'queries': 1, 'completed_queries': int(summary is not None),
            'airv_samples': 4 if summary else 0,
            'airv_verified_samples': int((summary or {}).get('exact_query_samples', 0)),
            'tokens': None, 'training_ok': None,
            'training_reconstruction_score': None,
            'training_reconstruction_exact_pairs': (summary or {}).get('exact_demo_samples'),
            'training_reconstruction_pairs': len(task['train']),
            'protocol_clean': True if summary else None,
            'seconds': (summary or {}).get('elapsed_seconds'), 'last_activity_unix': None,
            'test_top1': None, 'test_top2': None, 'committed_predictions': None,
        })
    result['panels']['evalsupportgrpotrain'] = {
        'service': train_state, 'all_frozen': train_frozen,
        'arms': [{
            'name': 'evalsupportgrpotrain-r0', 'encoding': '27B evaluation-support GRPO', 'replicate': 0,
            'status': train_status, 'concurrency': 1, 'tokens': {'input': 0, 'output': 0, 'total': 0, 'reported_tasks': 0, 'per_reported_task': None},
            'outer_airv': None, 'elapsed_seconds': train_end - train_started if train_started else 0,
            'started_unix': train_started, 'tasks': train_rows, 'total_tasks': len(rollout_tasks) or 32,
            'completed_tasks': sum(row['completed_queries'] for row in train_rows),
            'completed_queries': sum(row['completed_queries'] for row in train_rows), 'total_queries': len(rollout_tasks) or 32,
        }],
    }

    stage_tasks = read(STAGED / 'qwen38-27b-stage-aligned-grpo-train-v1-20260907/data/evaluation_support_challenges.json', {})
    stage_train_root = BASE / 'qwen38_27b_stage_aligned_grpo_train_v1_20260907'
    stage_train_state = unit_state('arc-qwen38-27b-stage-aligned-grpo-train-v1-20260907.service')
    stage_progress = read(stage_train_root / 'training/PROGRESS.json', {})
    stage_receipt = read(stage_train_root / 'training/TRAINING_COMPLETE.json', {})
    stage_rollout_rows = read_jsonl(stage_train_root / 'training/rollouts.jsonl')
    stage_summaries = (stage_receipt.get('task_summaries')
                       or stage_progress.get('task_summaries')
                       or completed_grpo_summaries(stage_train_root / 'training/rollouts.jsonl'))
    stage_by_task = {row.get('task_id'): row for row in stage_summaries if row.get('task_id')}
    stage_frozen = (stage_train_root / 'TRAINING_FROZEN').exists()
    stage_failed = (stage_train_root / 'FAILED').exists() or stage_train_state.get('ActiveState') == 'failed'
    stage_status = ('frozen' if stage_frozen else 'failed' if stage_failed else 'running'
                    if stage_train_state.get('ActiveState') in ('active', 'activating') and int(stage_train_state.get('MainPID', 0) or 0) > 0
                    else 'queued' if not stage_train_root.exists() else 'stopped')
    stage_started = (stage_train_root / 'TRAIN_PLAN.json').stat().st_mtime if (stage_train_root / 'TRAIN_PLAN.json').exists() else None
    stage_end = (stage_train_root / 'TRAINING_FROZEN').stat().st_mtime if stage_frozen else now
    stage_rows = []
    for task_id, task in stage_tasks.items():
        summary = stage_by_task.get(task_id)
        stage_rows.append({
            'task_id': task_id,
            'phase': 'optimized' if summary and not summary.get('skipped_zero_reward_variance') else
                     'zero-variance skipped' if summary else 'optimizing' if stage_status == 'running' else stage_status,
            'queries': 1, 'completed_queries': int(summary is not None),
            'airv_samples': 4 if summary else 0,
            'airv_verified_samples': int((summary or {}).get('exact_query_samples', 0)),
            'tokens': None, 'training_ok': None, 'training_reconstruction_score': None,
            'training_reconstruction_exact_pairs': (summary or {}).get('exact_demo_samples'),
            'training_reconstruction_pairs': len(task['train']), 'protocol_clean': True if summary else None,
            'seconds': (summary or {}).get('elapsed_seconds'), 'last_activity_unix': None,
            'test_top1': None, 'test_top2': None, 'committed_predictions': None,
        })
    result['panels']['evalsupportstagealignedtrain'] = {
        'service': stage_train_state, 'all_frozen': stage_frozen,
        'arms': [{
            'name': 'stagealignedtrain-r0', 'encoding': 'stage-aligned 27B GRPO', 'replicate': 0,
            'status': stage_status, 'concurrency': 1,
            'tokens': {'input': 0, 'output': 0, 'total': 0, 'reported_tasks': 0, 'per_reported_task': None},
            'outer_airv': None, 'elapsed_seconds': stage_end - stage_started if stage_started else 0,
            'started_unix': stage_started, 'tasks': stage_rows, 'total_tasks': len(stage_tasks) or 32,
            'completed_tasks': sum(row['completed_queries'] for row in stage_rows),
            'completed_queries': sum(row['completed_queries'] for row in stage_rows),
            'total_queries': len(stage_tasks) or 32,
            'optimizer': grpo_optimizer_view(stage_progress, stage_rollout_rows),
        }],
    }

    balanced_tasks = read(STAGED / 'qwen38-27b-stage-aligned-balanced-grpo-train-v1-20260907/data/evaluation_support_challenges.json', {})
    balanced_root = BASE / 'qwen38_27b_stage_aligned_balanced_grpo_train_v1_20260907'
    balanced_state = unit_state('arc-qwen38-27b-stage-aligned-balanced-grpo-train-v1-20260907.service')
    balanced_progress = read(balanced_root / 'training/PROGRESS.json', {})
    balanced_receipt = read(balanced_root / 'training/TRAINING_COMPLETE.json', {})
    balanced_rollout_rows = read_jsonl(balanced_root / 'training/rollouts.jsonl')
    balanced_summaries = (balanced_receipt.get('task_summaries')
                          or balanced_progress.get('task_summaries')
                          or completed_grpo_summaries(balanced_root / 'training/rollouts.jsonl'))
    balanced_by_task = {row.get('task_id'): row for row in balanced_summaries if row.get('task_id')}
    balanced_frozen = (balanced_root / 'TRAINING_FROZEN').exists()
    balanced_failed = (balanced_root / 'FAILED').exists() or balanced_state.get('ActiveState') == 'failed'
    balanced_status = ('frozen' if balanced_frozen else 'failed' if balanced_failed else 'running'
                       if balanced_state.get('ActiveState') in ('active', 'activating') and int(balanced_state.get('MainPID', 0) or 0) > 0
                       else 'queued' if not balanced_root.exists() else 'stopped')
    balanced_started = ((balanced_root / 'TRAIN_PLAN.json').stat().st_mtime
                        if (balanced_root / 'TRAIN_PLAN.json').exists() else None)
    balanced_end = ((balanced_root / 'TRAINING_FROZEN').stat().st_mtime
                    if balanced_frozen else now)
    balanced_rows = []
    for task_id, task in balanced_tasks.items():
        summary = balanced_by_task.get(task_id)
        balanced_rows.append({
            'task_id': task_id,
            'phase': 'optimized' if summary and not summary.get('skipped_zero_reward_variance') else
                     'zero-variance skipped' if summary else 'optimizing' if balanced_status == 'running' else balanced_status,
            'queries': 1, 'completed_queries': int(summary is not None),
            'airv_samples': len([row for row in balanced_rollout_rows if row.get('task_id') == task_id]),
            'airv_verified_samples': int((summary or {}).get('exact_query_samples', 0)),
            'tokens': None, 'training_ok': None, 'training_reconstruction_score': None,
            'training_reconstruction_exact_pairs': (summary or {}).get('exact_demo_samples'),
            'training_reconstruction_pairs': len(task['train']), 'protocol_clean': True if summary else None,
            'seconds': (summary or {}).get('elapsed_seconds'), 'last_activity_unix': None,
            'test_top1': None, 'test_top2': None, 'committed_predictions': None,
        })
    result['panels']['evalsupportstagealignedbalancedtrain'] = {
        'service': balanced_state, 'all_frozen': balanced_frozen,
        'arms': [{
            'name': 'stagealignedbalancedtrain-r0', 'encoding': 'stage-balanced macro-IoU 27B GRPO',
            'replicate': 0, 'status': balanced_status, 'concurrency': 1,
            'tokens': {'input': 0, 'output': 0, 'total': 0, 'reported_tasks': 0, 'per_reported_task': None},
            'outer_airv': None, 'elapsed_seconds': balanced_end - balanced_started if balanced_started else 0,
            'started_unix': balanced_started, 'tasks': balanced_rows, 'total_tasks': len(balanced_tasks) or 32,
            'completed_tasks': sum(row['completed_queries'] for row in balanced_rows),
            'completed_queries': sum(row['completed_queries'] for row in balanced_rows),
            'total_queries': len(balanced_tasks) or 32,
            'optimizer': grpo_optimizer_view(balanced_progress, balanced_rollout_rows),
        }],
    }
    return result


def detail(panel, name, tid):
    stage_train_specs = {
        ('evalsupportstagealignedtrain', 'stagealignedtrain-r0'): (
            BASE / 'qwen38_27b_stage_aligned_grpo_train_v1_20260907',
            STAGED / 'qwen38-27b-stage-aligned-grpo-train-v1-20260907/data/evaluation_support_challenges.json'),
        ('evalsupportstagealignedbalancedtrain', 'stagealignedbalancedtrain-r0'): (
            BASE / 'qwen38_27b_stage_aligned_balanced_grpo_train_v1_20260907',
            STAGED / 'qwen38-27b-stage-aligned-balanced-grpo-train-v1-20260907/data/evaluation_support_challenges.json'),
    }
    if (panel, name) in stage_train_specs and re.fullmatch(r'[0-9a-f]{8}', tid):
        root, task_path = stage_train_specs[(panel, name)]
        tasks = read(task_path, {})
        if tid not in tasks:
            raise ValueError('Task is outside this panel')
        progress = read(root / 'training/PROGRESS.json', {})
        receipt = read(root / 'training/TRAINING_COMPLETE.json', {})
        summaries = receipt.get('task_summaries') or progress.get('task_summaries') or []
        rollout_rows = [row for row in read_jsonl(root / 'training/rollouts.jsonl')
                        if row.get('task_id') == tid]
        attempts = []
        for row in rollout_rows:
            score = row.get('score') or {}
            attempts.append({
                'attempt_index': row.get('sample'),
                'view': f"optimizer group {row.get('group')}",
                'training_verified': score.get('all_demonstrations_exact'),
                'raw_records': [{
                    'test_index': 0,
                    'prompt': {'sha256': row.get('prompt_sha256'),
                               'query_labels_in_prompt': row.get('query_labels_in_prompt')},
                    'content': row.get('text'),
                    'reasoning': row.get('text'),
                    'training_ok_final': score.get('all_demonstrations_exact'),
                    'host_execution_feedback': score,
                    'audit': {'query_labels_in_prompt': row.get('query_labels_in_prompt')},
                    'attempt_1': None, 'attempt_2': None,
                }],
            })
        return {'task_id': tid, 'panel': panel, 'arm': name, 'task': tasks[tid],
                'generation_frozen': (root / 'TRAINING_FROZEN').exists(),
                'records': [],
                'outer_airv_attempts': attempts, 'readme': '', 'pseudocode_committed': None,
                'pseudocode_stages': None, 'live_output': '', 'live_solver': '',
                'observed_unix': time.time()}
    if panel in ('evalsupportgrpo', 'evalsupportgrpotrain') and name in ('evalsupportgrpo-r0', 'evalsupportgrpotrain-r0') and re.fullmatch(r'[0-9a-f]{8}', tid):
        root = BASE / 'qwen38_27b_eval_support_grpo_v1_20260907'
        tasks = read(STAGED / 'qwen38-27b-eval-support-grpo-v1-20260907/data/evaluation_support_challenges.json', {})
        if tid not in tasks:
            raise ValueError('Task is outside this panel')
        path = root / 'rollouts/rollouts.jsonl'
        if not path.exists():
            path = root / 'rollouts/rollouts.partial.jsonl'
        try:
            rows = [json.loads(line) for line in path.read_text().splitlines()
                    if line.strip() and json.loads(line).get('task_id') == tid]
        except (OSError, ValueError, json.JSONDecodeError):
            rows = []
        records = [{
            'test_index': 0, 'prompt': row.get('prompt'), 'content': row.get('text'),
            'reasoning': row.get('text'), 'seconds': row.get('request_seconds'),
            'training_ok_final': (row.get('score') or {}).get('all_queries_exact'),
            'host_execution_feedback': row.get('score'), 'stages': [],
            'attempt_1': None, 'attempt_2': None,
        } for row in rows]
        return {'observed_unix': time.time(), 'panel': panel, 'arm': name, 'task_id': tid,
                'task': tasks[tid], 'records': records, 'outer_airv_attempts': [],
                'generation_frozen': (root / 'ROLLOUTS_FROZEN').exists(),
                'pseudocode_committed': None, 'pseudocode_stages': None, 'readme': None,
                'live_solver': None, 'live_output': None}
    if panel not in ('development', 'confirmation', 'eval15', 'wave2dev', 'wave2eval', 'pseudodev', 'pseudoeval', 'fastdev', 'fasteval', 'singledev', 'relaxeddev', 'strategydev', 'arclangdev', 'revalidateddev', 'compileddev', 'twopassdev', 'iterativedev', 'generaldev', 'fullcodedev', 'hybriddev', 'guideddev', 'seededdev', 'inventorydev', 'seededconfirm', 'seededeval', *SEEDED_EVAL_BATCHES, 'parserdev', *SEEDED_HOLDOUT_BATCHES, 'headroomdev', 'rewritedev', 'qwen9bdev', 'qwen9bthroughput', 'qwen9bdirect', 'qwen9bairv', 'qwen27bairv', 'distillteacher', 'distillteachergrpo', 'reasondistilleval', 'reasondistilleval15', 'hardmixeddev', 'evalsupporthard15', 'evalsupporthard15base27', 'evalsupporthard15base27rewrite', 'evalsupporthard15grpo27', 'evalsupporthard15stagealignedgrpo27', 'evalsupporthard15matchedbase27', 'evalsupporthard15stageonly27', 'evalsupporthard15stagealignedbalancedgrpo27', 'evalsupportstagealigned', 'direct27eval', 'concise9beval', 'distillfrontiereval15', 'distilleval', 'distill32', 'distilllong', 'distilldirect', 'distillepoch1', 'distilldpo', 'grpoeval', 'grpo27eval', 'joint27eval15', 'airveval15', 'evalmatcheddev', 'dualairvdev', 'residualdev', 'dualeval15', 'thirdseeddev', 'tripleeval15', 'originaleval15', 'portfoliodev', 'airvdev') or not re.fullmatch(r'(digits|lowercase|uppercase|border_case|punctuation|pseudocode|fast|screened|single|integrated|review|portfolio|rot90|flip_h|transpose|arclang|revalidated|compiled|two_pass|iterative|general|original|hybrid|guided|seeded|inventory|seededc|seedede[2-6]?|parser|holdout[12]|headroom|rewrite|original9b|best9b|mixed27to9|direct9to27|digits9b|punctuation9b|lowercase9b|uppercase9b|digits27b|teacher27b|teachergrpo27|reasondistill|reasoning9bu64|reasoning64_(?:8k|4k)|step5|direct27u(?:16|32)|concise9b|base27|base27rewrite|evalsupport-?grpo27|stagealigned-?grpo27|stagealignedmatchedbase27|stagealignedstageonly27|stagealigned-balanced-grpo27-g(?:008|016|024|032)|stagealigned-base27|base9b|distill5|distill10|epoch1think|epoch1direct|dpo|grpo12|grpo27|evalmatched|candidate|airv27b|residual)-r[01]', name) or not re.fullmatch(r'[0-9a-f]{8}', tid):
        raise ValueError('Invalid task selection')
    # Accept links emitted before arm-directory spelling was corrected.
    if panel == 'evalsupporthard15grpo27':
        name = name.replace('evalsupportgrpo27-', 'evalsupport-grpo27-')
    if panel == 'evalsupporthard15stagealignedgrpo27':
        name = name.replace('stagealignedgrpo27-', 'stagealigned-grpo27-')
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
