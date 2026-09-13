#!/usr/bin/env python3
"""Serve live encoding progress and already-frozen local scoring artifacts."""
import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))
ARCHIVE = Path('/media/jcole75/8T/arc2026-runs/opencode-board-encoding-retry1-v2-20260905')
EVAL_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs/opencode-board-encoding-eval15-20260905')
WAVE2_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs/opencode-board-encoding-wave2-20260905')
EFFICIENCY_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs/arc-efficiency-retry1-20260905')
PSEUDO_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs/arc-pseudocode-retry3-20260905')
# The first rental is preserved as a failed setup archive.  The live panel
# follows the separately rooted retry so its status and receipt cannot be
# overwritten by a new controller invocation.
VAST_PANEL_CONFIG = ROOT / 'eval_out/opencode_v25_vast_l4x4_smoke_retry4_20260907/DASHBOARD_CONFIG.json'
# Current paired GH200 public-evaluation replication.  This adapter reads only
# the local plan and host-side score receipt; query labels never leave the
# workstation and the remote run is not used as a routing signal.
GH200_EVAL15_CONTROL = ROOT / 'eval_out/opencode_eval15_original_v3_seed20260908_20260907'
# Frozen GH200 code-handoff arm.  This panel is deliberately independent of
# the public-evaluation adapter below: the handoff ran on visible training
# pairs only and has no official ARC score to display.
GH200_HANDOFF14_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs/opencode_reasoning_code_handoff14_20260907')
# Frozen GH200 diagnostic.  This is intentionally a separate, read-only panel:
# it contains training-verification outcomes only and must never be presented as
# an ARC-2 public/eval score.
FAILURE_REPLAY_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs/opencode_failure_replay14_20260907_retry2')
# Shared root for read-only task-detail archives.  Keeping this injectable
# makes the dashboard projection testable without touching live run data.
RESEARCH_ARCHIVE_ROOT = Path('/media/jcole75/8T/arc2026-runs')
# The NVARC prediction run is prepared on a separate replacement Vast host.
# Keep the dashboard projection local and read-only: the remote worker writes
# under /workspace/nvarc-random15/run, while an operator may sync that output
# below this frozen control directory for host-side scoring and inspection.
NVARC_CONTROL_NAME = 'nvarc_random_eval15_20260907'
NVARC_REMOTE_OUTPUT_ROOT = '/workspace/nvarc-random15/run'
NVARC_REPLACEMENT_ROOT = '/workspace/arc-l4-replacement-9b-fp8-20260907'
NVARC_REPLACEMENT_INSTANCE_ID = 50208893
RLM_CONTROL_NAME = 'opencode_rlm_training15_20260907'
RLM_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs/opencode_rlm_training15_20260907')
RLM_EVAL_CONTROL_NAME = 'opencode_rlm_random_eval15_uncapped_20260907'
RLM_EVAL_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / RLM_EVAL_CONTROL_NAME
RLM_VISION_PAIR_CONTROL_NAME = 'opencode_rlm_vision_pair_training15_20260908'
RLM_VISION_PAIR_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / RLM_VISION_PAIR_CONTROL_NAME
# Single-arm Qwen3.5-9B direct-RLM training comparison.  The observer is
# explicit/receipt-gated and reuses the vision-pair output layout, so this
# card stays hidden until the new run is actually dispatched.
RLM_ALL9B_CONTROL_NAME = 'opencode_rlm_all9b_training15_20260908'
RLM_ALL9B_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / RLM_ALL9B_CONTROL_NAME
# Public-evaluation single-arm follow-up.  Its corrected bundle must declare
# ``public_eval_single_arm`` before this card treats the older prepared bundle
# as usable; the original prepared files remain historical provenance only.
RLM_ALL9B_PUBLIC_EVAL_CONTROL_NAME = 'opencode_rlm_all9b_random15_20260908'
RLM_ALL9B_PUBLIC_EVAL_CONTROL = ROOT / 'eval_out' / RLM_ALL9B_PUBLIC_EVAL_CONTROL_NAME
RLM_ALL9B_PUBLIC_EVAL_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / RLM_ALL9B_PUBLIC_EVAL_CONTROL_NAME
# Single-factor public random15 ablation that adds the autonomous artifact
# contract to the frozen all-9B text arm.  It has its own card and archive so
# its provenance/score lifecycle cannot overwrite the historical all-9B run.
RLM_ALL9B_AUTONOMOUS_PUBLIC_EVAL_CONTROL_NAME = 'opencode_rlm_all9b_autonomous_random15_20260908'
RLM_ALL9B_AUTONOMOUS_PUBLIC_EVAL_CONTROL = ROOT / 'eval_out' / RLM_ALL9B_AUTONOMOUS_PUBLIC_EVAL_CONTROL_NAME
RLM_ALL9B_AUTONOMOUS_PUBLIC_EVAL_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / RLM_ALL9B_AUTONOMOUS_PUBLIC_EVAL_CONTROL_NAME
# Single-arm Qwen3.8-27B public-evaluation ablation.  The autonomous artifact
# contract is the treatment and the preregistered nonthinking compaction policy
# remains fixed; this card is receipt-gated and independent of the historical
# 9B autonomous panel above.
RLM_27B_AUTONOMOUS_PUBLIC_EVAL_CONTROL_NAME = 'opencode_rlm_27b_autonomous_random15_20260908'
RLM_27B_AUTONOMOUS_PUBLIC_EVAL_CONTROL = ROOT / 'eval_out' / RLM_27B_AUTONOMOUS_PUBLIC_EVAL_CONTROL_NAME
RLM_27B_AUTONOMOUS_PUBLIC_EVAL_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / RLM_27B_AUTONOMOUS_PUBLIC_EVAL_CONTROL_NAME
# Public-evaluation single-arm vision presentation follow-up.  This card is
# deliberately separate from the PUBLIC TRAINING text/image pair: it uses the
# frozen random15 panel and the host-only vision observer contract.
RLM_PUBLIC_VISION_EVAL_CONTROL_NAME = 'opencode_rlm_matched_public_vision_random15_20260908'
RLM_PUBLIC_VISION_EVAL_CONTROL = ROOT / 'eval_out' / RLM_PUBLIC_VISION_EVAL_CONTROL_NAME
RLM_PUBLIC_VISION_EVAL_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / RLM_PUBLIC_VISION_EVAL_CONTROL_NAME
# Single-arm 27B compaction-policy public-evaluation follow-up.  The root
# thinking policy remains unchanged; only the preregistered nonthinking
# compaction treatment is represented by this card.
RLM_NONTHINKING_PUBLIC_EVAL_CONTROL_NAME = 'opencode_rlm_nonthinking_summary_random15_20260908'
RLM_NONTHINKING_PUBLIC_EVAL_CONTROL = ROOT / 'eval_out' / RLM_NONTHINKING_PUBLIC_EVAL_CONTROL_NAME
RLM_NONTHINKING_PUBLIC_EVAL_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / RLM_NONTHINKING_PUBLIC_EVAL_CONTROL_NAME
# Fresh matched 27B native-compaction continuation pair.  The importfix1
# archive is immutable provenance; dispatch controls and synchronized runtime
# archives live at the exact arm-specific paths below.  A prepared metadata
# archive alone must never become queued or running dashboard state.
RLM_NATIVE_COMPACTION_PAIR_ID = 'opencode_rlm_27b_native_continue_random15_20260909_importfix1'
RLM_NATIVE_COMPACTION_CONTROL_NAME = 'opencode_rlm_27b_native_continue_control_random15_20260909_importfix1'
RLM_NATIVE_COMPACTION_TREATMENT_NAME = RLM_NATIVE_COMPACTION_PAIR_ID
RLM_NATIVE_COMPACTION_CONTROL = ROOT / 'eval_out' / RLM_NATIVE_COMPACTION_CONTROL_NAME
RLM_NATIVE_COMPACTION_TREATMENT = ROOT / 'eval_out' / RLM_NATIVE_COMPACTION_TREATMENT_NAME
RLM_NATIVE_COMPACTION_PROVENANCE = Path(
    '/media/jcole75/8T/arc2026-runs/'
    'opencode_rlm_27b_native_continue_random15_20260909_importfix1_prepared'
)
RLM_NATIVE_COMPACTION_CONTROL_ARCHIVE = Path(
    '/media/jcole75/8T/arc2026-runs/' + RLM_NATIVE_COMPACTION_CONTROL_NAME
)
RLM_NATIVE_COMPACTION_TREATMENT_ARCHIVE = Path(
    '/media/jcole75/8T/arc2026-runs/' + RLM_NATIVE_COMPACTION_TREATMENT_NAME
)
# The native-treatment queue may be held behind the label-free development
# shadow screen.  This is a scheduler-side gate only: it must never replace
# the treatment plan's frozen solver predecessor or manufacture a score.
RLM_NATIVE_SHADOW_PRIORITY_GATE_ROOT = Path(
    '/media/jcole75/8T/arc2026-runs/'
    'opencode_shadow_priority_transition_20260909/native_gate'
)
RLM_NATIVE_SHADOW_PRIORITY_GATE_CONFIG = RLM_NATIVE_SHADOW_PRIORITY_GATE_ROOT / 'CONFIG.json'
RLM_NATIVE_SHADOW_PRIORITY_GATE_STATUS = RLM_NATIVE_SHADOW_PRIORITY_GATE_ROOT / 'STATUS.json'
RLM_NATIVE_SHADOW_PRIORITY_GATE_SCHEMA = 'opencode-native-compaction-shadow-priority-gate-v1'
# The live dispatcher uses its own immutable config schema.  Keep the
# dashboard's schema as the output contract while accepting that exact gate
# schema at the read boundary.
RLM_NATIVE_SHADOW_PRIORITY_GATE_CONFIG_SCHEMAS = frozenset({
    RLM_NATIVE_SHADOW_PRIORITY_GATE_SCHEMA,
    'arc-native-after-shadow-gate-config-v1',
})
RLM_NATIVE_SHADOW_PRIORITY_GATE_STATUS_SCHEMAS = frozenset({
    RLM_NATIVE_SHADOW_PRIORITY_GATE_SCHEMA,
    RLM_NATIVE_SHADOW_PRIORITY_GATE_SCHEMA.replace('-gate-', '-status-'),
    'arc-native-after-shadow-gate-status-v1',
})
RLM_NATIVE_SHADOW_SCREEN_RUN_ID = 'opencode_task_triage_development15_20260909_shadow_screen_v3'
# Fresh matched 27B early-runnable-hypothesis pair.  This is a separate
# single-factor public-evaluation pair: both arms keep native compaction
# continuation disabled and the treatment alone enables the prompt addendum.
# Dashboard state is receipt/marker gated; a frozen 8T bundle never implies
# queue admission or generation.
RLM_EARLY_HYPOTHESIS_PAIR_ID = 'opencode_rlm_27b_early_hypothesis_random15_20260909_importfix1'
RLM_EARLY_HYPOTHESIS_CONTROL_NAME = 'opencode_rlm_27b_early_hypothesis_control_random15_20260909_importfix1'
RLM_EARLY_HYPOTHESIS_TREATMENT_NAME = RLM_EARLY_HYPOTHESIS_PAIR_ID
RLM_EARLY_HYPOTHESIS_CONTROL = ROOT / 'eval_out' / RLM_EARLY_HYPOTHESIS_CONTROL_NAME
RLM_EARLY_HYPOTHESIS_TREATMENT = ROOT / 'eval_out' / RLM_EARLY_HYPOTHESIS_TREATMENT_NAME
RLM_EARLY_HYPOTHESIS_CONTROL_ARCHIVE = Path(
    '/media/jcole75/8T/arc2026-runs/' + RLM_EARLY_HYPOTHESIS_CONTROL_NAME
)
RLM_EARLY_HYPOTHESIS_TREATMENT_ARCHIVE = Path(
    '/media/jcole75/8T/arc2026-runs/' + RLM_EARLY_HYPOTHESIS_TREATMENT_NAME
)
RLM_EARLY_HYPOTHESIS_PREPARATION = Path(
    '/media/jcole75/8T/arc2026-runs/opencode_rlm_27b_early_hypothesis_pair_20260909'
)
RLM_SUMMARY_PAIR_CONTROL_NAME = 'opencode_rlm_summary_pair_training15_20260908'
RLM_SUMMARY_PAIR_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / RLM_SUMMARY_PAIR_CONTROL_NAME
# Prepared shared owned-server tail/backfill trial.  The adapter is strictly
# receipt-gated: the frozen 8T bundle alone must never become a queued card.
OWNED_TAIL_CONTROL = ROOT / 'eval_out/opencode_owned_tail_preparation_20260908'
OWNED_TAIL_BUNDLE = Path('/media/jcole75/8T/arc2026-runs/opencode_owned_tail_preparation_20260908/bundle_v2')
OWNED_TAIL_RUN_ID = 'opencode_owned_tail_summary_random15_20260908'
OWNED_TAIL_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / OWNED_TAIL_RUN_ID
OWNED_TAIL_REMOTE_ROOT = '/lambda/nfs/east-3/arc2026-drm/runs/' + OWNED_TAIL_RUN_ID
# Matched public-evaluation comparisons: each panel has an original OpenCode
# control and an RLM arm, with host-only official-equivalent scoring.  Plans
# alone are visible as prepared; a dispatch receipt is required before the
# dashboard calls a panel queued or running.
MATCHED_PUBLIC_PAIR_CONTROL = ROOT / 'eval_out/opencode_rlm_matched_public_pairs_20260908'
MATCHED_PUBLIC_PAIR_SPECS = {
    'random15': {
        'label': 'uniform random15',
        'panel': 'random15',
        'run_id': 'opencode_rlm_matched_random15_20260908',
        'archive': Path('/media/jcole75/8T/arc2026-runs/opencode_rlm_matched_random15_20260908'),
    },
    'confirmation15': {
        'label': 'confirmation15',
        'panel': 'confirmation15',
        'run_id': 'opencode_rlm_matched_confirmation15_20260908',
        'archive': Path('/media/jcole75/8T/arc2026-runs/opencode_rlm_matched_confirmation15_20260908'),
    },
}
# Prepared three-stage pseudocode transfer experiment.  It is intentionally
# kept separate from the single-model RLM cards: the teacher is common to the
# two coder arms, and the coder score/timing records must never be mistaken for
# a teacher solve or for public-evaluation evidence.
PSEUDOCODE_CROSSMODEL_CONTROL_NAME = 'opencode_rlm_pseudocode_crossmodel_training15_20260908'
PSEUDOCODE_CROSSMODEL_CONTROL = ROOT / 'eval_out' / PSEUDOCODE_CROSSMODEL_CONTROL_NAME
PSEUDOCODE_CROSSMODEL_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / PSEUDOCODE_CROSSMODEL_CONTROL_NAME
PSEUDOCODE_CROSSMODEL_PLAN = ROOT / 'docs/experiments/opencode_rlm_pseudocode_code_crossmodel_training15_plan_20260908.json'
# Corrected public-evaluation pseudocode transfer.  This is a separate
# receipt-gated card from the older PUBLIC TRAINING crossmodel panel above.
PSEUDOCODE_CROSSMODEL_PUBLIC_CONTROL_NAME = 'opencode_rlm_pseudocode_crossmodel_random15_checkpointed_20260908'
PSEUDOCODE_CROSSMODEL_PUBLIC_CONTROL = ROOT / 'eval_out' / PSEUDOCODE_CROSSMODEL_PUBLIC_CONTROL_NAME
PSEUDOCODE_CROSSMODEL_PUBLIC_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / PSEUDOCODE_CROSSMODEL_PUBLIC_CONTROL_NAME
# Prepared single-call 27B teacher followed by the two existing coder arms.
# The importfix1 bundle lives on 8T until an operator creates a dispatch
# control under eval_out. The adapter below selects that control when it
# exists, otherwise it reads the immutable bundle and can only show
# ``prepared``. A preparation receipt is deliberately not a dispatch receipt.
SINGLE_CALL_TEACHER_CODERS_RUN_ID = 'opencode_single_call_teacher_coders_random15_20260909_importfix2'
SINGLE_CALL_TEACHER_CODERS_CONTROL = ROOT / 'eval_out' / SINGLE_CALL_TEACHER_CODERS_RUN_ID
SINGLE_CALL_TEACHER_CODERS_PREPARATION = Path(
    '/media/jcole75/8T/arc2026-runs/'
    'opencode_single_call_teacher_coders_random15_20260909_importfix2'
)
SINGLE_CALL_TEACHER_CODERS_ARCHIVE = Path(
    '/media/jcole75/8T/arc2026-runs/' + SINGLE_CALL_TEACHER_CODERS_RUN_ID
)
# Development-only triage shadow screen.  This controller has two seeded
# shadow passes over the frozen development15 panel; it has no solver score
# projection.  Keep the 8T receipt root explicit because a prepared PLAN in
# eval_out (or an unrelated stale sibling) must not manufacture queue state.
TRIAGE_SHADOW_SCREEN_RUN_ID = 'opencode_task_triage_development15_20260909_shadow_screen_v3'
TRIAGE_SHADOW_SCREEN_ROOT = Path(
    '/media/jcole75/8T/arc2026-runs/opencode_task_triage_shadow_queue_20260909_v3'
)
TRIAGE_SHADOW_SCREEN_UNIT = 'arc-triage-shadow-screen-queue-20260909-v3.service'
TRIAGE_SHADOW_SCREEN_LABEL = 'development15 shadow screening, 2 seeds, no solver scores'
TRIAGE_DEVELOPMENT_PANEL_ROOT = Path(
    '/media/jcole75/8T/arc2026-runs/opencode_task_triage_development15_20260909'
)
# Fresh current-source original OpenCode control assigned behind the local
# shadow gate.  Its local queue receipt is the only pre-inference admission
# evidence; the prepared bundle itself must not look queued.
ORIGINAL_CURRENT_SOURCE_RUN_ID = 'opencode_original_current_source_random15_20260909'
ORIGINAL_CURRENT_SOURCE_PREPARATION = Path(
    '/media/jcole75/8T/arc2026-runs/opencode_original_current_source_random15_20260909_prepared'
)
ORIGINAL_CURRENT_SOURCE_CONTROL = ROOT / 'eval_out' / ORIGINAL_CURRENT_SOURCE_RUN_ID
ORIGINAL_CURRENT_SOURCE_ARCHIVE = Path(
    '/media/jcole75/8T/arc2026-runs/' + ORIGINAL_CURRENT_SOURCE_RUN_ID
)
ORIGINAL_CURRENT_SOURCE_UNIT = 'arc-original-after-shadow-20260909.service'
ORIGINAL_CURRENT_SOURCE_LABEL = 'fresh original policy · current matched source · random15'
# Two ordinary-RLM development measurements prepared behind the fresh current
# source baseline.  These are public-evaluation-derived development data, not
# an unseen panel.  Keep the per-seed paths explicit so a prepared sibling or
# a remote controller PID cannot manufacture dashboard queue state.
TRIAGE_SOLVER_CLOCKFIX2_PREPARED = Path(
    '/media/jcole75/8T/arc2026-runs/'
    'opencode_task_triage_solver_development15_20260909_clockfix2_prepared'
)
TRIAGE_SOLVER_CLOCKFIX2_CONTROL_ROOT = ROOT / 'eval_out'
TRIAGE_SOLVER_CLOCKFIX2_ARCHIVE_ROOT = Path('/media/jcole75/8T/arc2026-runs')
TRIAGE_SOLVER_CLOCKFIX2_OBSERVER_ROOT = Path(
    '/media/jcole75/8T/arc2026-runs/opencode_task_triage_host_candidates_20260909_clockfix2'
)
TRIAGE_SOLVER_CLOCKFIX2_ARMS = (
    {
        'seed': 20260909,
        'run_id': 'opencode_task_triage_solver_development15_seed20260909_20260909_clockfix2',
        'observer_unit': 'arc-triage-solver-20260909-clockfix2-observer-20260909.service',
    },
    {
        'seed': 20260910,
        'run_id': 'opencode_task_triage_solver_development15_seed20260910_20260909_clockfix2',
        'observer_unit': 'arc-triage-solver-20260910-clockfix2-observer-20260909.service',
    },
)
TRIAGE_SOLVER_CLOCKFIX2_LABEL = (
    'development15 ordinary RLM measurement · 2 seeds · no solver scores'
)
# GPU-only resource/admission smoke.  It is deliberately opt-in and has no
# ARC task or score projection; the companion observer activates it only after
# a dispatch receipt binds the exact local plan.
MIXED_HELPER_GPU_SMOKE_CONTROL_NAME = 'opencode_rlm_mixed_helper_gpu_smoke_20260908'


def _queue_retirement_marker(control, expected_run_id):
    """Read an explicit pre-inference queue retirement marker.

    Queue handles are lifecycle metadata, not solver outcomes.  The marker is
    deliberately opt-in and run-bound so a stale sibling or an ordinary
    failed inference cannot make a panel look retired before inference.
    """
    marker_path = Path(control) / 'QUEUE_RETIREMENT.json'
    marker = read(marker_path)
    if not isinstance(marker, dict) or not marker:
        return None
    marker_run_id = marker.get('run_id') or marker.get('run')
    if marker_run_id is not None and str(marker_run_id) != str(expected_run_id):
        return None
    retired = marker.get('retired_before_inference') is True
    retired = retired or str(marker.get('status') or '').lower() == 'retired_before_inference'
    if not retired:
        return None
    return {
        **marker,
        'path': str(marker_path),
        'run_id': str(marker_run_id or expected_run_id),
        'retired_before_inference': True,
    }


def _apply_queue_retirement(snapshot, control, expected_run_id):
    """Overlay an explicit queue retirement while preserving old artifacts."""
    if not isinstance(snapshot, dict):
        snapshot = {}
    marker = _queue_retirement_marker(control, expected_run_id)
    if marker is None:
        return snapshot
    result = dict(snapshot)
    previous_status = result.get('status')
    result['pre_retirement_status'] = previous_status
    result['status'] = 'retired_before_inference'
    result['state'] = {
        'name': 'retired_before_inference',
        'active': False,
        'final': True,
    }
    result['retired_before_inference'] = True
    result['queue_retirement'] = marker
    result['retirement_reason'] = marker.get('reason') or marker.get('message') or (
        'Queue handle retired before inference; preserved artifacts remain historical.'
    )
    result['historical_records_preserved'] = True
    # Receipt-gated cards normally use these flags to hide a panel.  An
    # explicit retirement marker is itself a verified lifecycle event, so keep
    # the card visible while making it inactive.
    result['visible'] = True
    result['activated'] = True
    result['activation_reason'] = None
    return result


def _queue_deferred_marker(control, expected_run_id):
    """Read an explicit queue deferral marker without treating it as failure.

    ``DEFERRED.json`` is used when a waiting queue handle is deliberately
    superseded before inference.  It is intentionally separate from a
    terminal inference receipt: no model outcome or score may be inferred
    from the marker.
    """
    marker_path = Path(control) / 'DEFERRED.json'
    marker = read(marker_path)
    if not isinstance(marker, dict) or not marker:
        return None
    marker_run_id = marker.get('run_id') or marker.get('run')
    if marker_run_id is not None and str(marker_run_id) != str(expected_run_id):
        return None
    deferred = marker.get('deferred') is True
    deferred = deferred or str(marker.get('status') or '').lower() in {
        'deferred', 'deferred_before_inference', 'deferred_before_start',
    }
    if not deferred:
        return None
    return {
        **marker,
        'path': str(marker_path),
        'run_id': str(marker_run_id or expected_run_id),
        'deferred_before_inference': True,
    }


def _apply_queue_deferred(snapshot, control, expected_run_id):
    """Overlay a deliberate pre-inference deferral on one dashboard card."""
    if not isinstance(snapshot, dict):
        snapshot = {}
    marker = _queue_deferred_marker(control, expected_run_id)
    if marker is None:
        return snapshot
    result = dict(snapshot)
    result['pre_deferred_status'] = result.get('status')
    result['status'] = 'deferred'
    result['state'] = {'name': 'deferred', 'active': False, 'final': True}
    result['deferred_before_inference'] = True
    result['queue_deferred'] = marker
    result['deferred_reason'] = marker.get('reason') or marker.get('message') or (
        'Queue handle deferred before inference; no model outcome or score exists.'
    )
    result['historical_records_preserved'] = True
    result['visible'] = True
    result['activated'] = True
    result['official_top1_points'] = None
    result['official_top2_points'] = None
    result['completed_official_top1_points'] = None
    result['completed_official_top2_points'] = None
    result['completed_tasks_total'] = 0
    if isinstance(result.get('completed_tasks'), dict):
        result['completed_tasks'] = {key: 0 for key in result['completed_tasks']}
    for arm in result.get('arms') or []:
        if not isinstance(arm, dict):
            continue
        arm['status'] = 'deferred'
        arm['completed_tasks'] = 0
        arm['official_top1_points'] = None
        arm['official_top2_points'] = None
        arm['score_status'] = 'unavailable'
        for row in arm.get('rows') or []:
            if isinstance(row, dict):
                row['status'] = 'deferred'
                row['ready'] = False
                row['top1_points'] = None
                row['top2_points'] = None
    result['warning'] = result['deferred_reason']
    result['provenance'] = str(result.get('provenance') or '') + (
        ' This queue handle was explicitly deferred before inference; '
        'preserved setup artifacts are historical and carry no accuracy result.'
    )
    return result


# Early-answer checkpoints are deliberately opt-in.  This registry is the
# only path the dashboard will read for that panel; it does not scan eval_out
# or the 8T archive looking for checkpoint-shaped files.  A run may either be
# represented by a single metadata object or by an explicit ``runs`` mapping.
EARLY_SUBMISSION_METADATA = ROOT / 'eval_out/early_submission_dashboard.json'

EARLY_SUBMISSION_SCHEMA = 'opencode-early-submission-dashboard-v1'
EARLY_L4_PILOT_RUN_ID = 'opencode_rlm_qwen35_9b_training15_l4_20260908'
VAST_JOINT_STOP_RECEIPT = ROOT / 'eval_out/vast_l4_joint_stop_20260908/API_STATUS.json'
# This pair is the only early-answer registry entry whose two arms share one
# model server.  Keep its timing projection deliberately local to this run;
# the generic early-answer panel has other lifecycle semantics.
LOCAL_EARLY_PAIR_RUN_ID = 'opencode_rlm_local9b_early_source_pair_training15_20260908'
LOCAL_EARLY_PAIR_TIMING_SCHEMA = 'opencode-local-early-source-pair-timing-v1'
# Local RTX3090 helper-delivery smoke.  This is an explicitly mapped training
# transport test, not a public-evaluation run.  Its projection is activated
# by observed server/task artifacts, never by PLAN.json's prepared status.
LOCAL9B_HELPER_RUN_ID = 'opencode_local9b_helper_delivery_20260908'
LOCAL9B_HELPER_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / LOCAL9B_HELPER_RUN_ID
LOCAL9B_HELPER_CONTROL = ROOT / 'eval_out' / LOCAL9B_HELPER_RUN_ID
# Local RTX3090 helper token-budget diagnostic.  It uses the same task/wave
# archive contract as the delivery smoke, but has two uncapped waves with
# different completion-token ceilings.  Keep this a separate run/card so its
# latency/content outcomes cannot be mixed with the historical delivery test.
LOCAL9B_HELPER_TOKEN_RUN_ID = 'opencode_local9b_helper_token_budget_20260908'
LOCAL9B_HELPER_TOKEN_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / LOCAL9B_HELPER_TOKEN_RUN_ID
LOCAL9B_HELPER_TOKEN_CONTROL = ROOT / 'eval_out' / LOCAL9B_HELPER_TOKEN_RUN_ID
# Corrected local RTX3090 two-task autonomous artifact-contract smoke.  This
# is deliberately a separate projection from the earlier helper-delivery
# cards: the fixed receipt is the only activation gate, and the superseded
# setup is retained only as provenance.  It is public-training integration
# evidence, never an ARC public-evaluation score.
LOCAL9B_AUTONOMOUS_SMOKE_RUN_ID = 'opencode_local9b_autonomous_smoke_20260908_fixed'
LOCAL9B_AUTONOMOUS_SMOKE_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / LOCAL9B_AUTONOMOUS_SMOKE_RUN_ID
LOCAL9B_AUTONOMOUS_SMOKE_CONTROL = ROOT / 'eval_out/opencode_local9b_autonomous_smoke_20260908'
LOCAL9B_AUTONOMOUS_SMOKE_FIXED_RECEIPT = 'FIXED_DISPATCH_RECEIPT.json'
# Prepared local 9B state-ledger diagnostic.  It reuses the strict two-task
# training smoke contract but remains a separate card and archive so a future
# ledger run cannot overwrite the completed baseline smoke.
LOCAL9B_STATE_LEDGER_RUN_ID = 'opencode_local9b_state_ledger_smoke_20260908'
LOCAL9B_STATE_LEDGER_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / LOCAL9B_STATE_LEDGER_RUN_ID
LOCAL9B_STATE_LEDGER_CONTROL = ROOT / 'eval_out' / LOCAL9B_STATE_LEDGER_RUN_ID
# Native persistent-REPL adoption pair.  The treatment archive and control
# directory are intentionally separate: the archive contains the immutable
# native run records, while the control directory owns the frozen pair plan
# and the later queued control arm.  This card is a two-task public-training
# diagnostic, never an ARC public-evaluation result.
LOCAL9B_NATIVE_REPL_RUN_ID = 'opencode_local9b_native_repl_smoke_20260908_fixed'
LOCAL9B_NATIVE_REPL_CONTROL_RUN_ID = 'opencode_local9b_native_repl_control_20260908_fixed'
LOCAL9B_NATIVE_REPL_PAIR_RUN_ID = 'opencode_local9b_native_repl_pair_20260908_fixed'
LOCAL9B_NATIVE_REPL_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / LOCAL9B_NATIVE_REPL_RUN_ID
LOCAL9B_NATIVE_REPL_CONTROL = ROOT / 'eval_out' / LOCAL9B_NATIVE_REPL_CONTROL_RUN_ID
LOCAL9B_NATIVE_REPL_CONTROL_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / LOCAL9B_NATIVE_REPL_CONTROL_RUN_ID
LOCAL9B_NATIVE_REPL_PAIR_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / LOCAL9B_NATIVE_REPL_PAIR_RUN_ID
LOCAL9B_NATIVE_REPL_DIRECT_RUN_ID = 'opencode_local9b_native_repl_direct_20260908'
LOCAL9B_NATIVE_REPL_DIRECT_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / LOCAL9B_NATIVE_REPL_DIRECT_RUN_ID
LOCAL9B_NATIVE_REPL_DIRECT_QUEUE = Path('/media/jcole75/8T/arc2026-runs') / 'opencode_local9b_native_repl_direct_queue_20260908'


def _vast_provider_stop_for_instance(instance_id):
    """Return authoritative provider lifecycle evidence for one Vast instance.

    A controller/status file can outlive the rented instance and therefore may
    not claim a run is live after the provider API has recorded an exit.  This
    receipt is host-side lifecycle evidence only; it never supplies a score or
    alters preserved predictions.
    """
    try:
        wanted = int(instance_id)
    except (TypeError, ValueError):
        return None
    # Resolve from ROOT at call time so the projection remains testable and
    # cannot accidentally keep a receipt from a different checkout.
    receipt_path = ROOT / 'eval_out/vast_l4_joint_stop_20260908/API_STATUS.json'
    receipt = read(receipt_path)
    if not isinstance(receipt, dict):
        return None
    for item in receipt.get('instances') or []:
        if not isinstance(item, dict):
            continue
        try:
            observed_id = int(item.get('id'))
        except (TypeError, ValueError):
            continue
        if observed_id != wanted:
            continue
        actual = str(item.get('actual_status') or item.get('cur_state') or '').lower()
        intended = str(item.get('intended_status') or '').lower()
        if actual not in {'exited', 'stopped', 'destroyed'} and intended not in {'stopped', 'destroyed'}:
            return None
        return {
            'instance_id': wanted,
            'actual_status': actual or 'unknown',
            'intended_status': intended or None,
            'cur_state': item.get('cur_state'),
            'observed_utc': receipt.get('observed_utc'),
            'provider_receipt_path': str(receipt_path),
            'billing_creditonly': (receipt.get('account_billing_summary') or {}).get('billing_creditonly'),
            'credit': (receipt.get('account_billing_summary') or {}).get('credit'),
            'balance': (receipt.get('account_billing_summary') or {}).get('balance'),
        }
    return None


def _early_provider_stop(metadata):
    runtime = metadata.get('runtime_provenance')
    runtime = runtime if isinstance(runtime, dict) else {}
    instance_id = metadata.get('provider_instance_id', runtime.get('instance_id'))
    return _vast_provider_stop_for_instance(instance_id)


def _mark_early_provider_interrupted(snapshot, stop):
    """Keep an early checkpoint visible while removing any live/final claim."""
    if not stop:
        return snapshot
    result = dict(snapshot)
    result['status'] = 'provider_interrupted'
    result['provider_lifecycle'] = stop
    result['provider_interrupted'] = True
    result['warning'] = (
        f"Vast instance {stop['instance_id']} is provider-stopped; "
        "banked predictions and interim host scores are preserved, but there is no final model score."
    )
    result['runtime_health'] = None
    completion = dict(result.get('task_completion') or {})
    completion.update({
        'status': 'provider_interrupted',
        'terminal': False,
        'source': 'authoritative Vast provider stop receipt',
        'provider_receipt_path': stop['provider_receipt_path'],
    })
    result['task_completion'] = completion
    progress = result.get('progress')
    if isinstance(progress, dict):
        progress = dict(progress)
        progress['status'] = 'provider_interrupted'
        result['progress'] = progress
    score = result.get('score')
    if isinstance(score, dict):
        score = dict(score)
        score['status'] = 'banked_interim_provider_interrupted'
        score['score_is_final'] = False
        score['banked'] = True
        score['banked_official_top1_points'] = score.get('official_top1_points')
        score['banked_official_top2_points'] = score.get('official_top2_points')
        result['score'] = score
    return result


def _mark_l4_provider_interrupted(snapshot, stop):
    """Mark a Vast L4 panel stopped while retaining banked arm/row predictions."""
    if not stop:
        return snapshot
    result = dict(snapshot)
    result['status'] = 'provider_interrupted'
    result['phase'] = 'provider stopped; banked predictions preserved; no final model score'
    result['terminal_status'] = 'provider_interrupted'
    result['provider_lifecycle'] = stop
    result['provider_interrupted'] = True
    result['warning'] = (
        f"Vast instance {stop['instance_id']} is provider-stopped. "
        "Banked predictions remain visible; no final model score is claimed."
    )
    state = dict(result.get('state') or {})
    state.update({'name': 'provider_interrupted', 'active': False, 'final': False})
    result['state'] = state
    arms = []
    for raw_arm in result.get('arms') or []:
        if not isinstance(raw_arm, dict):
            continue
        arm = dict(raw_arm)
        banked_top1 = arm.get('banked_top1_points')
        if banked_top1 is None:
            banked_top1 = arm.get('top1_points', arm.get('official_top1_points', arm.get('top1')))
        banked_top2 = arm.get('banked_top2_points')
        if banked_top2 is None:
            banked_top2 = arm.get('top2_points', arm.get('official_top2_points', arm.get('top2')))
        arm.update({
            'status': 'provider_interrupted',
            'phase': 'provider stopped; terminal generation status is stopped',
            'score_status': 'banked_provider_interrupted',
            'score_is_final': False,
            'banked_top1_points': banked_top1,
            'banked_top2_points': banked_top2,
            'official_top1_points': None,
            'official_top2_points': None,
        })
        arms.append(arm)
    if arms:
        result['arms'] = arms
    rows = []
    for raw_row in result.get('rows') or []:
        if not isinstance(raw_row, dict):
            continue
        row = dict(raw_row)
        banked_top1 = row.get('banked_top1_points', row.get('top1_points', row.get('top1')))
        banked_top2 = row.get('banked_top2_points', row.get('top2_points', row.get('top2')))
        row.update({
            'status': 'provider_interrupted',
            'phase': 'provider stopped; terminal generation status is stopped',
            'score_status': 'banked_provider_interrupted',
            'score_is_final': False,
            'banked_top1_points': banked_top1,
            'banked_top2_points': banked_top2,
            'top1_points': None,
            'top2_points': None,
        })
        rows.append(row)
    if rows:
        result['rows'] = rows
    return result


def _mark_nvarc_provider_interrupted(snapshot, stop):
    """Stop the NVARC projection without discarding its partial bank."""
    if not stop:
        return snapshot
    result = dict(snapshot)
    banked_top1 = result.get('completed_official_top1_points')
    if banked_top1 is None:
        banked_top1 = result.get('official_top1_points')
    banked_top2 = result.get('completed_official_top2_points')
    if banked_top2 is None:
        banked_top2 = result.get('official_top2_points')
    result.update({
        'status': 'provider_interrupted',
        'state': {'name': 'provider_interrupted', 'active': False, 'final': False},
        'provider_interrupted': True,
        'provider_lifecycle': stop,
        'official_top1_points': None,
        'official_top2_points': None,
        'banked_official_top1_points': banked_top1,
        'banked_official_top2_points': banked_top2,
        'warning': (
            f"Vast instance {stop['instance_id']} is provider-stopped. "
            "Banked partial predictions remain available; no final model score is claimed."
        ),
    })
    rows = []
    for raw_row in result.get('rows') or []:
        if not isinstance(raw_row, dict):
            continue
        row = dict(raw_row)
        row['status'] = 'provider_interrupted'
        row['banked_official_top1_points'] = row.get('official_top1_points')
        row['banked_official_top2_points'] = row.get('official_top2_points')
        rows.append(row)
    result['rows'] = rows
    source = result.get('source')
    if isinstance(source, dict):
        result['source'] = {**source, 'provider_lifecycle': stop}
    return result

def current_rlm_eval_name():
    full = 'opencode_rlm_public_eval120_uncapped_20260907'
    if (Path('/media/jcole75/8T/arc2026-runs') / full / 'STARTED').exists():
        return full
    return RLM_EVAL_CONTROL_NAME

NVARC_RECOVERY_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs/nvarc_random_eval15_2gpu_recovery_20260907')
state = {'observed_unix': None, 'error': 'Connecting to GH200', 'panels': {}}
lock = threading.Lock()
SEEDED_EVAL_PANELS = tuple(f'seededeval{i}' for i in range(2, 7))
SEEDED_HOLDOUT_PANELS = tuple(f'seededholdout{i}' for i in range(1, 3))


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _early_sha256(data):
    return hashlib.sha256(data).hexdigest()


def _early_path_has_symlink(path):
    """Return true if an explicitly declared artifact path crosses a symlink."""
    try:
        current = Path(path)
        # Do not inspect the filesystem root itself.  Checking each existing
        # component catches a symlinked archive root without rejecting normal
        # absolute paths whose parents are not created yet.
        for component in (current, *current.parents):
            if component.is_symlink():
                return True
    except OSError:
        return True
    return False


def _early_declared_path(metadata, key, metadata_path, *, required=False):
    """Resolve one path declared by an opted-in run, never infer a sibling."""
    value = metadata.get(key)
    if value is None:
        if required:
            raise ValueError(f'metadata is missing {key}')
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f'metadata {key} must be a non-empty path')
    path = Path(value)
    if not path.is_absolute():
        path = Path(metadata_path).parent / path
    if _early_path_has_symlink(path):
        raise ValueError(f'metadata {key} crosses a symlink')
    return path.absolute()


def _early_unavailable(metadata_path, reason, *, run_key=None):
    return {
        'schema_version': EARLY_SUBMISSION_SCHEMA,
        'status': 'unavailable',
        'opt_in': False,
        'run_key': run_key,
        'metadata_path': str(metadata_path),
        'reason': reason,
        'prediction_available': {
            'queries': 0, 'expected_queries': None, 'tasks': 0,
            'expected_tasks': None,
        },
        'task_completion': {
            'status': 'unknown', 'completed_tasks': None,
            'expected_tasks': None,
        },
        'score': None,
        'candidates': {'selected': [], 'selected_count': 0,
                       'training_metrics_available': False},
        'progress': {
            'status': 'unavailable', 'expected_tasks': None,
            'expected_queries': None, 'rows': [],
        },
    }


def _early_metadata_entry(raw, metadata_path, run_key=None):
    """Select an explicit run entry from the registry without path discovery."""
    if not isinstance(raw, dict):
        return None, 'metadata is not an object'
    if raw.get('runs') is not None:
        runs = raw.get('runs')
        if not isinstance(runs, dict) or not runs:
            return None, 'metadata runs mapping is empty or invalid'
        key = run_key or raw.get('current_run')
        if key is None and len(runs) == 1:
            key = next(iter(runs))
        if not isinstance(key, str) or key not in runs:
            return None, 'metadata does not explicitly select a run'
        entry = runs[key]
        if not isinstance(entry, dict):
            return None, 'selected metadata run is not an object'
        merged = {k: v for k, v in raw.items() if k != 'runs'}
        merged.update(entry)
        return merged, key
    return raw, run_key or raw.get('run_id')


def _early_select_current_run(raw, metadata_path, *, snapshots=None):
    """Choose the live default without changing the explicit registry.

    ``current_run`` is a durable declaration and remains the tie-breaker, but
    it can point at a completed arm while a sibling arm of a shared run is
    still generating.  The dashboard's default view should follow the most
    active registered run in that case.  Callers that pass ``run_key`` still
    bypass this helper, so historical/detail URLs retain their requested arm.
    """
    if not isinstance(raw, dict) or not isinstance(raw.get('runs'), dict):
        return raw.get('current_run') if isinstance(raw, dict) else None
    declared = raw.get('current_run')
    keys = [key for key in raw['runs'] if isinstance(key, str)]
    if not keys:
        return declared if isinstance(declared, str) else None
    if snapshots is None:
        snapshots = {}
        # Resolve each entry explicitly.  This keeps selection receipt-gated
        # and avoids any path inference from a run directory name.
        for key in keys:
            try:
                snapshots[key] = early_submission_snapshot(
                    metadata_path=metadata_path, run_key=key)
            except Exception:
                # A malformed unrelated entry must not make the current
                # dashboard disappear; it simply cannot win selection.
                snapshots[key] = {}

    activity_rank = {
        'running': 3,
        'queued': 2,
        'checkpoint_available': 1,
    }
    active = [
        key for key in keys
        if activity_rank.get((snapshots.get(key) or {}).get('status'), 0) > 0
    ]
    if active:
        highest = max(
            activity_rank.get((snapshots.get(key) or {}).get('status'), 0)
            for key in active
        )
        best = [
            key for key in active
            if activity_rank.get((snapshots.get(key) or {}).get('status'), 0) == highest
        ]
        # Stable declaration tie-breaker; otherwise preserve registry order.
        if isinstance(declared, str) and declared in best:
            return declared
        return best[0]
    if isinstance(declared, str) and declared in keys:
        return declared
    return keys[0]


def early_submission_l4_pilot_metadata_template(
    plan, pilot_root, bundle_root, *, host_score_root=None
):
    """Return the inactive dashboard contract for the prepared 9B L4 pilot.

    The pilot controller has two distinct roots: its runtime root contains the
    queue, worker, checkpoints, and controller receipts, while the frozen
    bundle contains the label-free challenge projection.  Keeping those paths
    explicit prevents the dashboard from guessing an archive or accidentally
    treating a historical run as current.  ``enabled`` intentionally remains
    false until a dispatch receipt and a verified host-score location
    exist; this helper only produces a launch-ready template and never writes
    or registers it.
    """
    if not isinstance(plan, dict):
        raise ValueError('pilot plan must be an object')
    run_id = plan.get('run_id')
    if not isinstance(run_id, str) or not run_id:
        raise ValueError('pilot plan run_id is required')
    root = Path(pilot_root).absolute()
    bundle = Path(bundle_root).absolute()
    panel = plan.get('panel') if isinstance(plan.get('panel'), dict) else {}
    task_count = plan.get('task_count') or panel.get('tasks')
    query_count = plan.get('query_count') or panel.get('queries')
    challenge_sha = plan.get('challenge_sha256') or panel.get('challenge_sha256')
    return {
        'schema_version': EARLY_SUBMISSION_SCHEMA,
        'enabled': False,
        'status': plan.get('status', 'prepared_not_dispatched'),
        'run_id': run_id,
        'title': 'PUBLIC TRAINING · RLM external context · Qwen3.5-9B · 2×L4 · 15 tasks',
        'scope': 'PUBLIC TRAINING',
        'provenance': (
            f"ARC-AGI-2 public training existing salted-hash15 panel · "
            f"challenge SHA-256 {challenge_sha or 'pending'} · "
            'early answers are diagnostic and never leaderboard eligible'
        ),
        'model': plan.get('model', 'Qwen3.5-9B BF16 base'),
        'expected_tasks': task_count,
        'expected_queries': query_count,
        'concurrency': plan.get('concurrency'),
        # These are the exact paths produced by run_rlm_l4_early_pilot.py.
        'challenges_path': str(bundle / 'challenges.json'),
        'progress_root': str(root / 'early_queue'),
        'consumer_root': str(root / 'early_worker'),
        'worker_root': str(root / 'early_worker' / 'worker'),
        'checkpoint_root': str(root / 'early_checkpoints'),
        'records_path': str(root / 'pilot' / 'records.json'),
        'task_completion_path': str(root / 'FINAL_STATUS.json'),
        # The host-only scorer must write outside the immutable checkpoint and
        # is deliberately unset until the operator chooses that local path.
        'host_score_root': str(Path(host_score_root).absolute()) if host_score_root else None,
        'host_score_receipt_path': None,
        'leaderboard_eligible': False,
        'synthetic_smoke': False,
        'selection_contract': 'complete-first training-fit top2 distinct whole-task grids',
        'host_score_contract': {
            'schema_version': 'opencode-early-submission-score-v1',
            'solutions_read_only_host_side': True,
            'model_feedback_sent': False,
            'selection_changed_by_scoring': False,
            'full_denominator_required': True,
        },
    }


def _early_safe_task_shape(metadata, metadata_path, latest=None):
    """Read only task IDs/query counts from an explicitly declared challenge file."""
    task_ids = []
    query_counts = {}
    challenge_path = _early_declared_path(metadata, 'challenges_path', metadata_path)
    if challenge_path is not None and challenge_path.is_file() and not _early_path_has_symlink(challenge_path):
        challenges = read(challenge_path)
        if isinstance(challenges, dict):
            for task_id, task in challenges.items():
                if not isinstance(task_id, str) or not isinstance(task, dict):
                    continue
                tests = task.get('test')
                if not isinstance(tests, list):
                    continue
                task_ids.append(task_id)
                query_counts[task_id] = len(tests)
    if latest is not None:
        selection = latest.get('manifest', {}).get('selection')
        if isinstance(selection, dict):
            for task_id, selected in selection.items():
                if isinstance(task_id, str) and task_id not in query_counts:
                    task_ids.append(task_id)
                    indices = (selected or {}).get('expected_test_indices', []) if isinstance(selected, dict) else []
                    query_counts[task_id] = len(indices) if isinstance(indices, list) else 0
    progress_root = _early_declared_path(metadata, 'progress_root', metadata_path)
    if progress_root is not None:
        request_root = progress_root / 'requests'
        if request_root.is_dir() and not request_root.is_symlink():
            for task_dir in sorted(request_root.iterdir()):
                if task_dir.is_dir() and not task_dir.is_symlink() and task_dir.name not in query_counts:
                    task_ids.append(task_dir.name)
                    query_counts[task_dir.name] = 0
    # Preserve challenge order, then append any explicitly observed task IDs.
    expected_tasks = metadata.get('expected_tasks')
    if expected_tasks is None and latest is not None:
        expected_tasks = latest.get('manifest', {}).get('expected_tasks')
    expected_queries = metadata.get('expected_queries')
    if expected_queries is None and latest is not None:
        expected_queries = latest.get('manifest', {}).get('expected_queries')
    if expected_queries is None and query_counts:
        expected_queries = sum(query_counts.values())
    return task_ids, query_counts, expected_tasks, expected_queries


def _early_json_key(value):
    """Return a stable key for deduplicating grouped native records."""
    try:
        return json.dumps(value, sort_keys=True, separators=(',', ':'),
                          ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return repr(value)


def _early_execution_signature(record):
    """Identify one solver execution across duplicate query rows.

    Native task-group records can copy the same stages and usage into every
    query row.  Prefer an explicit execution identity, then the stable stage
    trace; only the final fallback includes the query index.  This keeps total
    tokens and elapsed seconds from being multiplied by the query count.
    """
    for key in ('record_id', 'execution_id', 'task_execution_id', 'rollout_id'):
        if record.get(key) is not None:
            return f'{key}:{record[key]}'
    stages = record.get('stages')
    if isinstance(stages, list) and stages:
        return 'stages:' + _early_json_key(stages)
    ignored = {'test_index', 'attempt_1', 'attempt_2', 'pred', 'pred_shape'}
    return 'record:' + _early_json_key({key: value for key, value in record.items()
                                        if key not in ignored})


def _early_number(value):
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _early_usage(item):
    """Extract provider token usage from one record/stage without labels."""
    if not isinstance(item, dict):
        return {'prompt': 0, 'completion': 0, 'total': 0, 'available': False,
                'incomplete': False}
    usage = item.get('usage') or item.get('tokens') or item.get('token_usage')
    if not isinstance(usage, dict) and isinstance(item.get('model_result'), dict):
        usage = item['model_result'].get('usage')
    if isinstance(usage, dict):
        prompt = _early_number(usage.get('prompt', usage.get('prompt_tokens',
                                                               usage.get('input_tokens'))))
        completion = _early_number(usage.get('completion', usage.get('completion_tokens',
                                                                       usage.get('output_tokens'))))
        total = _early_number(usage.get('total', usage.get('total_tokens')))
        if not total and (prompt or completion):
            total = prompt + completion
        accounting = item.get('usage_accounting')
        if not isinstance(accounting, dict) and isinstance(item.get('model_result'), dict):
            accounting = item['model_result'].get('usage_accounting')
        incomplete = False
        if isinstance(accounting, dict):
            scope = accounting.get('scope')
            incomplete = ((scope is not None and scope != 'full_generation') or
                          accounting.get('interrupted_generation_tokens_included') is False)
        return {'prompt': prompt, 'completion': completion, 'total': total,
                'available': bool(prompt or completion or total),
                'incomplete': incomplete}
    stages = item.get('stages')
    if isinstance(stages, list):
        parts = [_early_usage(stage) for stage in stages if isinstance(stage, dict)]
        return {
            'prompt': sum(part['prompt'] for part in parts),
            'completion': sum(part['completion'] for part in parts),
            'total': sum(part['total'] for part in parts),
            'available': any(part['available'] for part in parts),
            'incomplete': any(part['incomplete'] for part in parts),
        }
    return {'prompt': 0, 'completion': 0, 'total': 0, 'available': False,
            'incomplete': False}


def _early_seconds(record):
    value = record.get('seconds', record.get('elapsed_seconds',
                                               record.get('duration_seconds')))
    try:
        return max(0.0, float(value)) if value is not None else None
    except (TypeError, ValueError):
        return None


def _early_record_complete(record):
    status = str(record.get('status') or '').lower()
    return (status in {'complete', 'completed', 'finished', 'success'} or
            record.get('finished_unix') is not None or
            'training_ok_final' in record or 'training_ok' in record)


def _early_execution_metrics(metadata, metadata_path):
    """Project deduplicated native timings/tokens from the declared records.

    The provider reports completed-step usage for these runs, so the totals
    are explicitly marked as lower bounds when interrupted generations are not
    included.  The function only reads the declared records path and never
    reads query labels or predictions into the metrics projection.
    """
    records_path = _early_declared_path(metadata, 'records_path', metadata_path)
    configured = metadata.get('concurrency')
    try:
        configured = int(configured) if configured is not None else None
    except (TypeError, ValueError):
        configured = None
    empty_tokens = {'prompt': 0, 'completion': 0, 'total': 0,
                    'available': False, 'incomplete': False,
                    'counted_tasks': 0, 'accounting_scope': None}
    result = {
        'configured_concurrency': configured,
        'observed_concurrency': None,
        'observed_concurrency_basis': 'unavailable: records have no overlap intervals',
        'tokens': dict(empty_tokens),
        'solver_seconds_total': 0.0,
        'solver_seconds_per_completed_task': None,
        'completed_tasks_with_usage': 0,
        'rows': {},
        'records_available': 0,
    }
    if records_path is None or not records_path.is_file() or _early_path_has_symlink(records_path):
        return result
    payload = read(records_path)
    records = payload.get('records') if isinstance(payload, dict) else None
    if not isinstance(records, list):
        return result
    by_task = {}
    intervals = []
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get('task_id'), str):
            continue
        task_id = record['task_id']
        by_task.setdefault(task_id, {})[_early_execution_signature(record)] = record
        result['records_available'] += 1
        start = record.get('started_unix', record.get('start_unix'))
        finish = record.get('finished_unix', record.get('finish_unix'))
        try:
            if start is not None and finish is not None and float(finish) >= float(start):
                intervals.extend(((float(start), 1), (float(finish), -1)))
        except (TypeError, ValueError):
            pass
    if intervals:
        active = peak = 0
        for _timestamp, delta in sorted(intervals, key=lambda item: (item[0], -item[1])):
            active += delta
            peak = max(peak, active)
        result['observed_concurrency'] = peak
        result['observed_concurrency_basis'] = 'peak overlap from task start/finish timestamps'
    totals = {'prompt': 0, 'completion': 0, 'total': 0}
    completed_count = 0
    for task_id, unique in by_task.items():
        task_tokens = {'prompt': 0, 'completion': 0, 'total': 0,
                       'available': False, 'incomplete': False}
        seconds = 0.0
        has_seconds = False
        complete = False
        for record in unique.values():
            complete = complete or _early_record_complete(record)
            usage = _early_usage(record)
            for key in ('prompt', 'completion', 'total'):
                task_tokens[key] += usage[key]
            task_tokens['available'] = task_tokens['available'] or usage['available']
            task_tokens['incomplete'] = task_tokens['incomplete'] or usage['incomplete']
            value = _early_seconds(record)
            if value is not None:
                seconds += value
                has_seconds = True
        task_tokens['counted_tasks'] = 1 if complete and task_tokens['available'] else 0
        task_row = {
            'seconds': seconds if has_seconds else None,
            'tokens': task_tokens,
            'complete': complete,
            'token_usage_incomplete': task_tokens['incomplete'],
        }
        result['rows'][task_id] = task_row
        if not complete:
            continue
        completed_count += 1
        result['solver_seconds_total'] += seconds if has_seconds else 0.0
        if task_tokens['available']:
            result['completed_tasks_with_usage'] += 1
            for key in totals:
                totals[key] += task_tokens[key]
    result['tokens'].update(totals)
    result['tokens']['available'] = result['completed_tasks_with_usage'] > 0
    result['tokens']['counted_tasks'] = result['completed_tasks_with_usage']
    result['tokens']['incomplete'] = any(
        row['token_usage_incomplete'] for row in result['rows'].values()
        if row['complete'] and row['tokens']['available']
    )
    result['tokens']['accounting_scope'] = (
        'completed_steps_only_lower_bound' if result['tokens']['incomplete']
        else 'full_generation' if result['tokens']['available'] else None
    )
    result['completed_tasks'] = completed_count
    result['solver_seconds_per_completed_task'] = (
        result['solver_seconds_total'] / completed_count if completed_count else None
    )
    return result


def _early_runtime_health(metadata, metadata_path):
    """Read a fresh, explicitly synced controller status for one run.

    ``FINAL_STATUS.json`` is intentionally allowed to lag while a controller
    is generating.  A declared sync-health receipt can supply the live state,
    but only while its own observation and controller heartbeat are fresh;
    stale files must remain unknown rather than being projected as running.
    """
    path = _early_declared_path(metadata, 'sync_health_path', metadata_path)
    if path is None or not path.is_file() or _early_path_has_symlink(path):
        return None
    health = read(path)
    if not isinstance(health, dict):
        return None
    observed = health.get('observed_unix')
    try:
        age = time.time() - float(observed)
    except (TypeError, ValueError):
        return None
    if age < 0 or age > 120:
        return None
    controller = health.get('controller_status')
    if not isinstance(controller, dict):
        return None
    if controller.get('status') not in {'running', 'complete', 'finished'}:
        return None
    if controller.get('stale') is True:
        return None
    return {
        'status': controller.get('status'),
        'observed_unix': float(observed),
        'age_seconds': age,
        'controller_status': controller.get('status'),
        'source': 'declared fresh sync_health controller status',
    }


def _early_merge_execution_metrics(progress, metrics):
    """Attach timing/token columns to progress rows without changing status."""
    if not isinstance(progress, dict):
        return progress
    for row in progress.get('rows') or []:
        if not isinstance(row, dict):
            continue
        item = (metrics.get('rows') or {}).get(row.get('task_id')) or {}
        tokens = item.get('tokens') or {}
        row['seconds'] = item.get('seconds')
        row['tokens'] = {key: tokens.get(key, 0) for key in ('prompt', 'completion', 'total')}
        row['tokens_available'] = bool(tokens.get('available'))
        row['token_usage_incomplete'] = bool(item.get('token_usage_incomplete'))
        row['tokens_per_completed_item'] = (
            tokens.get('total') if row.get('task_record') == 'complete' and tokens.get('available')
            else None
        )
    progress['configured_concurrency'] = metrics.get('configured_concurrency')
    progress['observed_concurrency'] = metrics.get('observed_concurrency')
    progress['observed_concurrency_basis'] = metrics.get('observed_concurrency_basis')
    progress['tokens'] = metrics.get('tokens')
    progress['solver_seconds_total'] = metrics.get('solver_seconds_total')
    progress['solver_seconds_per_completed_task'] = metrics.get('solver_seconds_per_completed_task')
    progress['records_available'] = metrics.get('records_available', 0)
    return progress


def _early_progress(metadata, metadata_path, *, latest=None, score=None, completion=None):
    """Project explicit queue/worker/controller state without model outputs.

    Queue markers describe source capture, worker completion markers describe
    published candidates, worker failure receipts describe candidate
    rejections, and immutable training-metrics records describe training-only
    verification.  The controller records and host score receipt are separate
    signals; none is inferred from another.
    """
    task_ids, query_counts, expected_tasks, expected_queries = _early_safe_task_shape(
        metadata, metadata_path, latest
    )
    counts = {
        task_id: {'source_snapshots': 0, 'candidate_published': 0,
                  'candidate_rejected': 0, 'training_verifications': 0,
                  'training_passes': 0, 'training_failures': 0,
                  'selected_answers': 0, 'available_queries': 0,
                  'task_record': 'pending'}
        for task_id in task_ids
    }
    progress_root = _early_declared_path(metadata, 'progress_root', metadata_path)
    worker_root = _early_declared_path(metadata, 'worker_root', metadata_path)
    consumer_root = _early_declared_path(metadata, 'consumer_root', metadata_path)
    records_path = _early_declared_path(metadata, 'records_path', metadata_path)
    rejection_keys = set()

    def add_rejection(record, fallback_key):
        if not isinstance(record, dict):
            return
        task_id = record.get('task_id')
        if not isinstance(task_id, str) or not task_id:
            return
        # Worker failure receipts and consumer terminal records refer to the
        # same source via source_sha256 when available.  Deduplicate that
        # pair so a rejection is never displayed twice.
        key = (task_id, record.get('source_sha256') or record.get('failure_id')
               or record.get('request_id') or fallback_key)
        if key in rejection_keys:
            return
        rejection_keys.add(key)
        row(task_id)['candidate_rejected'] += 1

    def row(task_id):
        if task_id not in counts:
            counts[task_id] = {'source_snapshots': 0, 'candidate_published': 0,
                               'candidate_rejected': 0, 'training_verifications': 0,
                               'training_passes': 0, 'training_failures': 0,
                               'selected_answers': 0, 'available_queries': 0,
                               'task_record': 'observed'}
            task_ids.append(task_id)
            query_counts.setdefault(task_id, 0)
        return counts[task_id]

    if progress_root is not None:
        request_root = progress_root / 'requests'
        if request_root.is_dir() and not request_root.is_symlink():
            for task_dir in request_root.iterdir():
                if not task_dir.is_dir() or task_dir.is_symlink():
                    continue
                for marker_path in task_dir.glob('*.COMPLETE.json'):
                    if marker_path.is_symlink() or _early_path_has_symlink(marker_path):
                        continue
                    marker = read(marker_path)
                    if isinstance(marker, dict) and marker.get('status') == 'complete':
                        row(marker.get('task_id', task_dir.name))['source_snapshots'] += 1

    if worker_root is not None and worker_root.is_dir() and not worker_root.is_symlink():
        candidate_root = worker_root / 'candidates'
        if candidate_root.is_dir() and not candidate_root.is_symlink():
            for task_dir in candidate_root.iterdir():
                if not task_dir.is_dir() or task_dir.is_symlink():
                    continue
                for marker_path in task_dir.glob('*.COMPLETE.json'):
                    if marker_path.is_symlink() or _early_path_has_symlink(marker_path):
                        continue
                    marker = read(marker_path)
                    if isinstance(marker, dict) and marker.get('status') == 'complete':
                        row(marker.get('task_id', task_dir.name))['candidate_published'] += 1
        failure_root = worker_root / 'failures'
        if failure_root.is_dir() and not failure_root.is_symlink():
            for failure_path in failure_root.glob('*.receipt.json'):
                if failure_path.is_symlink() or _early_path_has_symlink(failure_path):
                    continue
                failure = read(failure_path)
                if isinstance(failure, dict) and failure.get('failure_kind') == 'candidate_rejection':
                    add_rejection(failure, failure_path.name)
        metrics_root = worker_root / 'training_metrics'
        if metrics_root.is_dir() and not metrics_root.is_symlink():
            for task_dir in metrics_root.iterdir():
                if not task_dir.is_dir() or task_dir.is_symlink():
                    continue
                for metrics_path in task_dir.glob('*.json'):
                    if metrics_path.is_symlink() or _early_path_has_symlink(metrics_path):
                        continue
                    metrics = read(metrics_path)
                    provenance = metrics.get('training_metrics_provenance') if isinstance(metrics, dict) else None
                    if (isinstance(metrics, dict)
                            and metrics.get('schema_version') == 'opencode-early-answer-training-metrics-v1'
                            and isinstance(provenance, dict)
                            and provenance.get('query_labels_loaded') is False):
                        item = row(metrics.get('task_id', task_dir.name))
                        item['training_verifications'] += 1
                        values = metrics.get('training_metrics') or {}
                        exact_pairs = values.get('exact_pairs')
                        pair_count = values.get('pair_count')
                        if (isinstance(exact_pairs, int) and not isinstance(exact_pairs, bool)
                                and isinstance(pair_count, int) and not isinstance(pair_count, bool)
                                and pair_count > 0 and exact_pairs == pair_count):
                            item['training_passes'] += 1
                        else:
                            item['training_failures'] += 1

    if consumer_root is not None and consumer_root.is_dir() and not consumer_root.is_symlink():
        completed_root = consumer_root / 'completed'
        if completed_root.is_dir() and not completed_root.is_symlink():
            for path in completed_root.glob('*.json'):
                if path.is_symlink() or _early_path_has_symlink(path):
                    continue
                record = read(path)
                if not isinstance(record, dict):
                    continue
                worker_result = record.get('worker_result') or {}
                task_id = worker_result.get('task_id') or record.get('task_id')
                if record.get('status') == 'candidate_rejected':
                    add_rejection({**worker_result, 'task_id': task_id,
                                   'request_id': record.get('request_id')}, path.name)
        failure_root = consumer_root / 'failures'
        if failure_root.is_dir() and not failure_root.is_symlink():
            for path in failure_root.glob('*.json'):
                if path.is_symlink() or _early_path_has_symlink(path):
                    continue
                record = read(path)
                if isinstance(record, dict) and record.get('status') == 'candidate_rejected':
                    add_rejection(record, path.name)

    if records_path is not None and records_path.is_file() and not _early_path_has_symlink(records_path):
        records_payload = read(records_path)
        records = records_payload.get('records') if isinstance(records_payload, dict) else None
        if isinstance(records, list):
            for record in records:
                if not isinstance(record, dict) or not isinstance(record.get('task_id'), str):
                    continue
                item = row(record['task_id'])
                status = str(record.get('status') or '').lower()
                if (status in {'complete', 'completed', 'finished', 'success'}
                        or record.get('finished_unix') is not None
                        or 'training_ok_final' in record or 'training_ok' in record):
                    item['task_record'] = 'complete'
                elif item['task_record'] == 'pending':
                    item['task_record'] = 'recorded'

    selected_by_task = {}
    if latest is not None:
        selection = latest.get('manifest', {}).get('selection')
        if isinstance(selection, dict):
            selected_by_task = selection
        submission = latest.get('submission')
        if isinstance(submission, dict):
            for task_id, guesses in submission.items():
                if not isinstance(guesses, list):
                    continue
                item = row(task_id)
                item['available_queries'] = sum(
                    1 for guess in guesses
                    if isinstance(guess, dict) and (guess.get('attempt_1') or guess.get('attempt_2'))
                )
    score_by_task = {}
    if isinstance(score, dict):
        score_by_task = {item.get('task_id'): item for item in score.get('task_scores', [])
                         if isinstance(item, dict) and isinstance(item.get('task_id'), str)}
    rows = []
    for task_id in task_ids:
        item = counts[task_id]
        selected = selected_by_task.get(task_id)
        selected_ids = selected.get('selected_candidate_ids') if isinstance(selected, dict) else []
        item['selected_answers'] = len(selected_ids) if isinstance(selected_ids, list) else 0
        task_score = score_by_task.get(task_id) or {}
        if item['candidate_published']:
            candidate_state = 'candidate_published'
        elif item['candidate_rejected']:
            candidate_state = 'candidate_rejected'
        elif item['source_snapshots']:
            candidate_state = 'captured'
        else:
            candidate_state = 'pending'
        rows.append({
            'task_id': task_id,
            'query_count': query_counts.get(task_id, 0),
            'source_snapshots': item['source_snapshots'],
            'candidate_state': candidate_state,
            'candidate_published': item['candidate_published'],
            'candidate_rejected': item['candidate_rejected'],
            'training_verification': (
                'pass' if item['training_passes'] else
                'checked_fail' if item['training_verifications'] else 'pending'
            ),
            'training_verifications': item['training_verifications'],
            'training_passes': item['training_passes'],
            'training_failures': item['training_failures'],
            'selected_answers': item['selected_answers'],
            'available_queries': item['available_queries'],
            'task_record': item['task_record'],
            'official_top1_points': task_score.get('top1_points'),
            'official_top2_points': task_score.get('top2_points'),
        })
    complete_count = sum(item['task_record'] == 'complete' for item in counts.values())
    checked_count = sum(item['training_verifications'] > 0 for item in counts.values())
    pass_count = sum(item['training_passes'] > 0 for item in counts.values())
    failed_count = sum(
        item['training_verifications'] > 0 and item['training_passes'] == 0
        for item in counts.values()
    )
    selected_count = sum(item['selected_answers'] > 0 for item in counts.values())
    status = (completion or {}).get('status') if isinstance(completion, dict) else None
    if status in {'complete', 'completed', 'finished'}:
        progress_status = 'complete'
    elif any(value for value in counts.values() if any(value.get(key) for key in (
        'source_snapshots', 'candidate_published', 'candidate_rejected', 'training_verifications'))):
        progress_status = 'running'
    else:
        progress_status = 'queued'
    return {
        'status': progress_status,
        'expected_tasks': expected_tasks,
        'expected_queries': expected_queries,
        'source_snapshots': sum(item['source_snapshots'] for item in counts.values()),
        'candidate_published': sum(item['candidate_published'] for item in counts.values()),
        'candidate_rejected': sum(item['candidate_rejected'] for item in counts.values()),
        # ``training_verified_tasks`` is retained as the pass count for API
        # compatibility.  A metrics file alone means only checked, not pass.
        'training_verified_tasks': pass_count,
        'training_checked_tasks': checked_count,
        'training_pass_tasks': pass_count,
        'training_failed_tasks': failed_count,
        'completed_tasks': complete_count,
        'selected_tasks': selected_count,
        'rows': rows,
    }


def _early_read_checkpoint(directory, expected_run_id):
    """Read and hash-check one immutable publisher snapshot."""
    complete_path = directory / 'COMPLETE.json'
    if not complete_path.is_file() or _early_path_has_symlink(complete_path):
        return None
    try:
        complete_bytes = complete_path.read_bytes()
        complete = json.loads(complete_bytes)
        if (complete.get('schema_version') != 'opencode-early-submission-complete-v1'
                or complete.get('status') != 'complete'
                or complete.get('snapshot_id') != directory.name):
            return None
        artifacts = {}
        for name in ('submission', 'manifest', 'receipt'):
            path = directory / f'{name}.json'
            if _early_path_has_symlink(path):
                return None
            payload = path.read_bytes()
            if _early_sha256(payload) != complete.get(f'{name}_sha256'):
                return None
            artifacts[name] = json.loads(payload)
        manifest = artifacts['manifest']
        receipt = artifacts['receipt']
        if (manifest.get('run_id') != expected_run_id
                or receipt.get('run_id') != expected_run_id
                or receipt.get('snapshot_id') != directory.name
                or manifest.get('submission_sha256') != complete.get('submission_sha256')
                or manifest.get('selection_uses_query_labels') is not False):
            return None
        return {
            'directory': directory,
            'complete': complete,
            'manifest': manifest,
            'submission': artifacts['submission'],
            'receipt': receipt,
        }
    except (OSError, ValueError, TypeError, KeyError):
        return None


def _early_candidate_rows(metadata, manifest):
    """Project selected source hashes and training metrics, if declared."""
    worker_root = _early_declared_path(metadata, 'worker_root',
                                       metadata.get('_metadata_path', ''))
    selection = manifest.get('selection')
    if not isinstance(selection, dict):
        return []
    evidence = {item.get('candidate_id'): item for item in manifest.get('worker_evidence', [])
                if isinstance(item, dict) and isinstance(item.get('candidate_id'), str)}
    rows = []
    for task_id, selected in selection.items():
        if not isinstance(selected, dict):
            continue
        ids = selected.get('selected_candidate_ids') or []
        source_hashes = selected.get('selected_source_sha256') or []
        for index, candidate_id in enumerate(ids):
            if not isinstance(candidate_id, str):
                continue
            source_sha = source_hashes[index] if index < len(source_hashes) else None
            receipt = None
            candidate = None
            if worker_root is not None:
                receipt_path = worker_root / 'candidates' / str(task_id) / f'{candidate_id}.receipt.json'
                candidate_path = worker_root / 'candidates' / str(task_id) / f'{candidate_id}.candidate.json'
                try:
                    receipt = read(receipt_path)
                    candidate = read(candidate_path)
                except OSError:
                    receipt = candidate = None
            if isinstance(candidate, dict):
                source_sha = candidate.get('source_sha256', source_sha)
            metrics = (receipt or {}).get('training_metrics')
            if not isinstance(metrics, dict) and isinstance(candidate, dict):
                metrics = candidate.get('training_metrics')
            if isinstance(metrics, dict):
                metrics = {key: metrics.get(key) for key in (
                    'exact_pairs', 'pair_count', 'cell_correct', 'cell_count')}
            else:
                metrics = None
            evidence_item = evidence.get(candidate_id) or {}
            rows.append({
                'task_id': str(task_id), 'candidate_id': candidate_id,
                'source_sha256': source_sha,
                'source_state': (candidate or {}).get('source_state', 'unknown'),
                'snapshot_ordinal': (candidate or {}).get('snapshot_ordinal'),
                'observed_unix': (candidate or {}).get('observed_unix'),
                'training_metrics': metrics,
                'candidate_sha256': evidence_item.get('candidate_sha256'),
                'training_metrics_available': metrics is not None,
            })
    return rows


def _early_score_for_snapshot(metadata, snapshot):
    """Read only a separately declared host score receipt for this snapshot."""
    score_path_text = metadata.get('host_score_receipt_path')
    score_root = _early_declared_path(metadata, 'host_score_root',
                                      metadata.get('_metadata_path', ''))
    paths = []
    if score_path_text:
        score_path = _early_declared_path(metadata, 'host_score_receipt_path',
                                          metadata.get('_metadata_path', ''))
        if score_path is not None:
            paths.append(score_path)
    elif score_root is not None and score_root.is_dir():
        # This is bounded to the explicitly declared score root.  It never
        # searches a run archive or promotes an unrelated score artifact.
        paths.extend(sorted(score_root.glob('*.json')))
    for path in paths:
        if _early_path_has_symlink(path):
            continue
        score = read(path)
        if not isinstance(score, dict):
            continue
        binding = score.get('binding') or {}
        if (score.get('schema_version') != 'opencode-early-submission-score-v1'
                or score.get('run_id') != metadata.get('run_id')
                or binding.get('checkpoint_id') != snapshot['complete'].get('snapshot_id')
                or score.get('model_feedback_sent') is not False
                or score.get('external_competition_score') is not False
                or score.get('selection_changed_by_scoring') is not False):
            continue
        expected = snapshot['manifest'].get('expected_tasks')
        if (score.get('expected_tasks') != expected
                or score.get('expected_queries') != snapshot['manifest'].get('expected_queries')):
            continue
        return {
            'receipt_path': str(path),
            'status': score.get('score_status'),
            'score_is_final': bool(
                score.get('score_is_final') is True or
                str(score.get('score_status') or '').lower() in {
                    'final', 'complete', 'official_final', 'official_complete'
                }
            ),
            'official_top1_points': score.get('top1_points'),
            'official_top2_points': score.get('top2_points'),
            'official_top1_rate': score.get('official_equivalent_top1'),
            'official_top2_rate': score.get('official_equivalent_top2'),
            'expected_tasks': score.get('expected_tasks'),
            'expected_queries': score.get('expected_queries'),
            'available_queries': score.get('available_queries'),
            'task_scores': score.get('task_scores') or [],
            'scored_unix': score.get('scored_unix'),
            'solutions_sha256': binding.get('solutions_sha256'),
            'full_denominator': True,
        }
    return None


def early_submission_snapshot(metadata_path=None, run_key=None):
    """Project explicitly declared early checkpoints and optional host scores.

    The publisher has no label access and does not score.  This projection
    keeps its prediction availability separate from task terminality, and only
    displays official-equivalent numbers when a matching host-only score
    receipt is explicitly declared by the run metadata.
    """
    metadata_path = Path(metadata_path or EARLY_SUBMISSION_METADATA)
    raw = read(metadata_path)
    if run_key is None and isinstance(raw, dict) and isinstance(raw.get('runs'), dict):
        # Resolve each declared arm once and reuse the selected projection.
        # The live endpoint is polled frequently; recomputing the winning arm
        # after selection needlessly rereads large archived records.
        candidate_snapshots = {
            key: early_submission_snapshot(metadata_path=metadata_path, run_key=key)
            for key in raw['runs'] if isinstance(key, str)
        }
        run_key = _early_select_current_run(
            raw, metadata_path, snapshots=candidate_snapshots)
        selected_snapshot = candidate_snapshots.get(run_key)
        if isinstance(selected_snapshot, dict):
            return selected_snapshot
    metadata, selected_key = _early_metadata_entry(raw, metadata_path, run_key)
    if metadata is None:
        return _early_unavailable(metadata_path, selected_key, run_key=run_key)
    metadata['_metadata_path'] = str(metadata_path)
    if metadata.get('enabled') is not True:
        return _early_unavailable(metadata_path, 'metadata opt-in is not enabled',
                                  run_key=selected_key)
    if metadata.get('schema_version') != EARLY_SUBMISSION_SCHEMA:
        return _early_unavailable(metadata_path, 'unsupported metadata schema',
                                  run_key=selected_key)
    run_id = metadata.get('run_id')
    if not isinstance(run_id, str) or not run_id:
        return _early_unavailable(metadata_path, 'metadata run_id is required',
                                  run_key=selected_key)
    provider_stop = _early_provider_stop(metadata)
    try:
        checkpoint_root = _early_declared_path(metadata, 'checkpoint_root',
                                               metadata_path, required=True)
        # Candidate receipts are optional, but when supplied they are also
        # explicit and are never inferred from checkpoint paths.
        _early_declared_path(metadata, 'worker_root', metadata_path)
        _early_declared_path(metadata, 'consumer_root', metadata_path)
        _early_declared_path(metadata, 'progress_root', metadata_path)
        _early_declared_path(metadata, 'records_path', metadata_path)
        _early_declared_path(metadata, 'challenges_path', metadata_path)
        completion_path = _early_declared_path(metadata, 'task_completion_path', metadata_path)
        snapshots_root = checkpoint_root / 'snapshots'
        snapshots = []
        if snapshots_root.is_dir() and not _early_path_has_symlink(snapshots_root):
            for directory in snapshots_root.iterdir():
                if directory.is_dir() and not directory.is_symlink():
                    snapshot = _early_read_checkpoint(directory, run_id)
                    if snapshot is not None:
                        snapshots.append(snapshot)
        snapshots.sort(key=lambda item: (
            float(item['receipt'].get('submission_durable_unix') or 0),
            item['complete'].get('snapshot_id', ''),
        ))
        latest = snapshots[-1] if snapshots else None
        completion = {'status': 'unknown', 'completed_tasks': None,
                      'expected_tasks': metadata.get('expected_tasks')}
        if completion_path is not None and completion_path.is_file():
            value = read(completion_path)
            if isinstance(value, dict):
                completion = {
                    'status': value.get('status', value.get('state', 'unknown')),
                    'completed_tasks': value.get('completed_tasks', value.get('complete')),
                    'expected_tasks': value.get('expected_tasks', metadata.get('expected_tasks')),
                    'completed_queries': value.get('completed_queries'),
                    'terminal': value.get('terminal', value.get('final')),
                    'path': str(completion_path),
                }

        execution_metrics = _early_execution_metrics(metadata, metadata_path)
        runtime_health = _early_runtime_health(metadata, metadata_path)
        runtime_provenance = metadata.get('runtime_provenance')
        runtime_provenance = runtime_provenance if isinstance(runtime_provenance, dict) else {}

        if (completion.get('status') in (None, 'unknown')
                and isinstance(runtime_health, dict)
                and runtime_health.get('status') == 'running'):
            completion = {
                **completion,
                'status': 'running',
                'terminal': False,
                'source': runtime_health['source'],
                'observed_unix': runtime_health['observed_unix'],
            }

        def merge_interim_completion(current, progress):
            """Expose declared task records before the controller finalizes.

            A controller status file can be fresh and still carry a null or
            stale completed count while the evaluator's declared records have
            already been durably written.  Keep terminal status authoritative,
            but use the monotonic record count for a live progress display.
            """
            observed = progress.get('completed_tasks') if isinstance(progress, dict) else None
            if (not isinstance(observed, int) or isinstance(observed, bool)
                    or observed <= 0 or current.get('terminal') is True):
                return current
            existing = current.get('completed_tasks')
            if isinstance(existing, int) and not isinstance(existing, bool) and existing >= observed:
                return current
            return {
                **current,
                'status': current.get('status') if current.get('status') not in (None, 'unknown') else 'running',
                'completed_tasks': observed,
                'expected_tasks': progress.get('expected_tasks', current.get('expected_tasks')),
                'source': 'declared records_path (interim task records)',
                'terminal': False,
            }

        if latest is None:
            progress = _early_progress(metadata, metadata_path, completion=completion)
            _early_merge_execution_metrics(progress, execution_metrics)
            completion = merge_interim_completion(completion, progress)
            timing = _local_early_pair_timing(
                metadata, metadata_path, score=None, now=time.time())
            return _mark_early_provider_interrupted({
                'schema_version': EARLY_SUBMISSION_SCHEMA,
                'status': 'queued', 'opt_in': True, 'run_key': selected_key,
                'run_id': run_id, 'title': metadata.get('title'),
                'scope': metadata.get('scope'), 'provenance': metadata.get('provenance'),
                'leaderboard_eligible': bool(metadata.get('leaderboard_eligible', False)),
                'metadata_path': str(metadata_path), 'reason': 'no immutable checkpoint yet',
                'prediction_available': {'queries': 0, 'expected_queries': metadata.get('expected_queries'),
                                         'tasks': 0, 'expected_tasks': metadata.get('expected_tasks')},
                'task_completion': completion, 'score': None,
                'concurrency': execution_metrics.get('configured_concurrency'),
                'configured_concurrency': execution_metrics.get('configured_concurrency'),
                'observed_concurrency': execution_metrics.get('observed_concurrency'),
                'observed_concurrency_basis': execution_metrics.get('observed_concurrency_basis'),
                'tokens': execution_metrics.get('tokens'),
                'total_tokens': execution_metrics.get('tokens', {}).get('total'),
                'tokens_per_completed_item': (
                    execution_metrics.get('tokens', {}).get('total') /
                    execution_metrics.get('tokens', {}).get('counted_tasks')
                    if execution_metrics.get('tokens', {}).get('available') and
                    execution_metrics.get('tokens', {}).get('counted_tasks') else None
                ),
                'solver_seconds_total': execution_metrics.get('solver_seconds_total'),
                'solver_seconds_per_completed_task': execution_metrics.get(
                    'solver_seconds_per_completed_task'),
                'server_startup_seconds': runtime_provenance.get('model_server_startup_seconds'),
                'runtime_health': runtime_health,
                'wall_seconds_startup_inclusive': None,
                'timing': timing,
                'candidates': {'selected': [], 'selected_count': 0,
                               'training_metrics_available': False},
                'progress': progress,
            }, provider_stop)
        manifest = latest['manifest']
        receipt = latest['receipt']
        expected_tasks = manifest.get('expected_tasks', metadata.get('expected_tasks'))
        expected_queries = manifest.get('expected_queries', metadata.get('expected_queries'))
        available_queries = receipt.get('available_queries', manifest.get('available_queries', 0))
        selected_candidates = _early_candidate_rows(metadata, manifest)
        score = _early_score_for_snapshot(metadata, latest)
        progress = _early_progress(metadata, metadata_path, latest=latest,
                                   score=score, completion=completion)
        _early_merge_execution_metrics(progress, execution_metrics)
        completion = merge_interim_completion(completion, progress)
        timing = _local_early_pair_timing(
            metadata, metadata_path, score=score, now=time.time())
        projected_status = (
            'complete' if completion.get('status') in ('complete', 'completed', 'finished') else
            'running' if completion.get('status') == 'running' else
            'checkpoint_available'
        )
        # A local shared pair can finish this arm and publish an interim
        # checkpoint before its sibling or the final host score.  Keep the
        # task-level record visible, but do not present the arm as complete.
        if (projected_status == 'complete' and isinstance(timing, dict)
                and timing.get('status') in {'pair_terminal_pending',
                                              'terminal_score_pending'}):
            projected_status = 'checkpoint_available'
        return _mark_early_provider_interrupted({
            'schema_version': EARLY_SUBMISSION_SCHEMA,
            'status': projected_status,
            'opt_in': True, 'run_key': selected_key, 'run_id': run_id,
            'title': metadata.get('title'), 'scope': metadata.get('scope'),
            'provenance': metadata.get('provenance'), 'model': metadata.get('model'),
            'leaderboard_eligible': bool(metadata.get('leaderboard_eligible', False)),
            'synthetic_smoke': bool(metadata.get('synthetic_smoke', False)),
            'metadata_path': str(metadata_path),
            'checkpoint': {
                'snapshot_id': latest['complete'].get('snapshot_id'),
                'submission_sha256': latest['complete'].get('submission_sha256'),
                'submission_path': str(latest['directory'] / 'submission.json'),
                'manifest_path': str(latest['directory'] / 'manifest.json'),
                'receipt_path': str(latest['directory'] / 'receipt.json'),
                'observed_complete_candidates_unix': receipt.get('observed_complete_candidates_unix'),
                'submission_durable_unix': receipt.get('submission_durable_unix'),
                'startup_inclusive_seconds': receipt.get('startup_inclusive_seconds'),
                'timestamp_basis': receipt.get('timestamp_basis'),
            },
            'prediction_available': {
                'queries': available_queries, 'expected_queries': expected_queries,
                'tasks': sum(1 for selected in (manifest.get('selection') or {}).values()
                             if selected.get('selected_candidate_ids')),
                'expected_tasks': expected_tasks,
            },
            'task_completion': completion,
            'score': score,
            'concurrency': execution_metrics.get('configured_concurrency'),
            'configured_concurrency': execution_metrics.get('configured_concurrency'),
            'observed_concurrency': execution_metrics.get('observed_concurrency'),
            'observed_concurrency_basis': execution_metrics.get('observed_concurrency_basis'),
            'tokens': execution_metrics.get('tokens'),
            'total_tokens': execution_metrics.get('tokens', {}).get('total'),
            'tokens_per_completed_item': (
                execution_metrics.get('tokens', {}).get('total') /
                execution_metrics.get('tokens', {}).get('counted_tasks')
                if execution_metrics.get('tokens', {}).get('available') and
                execution_metrics.get('tokens', {}).get('counted_tasks') else None
            ),
            'solver_seconds_total': execution_metrics.get('solver_seconds_total'),
            'solver_seconds_per_completed_task': execution_metrics.get(
                'solver_seconds_per_completed_task'),
            'server_startup_seconds': runtime_provenance.get('model_server_startup_seconds'),
            'runtime_health': runtime_health,
            'wall_seconds_startup_inclusive': receipt.get('startup_inclusive_seconds'),
            'timing': timing,
            'candidates': {
                'selected': selected_candidates,
                'selected_count': sum(len((selected or {}).get('selected_candidate_ids') or [])
                                      for selected in (manifest.get('selection') or {}).values()),
                'training_metrics_available': any(row.get('training_metrics_available')
                                                  for row in selected_candidates),
            },
            'progress': progress,
        }, provider_stop)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return _early_unavailable(metadata_path, f'invalid declared artifacts: {exc}',
                                  run_key=selected_key)


def early_submission_registry_snapshot(metadata_path=None):
    """Project every explicitly registered early-answer run independently.

    The single-run endpoint remains the compatibility view selected by
    ``current_run``.  This endpoint is the multi-run view used when two model
    workers are active concurrently: each entry is resolved through the same
    opt-in and provenance checks as the single-run projection, and no path is
    inferred from another entry or from a run directory name.
    """
    metadata_path = Path(metadata_path or EARLY_SUBMISSION_METADATA)
    raw = read(metadata_path)
    if not isinstance(raw, dict):
        return {
            'schema_version': EARLY_SUBMISSION_SCHEMA,
            'status': 'unavailable', 'opt_in': False,
            'current_run': None, 'registry_path': str(metadata_path),
            'runs': {}, 'run_count': 0, 'active_run_count': 0,
            'reason': 'metadata is not an object',
        }
    declared_runs = raw.get('runs')
    if isinstance(declared_runs, dict):
        keys = [key for key in declared_runs if isinstance(key, str)]
    elif 'run_id' in raw:
        key = raw.get('run_id')
        keys = [key] if isinstance(key, str) and key else []
    else:
        keys = []
    # Resolve every declared arm explicitly first.  The default selection may
    # move to a sibling that is actually running, while detail selections and
    # the registry file itself remain unchanged.
    runs = {
        key: early_submission_snapshot(metadata_path=metadata_path, run_key=key)
        for key in keys
    }
    current = _early_select_current_run(raw, metadata_path, snapshots=runs)
    if isinstance(current, str) and current in runs:
        keys = [current] + [key for key in keys if key != current]
        runs = {key: runs[key] for key in keys}
    opted_in = {
        key: snapshot for key, snapshot in runs.items()
        if snapshot.get('opt_in') is True
    }
    active = {
        key: snapshot for key, snapshot in opted_in.items()
        if snapshot.get('status') in {'queued', 'running', 'checkpoint_available'}
    }
    provider_interrupted = {
        key: snapshot for key, snapshot in opted_in.items()
        if snapshot.get('status') == 'provider_interrupted'
    }
    return {
        'schema_version': EARLY_SUBMISSION_SCHEMA,
        'status': 'running' if any(snapshot.get('status') in {'queued', 'running', 'checkpoint_available'}
                                   for snapshot in active.values()) else
                  'complete' if opted_in and all(snapshot.get('status') == 'complete'
                                                  for snapshot in opted_in.values()) else
                  'provider_interrupted' if provider_interrupted else
                  'unavailable',
        'opt_in': bool(opted_in),
        'current_run': current if isinstance(current, str) else None,
        'registry_path': str(metadata_path),
        'runs': runs,
        'run_count': len(runs),
        'active_run_count': len(active),
        'opted_in_run_count': len(opted_in),
        'provider_interrupted_run_count': len(provider_interrupted),
        'reason': None if opted_in else 'no explicitly opted-in run entries',
    }


def read_text_number(path):
    try:
        return float(path.read_text().strip())
    except (OSError, ValueError):
        return None


def _early_float_file(path):
    """Read one host lifecycle timestamp without following links."""
    if path is None or _early_path_has_symlink(path):
        return None
    try:
        value = Path(path).read_text(encoding='utf-8').strip()
        return float(value) if value else None
    except (OSError, TypeError, ValueError):
        return None


def _local_early_pair_peer_metadata(metadata, metadata_path):
    """Resolve the explicitly declared sibling arm of the local pair.

    This is intentionally a registry-key lookup, never a directory scan.  It
    lets each per-arm API response report the shared sequence clock while
    keeping the timing correction isolated from unrelated early-answer runs.
    """
    if (metadata.get('pair_run_id') != LOCAL_EARLY_PAIR_RUN_ID or
            metadata.get('arm') not in {'control', 'early_source'}):
        return None
    peer_arm = 'early_source' if metadata.get('arm') == 'control' else 'control'
    raw = read(metadata_path)
    runs = raw.get('runs') if isinstance(raw, dict) else None
    if not isinstance(runs, dict):
        return None
    peer = runs.get(f'{LOCAL_EARLY_PAIR_RUN_ID}:{peer_arm}')
    if not isinstance(peer, dict):
        return None
    merged = {key: value for key, value in raw.items() if key != 'runs'}
    merged.update(peer)
    return merged


def _local_early_pair_arm_inputs(metadata, metadata_path, *, now=None):
    """Read lifecycle clocks for one local pair arm.

    The returned endpoint is a terminal marker when one exists, otherwise a
    fresh controller observation.  In particular, the early arm's historical
    ``preflight_setup_seconds`` is not used: it includes the completed control
    arm and would make the treatment look much slower than its own interval.
    """
    if (metadata.get('pair_run_id') != LOCAL_EARLY_PAIR_RUN_ID or
            metadata.get('arm') not in {'control', 'early_source'}):
        return None
    runtime = metadata.get('runtime_provenance')
    runtime = runtime if isinstance(runtime, dict) else {}
    sync = metadata.get('sync_config')
    sync = sync if isinstance(sync, dict) else {}
    archive_value = metadata.get('archive_root') or sync.get('archive_root')
    archive = Path(archive_value) if isinstance(archive_value, str) else None
    if archive is None or _early_path_has_symlink(archive):
        return None

    def path_from(*values):
        for value in values:
            if isinstance(value, str) and value:
                path = Path(value)
                if not _early_path_has_symlink(path):
                    return path
        return None

    server_clock_path = path_from(
        runtime.get('server_clock_path'), sync.get('shared_server_clock_path'))
    arm_clock_path = path_from(runtime.get('arm_clock_path'), sync.get('arm_clock_path'))
    server_clock = read(server_clock_path) if server_clock_path else None
    server_clock = server_clock if isinstance(server_clock, dict) else {}
    arm_clock = read(arm_clock_path) if arm_clock_path else None
    arm_clock = arm_clock if isinstance(arm_clock, dict) else {}
    dispatch = None
    for name in ('DISPATCH.json', 'DISPATCH_RECEIPT.json'):
        candidate = archive / name
        value = read(candidate)
        if isinstance(value, dict):
            dispatch = value
            break
    dispatch = dispatch if isinstance(dispatch, dict) else {}
    final_status = read(archive / 'FINAL_STATUS.json')
    final_status = final_status if isinstance(final_status, dict) else {}
    arm_result = read(archive / 'ARM_RESULT.json')
    arm_result = arm_result if isinstance(arm_result, dict) else {}
    controller = read(archive / 'CONTROLLER_STATUS.json')
    controller = controller if isinstance(controller, dict) else {}
    health_path = path_from(sync.get('health_path'))
    health = read(health_path) if health_path else None
    health = health if isinstance(health, dict) else {}

    def number(*values):
        for value in values:
            try:
                if value is not None:
                    number_value = float(value)
                    if math.isfinite(number_value):
                        return number_value
            except (TypeError, ValueError):
                continue
        return None

    server_launch = number(server_clock.get('launch_started_unix'),
                            arm_clock.get('server_launch_unix'),
                            dispatch.get('server_launch_unix'))
    server_ready = number(server_clock.get('server_ready_unix'),
                           arm_clock.get('server_ready_unix'))
    server_startup = (max(0.0, server_ready - server_launch)
                      if server_ready is not None and server_launch is not None else
                      number(runtime.get('model_server_startup_seconds'),
                             arm_clock.get('server_startup_seconds')))
    arm_started = number(arm_clock.get('arm_started_unix'),
                         runtime.get('arm_started_unix'),
                         _early_float_file(archive / 'ARM_STARTED_UNIX'))
    generation_dispatched = number(
        arm_clock.get('generation_dispatched_unix'),
        dispatch.get('generation_dispatched_unix'),
        dispatch.get('dispatched_unix'), dispatch.get('dispatch_unix'))
    terminal_unix = number(
        _early_float_file(archive / 'TERMINAL'),
        arm_clock.get('arm_finished_unix'),
        _early_float_file(archive / 'GENERATION_TERMINAL'))
    final_state = str(final_status.get('status') or '').lower()
    arm_result_state = str(arm_result.get('status') or '').lower()
    terminal_recorded = final_state in {'complete', 'completed', 'finished'} or \
        arm_result_state in {'complete', 'completed', 'finished'}
    terminal_observed = terminal_unix is not None
    terminal_evidence = terminal_observed and terminal_recorded
    observed_unix = number(
        health.get('observed_unix'), controller.get('observed_unix'), now,
    )
    endpoint_unix = terminal_unix if terminal_evidence else observed_unix
    if endpoint_unix is None:
        endpoint_unix = generation_dispatched
    return {
        'arm': metadata.get('arm'),
        'server_launch_unix': server_launch,
        'server_ready_unix': server_ready,
        'server_startup_seconds': server_startup,
        'arm_started_unix': arm_started,
        'generation_dispatched_unix': generation_dispatched,
        'terminal_unix': terminal_unix,
        'terminal_observed': terminal_observed,
        'terminal_recorded': terminal_recorded,
        'terminal_evidence': terminal_evidence,
        'observed_unix': observed_unix,
        'endpoint_unix': endpoint_unix,
        'controller_status': controller.get('status'),
    }


def _local_early_pair_timing(metadata, metadata_path, *, score=None,
                             now=None):
    """Build non-misleading timing fields for the local shared-server pair.

    ``shared_sequence_elapsed_seconds`` is the wall clock from the one server
    launch through the current pair endpoint.  ``arm_generation_elapsed`` and
    ``arm_setup`` are arm-local intervals.  The standalone value is explicitly
    a projection until both arms have authoritative terminal records and a
    final host score; it is never presented as a completed result early.
    """
    if (metadata.get('pair_run_id') != LOCAL_EARLY_PAIR_RUN_ID or
            metadata.get('arm') not in {'control', 'early_source'}):
        return None
    if now is None:
        now = time.time()
    own = _local_early_pair_arm_inputs(metadata, metadata_path, now=now)
    if own is None:
        return None
    peer_metadata = _local_early_pair_peer_metadata(metadata, metadata_path)
    peer = (_local_early_pair_arm_inputs(peer_metadata, metadata_path, now=now)
            if peer_metadata is not None else None)
    clocks = [value for value in (own, peer) if value is not None]
    server_launch = own.get('server_launch_unix')
    if server_launch is None:
        return None
    endpoints = [value.get('endpoint_unix') for value in clocks
                 if value.get('endpoint_unix') is not None]
    pair_endpoint = max(endpoints) if endpoints else None
    pair_terminal = len(clocks) == 2 and all(value.get('terminal_evidence') for value in clocks)
    generation = None
    if (own.get('generation_dispatched_unix') is not None and
            own.get('endpoint_unix') is not None):
        generation = max(0.0, own['endpoint_unix'] - own['generation_dispatched_unix'])
    setup = None
    if (own.get('arm_started_unix') is not None and
            own.get('generation_dispatched_unix') is not None):
        setup = max(0.0, own['generation_dispatched_unix'] - own['arm_started_unix'])
    startup = own.get('server_startup_seconds')
    starts = [value['arm_started_unix'] for value in clocks
              if value.get('arm_started_unix') is not None]
    ready = own.get('server_ready_unix')
    # Shared preflight ends at the first arm start. Its own setup is charged
    # separately below, so neither omit preflight nor count first-arm setup twice.
    first_arm_preflight = (max(0.0, min(starts) - ready)
                           if len(starts) == 2 and ready is not None else None)
    standalone = (startup + first_arm_preflight + setup + generation
                  if all(value is not None for value in (startup, first_arm_preflight, setup, generation))
                  else None)
    score_status = str((score or {}).get('status') or '').lower()
    score_final = bool((score or {}).get('score_is_final') is True or
                       score_status in {'final', 'complete', 'official_final',
                                        'official_complete'})
    if not own.get('terminal_evidence'):
        timing_status = 'running'
    elif not pair_terminal:
        timing_status = 'pair_terminal_pending'
    elif not score_final:
        timing_status = 'terminal_score_pending'
    else:
        timing_status = 'complete'
    top2 = (score or {}).get('official_top2_points')
    try:
        top2 = float(top2) if top2 is not None else None
    except (TypeError, ValueError):
        top2 = None
    shared_elapsed = (max(0.0, pair_endpoint - server_launch)
                      if pair_endpoint is not None else None)
    def rate(points, seconds):
        return (points * 3600.0 / seconds
                if points is not None and seconds is not None and seconds > 0 else None)
    notes = [
        'Shared sequence wall includes the other arm and is not this arm\'s generation time.',
        'Standalone reconstruction is provisional until both arms have terminal records and a final host score.',
        'Reconstruction includes shared preflight once per standalone comparison; it is not a measured independent cold-start run.',
    ]
    if metadata.get('arm') == 'early_source':
        notes.append('Treatment setup is measured from its own arm start; prior control-arm wait is excluded.')
    return {
        'schema_version': LOCAL_EARLY_PAIR_TIMING_SCHEMA,
        'scope': 'local_early_source_pair',
        'arm': own.get('arm'),
        'status': timing_status,
        'is_final': timing_status == 'complete',
        'pair_terminal': pair_terminal,
        'arm_terminal': bool(own.get('terminal_evidence')),
        'score_final': score_final,
        'score_status': score_status or None,
        'server_launch_unix': server_launch,
        'server_ready_unix': own.get('server_ready_unix'),
        'server_startup_seconds': startup,
        'shared_first_arm_preflight_seconds': first_arm_preflight,
        'arm_started_unix': own.get('arm_started_unix'),
        'generation_dispatched_unix': own.get('generation_dispatched_unix'),
        'arm_setup_seconds': setup,
        'arm_generation_elapsed_seconds': generation,
        'shared_sequence_elapsed_seconds': shared_elapsed,
        'shared_sequence_endpoint_unix': pair_endpoint,
        'standalone_reconstructed_seconds': standalone,
        'standalone_reconstruction_status': 'complete' if timing_status == 'complete' else 'provisional',
        'standalone_reconstruction_basis': (
            'server startup + shared preflight before first arm start + this arm setup + this arm generation interval'
        ),
        'interim_top2_points': top2,
        'interim_top2_points_per_shared_sequence_hour': rate(top2, shared_elapsed),
        'interim_top2_points_per_standalone_hour': rate(top2, standalone),
        'notes': notes,
    }


def read_training_repl_journal(record_dir, task_id):
    """Read the optional training-only REPL journal for one task.

    The REPL server writes ``training_repl_journal.jsonl`` inside the task's
    scratch workspace.  Keep the lookup deliberately narrow: a journal from a
    different task must never be shown in this task's detail view, and a
    run-level journal without task identifiers cannot be safely attributed.
    """
    task_dir = record_dir / 'scratch' / f'scratch_{task_id}'
    candidates = (
        task_dir / 'training_repl_journal.jsonl',
        record_dir / f'scratch_{task_id}' / 'training_repl_journal.jsonl',
        record_dir / 'scratch' / task_id / 'training_repl_journal.jsonl',
    )
    for path in candidates:
        if not path.is_file():
            continue
        try:
            entries = []
            for line in path.read_text(encoding='utf-8').splitlines():
                try:
                    entry = json.loads(line)
                except ValueError:
                    # A process can be killed while appending the final JSONL
                    # line.  Preserve the valid preceding entries.
                    continue
                if isinstance(entry, dict):
                    entries.append(entry)
        except OSError:
            continue
        return {
            'scope': 'training_only',
            'path': str(path),
            'entries': entries,
        }
    return None


def vast_l4fix4_snapshot():
    """Read the opt-in local Vast panel without exposing provider credentials."""
    try:
        from watch_vast_l4fix4_dashboard import load_vast_snapshot

        return load_vast_snapshot(VAST_PANEL_CONFIG)
    except Exception as exc:
        return {
            'schema_version': 'vast-l4fix4-dashboard-v1',
            'run_id': 'vastl4fix4',
            'title': 'Vast L4 fix4',
            'state': {'name': 'error', 'active': False, 'final': False, 'queued': False},
            'metrics': {'expected_tasks': 0, 'completed_tasks': 0, 'passed_tasks': 0,
                        'top1_tasks': 0, 'top2_tasks': 0,
                        'tokens': {'prompt': 0, 'completion': 0, 'total': 0},
                        'phase_counts': {}},
            'tasks': [],
            'warnings': [f'Vast panel unavailable: {type(exc).__name__}: {exc}'],
        }


def research_task_detail(run, arm, task_id):
    """Local dashboard-only boards and traces; never consumed by inference."""
    names = {'tooldelivery': 'opencode_tool_delivery_training15_20260907',
             'native9b': 'opencode_9b_native_training15_20260907',
             'originalrandom': 'opencode_original_random_eval15_control_20260907',
             'inspectioneval': 'opencode_training_inspection_selected_eval15_20260907',
             'trainrepl': 'opencode_training_repl_train15_20260907',
             'trainanalysis': 'opencode_training_analysis_train15_20260907',
             'reserved': 'opencode_reserved_delivery_canary_20260907',
             'residual': 'opencode_visual_residual_tools_20260907',
             'seededresidual': 'opencode_visual_seeded_tools_20260907',
             'l4': 'vast_l4_deadline_20260907',
             'l427b': 'vast_l4_27b_streamed_20260907',
             'l49bstream': 'vast_l4_9b_streamed_20260907',
             'l49breplay': 'vast_l4_9b_code_replay_20260907',
             'l49matrix': 'vast_l4_9b_fp8_matrix_20260907',
             'l4originaleval': 'vast_l4_original_eval15_20260907',
             'l4originalnative': 'opencode_original_random15_l4_native_tools_verified_20260908',
             'l427vvisual': 'vast_l4_27b_vllm_visual_20260907',
             'evalvisual': 'opencode_visual_eval15_20260907',
             'randomvisual': 'opencode_visual_random_eval15_20260907',
             'cascade': 'opencode_visual_cascade_train15_20260907',
             'evalcascade': 'opencode_visual_cascade_eval15_20260907',
             'visual': 'opencode_visual_pair_v2_20260907',
             'nvarc': NVARC_CONTROL_NAME,
             'rlm': RLM_CONTROL_NAME,
             'rlmvision': RLM_VISION_PAIR_CONTROL_NAME,
             'rlmall9b': RLM_ALL9B_CONTROL_NAME,
             'rlmall9bpublic': RLM_ALL9B_PUBLIC_EVAL_CONTROL_NAME,
             'rlmall9bautonomouspublic': RLM_ALL9B_AUTONOMOUS_PUBLIC_EVAL_CONTROL_NAME,
             'rlm27bautonomouspublic': RLM_27B_AUTONOMOUS_PUBLIC_EVAL_CONTROL_NAME,
             'rlmnonthinkingpublic': RLM_NONTHINKING_PUBLIC_EVAL_CONTROL_NAME,
             'rlmnativecompactioncontrol': RLM_NATIVE_COMPACTION_CONTROL_NAME,
             'rlmnativecompactiontreatment': RLM_NATIVE_COMPACTION_TREATMENT_NAME,
             'rlmearlyhypothesiscontrol': RLM_EARLY_HYPOTHESIS_CONTROL_NAME,
             'rlmearlyhypothesistreatment': RLM_EARLY_HYPOTHESIS_TREATMENT_NAME,
             'rlmvisionpublic': RLM_PUBLIC_VISION_EVAL_CONTROL_NAME,
             'rlmsummary': RLM_SUMMARY_PAIR_CONTROL_NAME,
             'matchedrandom15': 'opencode_rlm_matched_random15_20260908',
             'matchedconfirmation15': 'opencode_rlm_matched_confirmation15_20260908',
             'pseudocodecrossmodel': PSEUDOCODE_CROSSMODEL_CONTROL_NAME,
             'pseudocodecrossmodelpublic': PSEUDOCODE_CROSSMODEL_PUBLIC_CONTROL_NAME,
             'pseudocoderecoverypublic': 'opencode_rlm_pseudocode_recovery_coders_random15_20260909',
             'singlecallteachercoders': SINGLE_CALL_TEACHER_CODERS_RUN_ID,
             'rlmeval': current_rlm_eval_name()}
    if run not in names:
        raise ValueError('Unknown research run')
    control = ROOT / 'eval_out' / names[run]
    if run == 'pseudocoderecoverypublic':
        control = Path('/media/jcole75/8T/arc2026-runs') / names[run]
    if run == 'singlecallteachercoders':
        control = _single_call_teacher_control_root()
    native_compaction_run = run in (
        'rlmnativecompactioncontrol', 'rlmnativecompactiontreatment',
    )
    early_hypothesis_run = run in (
        'rlmearlyhypothesiscontrol', 'rlmearlyhypothesistreatment',
    )
    if run == 'rlmnativecompactioncontrol':
        control = RLM_NATIVE_COMPACTION_CONTROL
    elif run == 'rlmnativecompactiontreatment':
        control = RLM_NATIVE_COMPACTION_TREATMENT
    elif run == 'rlmearlyhypothesiscontrol':
        control = RLM_EARLY_HYPOTHESIS_CONTROL
    elif run == 'rlmearlyhypothesistreatment':
        control = RLM_EARLY_HYPOTHESIS_TREATMENT
    tasks = (_nvarc_challenges(control)[0] if run == 'nvarc'
             else _crossmodel_panel(control, _crossmodel_plan()[1])[0]
             if run == 'pseudocodecrossmodel'
             else read(control / 'bundle/challenges.json') or {}
             if run in ('pseudocodecrossmodelpublic', 'singlecallteachercoders')
             else read(ROOT / 'eval_out/opencode_rlm_matched_public_pairs_20260908' /
                       ('random15' if run == 'matchedrandom15' else 'confirmation15') /
                       'challenges.json') or {}
             if run in ('matchedrandom15', 'matchedconfirmation15')
             else _all9b_public_eval_challenges(
                       control,
                       _single_arm_public_eval_plan(
                           control,
                           (RLM_ALL9B_PUBLIC_EVAL_CONTROL_NAME if run == 'rlmall9bpublic' else
                            RLM_ALL9B_AUTONOMOUS_PUBLIC_EVAL_CONTROL_NAME if run == 'rlmall9bautonomouspublic' else
                            RLM_27B_AUTONOMOUS_PUBLIC_EVAL_CONTROL_NAME if run == 'rlm27bautonomouspublic' else
                            RLM_NONTHINKING_PUBLIC_EVAL_CONTROL_NAME if run == 'rlmnonthinkingpublic' else
                            RLM_PUBLIC_VISION_EVAL_CONTROL_NAME),
                           'vision_public' if run == 'rlmvisionpublic' else 'text',
                       )[0],
                       _single_arm_public_eval_plan(
                           control,
                           (RLM_ALL9B_PUBLIC_EVAL_CONTROL_NAME if run == 'rlmall9bpublic' else
                            RLM_ALL9B_AUTONOMOUS_PUBLIC_EVAL_CONTROL_NAME if run == 'rlmall9bautonomouspublic' else
                            RLM_27B_AUTONOMOUS_PUBLIC_EVAL_CONTROL_NAME if run == 'rlm27bautonomouspublic' else
                            RLM_NONTHINKING_PUBLIC_EVAL_CONTROL_NAME if run == 'rlmnonthinkingpublic' else
                            RLM_PUBLIC_VISION_EVAL_CONTROL_NAME),
                           'vision_public' if run == 'rlmvisionpublic' else 'text',
                       )[1],
                   )[0]
             if run in ('rlmall9bpublic', 'rlmall9bautonomouspublic', 'rlm27bautonomouspublic', 'rlmnonthinkingpublic', 'rlmvisionpublic')
             else read(control / 'bundle/challenges.json') or {})
    if native_compaction_run or early_hypothesis_run:
        # Native pair controls use the same frozen prompt-only challenge file
        # as the dashboard arm, while the run-specific archive is selected
        # below from the immutable role binding.
        tasks = read(control / 'bundle/challenges.json') or tasks
    if run == 'l4originalnative' and not tasks:
        # The dispatch bundle may be remote-only during admission.  The panel
        # is already frozen locally in the prompt-only random15 projection;
        # use it for board rendering until the native bundle is synced.
        tasks = read(ROOT / 'eval_out/opencode_random_eval15_20260907/challenges.json') or {}
    if task_id not in tasks:
        raise ValueError('Task is outside the frozen panel')
    if native_compaction_run:
        role = ('control' if run == 'rlmnativecompactioncontrol' else 'treatment')
        if arm != 'text':
            raise ValueError('Unknown native compaction arm')
        native_control, plan_path, expected_run_id = _native_compaction_plan_source(role)
        plan = read(plan_path) or {}
        plan_valid, plan_reason = _native_compaction_plan_valid(
            plan, plan_path, role, expected_run_id,
        )
        if not plan_valid:
            raise ValueError('Native compaction plan is not valid: ' + str(plan_reason))
        archive = (RLM_NATIVE_COMPACTION_CONTROL_ARCHIVE if role == 'control'
                   else RLM_NATIVE_COMPACTION_TREATMENT_ARCHIVE)
        if _early_path_has_symlink(archive):
            raise ValueError('Native compaction archive crosses a symlink')
        record_dir = archive / 'text' / 'pilot'
        records_payload = read(record_dir / 'records.json') or {}
        raw_records = records_payload.get('records') if isinstance(records_payload, dict) else []
        raw_records = raw_records if isinstance(raw_records, list) else []
        record = next((item for item in raw_records
                       if isinstance(item, dict) and str(item.get('task_id')) == str(task_id)), {})
        submission = read(record_dir / 'submission.json') or {}
        attempts = submission.get(task_id) if isinstance(submission, dict) else None
        attempts = attempts if isinstance(attempts, list) else []
        expected = len(tasks[task_id].get('test') or [])
        candidates = [item.get('attempt_1') if isinstance(item, dict) else None
                      for item in attempts]
        if not candidates and record:
            candidate = record.get('candidates')
            if isinstance(candidate, list):
                candidates = candidate
            elif record.get('attempt_1') is not None:
                attempt = record.get('attempt_1')
                candidates = attempt if expected > 1 and isinstance(attempt, list) else [attempt]
        remote_evidence = _native_compaction_remote_evidence(archive)
        terminal = any((archive / marker).is_file() for marker in ('TERMINAL', 'COMPLETED'))
        solutions = (read(ROOT / 'data/arc-agi-2_evaluation_solutions.json') or {}
                     if terminal else {})
        return {
            'schema_version': 'opencode-rlm-native-compaction-task-detail-v1',
            'run': run,
            'run_id': expected_run_id,
            'pair_id': RLM_NATIVE_COMPACTION_PAIR_ID,
            'pair_role': role,
            'arm': arm,
            'native_compaction_continue': role == 'treatment',
            'task_id': task_id,
            'task': tasks[task_id],
            'candidates': candidates,
            'rlm_attempts': attempts,
            'provenance': (
                'Public EVALUATION task · native-compaction control; labels remain host-side'
                if role == 'control' else
                'Public EVALUATION task · native-compaction continuation treatment; labels remain host-side'
            ),
            'gold': solutions.get(task_id),
            'prompts': {'solver': record.get('prompt')} if record.get('prompt') else {},
            'reasoning': record.get('reasoning'),
            'output': record.get('content'),
            'source': record.get('solver_source_final') or record.get('source'),
            'tool_trace': record.get('tool_trace'),
            'error': record.get('error'),
            'training_ok': record.get('training_ok_final', record.get('training_ok')),
            'training_repl_journal': read_training_repl_journal(record_dir, task_id),
            'rlm': record.get('rlm'),
            'helper_stages': [stage for stage in (record.get('stages') or [])
                             if isinstance(stage, dict) and stage.get('depth') == 1],
            'metadata_revision': plan.get('metadata_revision'),
            'plan_path': str(plan_path),
            'archive_root': str(archive),
            'remote_evidence': remote_evidence,
            'dispatch_receipt_valid': bool(read(native_control / 'DISPATCH_RECEIPT.json')),
            'concurrency': plan.get('concurrency'),
            'generated_utc': record.get('generated_utc'),
        }
    if early_hypothesis_run:
        role = ('control' if run == 'rlmearlyhypothesiscontrol' else 'treatment')
        if arm != 'text':
            raise ValueError('Unknown early hypothesis arm')
        early_control, plan_path, expected_run_id = _early_hypothesis_plan_source(role)
        plan = read(plan_path) or {}
        plan_valid, plan_reason = _early_hypothesis_plan_valid(
            plan, plan_path, role, expected_run_id,
        )
        if not plan_valid:
            raise ValueError('Early hypothesis plan is not valid: ' + str(plan_reason))
        archive = (RLM_EARLY_HYPOTHESIS_CONTROL_ARCHIVE if role == 'control'
                   else RLM_EARLY_HYPOTHESIS_TREATMENT_ARCHIVE)
        if _early_path_has_symlink(archive):
            raise ValueError('Early hypothesis archive crosses a symlink')
        record_dir = archive / 'text' / 'pilot'
        records_payload = read(record_dir / 'records.json') or {}
        raw_records = records_payload.get('records') if isinstance(records_payload, dict) else []
        raw_records = raw_records if isinstance(raw_records, list) else []
        record = next((item for item in raw_records
                       if isinstance(item, dict) and str(item.get('task_id')) == str(task_id)), {})
        submission = read(record_dir / 'submission.json') or {}
        attempts = submission.get(task_id) if isinstance(submission, dict) else None
        attempts = attempts if isinstance(attempts, list) else []
        expected = len(tasks[task_id].get('test') or [])
        candidates = [item.get('attempt_1') if isinstance(item, dict) else None
                      for item in attempts]
        if not candidates and record:
            candidate = record.get('candidates')
            if isinstance(candidate, list):
                candidates = candidate
            elif record.get('attempt_1') is not None:
                attempt = record.get('attempt_1')
                candidates = attempt if expected > 1 and isinstance(attempt, list) else [attempt]
        remote_evidence = _native_compaction_remote_evidence(archive)
        terminal = any((archive / marker).is_file() for marker in ('TERMINAL', 'COMPLETED'))
        solutions = (read(ROOT / 'data/arc-agi-2_evaluation_solutions.json') or {}
                     if terminal else {})
        return {
            'schema_version': 'opencode-rlm-early-hypothesis-task-detail-v1',
            'run': run,
            'run_id': expected_run_id,
            'pair_id': RLM_EARLY_HYPOTHESIS_PAIR_ID,
            'pair_role': role,
            'arm': arm,
            'early_runnable_hypothesis': role == 'treatment',
            'task_id': task_id,
            'task': tasks[task_id],
            'candidates': candidates,
            'rlm_attempts': attempts,
            'provenance': (
                'Public EVALUATION task · early-runnable-hypothesis control; labels remain host-side'
                if role == 'control' else
                'Public EVALUATION task · early-runnable-hypothesis treatment; labels remain host-side'
            ),
            'gold': solutions.get(task_id),
            'prompts': {'solver': record.get('prompt')} if record.get('prompt') else {},
            'reasoning': record.get('reasoning'),
            'output': record.get('content'),
            'source': record.get('solver_source_final') or record.get('source'),
            'tool_trace': record.get('tool_trace'),
            'error': record.get('error'),
            'training_ok': record.get('training_ok_final', record.get('training_ok')),
            'training_repl_journal': read_training_repl_journal(record_dir, task_id),
            'rlm': record.get('rlm'),
            'helper_stages': [stage for stage in (record.get('stages') or [])
                             if isinstance(stage, dict) and stage.get('depth') == 1],
            'metadata_revision': plan.get('metadata_revision'),
            'plan_path': str(plan_path),
            'archive_root': str(archive),
            'remote_evidence': remote_evidence,
            'dispatch_receipt_valid': bool(read(early_control / 'DISPATCH_RECEIPT.json')),
            'concurrency': plan.get('concurrency'),
            'generated_utc': record.get('generated_utc'),
        }
    if run == 'nvarc':
        if arm not in ('nvarc', 'replacement2', 'qwen4b'):
            raise ValueError('Unknown NVARC arm')
        output_dir = _nvarc_output_dir(control)
        predictions = _nvarc_submission(output_dir, list(tasks))
        task_predictions = predictions.get(task_id) or []
        solutions = read(ROOT / 'data/arc-agi-2_evaluation_solutions.json') or {}
        return {
            'task_id': task_id,
            'arm': arm,
            'task': tasks[task_id],
            'candidates': [row.get('attempt_1') if isinstance(row, dict) else None
                           for row in task_predictions],
            'nvarc_attempts': task_predictions,
            'provenance': 'Public EVALUATION task · NVARC prediction-only; labels are read locally for dashboard scoring',
            'gold': solutions.get(task_id),
            'prompts': {},
            'reasoning': None,
            'output': None,
            'source': None,
            'tool_trace': None,
            'error': None,
            'training_ok': None,
            'training_repl_journal': None,
        }
    if run in ('pseudocodecrossmodelpublic', 'pseudocoderecoverypublic', 'singlecallteachercoders'):
        if run == 'pseudocoderecoverypublic' and arm not in ('coder27', 'coder9'):
            raise ValueError('Unknown recovered coder stage')
        if arm not in ('teacher27', 'coder27', 'coder9'):
            raise ValueError('Unknown public pseudocode cross-model stage')
        public_control = control if run == 'pseudocoderecoverypublic' else PSEUDOCODE_CROSSMODEL_PUBLIC_CONTROL
        archive_value = control if run == 'pseudocoderecoverypublic' else PSEUDOCODE_CROSSMODEL_PUBLIC_ARCHIVE
        if run == 'singlecallteachercoders':
            public_control = control
            archive_value = SINGLE_CALL_TEACHER_CODERS_ARCHIVE
        live = read(public_control / 'LIVE_STATUS.json') or {}
        if isinstance(live, dict):
            source = live.get('source') if isinstance(live.get('source'), dict) else {}
            declared_archive = source.get('archive_root')
            if declared_archive:
                candidate = Path(str(declared_archive))
                if candidate.is_absolute() and not _early_path_has_symlink(candidate):
                    archive_value = candidate
        stage_root = Path(archive_value) / arm
        if _early_path_has_symlink(stage_root):
            raise ValueError('Public pseudocode stage path crosses a symlink')
        try:
            from observe_opencode_rlm_pseudocode_crossmodel_public_random15 import _record_map, _records_payload, _stage_output
            record = _record_map(_records_payload(stage_root), teacher=arm == 'teacher27').get(task_id) or {}
        except Exception:
            record = {}
        output_root = _stage_output(stage_root)
        if run == 'singlecallteachercoders' and arm == 'teacher27':
            response = record.get('response') or {}
            request = read(output_root / task_id / 'request.json') or {}
            record = {**record, 'prompt': json.dumps(request.get('messages') or [], ensure_ascii=False, indent=2),
                      'reasoning': response.get('reasoning'), 'content': response.get('content')}
        submission = read(output_root / 'submission.json') if arm != 'teacher27' else None
        attempts = submission.get(task_id) if isinstance(submission, dict) else None
        if not isinstance(attempts, list):
            attempts = []
        expected = len(tasks[task_id].get('test') or [])
        candidates = [item.get('attempt_1') if isinstance(item, dict) else None for item in attempts]
        return {
            'task_id': task_id, 'arm': arm, 'task': tasks[task_id],
            'candidates': candidates, 'rlm_attempts': attempts if arm != 'teacher27' else None,
            'provenance': ('Public EVALUATION task · 27B RLM pseudocode teacher; teacher output is not a solve score'
                           if arm == 'teacher27' else
                           'Public EVALUATION task · coder consuming the frozen 27B pseudocode handoff; host-only labels'),
            'gold': None if arm == 'teacher27' else
                    (read(ROOT / 'data/arc-agi-2_evaluation_solutions.json') or {}).get(task_id),
            'prompts': ({'teacher': record.get('prompt')} if arm == 'teacher27' else
                        {'solver': record.get('prompt')} if record.get('prompt') else {}),
            'reasoning': record.get('reasoning') or '\n\n'.join(
                stage.get('reasoning') or '' for stage in record.get('stages') or []),
            'output': record.get('content'),
            'source': record.get('solver_source_final') or record.get('source'),
            'tool_trace': record.get('tool_trace'), 'error': record.get('error'),
            'training_ok': None,
            'teacher_artifact': record.get('teacher_artifact') if arm == 'teacher27' else None,
            'training_repl_journal': None, 'rlm': record.get('rlm'),
            'helper_stages': [stage for stage in (record.get('stages') or [])
                             if isinstance(stage, dict) and stage.get('depth') == 1],
        }
    if run == 'rlmvisionpublic':
        if arm != 'vision_public':
            raise ValueError('Unknown public vision arm')
        public_control = RLM_PUBLIC_VISION_EVAL_CONTROL
        archive_value = RLM_PUBLIC_VISION_EVAL_ARCHIVE
        live = (read(public_control / 'live_score' / 'LIVE_SCORE.json') or
                read(public_control / 'LIVE_SCORE.json') or {})
        if isinstance(live, dict):
            declared_archive = (live.get('archive_root') or
                                (live.get('source') or {}).get('archive_root'))
            if declared_archive:
                candidate = Path(str(declared_archive))
                if candidate.is_absolute() and not _early_path_has_symlink(candidate):
                    archive_value = candidate
        stage_root = Path(archive_value) / 'vision_public'
        if _early_path_has_symlink(stage_root):
            raise ValueError('Public vision stage path crosses a symlink')
        pilot_root = stage_root / 'pilot'
        records_payload = read(pilot_root / 'records.json') or {}
        records = records_payload.get('records') if isinstance(records_payload, dict) else []
        records = records if isinstance(records, list) else []
        record = next((row for row in records
                       if isinstance(row, dict) and str(row.get('task_id')) == str(task_id)), {})
        submission = read(pilot_root / 'submission.json') or {}
        attempts = submission.get(task_id) if isinstance(submission, dict) else None
        attempts = attempts if isinstance(attempts, list) else []
        candidates = [item.get('attempt_1') if isinstance(item, dict) else None
                      for item in attempts]
        return {
            'task_id': task_id, 'arm': arm, 'task': tasks[task_id],
            'candidates': candidates, 'rlm_attempts': attempts,
            'provenance': ('Public EVALUATION task · Qwen3.8-27B RLM vision_public; '
                           'deterministic board images are supplied to the root model message; '
                           'labels remain host-side'),
            'gold': (read(ROOT / 'data/arc-agi-2_evaluation_solutions.json') or {}).get(task_id),
            'prompts': {'solver': record.get('prompt')} if record.get('prompt') else {},
            'reasoning': record.get('reasoning'),
            'output': record.get('content'),
            'source': record.get('solver_source_final') or record.get('source'),
            'tool_trace': record.get('tool_trace'), 'error': record.get('error'),
            'training_ok': None, 'vision': record.get('vision') or record.get('images'),
            'training_repl_journal': None, 'rlm': record.get('rlm'),
            'helper_stages': [stage for stage in (record.get('stages') or [])
                             if isinstance(stage, dict) and stage.get('depth') == 1],
        }
    if run == 'pseudocodecrossmodel':
        if arm not in ('teacher27', 'coder27', 'coder9'):
            raise ValueError('Unknown pseudocode cross-model stage')
        _cross_control, cross_plan, _plan_path = _crossmodel_plan()
        dashboard = cross_plan.get('dashboard') if isinstance(cross_plan.get('dashboard'), dict) else {}
        live_dashboard = read(_cross_control / 'LIVE_STATUS.json') or {}
        live_dashboard = live_dashboard.get('dashboard') if isinstance(live_dashboard, dict) else {}
        plan_stage_roots = dashboard.get('stage_roots') if isinstance(dashboard.get('stage_roots'), dict) else {}
        live_stage_roots = live_dashboard.get('stage_roots') if isinstance(live_dashboard, dict) else {}
        stage_roots = {**live_stage_roots, **plan_stage_roots}
        defaults = {'teacher27': 'teacher', 'coder27': 'coder27', 'coder9': 'coder9'}
        root_value = stage_roots.get(arm, defaults[arm])
        if isinstance(root_value, dict):
            root_value = root_value.get('root') or root_value.get('path')
        archive = Path(root_value or defaults[arm])
        if not archive.is_absolute():
            archive = control / archive
        if _early_path_has_symlink(archive):
            raise ValueError('Cross-model stage path crosses a symlink')
        record = _crossmodel_records(archive, teacher=arm == 'teacher27').get(task_id) or {}
        artifact = record.get('teacher_artifact') if arm == 'teacher27' else None
        pseudocode = None
        if isinstance(artifact, dict) and isinstance(artifact.get('path'), str):
            artifact_path = Path(artifact['path'])
            if not artifact_path.is_file():
                # Remote records retain the worker's absolute path.  The
                # observer copies the label-safe pseudocode file under the
                # explicit local stage archive, so resolve that mirror when
                # the embedded path belongs to the remote workspace.
                mirrored = (_crossmodel_output_root(archive) / task_id / 'workspace' / 'pseudocode.txt')
                if mirrored.is_file():
                    artifact_path = mirrored
            if artifact_path.is_file() and not _early_path_has_symlink(artifact_path):
                try:
                    pseudocode = artifact_path.read_text(encoding='utf-8')
                except OSError:
                    pseudocode = None
        output_archive = _crossmodel_output_root(archive)
        submission = read(output_archive / 'submission.json') if arm != 'teacher27' else None
        attempts = submission.get(task_id) if isinstance(submission, dict) else None
        if not isinstance(attempts, list):
            attempts = []
        expected = len(tasks[task_id].get('test') or [])
        if not attempts and record:
            attempt_1 = record.get('attempt_1')
            attempt_2 = record.get('attempt_2')
            if expected == 1 and (attempt_1 is not None or attempt_2 is not None):
                attempts = [{'attempt_1': attempt_1, 'attempt_2': attempt_2}]
        candidates = [item.get('attempt_1') if isinstance(item, dict) else None for item in attempts]
        helper_stages = [stage for stage in (record.get('stages') or [])
                         if isinstance(stage, dict) and stage.get('depth') == 1]
        return {
            'task_id': task_id, 'arm': arm, 'task': tasks[task_id],
            'candidates': candidates,
            'rlm_attempts': attempts if arm != 'teacher27' else None,
            'provenance': ('Public TRAINING task · 27B RLM pseudocode teacher; '
                           'teacher artifact validity is not a solve score'
                           if arm == 'teacher27' else
                           'Public TRAINING task · coder consuming the frozen 27B pseudocode handoff'),
            'gold': None if arm == 'teacher27' else
                    (read(ROOT / 'data/arc-agi-2_training_solutions.json') or {}).get(task_id),
            'prompts': ({'teacher': record.get('prompt')} if arm == 'teacher27' else
                        {'solver': record.get('prompt')} if record.get('prompt') else {}),
            'reasoning': record.get('reasoning') or '\n\n'.join(
                stage.get('reasoning') or '' for stage in record.get('stages') or []),
            'output': record.get('content'),
            'source': None if arm == 'teacher27' else
                      record.get('solver_source_final') or record.get('source'),
            'tool_trace': record.get('tool_trace'), 'error': record.get('error'),
            'training_ok': record.get('training_ok_final', record.get('training_ok')),
            'teacher_artifact': {
                'validated': artifact.get('validated') if isinstance(artifact, dict) else None,
                'sha256': artifact.get('sha256') if isinstance(artifact, dict) else None,
                'path': artifact.get('path') if isinstance(artifact, dict) else None,
                'pseudocode': pseudocode,
            } if arm == 'teacher27' else None,
            'training_repl_journal': read_training_repl_journal(archive, task_id) if arm == 'teacher27' else None,
            'rlm': record.get('rlm') if arm == 'teacher27' else None,
            'helper_stages': helper_stages if arm == 'teacher27' else None,
        }
    archive = RESEARCH_ARCHIVE_ROOT / names[run]
    if run in ('visual', 'evalvisual', 'randomvisual', 'cascade', 'evalcascade'):
        if arm not in (read(control / 'bundle/PLAN.json') or {}).get('arms', []):
            raise ValueError('Unknown visual arm')
        archive /= arm
    elif run == 'l49matrix':
        plan = read(control / 'bundle/PLAN.json') or {}
        if arm not in (plan.get('arms') or []):
            raise ValueError('Unknown L4 matrix arm')
        archive /= arm
    elif run == 'l4originaleval':
        if arm not in ('original_digits', 'original', 'digits'):
            raise ValueError('Unknown original public-evaluation arm')
        archive /= 'public'
    elif run == 'l4originalnative':
        if arm not in ('original_native', 'original_digits', 'native'):
            raise ValueError('Unknown corrected native-tools public-evaluation arm')
    elif run in ('rlm', 'rlmeval'):
        if arm not in ('rlm', 'external_context', 'training'):
            raise ValueError('Unknown RLM arm')
    elif run == 'rlmvision':
        if arm not in ('text', 'images'):
            raise ValueError('Unknown matched RLM modality arm')
        archive /= arm
    elif run in ('rlmall9b', 'rlmall9bpublic', 'rlmnonthinkingpublic'):
        if arm != 'text':
            raise ValueError('Unknown single-arm public RLM arm')
        archive /= arm
    elif run == 'rlmsummary':
        if arm not in ('default_summary', 'nonthinking_summary'):
            raise ValueError('Unknown RLM compaction-policy arm')
        archive /= arm
    elif run in ('matchedrandom15', 'matchedconfirmation15'):
        if arm not in ('original', 'rlm'):
            raise ValueError('Unknown matched public-evaluation arm')
    elif run in ('l4', 'l427b', 'l49bstream', 'l49breplay', 'l427vvisual'):
        if arm != ('9b_text' if run in ('l4', 'l49bstream', 'l49breplay') else '27b_images' if run == 'l427vvisual' else '27b_text'):
            raise ValueError('Unknown L4 arm')
    else:
        if arm != 'reserved':
            raise ValueError('Unknown canary arm')
    if run == 'l49matrix':
        record_dir = archive / 'pilot'
    elif run in ('rlm', 'rlmeval', 'rlmvision', 'rlmall9b', 'rlmall9bpublic', 'rlmnonthinkingpublic', 'rlmsummary',
                 'matchedrandom15', 'matchedconfirmation15', 'l4originalnative'):
        record_dir = archive / 'pilot'
    else:
        record_dir = archive / ('9b_text' if run in ('l4', 'l49bstream', 'l49breplay') else '27b_text' if run == 'l427b' else '27b_images' if run == 'l427vvisual' else 'pilot')
    records = [r for r in (read(record_dir / 'records.json') or {}).get('records', [])
               if r.get('task_id') == task_id]
    record = records[0] if records else {}
    if run in ('visual', 'evalvisual', 'randomvisual', 'cascade', 'evalcascade', 'l4', 'l427b', 'l49bstream', 'l49breplay', 'l49matrix', 'l427vvisual'):
        candidates = record.get('candidates') or []
    elif run in ('rlm', 'rlmeval', 'rlmvision', 'rlmall9b', 'rlmall9bpublic', 'rlmnonthinkingpublic', 'rlmsummary',
                 'matchedrandom15', 'matchedconfirmation15'):
        expected = len(tasks[task_id].get('test') or [])
        if run in ('rlmeval', 'rlmall9bpublic', 'rlmnonthinkingpublic', 'rlmsummary', 'matchedrandom15', 'matchedconfirmation15') and len(records) > 1:
            by_index = {int(item.get('test_index')): item for item in records
                        if item.get('test_index') is not None}
            candidates = [by_index[index].get('attempt_1') if index in by_index else None
                          for index in range(expected)]
        else:
            candidate = record.get('candidates')
            if not isinstance(candidate, list) or not candidate:
                attempt = record.get('attempt_1')
                # Native grouped records store one grid for a one-query task
                # and a list of grids when a task has multiple queries.
                candidate = attempt if expected > 1 else [attempt] if attempt is not None else []
            candidates = candidate
    else:
        candidates = [next((r.get('attempt_1') for r in records if r.get('test_index') == i), None)
                      for i in range(len(tasks[task_id]['test']))]
    prompts = {}
    if run in ('visual', 'evalvisual', 'randomvisual', 'cascade', 'evalcascade', 'l4', 'l427b', 'l49bstream', 'l49breplay', 'l49matrix', 'l427vvisual'):
        for phase in ('analysis', 'code'):
            path = record_dir / task_id / f'{phase}.prompt.txt'
            if path.is_file():
                prompts[phase] = path.read_text()
    elif run in ('rlm', 'rlmeval', 'rlmvision', 'rlmall9b', 'rlmall9bpublic', 'rlmnonthinkingpublic', 'rlmsummary',
               'matchedrandom15', 'matchedconfirmation15'):
        if record.get('prompt'):
            prompts['solver'] = record.get('prompt')
    else:
        prompts['solver'] = record.get('prompt')
    if run in ('cascade', 'evalcascade'):
        for phase in ('analysis', 'code'):
            path = record_dir / 'visual' / task_id / f'{phase}.prompt.txt'
            if path.is_file():
                prompts[phase] = path.read_text()
        executable = record.get('executable_records') or []
        if executable:
            prompts['executable_refinement'] = executable[0].get('prompt')
            record = dict(record)
            record['reasoning'] = '\n\n'.join(s.get('reasoning') or '' for s in record.get('stages', [])) + '\n\nEXECUTABLE REFINEMENT:\n' + (executable[0].get('reasoning') or '')
            record['tool_trace'] = executable[0].get('tool_trace')
    training_repl_journal = (
        read_training_repl_journal(record_dir, task_id)
        if run in ('trainrepl', 'inspectioneval', 'rlm', 'rlmeval', 'rlmvision', 'rlmall9b',
                   'rlmall9bpublic', 'rlmnonthinkingpublic', 'rlmsummary', 'matchedrandom15', 'matchedconfirmation15') else None
    )
    rlm_attempts = None
    if run in ('rlm', 'rlmeval', 'rlmvision', 'rlmall9b', 'rlmall9bpublic', 'rlmsummary',
               'matchedrandom15', 'matchedconfirmation15'):
        rlm_attempts = []
        if len(records) > 1:
            by_index = {int(item.get('test_index')): item for item in records
                        if item.get('test_index') is not None}
            rlm_attempts = [by_index[index] if index in by_index else {}
                            for index in range(len(tasks[task_id].get('test') or []))]
        elif record:
            expected = len(tasks[task_id].get('test') or [])
            attempt_1 = record.get('attempt_1')
            attempt_2 = record.get('attempt_2')
            if expected > 1 and isinstance(attempt_1, list) and len(attempt_1) == expected:
                rlm_attempts = [{'attempt_1': first,
                                 'attempt_2': attempt_2[index] if isinstance(attempt_2, list) and index < len(attempt_2) else None}
                                for index, first in enumerate(attempt_1)]
            else:
                rlm_attempts = [{'attempt_1': attempt_1, 'attempt_2': attempt_2}]
    helper_stages = [stage for stage in (record.get('stages') or [])
                     if isinstance(stage, dict) and stage.get('depth') == 1]
    if run in ('rlm', 'rlmeval', 'rlmvision', 'rlmall9b', 'rlmall9bpublic', 'rlmsummary',
               'matchedrandom15', 'matchedconfirmation15') and not helper_stages:
        journal_path = record_dir / 'scratch' / f'scratch_{task_id}' / 'rlm_calls.jsonl'
        if journal_path.is_file():
            latest = {}
            try:
                for line in journal_path.read_text(encoding='utf-8').splitlines():
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(event, dict) and event.get('name'):
                        latest[event['name']] = event
                helper_stages = list(latest.values())
            except OSError:
                pass
    evaluation_run = run in ('rlmeval', 'rlmall9bpublic', 'rlmnonthinkingpublic', 'evalvisual', 'randomvisual', 'evalcascade',
                             'matchedrandom15', 'matchedconfirmation15',
                             'l4originaleval', 'l4originalnative', 'inspectioneval', 'originalrandom')
    return {'task_id': task_id, 'arm': arm, 'task': tasks[task_id], 'candidates': candidates,
            'provenance': ('Public EVALUATION task · Qwen3.5-9B BF16 single-arm RLM random15' if run == 'rlmall9bpublic' else
                           'Public EVALUATION task · Qwen3.8-27B NVFP4 RLM random15 · qwen27_nonthinking_matched compaction' if run == 'rlmnonthinkingpublic' else
                           'Public EVALUATION task · exploratory RLM external context' if run == 'rlmeval' else
                           'Public TRAINING task · RLM compaction-policy comparison' if run == 'rlmsummary' else
                           'Public TRAINING task · RLM external context' if run == 'rlm' else
                           'Public EVALUATION task' if evaluation_run else 'Public TRAINING task'),
            'gold': (read(ROOT / ('data/arc-agi-2_evaluation_solutions.json' if evaluation_run else 'data/arc-agi-2_training_solutions.json')) or {}).get(task_id),
            'prompts': prompts, 'reasoning': record.get('reasoning') or '\n\n'.join(s.get('reasoning') or '' for s in record.get('stages', [])),
            'output': record.get('content') or '\n\n'.join(s.get('content') or '' for s in record.get('stages', [])),
            'source': record.get('solver_source_final') or record.get('source'),
            'tool_trace': record.get('tool_trace'), 'error': record.get('error'),
            'training_ok': record.get('training_ok_final', record.get('training_ok')),
            'training_repl_journal': training_repl_journal,
            'rlm': record.get('rlm') if run in ('rlm', 'rlmeval', 'rlmvision', 'rlmall9b', 'rlmall9bpublic', 'rlmnonthinkingpublic', 'rlmsummary') else None,
            'rlm_attempts': rlm_attempts,
            'helper_stages': helper_stages if run in ('rlm', 'rlmeval', 'rlmall9bpublic', 'rlmnonthinkingpublic', 'rlmsummary') else None}


def gh200_eval15_snapshot():
    """Project the current paired eval15 run from local, host-side receipts.

    The historical arm key can be stale (for example ``v3_punctuation`` while
    its frozen settings say ``board_encoding=digits``), so display metadata is
    taken from the arm settings rather than the key.  This projection contains
    no query prompts or model outputs; those remain in the run archive and are
    added only after an explicit local archive sync.
    """
    control = GH200_EVAL15_CONTROL
    plan = read(control / 'PLAN.json') or {}
    live = read(control / 'live_score' / 'LIVE_SCORE.json') or {}
    plan_arms = plan.get('arms') if isinstance(plan.get('arms'), dict) else {}
    live_arms = live.get('arms') if isinstance(live.get('arms'), dict) else {}
    panel_ids = live.get('panel_ids') or []

    def config_for(name):
        if isinstance(plan_arms.get(name), dict):
            return plan_arms[name]
        # The score writer normalizes the v3 key to its actual encoding.  Match
        # the one v3 policy by its settings, never by assuming the key text.
        if name.startswith('v3_'):
            candidates = [value for key, value in plan_arms.items()
                          if key.startswith('v3_') and isinstance(value, dict)]
            if len(candidates) == 1:
                return candidates[0]
        return {}

    if not plan or not live:
        return {
            'schema_version': 'opencode-eval15-current-dashboard-v1',
            'run_id': 'opencode-eval15-original-v3-single-replication-20260907',
            'title': 'GH200 paired public-evaluation 15',
            'state': {'name': 'unavailable', 'active': False, 'final': False},
            'source': {'kind': 'arc2_public_evaluation', 'holdout_excluded': True,
                       'query_labels_used_only_host_side': True},
            'panel_ids': [], 'arms': [], 'tasks': [],
            'warning': 'The local plan or host-side score receipt is not available yet.',
        }

    arms = []
    task_rows = []
    for name, payload in live_arms.items():
        payload = payload if isinstance(payload, dict) else {}
        settings = config_for(name)
        # For a pending arm there may be no per-task rows yet.  Keep the fixed
        # panel visible so the dashboard makes coverage and provenance clear.
        rows_by_task = {row.get('task_id'): row for row in payload.get('task_rows', [])
                        if isinstance(row, dict) and row.get('task_id')}
        completed = int(payload.get('complete_tasks') or 0)
        arm_status = 'complete' if completed >= int(payload.get('panel_task_count') or plan.get('task_count') or 0) else 'running'
        if payload.get('submission_snapshot') in ('unavailable_or_partial', None) and completed == 0 and not payload.get('started'):
            arm_status = 'queued'
        arm = {
            'name': name,
            'label': settings.get('policy') or name,
            'board_encoding': settings.get('board_encoding'),
            'policy': settings.get('policy'),
            'status': arm_status,
            'completed_tasks': completed,
            'task_count': int(payload.get('panel_task_count') or plan.get('task_count') or len(panel_ids)),
            'available_query_rows': payload.get('available_query_rows'),
            'official_top1_points': payload.get('official_top1_points'),
            'official_top2_points': payload.get('official_top2_points'),
            'official_top1_rate': payload.get('official_top1_rate'),
            'official_top2_rate': payload.get('official_top2_rate'),
            'submission_snapshot': payload.get('submission_snapshot'),
            'task_rows': payload.get('task_rows') or [],
        }
        arms.append(arm)
        for task_id in panel_ids:
            row = rows_by_task.get(task_id, {})
            task_rows.append({
                'task_id': task_id,
                'arm': name,
                'policy': settings.get('policy') or name,
                'board_encoding': settings.get('board_encoding'),
                'status': 'complete' if row.get('ready') is True else arm_status,
                'top1_points': row.get('top1_points'),
                'top2_points': row.get('top2_points'),
            })
    all_frozen = bool(live.get('all_arms_frozen'))
    state_name = 'complete' if all_frozen else ('running' if arms else 'unavailable')
    return {
        'schema_version': 'opencode-eval15-current-dashboard-v1',
        'run_id': plan.get('experiment', control.name),
        'title': f"GH200 paired public-evaluation 15 · seed {plan.get('seed', 'unknown')}",
        'state': {'name': state_name, 'active': state_name == 'running', 'final': all_frozen},
        'source': {
            'kind': 'arc2_public_evaluation',
            'panel_source': plan.get('panel_source'),
            'task_count': plan.get('task_count', len(panel_ids)),
            'panel_ids': panel_ids,
            'challenge_sha256': plan.get('challenge_sha256'),
            'holdout_excluded': True,
            'query_labels_used_only_host_side': bool(plan.get('query_labels_on_generation_host') is False),
            'remote_run_root': live.get('remote_run_root'),
            'score_is_diagnostic_until_frozen': bool(live.get('score_is_diagnostic_until_frozen', True)),
        },
        'generated_utc': live.get('generated_utc'),
        'concurrency': plan.get('concurrency'),
        'startup_inclusive_budget_seconds': plan.get('startup_inclusive_budget_seconds'),
        'arms': arms,
        'tasks': task_rows,
        'note': 'Host-side official-equivalent score only; incomplete arms and unfinished tasks are not promoted.',
    }


def _matched_pair_arm_status(payload, *, dispatched, frozen, task_count,
                             terminal_incomplete=False):
    """Classify one matched public arm without treating a plan as queued."""
    if not isinstance(payload, dict):
        return 'terminal_incomplete' if terminal_incomplete else ('queued' if dispatched else 'prepared')
    complete = int(payload.get('complete_tasks') or payload.get('completed_tasks') or 0)
    payload_status = str(payload.get('status') or '').lower()
    if payload_status in {'failed', 'error', 'aborted'}:
        return 'failed'
    # A terminal score receipt is authoritative even when one arm never
    # emitted a started marker.  Do not turn an interrupted/failed arm into a
    # queued arm merely because its task rows are empty.
    if terminal_incomplete:
        return 'terminal_incomplete'
    if (bool(payload.get('frozen')) or payload.get('status') == 'complete') and complete >= task_count:
        return 'complete'
    # LIVE_SCORE emits an observed timestamp when it writes a queued
    # placeholder.  That timestamp is not evidence that generation started.
    if payload_status in {'queued', 'pending', 'waiting',
                          'awaiting_consistent_checkpoint'}:
        return 'queued' if dispatched else 'prepared'
    if payload_status in {'running', 'started', 'active'}:
        return 'running'
    if payload.get('started') or payload.get('observed_utc') or complete > 0:
        return 'running'
    return 'queued' if dispatched else 'prepared'


def _matched_pair_arm_score(payload, key):
    if not isinstance(payload, dict):
        return None
    value = payload.get(f'official_{key}_points')
    if value is None:
        value = payload.get(f'{key}_points')
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _matched_pair_arm_tokens(payload):
    """Expose only explicit provider token totals; missing usage stays null."""
    if not isinstance(payload, dict):
        return {'available': False, 'exact': False, 'incomplete': True,
                'prompt': None, 'completion': None, 'total': None}
    raw = payload.get('tokens')
    if not isinstance(raw, dict):
        raw = payload.get('token_usage')
    raw = raw if isinstance(raw, dict) else {}
    prompt = raw.get('prompt', payload.get('prompt_tokens'))
    completion = raw.get('completion', payload.get('completion_tokens'))
    total = raw.get('total', payload.get('total_tokens'))
    if total is None and prompt is not None and completion is not None:
        try:
            total = int(prompt) + int(completion)
        except (TypeError, ValueError):
            total = None
    explicit_available = raw.get('available')
    if explicit_available is False:
        # A live scorer can publish zero placeholders while provider usage is
        # still unavailable.  Preserve that declaration instead of turning
        # the placeholder into a measured zero.
        available = False
    elif explicit_available is True:
        available = total is not None or prompt is not None or completion is not None
    else:
        available = total is not None or prompt is not None or completion is not None
    incomplete = bool(raw.get('incomplete') or payload.get('token_usage_incomplete'))
    explicit_exact = raw.get('exact')
    exact = (bool(explicit_exact) if explicit_exact is not None
             else bool(available and not incomplete))
    return {
        'available': available,
        'exact': exact,
        'incomplete': incomplete,
        'prompt': prompt,
        'completion': completion,
        'total': total,
    }


def _matched_pair_arm_vllm_metrics(payload, *, run_id, arm_name, plan):
    """Project one identity-bound, arm-level vLLM counter snapshot.

    These are server-lifetime counters from the observer probe.  Keep them
    separate from task receipts and never infer zeros when the current probe
    is unavailable or belongs to another run/arm/container.
    """
    unavailable = {
        'status': 'unavailable', 'available': False, 'exact': False,
        'incomplete': True, 'run_id': run_id, 'arm': arm_name,
        'counter_scope': 'vLLM server-lifetime cumulative counters',
        'usage_is_billed_or_per_item': False,
    }
    raw = payload.get('vllm_runtime_metrics') if isinstance(payload, dict) else None
    if not isinstance(raw, dict):
        unavailable['error'] = 'no current vLLM metrics probe result'
        return unavailable
    if raw.get('run_id') != run_id or raw.get('arm') != arm_name:
        unavailable['error'] = 'vLLM metrics identity binding rejected'
        return unavailable
    expected_container = plan.get('container')
    if (expected_container is not None and raw.get('container') is not None
            and raw.get('container') != expected_container):
        unavailable['error'] = 'vLLM metrics container binding rejected'
        return unavailable
    expected_port = plan.get('model_port')
    if (expected_port is not None and raw.get('model_port') is not None):
        try:
            if int(raw['model_port']) != int(expected_port):
                unavailable['error'] = 'vLLM metrics model-port binding rejected'
                return unavailable
        except (TypeError, ValueError):
            unavailable['error'] = 'vLLM metrics model-port binding rejected'
            return unavailable
    projected = {
        'status': str(raw.get('status') or 'unavailable'),
        'available': raw.get('available') is True and raw.get('status') == 'available',
        'exact': raw.get('exact') is True,
        'incomplete': raw.get('incomplete') is not False,
        'run_id': run_id, 'arm': arm_name,
        'observed_unix': raw.get('observed_unix'),
        'observed_utc': raw.get('observed_utc'),
        'arm_started_unix': raw.get('arm_started_unix'),
        'container_started_unix': raw.get('container_started_unix'),
        'container_start_delta_seconds': raw.get('container_start_delta_seconds'),
        'prompt_tokens_total': raw.get('prompt_tokens_total'),
        'generation_tokens_total': raw.get('generation_tokens_total'),
        'running_requests': raw.get('running_requests'),
        'waiting_requests': raw.get('waiting_requests'),
        'counter_scope': str(raw.get('counter_scope') or
                             'vLLM server-lifetime cumulative counters'),
        'usage_is_billed_or_per_item': False,
    }
    if projected['status'] != 'available' or not projected['available']:
        projected['status'] = 'unavailable'
        projected['available'] = False
        projected['error'] = str(raw.get('error') or 'current vLLM metrics unavailable')
    elif isinstance(raw.get('limitations'), list):
        projected['limitations'] = [str(item) for item in raw['limitations']]
    return projected


def _matched_pair_arm_last_observed_vllm_metrics(payload, *, run_id, arm_name, plan):
    """Project the latest archived server sample separately from live state."""
    unavailable = {
        'status': 'unavailable', 'available': False, 'exact': False,
        'incomplete': True, 'historical': True, 'fresh': False,
        'run_id': run_id, 'arm': arm_name,
        'counter_scope': 'last-observed vLLM server-lifetime cumulative counters',
        'usage_is_billed_or_per_item': False,
    }
    raw = payload.get('vllm_runtime_metrics_last_observed') if isinstance(payload, dict) else None
    if not isinstance(raw, dict):
        unavailable['error'] = 'no last-observed vLLM metrics snapshot'
        return unavailable
    if raw.get('historical') is not True or raw.get('fresh') is not False:
        unavailable['error'] = 'last-observed vLLM metrics provenance is not historical'
        return unavailable
    if raw.get('run_id') != run_id or raw.get('arm') != arm_name:
        unavailable['error'] = 'last-observed vLLM metrics identity binding rejected'
        return unavailable
    expected_container = plan.get('container')
    if (expected_container is not None and raw.get('container') is not None
            and raw.get('container') != expected_container):
        unavailable['error'] = 'last-observed vLLM metrics container binding rejected'
        return unavailable
    expected_port = plan.get('model_port')
    if (expected_port is not None and raw.get('model_port') is not None):
        try:
            if int(raw['model_port']) != int(expected_port):
                unavailable['error'] = 'last-observed vLLM metrics model-port binding rejected'
                return unavailable
        except (TypeError, ValueError):
            unavailable['error'] = 'last-observed vLLM metrics model-port binding rejected'
            return unavailable
    if raw.get('status') != 'last_observed' or raw.get('available') is not True:
        unavailable['error'] = 'last-observed vLLM metrics sample is unavailable'
        return unavailable
    projected = dict(unavailable)
    projected['status'] = 'last_observed'
    for key in (
        'observed_unix', 'observed_utc', 'as_of_observed_unix',
        'as_of_observed_utc', 'arm_started_unix', 'container_started_unix',
        'container_start_delta_seconds', 'prompt_tokens_total',
        'generation_tokens_total', 'running_requests', 'waiting_requests',
    ):
        if key in raw:
            projected[key] = raw[key]
    projected['available'] = True
    projected['limitations'] = [str(item) for item in raw.get('limitations', [])]
    return projected


def _matched_pair_arm_clock(payload):
    raw = payload.get('clock') if isinstance(payload, dict) else None
    raw = raw if isinstance(raw, dict) else {}
    elapsed = (raw.get('startup_inclusive_elapsed_seconds')
               if raw.get('startup_inclusive_elapsed_seconds') is not None
               else raw.get('startup_inclusive_seconds'))
    return {
        'startup_inclusive_elapsed_seconds': elapsed,
        'startup_inclusive_budget_seconds': raw.get('startup_inclusive_budget_seconds'),
        'global_started_unix': raw.get('global_started_unix'),
        'frozen_unix': raw.get('frozen_unix'),
        'generation_exit_code': raw.get('generation_exit_code'),
    }


def matched_public_pair_snapshot(panel):
    """Project one explicit matched public-evaluation pair.

    A frozen PLAN.json is shown as ``prepared``.  Only a matching
    DISPATCH_RECEIPT.json promotes it to queued/running, which prevents draft
    plans from appearing as real workload.  Scores are read from local
    LIVE_SCORE.json uses task-macro diagnostics.  Supplemental host-only
    OFFICIAL_QUERY_SCORE receipts provide the Kaggle output-weighted metric.
    """
    spec = MATCHED_PUBLIC_PAIR_SPECS.get(panel)
    if spec is None:
        raise ValueError('Unknown matched public-evaluation pair')
    control = MATCHED_PUBLIC_PAIR_CONTROL / panel
    plan = read(control / 'PLAN.json') or {}
    if not isinstance(plan, dict) or not plan:
        return {
            'schema_version': 'opencode-rlm-matched-public-pair-dashboard-v1',
            'run_id': spec['run_id'], 'panel': panel, 'status': 'unavailable',
            'state': {'name': 'unavailable', 'active': False, 'final': False},
            'scope': 'PUBLIC EVALUATION', 'arms': [], 'rows': [],
            'provenance': 'PUBLIC EVALUATION matched pair plan unavailable.',
        }
    receipt = read(control / 'DISPATCH_RECEIPT.json')
    receipt = receipt if isinstance(receipt, dict) else {}
    receipt_run_id = receipt.get('run_id')
    try:
        receipt_pid = int(receipt.get('pid') or receipt.get('controller_pid') or 0)
    except (TypeError, ValueError):
        receipt_pid = 0
    # Require an exact run binding and a positive controller pid before a
    # frozen plan can appear as queued workload.
    plan_valid = str(plan.get('run_id') or '') == spec['run_id']
    receipt_valid = (plan_valid and bool(receipt) and
                     receipt_run_id == spec['run_id'] and receipt_pid > 0)
    dispatched = receipt_valid
    score = read(control / 'live_score/LIVE_SCORE.json')
    score = score if isinstance(score, dict) else {}
    archive_status = read(spec['archive'] / 'LIVE_STATUS.json')
    archive_status = archive_status if isinstance(archive_status, dict) else {}
    score_arms = score.get('arms') if isinstance(score.get('arms'), dict) else {}
    panel_ids = [str(task_id) for task_id in
                 (score.get('panel_ids') or plan.get('task_ids') or [])]
    task_count = int(plan.get('task_count') or len(panel_ids) or 15)
    if not panel_ids:
        panel_ids = [str(task_id) for task_id in (plan.get('task_ids') or [])]
    query_count = int(plan.get('query_count') or score.get('query_count') or 0)
    if not query_count:
        challenges = read(control / 'challenges.json')
        if isinstance(challenges, dict):
            query_count = sum(len((challenges.get(task_id) or {}).get('test') or [])
                              for task_id in panel_ids)
    all_frozen = bool(score.get('all_arms_frozen'))
    score_status = str(score.get('status') or '').strip().lower()
    terminal_incomplete = score_status in {
        'terminal_incomplete', 'run_terminal', 'interrupted',
        'provider_interrupted', 'stopped', 'aborted', 'failed',
    } or (bool(score.get('run_terminal')) and score_status not in {
        'complete', 'completed', 'success', 'succeeded', 'terminal',
    })
    arms = []
    flattened = []
    for arm_spec in plan.get('arms') or []:
        if isinstance(arm_spec, str):
            arm_name, policy = arm_spec, arm_spec
        elif isinstance(arm_spec, dict):
            arm_name = str(arm_spec.get('name') or arm_spec.get('arm') or '')
            policy = str(arm_spec.get('policy') or arm_name)
        else:
            continue
        if not arm_name:
            continue
        payload = score_arms.get(arm_name)
        if not isinstance(payload, dict):
            payload = {}
        task_rows = payload.get('task_rows')
        task_rows = task_rows if isinstance(task_rows, list) else []
        by_task = {str(row.get('task_id')): row for row in task_rows
                   if isinstance(row, dict) and row.get('task_id')}
        completed = int(payload.get('complete_tasks') or payload.get('completed_tasks') or
                        sum(1 for row in task_rows if row.get('ready') is True))
        status = _matched_pair_arm_status(
            payload, dispatched=dispatched,
            frozen=all_frozen or bool(payload.get('frozen')),
            task_count=task_count,
            terminal_incomplete=terminal_incomplete,
        )
        clock = _matched_pair_arm_clock(payload)
        if dispatched and status == 'running' and clock['startup_inclusive_elapsed_seconds'] is None:
            # Advance only to the host observer's timestamp, not the browser's
            # current time: a stale observer must not look like fresh progress.
            try:
                started = float((spec['archive'] / arm_name / 'GLOBAL_STARTED_UNIX').read_text())
                observed = datetime.fromisoformat(str(score['generated_utc']).replace('Z', '+00:00'))
                elapsed = observed.timestamp() - started
                if math.isfinite(started) and started > 0 and math.isfinite(elapsed) and elapsed >= 0:
                    clock.update(startup_inclusive_elapsed_seconds=elapsed,
                                 global_started_unix=started,
                                 elapsed_observed_utc=score['generated_utc'],
                                 provisional=True)
            except (OSError, KeyError, TypeError, ValueError):
                pass
        tokens = _matched_pair_arm_tokens(payload)
        server_metrics = _matched_pair_arm_vllm_metrics(
            payload, run_id=spec['run_id'], arm_name=arm_name, plan=plan,
        )
        server_metrics_last_observed = _matched_pair_arm_last_observed_vllm_metrics(
            payload, run_id=spec['run_id'], arm_name=arm_name, plan=plan,
        )
        top1 = _matched_pair_arm_score(payload, 'top1')
        top2 = _matched_pair_arm_score(payload, 'top2')
        query_receipt = read(control / 'live_score' / f'OFFICIAL_QUERY_SCORE_{arm_name}.json')
        query_receipt = query_receipt if isinstance(query_receipt, dict) else {}
        query_current = query_receipt.get('current')
        query_receipt_valid = (
            dispatched and query_receipt.get('run_id') == spec['run_id']
            and query_receipt.get('arm') == arm_name
            and query_receipt.get('submission_consistent_with_records') is True
            and query_receipt.get('query_count') == query_count
            and query_receipt.get('task_count') == task_count
            and isinstance(query_current, dict)
            and all(isinstance(query_current.get(key), int)
                    and not isinstance(query_current.get(key), bool)
                    and 0 <= query_current[key] <= query_count
                    for key in ('top1_query_hits', 'top2_query_hits'))
        )
        if all_frozen and status == 'running' and completed >= task_count:
            status = 'complete'
        score_status = ('final' if status == 'complete' and top2 is not None else
                        'interim' if top2 is not None else 'unavailable')
        rows = []
        for task_id in panel_ids:
            row = by_task.get(task_id, {})
            row_status = 'complete' if row.get('ready') is True else status
            task_row = {
                'task_id': task_id, 'arm': arm_name, 'policy': policy,
                'status': row_status, 'ready': row.get('ready') is True,
                'top1_points': row.get('top1_points'),
                'top2_points': row.get('top2_points'),
            }
            rows.append(task_row)
            flattened.append(task_row)
        arm = {
            'name': arm_name,
            'label': 'RLM' if policy == 'rlm' else 'Original OpenCode',
            'policy': policy,
            'status': status,
            'completed_tasks': completed,
            'task_count': task_count,
            'available_query_rows': payload.get('available_query_rows'),
            'official_top1_points': top1,
            'official_top2_points': top2,
            'official_top1_rate': payload.get('official_top1_rate'),
            'official_top2_rate': payload.get('official_top2_rate'),
            'task_macro_score_unit': 'task',
            'query_score': query_current if query_receipt_valid else None,
            'query_score_status': ('final' if query_receipt_valid and query_receipt.get('run_terminal')
                                   else 'interim' if query_receipt_valid else 'unavailable'),
            'score_status': score_status,
            'submission_snapshot': payload.get('submission_snapshot'),
            'clock': clock,
            'tokens': tokens,
            'server_metrics': server_metrics,
            'server_metrics_last_observed': server_metrics_last_observed,
            'rows': rows,
        }
        arms.append(arm)
    if not arms:
        # Keep a visible pair even if the score writer has not emitted arm
        # payloads yet, using the frozen plan's names.
        for arm_spec in plan.get('arms') or []:
            name = arm_spec if isinstance(arm_spec, str) else arm_spec.get('name')
            if name:
                arms.append({'name': name, 'label': 'RLM' if name == 'rlm' else 'Original OpenCode',
                             'policy': name,
                             'status': ('terminal_incomplete' if terminal_incomplete
                                        else 'queued' if dispatched else 'prepared'),
                             'completed_tasks': 0, 'task_count': task_count,
                             'official_top1_points': None, 'official_top2_points': None,
                             'score_status': 'unavailable', 'clock': _matched_pair_arm_clock({}),
                             'tokens': _matched_pair_arm_tokens({}),
                             'server_metrics': _matched_pair_arm_vllm_metrics(
                                 {}, run_id=spec['run_id'], arm_name=name, plan=plan,
                             ), 'server_metrics_last_observed':
                             _matched_pair_arm_last_observed_vllm_metrics(
                                 {}, run_id=spec['run_id'], arm_name=name, plan=plan,
                             ), 'rows': [
                                 {'task_id': task_id, 'arm': name, 'policy': name,
                                  'status': ('terminal_incomplete' if terminal_incomplete
                                             else 'queued' if dispatched else 'prepared'),
                                  'ready': False, 'top1_points': None, 'top2_points': None}
                                 for task_id in panel_ids]})
    statuses = [str(arm.get('status')) for arm in arms]
    if terminal_incomplete:
        status = 'terminal_incomplete'
    elif any(status == 'running' for status in statuses):
        status = 'running'
    elif any(status == 'queued' for status in statuses):
        status = 'queued'
    elif all(status == 'complete' for status in statuses) and statuses:
        status = 'complete'
    elif any(status == 'failed' for status in statuses):
        status = 'failed'
    else:
        status = 'prepared'
    if not dispatched:
        status = 'prepared'
    original = next((arm for arm in arms if arm.get('policy') == 'original'), {})
    original_clock = original.get('clock') or {}
    original_seconds = original_clock.get('startup_inclusive_elapsed_seconds')
    baseline_measured = (
        dispatched and original.get('status') == 'complete'
        and original_clock.get('generation_exit_code') == 0
        and isinstance(original_seconds, (int, float))
        and not isinstance(original_seconds, bool)
        and math.isfinite(original_seconds) and original_seconds > 0
    )
    target = {
        'official_top2_rate': 0.40,
        'official_top2_points': math.ceil(0.40 * query_count) if query_count else None,
        'score_unit': 'test_output',
        'query_count': query_count,
        'runtime_fraction_of_original': 0.50,
        'original_completion_seconds': original_seconds if baseline_measured else None,
        'max_startup_inclusive_seconds': original_seconds * 0.50 if baseline_measured else None,
        'runtime_status': 'measured' if baseline_measured else 'awaiting_completed_original',
        'description': 'RLM target: at least 40% official top-2 at half the matched original completion time',
        'qualification': 'Measured runtime threshold only; success also requires score, protocol audit and separate-panel confirmation.',
    }
    overlap_ids = plan.get('known_training_collection_overlap_ids')
    if overlap_ids is None:
        overlap_ids = plan.get('learning_exposure')
    if not isinstance(overlap_ids, list):
        overlap_ids = []
    overlap_ids = [str(task_id) for task_id in overlap_ids if task_id is not None]
    if overlap_ids:
        overlap_disclosure = (
            f"Frozen plan explicitly lists {len(overlap_ids)} task(s) with prior "
            "training/collection exposure; this disclosure is not a score adjustment."
        )
    else:
        overlap_disclosure = (
            'Frozen plan lists no prior training/collection overlap IDs; this is a '
            'plan disclosure, not an independent content audit.'
        )
    return {
        'schema_version': 'opencode-rlm-matched-public-pair-dashboard-v1',
        'run_id': spec['run_id'], 'panel': panel, 'panel_label': spec['label'],
        'title': f"PUBLIC EVALUATION · matched original vs RLM · {spec['label']} · 15 tasks",
        'scope': 'PUBLIC EVALUATION', 'status': status,
        'state': {'name': status, 'active': status in {'queued', 'running'},
                  'final': status in {'complete', 'failed', 'terminal_incomplete'}},
        'prepared': not dispatched,
        'plan_valid': plan_valid,
        'dispatch_receipt_present': bool(receipt),
        'dispatch_receipt_valid': receipt_valid,
        'terminal_incomplete': terminal_incomplete,
        'model': plan.get('model'), 'concurrency': plan.get('concurrency'),
        'expected_tasks': task_count,
        'completed_tasks': {str(a.get('policy') or a.get('name')): int(a.get('completed_tasks') or 0)
                            for a in arms},
        'completed_tasks_total': sum(int(a.get('completed_tasks') or 0) for a in arms),
        'expected_queries': query_count,
        'arms': arms, 'rows': flattened,
        'target': target,
        'dispatch': {
            'run_id': receipt_run_id if receipt_valid else spec['run_id'],
            'controller_pid': receipt_pid if receipt_valid else None,
            'dispatched_unix': receipt.get('dispatched_unix') if receipt_valid else None,
            'remote_output': (receipt.get('remote_output') if receipt_valid
                              else plan.get('remote_output')),
            'receipt_status': receipt.get('status') if receipt_valid else None,
        },
        'source': {
            'kind': 'arc2_public_evaluation', 'panel': plan.get('panel', panel),
            'panel_label': spec['label'], 'task_count': task_count,
            'query_count': query_count, 'task_ids': panel_ids,
            'challenge_sha256': plan.get('challenge_sha256'),
            'public_eval_comparison': True, 'holdout_excluded': True,
            'query_labels_used_only_host_side': True,
            'known_training_collection_overlap_ids': overlap_ids,
            'prior_training_overlap_count': len(overlap_ids),
            'prior_training_overlap_disclosure': overlap_disclosure,
            'remote_run_root': plan.get('remote_output'),
            'archive_root': str(spec['archive']),
        },
        'generated_utc': score.get('generated_utc') or archive_status.get('generated_utc'),
        'provenance': (
            f"PUBLIC EVALUATION · {spec['label']} fixed 15-task panel. Matched original OpenCode "
            "and RLM arms use the same Qwen3.8-27B server, seed, concurrency and text interface. "
            "Query labels stay host-side; the Kaggle-equivalent score counts each test output. "
            "Older LIVE_SCORE points average within each task and are task-macro diagnostics. "
            "Target is at least 40% official top-2 at half the matched original runtime."
        ),
        'score_is_diagnostic_until_frozen': not all_frozen,
    }


def gh200_rlm_matched_public_pairs_snapshot():
    pairs = []
    for panel in ('random15', 'confirmation15'):
        pair = matched_public_pair_snapshot(panel)
        spec = MATCHED_PUBLIC_PAIR_SPECS.get(panel) or {}
        pair = _apply_queue_deferred(
            pair,
            MATCHED_PUBLIC_PAIR_CONTROL / panel,
            spec.get('run_id') or pair.get('run_id'),
        )
        pairs.append(pair)
    statuses = [str(pair.get('status')) for pair in pairs]
    if any(status == 'terminal_incomplete' for status in statuses):
        status = 'terminal_incomplete'
    elif any(status == 'running' for status in statuses):
        status = 'running'
    elif any(status == 'queued' for status in statuses):
        status = 'queued'
    elif any(status == 'deferred' for status in statuses):
        status = 'deferred'
    elif any(status == 'prepared' for status in statuses):
        status = 'prepared'
    elif any(status == 'failed' for status in statuses):
        status = 'failed'
    else:
        status = 'complete'
    current = next((pair for pair in pairs if pair.get('status') in {'running', 'queued'}), None)
    return {
        'schema_version': 'opencode-rlm-matched-public-pairs-dashboard-v1',
        'scope': 'PUBLIC EVALUATION', 'status': status,
        'state': {'name': status, 'active': status in {'queued', 'running'},
                  'final': status in {'complete', 'failed', 'terminal_incomplete', 'deferred'}},
        'pairs': pairs, 'current_pair': current,
        'target': {'official_top2_rate': 0.40,
                   'runtime_fraction_of_original': 0.50},
        'provenance': 'PUBLIC EVALUATION matched original-vs-RLM pairs; host-only official-equivalent scoring.',
    }


def _nvarc_control_root():
    return ROOT / 'eval_out' / NVARC_CONTROL_NAME


def _nvarc_challenges(control):
    for path in (
        control / 'challenges.json',
        control / 'remote_bundle_2gpu' / 'challenges.json',
        control / 'remote_bundle' / 'challenges.json',
    ):
        value = read(path)
        if isinstance(value, dict) and value:
            return value, path
    return {}, control / 'challenges.json'


def _nvarc_output_dir(control):
    """Select a known local sync location without recursively scanning the archive."""
    candidates = (
        control / 'replacement2' / 'run',
        control / 'remote_output' / 'run',
        control / 'remote_bundle_2gpu' / 'run',
        control / 'run',
        control / 'output',
        NVARC_RECOVERY_ARCHIVE / 'run',
        NVARC_RECOVERY_ARCHIVE / 'replacement2' / 'run',
    )
    for path in candidates:
        if any((path / name).is_file() for name in ('submission.json', 'merged_summary.json', 'summary.json')):
            return path
        if any((path / f'rank{rank}' / 'submission.json').is_file() for rank in range(4)):
            return path
    return candidates[0]


def _nvarc_status(control):
    """Read only explicitly named local status receipts from the replacement run."""
    for path in (
        control / 'replacement2' / 'LIVE_STATUS.json',
        control / 'replacement2' / 'NVARC_STATUS.json',
        control / 'REMOTE_RUN_2GPU_STATUS.json',
        control / 'LIVE_STATUS.json',
        control / 'NVARC_STATUS.json',
        control / 'CURRENT_STATUS.json',
        control / 'REMOTE_STATUS.json',
        NVARC_RECOVERY_ARCHIVE / 'REMOTE_RUN_2GPU_STATUS.json',
        NVARC_RECOVERY_ARCHIVE / 'LIVE_STATUS.json',
    ):
        value = read(path)
        if isinstance(value, dict) and value:
            return value, path
    return {}, None


def _nvarc_submission(output_dir, task_ids):
    """Load merged or fixed-rank prediction outputs without accepting labels."""
    merged = read(output_dir / 'submission.json')
    if isinstance(merged, dict) and any(task_id in merged for task_id in task_ids):
        return {task_id: merged[task_id] for task_id in task_ids if task_id in merged}
    combined = {}
    for rank in range(4):
        value = read(output_dir / f'rank{rank}' / 'submission.json')
        if not isinstance(value, dict):
            continue
        for task_id in task_ids:
            if task_id in value and task_id not in combined:
                combined[task_id] = value[task_id]
    return combined


def _nvarc_query_complete(predictions, task):
    expected = len(task.get('test') or [])
    return (
        isinstance(predictions, list)
        and len(predictions) == expected
        and all(isinstance(row, dict) and 'attempt_1' in row and 'attempt_2' in row for row in predictions)
    )


def nvarc_current_snapshot():
    """Project the replacement-2×L4 NVARC run using host-side labels only.

    The remote NVARC process runs with ``--no-score`` and writes prediction
    artifacts under ``/workspace/nvarc-random15/run``.  This function reads
    only an explicitly synced local output directory and computes official
    equivalents against the workstation's ARC-2 solutions file after a task's
    two attempts are complete.  No remote command or remote file access is
    performed by the dashboard.
    """
    control = _nvarc_control_root()
    plan = read(control / 'PLAN.json') or {}
    manifest = read(control / 'PREDICTION_BUNDLE_MANIFEST.json') or {}
    prep = read(control / 'REMOTE_PREP_STATUS.json') or {}
    status, status_path = _nvarc_status(control)
    output_dir = _nvarc_output_dir(control)
    challenges, challenge_path = _nvarc_challenges(control)
    task_ids = list(challenges)
    submission = _nvarc_submission(output_dir, task_ids)
    summary = read(output_dir / 'merged_summary.json') or read(output_dir / 'summary.json') or {}
    status_rows = status.get('rows') or status.get('task_rows') or []
    status_by_task = {
        row.get('task_id'): row for row in status_rows
        if isinstance(row, dict) and row.get('task_id')
    }
    solutions = read(ROOT / 'data/arc-agi-2_evaluation_solutions.json')
    rows = []
    for task_id in task_ids:
        task = challenges.get(task_id) or {}
        predictions = submission.get(task_id)
        complete = _nvarc_query_complete(predictions, task)
        score = None
        if complete and isinstance(solutions, dict) and task_id in solutions:
            try:
                score = official_equivalents({task_id: predictions}, solutions, [task_id])
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                score = None
        source_row = status_by_task.get(task_id) or {}
        rows.append({
            'task_id': task_id,
            'status': 'complete' if complete else source_row.get('status', 'queued'),
            'complete': complete,
            'query_count': len(task.get('test') or []),
            # Scores are promoted only after this workstation has both the
            # complete prediction rows and the private evaluation solutions.
            # A remote status row cannot supply an official score by itself.
            'top1': score.get('top1') if score else None,
            'top2': score.get('top2') if score else None,
            'official_top1_points': score.get('top1_points') if score else None,
            'official_top2_points': score.get('top2_points') if score else None,
            'prediction_available': complete,
            'seconds': source_row.get('seconds', source_row.get('elapsed_seconds')),
        })
    completed_rows = [row for row in rows if row['complete']]
    completed_top1 = sum(row.get('official_top1_points') or 0.0 for row in completed_rows)
    completed_top2 = sum(row.get('official_top2_points') or 0.0 for row in completed_rows)
    worker_count = (
        status.get('concurrency') or status.get('worker_count') or
        (read(control / 'REMOTE_BUNDLE_2GPU_MANIFEST.json') or {}).get('fixed_gpu_workers') or
        (read(control / 'REMOTE_BUNDLE_MANIFEST.json') or {}).get('fixed_gpu_workers') or
        (plan.get('settings') or {}).get('num_gpus') or 2
    )
    expected_tasks = len(task_ids) or int(plan.get('bundle', {}).get('task_count') or manifest.get('task_count') or 15)
    raw_status = str(status.get('status') or status.get('state') or '').lower()
    run_valid = summary.get('run_valid') is True or summary.get('prediction_only') is True and summary.get('run_valid') is True
    output_complete = len(completed_rows) >= expected_tasks and len(submission) >= expected_tasks
    if output_complete and (run_valid or (output_dir / 'submission.json').is_file()):
        state_name = 'complete'
    elif raw_status in {'failed', 'error', 'stopped'}:
        state_name = 'failed'
    elif completed_rows or raw_status in {'starting', 'running', 'active'}:
        state_name = 'running'
    elif status or prep.get('runtime_preparation') or output_dir.exists() or plan:
        state_name = 'prepared'
    else:
        state_name = 'unavailable'
    elapsed = (
        status.get('wall_seconds_startup_inclusive')
        if status.get('wall_seconds_startup_inclusive') is not None
        else status.get('startup_inclusive_seconds')
        if status.get('startup_inclusive_seconds') is not None
        else summary.get('wall_seconds_startup_inclusive')
        if summary.get('wall_seconds_startup_inclusive') is not None
        else summary.get('elapsed_seconds')
    )
    elapsed_from_status_observation = False
    if elapsed is None:
        started = status.get('started_utc') or status.get('start_utc')
        observed = (status.get('finished_utc') or status.get('completed_utc') or
                    status.get('latest_observation_utc'))
        try:
            if started and observed:
                elapsed = (datetime.fromisoformat(str(observed).replace('Z', '+00:00')) -
                           datetime.fromisoformat(str(started).replace('Z', '+00:00'))).total_seconds()
                elapsed_from_status_observation = elapsed >= 0
        except (TypeError, ValueError):
            elapsed = None
    all_complete = len(completed_rows) >= expected_tasks
    official_top1 = completed_top1 if all_complete else None
    official_top2 = completed_top2 if all_complete else None
    plan_bundle = plan.get('bundle') if isinstance(plan.get('bundle'), dict) else {}
    label_safety = plan.get('label_safety') if isinstance(plan.get('label_safety'), dict) else {}
    label_safe = bool(
        plan_bundle.get('query_labels_in_bundle') is False and
        label_safety.get('host_side_scoring_required', True)
    )
    provenance = (
        'PUBLIC EVALUATION · uniform random15 from the 105 public-evaluation IDs remaining after the prior smallest15; '
        '23 queries; NVARC Qwen3-4B step93000 prediction-only run on replacement 2×L4. '
        'Generation uses no query labels; official equivalents are computed locally after sync.'
    )
    token_data = status.get('tokens') or summary.get('tokens')
    if not isinstance(token_data, dict):
        token_data = {'prompt': None, 'completion': None, 'total': None, 'available': False}
    else:
        token_data = {**token_data, 'available': True}
    provider_stop = _vast_provider_stop_for_instance(NVARC_REPLACEMENT_INSTANCE_ID)
    return _mark_nvarc_provider_interrupted({
        'schema_version': 'nvarc-replacement2-dashboard-v1',
        'run': 'nvarc',
        'run_id': NVARC_CONTROL_NAME,
        'title': 'Vast replacement 2×L4 · NVARC Qwen3-4B · random15',
        'status': state_name,
        'scope': 'PUBLIC EVALUATION',
        'state': {'name': state_name, 'active': state_name == 'running', 'final': state_name == 'complete'},
        'source': {
            'kind': 'arc2_public_evaluation',
            'panel_source': plan_bundle.get('source_manifest') or 'frozen random15 panel',
            'challenge_path': str(challenge_path),
            'challenge_sha256': plan_bundle.get('challenge_sha256') or manifest.get('staged_challenge_sha256'),
            'task_count': expected_tasks,
            'query_count': int(plan_bundle.get('query_count') or manifest.get('query_count') or sum(len(v.get('test') or []) for v in challenges.values())),
            'query_labels_used_only_host_side': label_safe,
            'solutions_in_generation_bundle': False,
            'remote_output_root': NVARC_REMOTE_OUTPUT_ROOT,
            'replacement_root': NVARC_REPLACEMENT_ROOT,
            'local_control_root': str(control),
            'local_output_root': str(output_dir),
            'status_path': str(status_path) if status_path else None,
            # The stale prep receipt describes the retired 50192591 host;
            # this projection belongs to the separately prepared replacement
            # contract, so keep the replacement instance pinned explicitly.
            'instance_id': NVARC_REPLACEMENT_INSTANCE_ID,
            'host': status.get('host') or prep.get('host') or 'root@ssh1.vast.ai:18892',
        },
        'panel_ids': task_ids,
        'concurrency': int(worker_count),
        'expected_tasks': expected_tasks,
        'completed_tasks': len(completed_rows),
        'official_top1_points': official_top1,
        'official_top2_points': official_top2,
        'completed_official_top1_points': completed_top1,
        'completed_official_top2_points': completed_top2,
        'tokens': token_data,
        'wall_seconds_startup_inclusive': elapsed,
        'wall_time_basis': (
            'latest remote status observation (run not yet synced)'
            if elapsed_from_status_observation else
            'reported by run receipt; unavailable until the remote output is synced'
            if elapsed is None else 'run receipt'
        ),
        'rows': rows,
        'summary': summary if isinstance(summary, dict) else {},
        'queued_next': status.get('queued_next'),
        'warning': status.get('warning') or (
            prep.get('remote_access_observation', {}).get('interpretation')
            if raw_status not in {'starting', 'running', 'active'} else None
        ),
        'provenance': provenance,
        'note': 'Per-task official top-1/top-2 are host-side equivalents. Missing output, token, and timing fields remain unavailable rather than estimated.',
    }, provider_stop)


def rlm_training_snapshot():
    """Return the current RLM training canary projection.

    The finite observer owns ``LIVE_STATUS.json`` and performs all host-side
    training scoring.  The server only reads that projection, adding a queued
    fixed-panel view when the observer has not published its first snapshot.
    Public-evaluation score fields are intentionally unavailable for this
    training-only run.
    """
    control = ROOT / 'eval_out' / RLM_CONTROL_NAME
    plan = read(control / 'bundle/PLAN.json') or {}
    live = read(control / 'LIVE_STATUS.json') or {}
    task_ids = [str(task_id) for task_id in (plan.get('task_ids') or [])]
    if not isinstance(live, dict) or not live:
        rows = [{'task_id': task_id, 'status': 'queued', 'query_count': 1,
                 'completed_queries': 0, 'training_ok': None, 'top1': None,
                 'top2': None, 'training_top1_points': None,
                 'training_top2_points': None, 'root_tokens': None,
                 'helper_tokens': None, 'seconds': None}
                for task_id in task_ids]
        return {
            'schema_version': 'opencode-rlm-training15-dashboard-v1',
            'generated_utc': datetime.utcnow().isoformat() + 'Z',
            'run': 'rlm', 'run_id': RLM_CONTROL_NAME,
            'title': 'PUBLIC TRAINING · RLM external context · 27B · 15 tasks',
            'scope': 'PUBLIC TRAINING', 'status': 'queued',
            'state': {'name': 'queued', 'active': False, 'final': False},
            'model': plan.get('model'), 'variant': 'RLM external training context',
            'concurrency': plan.get('concurrency', 15),
            'expected_tasks': len(task_ids), 'completed_tasks': 0, 'complete': 0,
            'training_top1_points': None, 'training_top2_points': None,
            'completed_training_top1_points': 0.0,
            'completed_training_top2_points': 0.0,
            'official_top1_points': None, 'official_top2_points': None,
            'tokens': {'available': False, 'prompt': None, 'completion': None,
                       'total': None},
            'total_tokens': None, 'tokens_per_completed_task': None,
            'stage_seconds': plan.get('stage_seconds'),
            'analysis_seconds': plan.get('analysis_seconds'),
            'delivery_reserve_seconds': plan.get('delivery_reserve_seconds'),
            'helper_max_tokens': (plan.get('rlm') or {}).get('helper_max_tokens'),
            'helper_timeout_seconds': (plan.get('rlm') or {}).get('helper_timeout_seconds'),
            'max_depth': (plan.get('rlm') or {}).get('max_depth'),
            'max_calls': (plan.get('rlm') or {}).get('max_helper_calls_per_task'),
            'rows': rows, 'source': {
                'kind': 'arc2_public_training', 'task_count': len(task_ids),
                'task_ids': task_ids, 'selection': plan.get('selection'),
                'query_outputs_on_remote': plan.get('query_outputs_on_remote'),
                'query_labels_used_only_host_side': True,
                'archive_root': str(RLM_ARCHIVE),
            },
            'provenance': 'PUBLIC TRAINING · RLM external context; observer awaiting the first GH200 receipt. No public-evaluation score is available.',
            'training_only': True, 'labels_used_only_host_side': True,
        }
    result = dict(live)
    # Keep the immutable panel identity and safety labels authoritative even
    # if a future observer writes a stale or incomplete convenience field.
    result.update({
        'schema_version': result.get('schema_version', 'opencode-rlm-training15-dashboard-v1'),
        'run': 'rlm', 'run_id': RLM_CONTROL_NAME,
        'title': 'PUBLIC TRAINING · RLM external context · 27B · 15 tasks',
        'scope': 'PUBLIC TRAINING', 'training_only': True,
        'labels_used_only_host_side': True,
        'official_top1_points': None, 'official_top2_points': None,
    })
    result.setdefault('expected_tasks', len(task_ids))
    result.setdefault('completed_tasks', result.get('complete', 0))
    result.setdefault('rows', [])
    result.setdefault('source', {})
    result['source'] = {**result['source'], 'kind': 'arc2_public_training',
                        'query_labels_used_only_host_side': True,
                        'archive_root': str(RLM_ARCHIVE),
                        'task_count': result.get('expected_tasks', len(task_ids)),
                        'task_ids': task_ids or result['source'].get('task_ids', [])}
    return result


def rlm_vision_pair_snapshot():
    """Return the matched text/image RLM training pair projection."""
    control = ROOT / 'eval_out' / RLM_VISION_PAIR_CONTROL_NAME
    plan = read(control / 'bundle/PLAN.json') or {}
    live = read(control / 'LIVE_STATUS.json') or {}
    task_ids = [str(task_id) for task_id in (plan.get('task_ids') or [])]
    challenges = read(control / 'bundle/challenges.json')
    challenges = challenges if isinstance(challenges, dict) else {}
    query_count = sum(len((challenges.get(task_id) or {}).get('test') or [])
                      for task_id in task_ids)
    if not isinstance(live, dict) or not live:
        rows = []
        for arm in ('text', 'images'):
            rows.extend({'task_id': task_id, 'arm': arm, 'vision': arm == 'images',
                         'status': 'queued',
                         'query_count': len((challenges.get(task_id) or {}).get('test') or []),
                         'completed_queries': 0, 'training_top1_points': None,
                         'training_top2_points': None, 'root_tokens': None,
                         'helper_tokens': None, 'seconds': None,
                         'shared_slot_timing': None}
                        for task_id in task_ids)
        arms = [{'arm': arm, 'vision': arm == 'images', 'status': 'queued',
                 'completed_tasks': 0, 'expected_tasks': len(task_ids),
                 'completed_queries': 0, 'expected_queries': query_count,
                 'training_top1_points': None, 'training_top2_points': None,
                 'prediction_checkpoints': {'count': 0, 'latest': None, 'curve': []},
                 'visual_manifest': {'available': False, 'png_count': 0,
                                     'verified': False, 'reason': 'arm not synced'},
                 'rows': [row for row in rows if row['arm'] == arm]}
                for arm in ('text', 'images')]
        return {
            'schema_version': 'opencode-rlm-vision-pair-training15-dashboard-v1',
            'generated_utc': datetime.utcnow().isoformat() + 'Z',
            'run': 'rlmvision', 'run_id': RLM_VISION_PAIR_CONTROL_NAME,
            'title': 'PUBLIC TRAINING · RLM matched text vs images · Qwen3.8-27B · 15 tasks',
            'scope': 'PUBLIC TRAINING', 'status': 'queued',
            'state': {'name': 'queued', 'active': True, 'final': False},
            'model': plan.get('model'), 'variant': 'Matched text/image modality pair',
            'concurrency': plan.get('concurrency', 15),
            'expected_tasks': len(task_ids), 'completed_tasks': {'text': 0, 'images': 0},
            'expected_queries': query_count, 'completed_queries': {'text': 0, 'images': 0},
            'arms': arms, 'rows': rows,
            'checkpoint_summaries': {arm['arm']: arm['prediction_checkpoints'] for arm in arms},
            'source': {
                'kind': 'arc2_public_training', 'task_count': len(task_ids),
                'query_count': query_count, 'task_ids': task_ids,
                'challenge_sha256': plan.get('challenge_sha256'),
                'query_outputs_on_remote': False,
                'query_labels_used_only_host_side': True,
                'solutions_in_generation_bundle': False,
                'archive_root': str(RLM_VISION_PAIR_ARCHIVE),
                'remote_run_root': plan.get('remote_output'),
                'arms': [{'name': 'text', 'vision': False}, {'name': 'images', 'vision': True}],
                'matched_settings': plan.get('matched_settings'),
            },
            'provenance': 'PUBLIC TRAINING · matched text/image RLM pair; queued after full120. No public-evaluation score is available.',
            'training_only': True, 'labels_used_only_host_side': True,
            'exploratory': True, 'promotion_status': 'not_promoted',
        }
    result = dict(live)
    result.update({
        'schema_version': result.get('schema_version', 'opencode-rlm-vision-pair-training15-dashboard-v1'),
        'run': 'rlmvision', 'run_id': RLM_VISION_PAIR_CONTROL_NAME,
        'title': 'PUBLIC TRAINING · RLM matched text vs images · Qwen3.8-27B · 15 tasks',
        'scope': 'PUBLIC TRAINING', 'training_only': True,
        'labels_used_only_host_side': True,
    })
    result.setdefault('expected_tasks', len(task_ids))
    result.setdefault('expected_queries', query_count)
    result.setdefault('arms', [])
    result.setdefault('rows', [])
    result['source'] = {**(result.get('source') or {}),
                        'kind': 'arc2_public_training',
                        'task_count': len(task_ids), 'query_count': query_count,
                        'task_ids': task_ids,
                        'challenge_sha256': plan.get('challenge_sha256'),
                        'query_outputs_on_remote': False,
                        'query_labels_used_only_host_side': True,
                        'archive_root': str(RLM_VISION_PAIR_ARCHIVE),
                        'remote_run_root': plan.get('remote_output'),
                        'matched_settings': plan.get('matched_settings')}
    result.setdefault('provenance', 'PUBLIC TRAINING · matched text/image RLM pair; training solutions remain host-side.')
    return result


def rlm_all9b_training_snapshot():
    """Read the receipt-gated single-arm Qwen3.5-9B training projection."""
    try:
        import observe_opencode_rlm_all9b_training15 as adapter

        result = adapter.snapshot()
    except Exception as exc:
        result = {
            'schema_version': 'opencode-rlm-all9b-training15-dashboard-v1',
            'run': 'rlmall9b',
            'run_id': RLM_ALL9B_CONTROL_NAME,
            'title': 'PUBLIC TRAINING · RLM all-Qwen3.5-9B · text · 15 tasks',
            'scope': 'PUBLIC TRAINING',
            'status': 'unavailable',
            'state': {'name': 'unavailable', 'active': False, 'final': False},
            'visible': False,
            'activated': False,
            'activation_reason': f'{type(exc).__name__}: {exc}',
            'training_only': True,
            'labels_used_only_host_side': True,
            'arms': [], 'rows': [], 'scores': None, 'tokens': None,
            'provenance': 'PUBLIC TRAINING · Qwen3.5-9B direct RLM; panel unavailable.',
        }
    return _apply_queue_retirement(
        result, ROOT / 'eval_out' / RLM_ALL9B_CONTROL_NAME, RLM_ALL9B_CONTROL_NAME,
    )


def _summary_pair_runtime_plan(control):
    """Use the locally dispatched runtime bundle when one is named."""
    fallback = control / 'bundle/PLAN.json'
    receipt = read(control / 'DISPATCH_RECEIPT.json') or {}
    runtime_value = receipt.get('runtime_bundle') if isinstance(receipt, dict) else None
    if isinstance(runtime_value, dict):
        runtime_value = runtime_value.get('path') or runtime_value.get('root')
    if isinstance(runtime_value, str) and runtime_value:
        candidate = Path(runtime_value)
        if not candidate.is_absolute():
            candidate = control / candidate
        if candidate.name != 'PLAN.json':
            candidate = candidate / 'PLAN.json'
        try:
            candidate = candidate.resolve()
            if candidate.is_relative_to(control.resolve()) and not _early_path_has_symlink(candidate):
                plan = read(candidate)
                if isinstance(plan, dict):
                    return plan, candidate
        except (OSError, RuntimeError, ValueError):
            pass
    plan = read(fallback) or {}
    return (plan if isinstance(plan, dict) else {}), fallback


def rlm_summary_pair_snapshot():
    """Return the matched default/thinking-off compaction training projection."""
    control = ROOT / 'eval_out' / RLM_SUMMARY_PAIR_CONTROL_NAME
    plan, runtime_plan_path = _summary_pair_runtime_plan(control)
    live = read(control / 'LIVE_STATUS.json') or {}
    task_ids = [str(task_id) for task_id in (plan.get('task_ids') or [])]
    challenges = read(control / 'bundle/challenges.json')
    challenges = challenges if isinstance(challenges, dict) else {}
    query_count = sum(len((challenges.get(task_id) or {}).get('test') or [])
                      for task_id in task_ids)
    arms_names = ('default_summary', 'nonthinking_summary')
    if not isinstance(live, dict) or not live:
        rows = []
        for arm in arms_names:
            rows.extend({'task_id': task_id, 'arm': arm, 'vision': False,
                         'summary_policy': 'thinking-off' if arm == 'nonthinking_summary' else 'default',
                         'compaction_policy': ('qwen27_nonthinking_matched'
                                               if arm == 'nonthinking_summary' else 'default'),
                         'status': 'queued',
                         'query_count': len((challenges.get(task_id) or {}).get('test') or []),
                         'completed_queries': 0, 'training_top1_points': None,
                         'training_top2_points': None, 'root_tokens': None,
                         'helper_tokens': None, 'seconds': None}
                        for task_id in task_ids)
        arms = [{'arm': arm, 'vision': False,
                 'summary_policy': 'thinking-off' if arm == 'nonthinking_summary' else 'default',
                 'compaction_policy': ('qwen27_nonthinking_matched'
                                       if arm == 'nonthinking_summary' else 'default'),
                 'status': 'queued', 'completed_tasks': 0,
                 'expected_tasks': len(task_ids), 'completed_queries': 0,
                 'expected_queries': query_count,
                 'training_top1_points': None, 'training_top2_points': None,
                 'prediction_checkpoints': {'count': 0, 'latest': None, 'curve': []},
                 'visual_manifest': {'available': False, 'reason': 'text-only arm'},
                 'shared_slot_timing_summary': {
                     'available': False, 'completed_timed_tasks': 0,
                     'queue_wait_seconds': None, 'admitted_active_seconds': None,
                     'basis': 'no completed shared-slot timing synced yet',
                 },
                 'rows': [row for row in rows if row['arm'] == arm]}
                for arm in arms_names]
        return {
            'schema_version': 'opencode-rlm-summary-pair-training15-dashboard-v1',
            'generated_utc': datetime.utcnow().isoformat() + 'Z',
            'run': 'rlmsummary', 'run_id': RLM_SUMMARY_PAIR_CONTROL_NAME,
            'title': 'PUBLIC TRAINING · RLM compaction-policy pair · Qwen3.8-27B · 15 tasks',
            'scope': 'PUBLIC TRAINING', 'status': 'queued',
            'state': {'name': 'queued', 'active': True, 'final': False},
            'model': plan.get('model'), 'variant': 'Matched compaction-policy pair; output limits inherited',
            'compaction_output_limit': plan.get('compaction_output_limit', plan.get('root_output_limit')),
            'compaction_native_max_tokens': plan.get('compaction_native_max_tokens'),
            'concurrency': plan.get('concurrency', 15),
            'shared_task_slots': plan.get('shared_task_slots', plan.get('global_task_slots')),
            'shared_server_startup': plan.get('shared_server_startup', plan.get('shared_startup')),
            'shared_slot_events': {
                'available': False, 'event_count': 0,
                'basis': 'observer has not synced archived shared-slot events yet',
            },
            'runtime_plan_path': str(runtime_plan_path),
            'expected_tasks': len(task_ids),
            'completed_tasks': {arm: 0 for arm in arms_names},
            'expected_queries': query_count,
            'completed_queries': {arm: 0 for arm in arms_names},
            'arms': arms, 'rows': rows,
            'shared_slot_timing_summaries': {
                arm: arms[index].get('shared_slot_timing_summary')
                for index, arm in enumerate(arms_names)
            },
            'checkpoint_summaries': {arm['arm']: arm['prediction_checkpoints'] for arm in arms},
            'source': {
                'kind': 'arc2_public_training', 'task_count': len(task_ids),
                'query_count': query_count, 'task_ids': task_ids,
                'challenge_sha256': plan.get('challenge_sha256'),
                'query_outputs_on_remote': False,
                'query_labels_used_only_host_side': True,
                'solutions_in_generation_bundle': False,
                'archive_root': str(RLM_SUMMARY_PAIR_ARCHIVE),
                'remote_run_root': plan.get('remote_output'),
                'arms': [{'name': arm, 'vision': False,
                          'summary_policy': 'thinking-off' if arm == 'nonthinking_summary' else 'default',
                          'compaction_policy': ('qwen27_nonthinking_matched'
                                                if arm == 'nonthinking_summary' else 'default')}
                         for arm in arms_names],
                'matched_settings': plan.get('matched_settings'),
                'shared_task_slots': plan.get('shared_task_slots', plan.get('global_task_slots')),
                'shared_server_startup': plan.get('shared_server_startup', plan.get('shared_startup')),
                'runtime_plan_path': str(runtime_plan_path),
            },
            'provenance': ('PUBLIC TRAINING · matched RLM default vs thinking-off compaction-policy pair; '
                           'current amendment inherits configured/native output limits and changes only the '
                           'hidden compaction thinking switch. Queued after the vision pair. '
                           'No public-evaluation score is available.'),
            'training_only': True, 'labels_used_only_host_side': True,
            'exploratory': True, 'promotion_status': 'not_promoted',
        }
    result = dict(live)
    result.update({
        'schema_version': result.get('schema_version', 'opencode-rlm-summary-pair-training15-dashboard-v1'),
        'run': 'rlmsummary', 'run_id': RLM_SUMMARY_PAIR_CONTROL_NAME,
        'title': 'PUBLIC TRAINING · RLM compaction-policy pair · Qwen3.8-27B · 15 tasks',
        'scope': 'PUBLIC TRAINING', 'training_only': True,
        'labels_used_only_host_side': True,
    })
    result.setdefault('expected_tasks', len(task_ids))
    result.setdefault('expected_queries', query_count)
    result.setdefault('arms', [])
    result.setdefault('rows', [])
    result.setdefault('shared_slot_timing_summaries', {
        arm.get('arm'): arm.get('shared_slot_timing_summary')
        for arm in result.get('arms') or [] if isinstance(arm, dict)
    })
    result.setdefault('shared_slot_events', {
        'available': False, 'event_count': 0,
        'basis': 'observer has not synced archived shared-slot events yet',
    })
    result['source'] = {**(result.get('source') or {}),
                        'kind': 'arc2_public_training',
                        'task_count': len(task_ids), 'query_count': query_count,
                        'task_ids': task_ids,
                        'challenge_sha256': plan.get('challenge_sha256'),
                        'query_outputs_on_remote': False,
                        'query_labels_used_only_host_side': True,
                        'archive_root': str(RLM_SUMMARY_PAIR_ARCHIVE),
                        'remote_run_root': plan.get('remote_output'),
                        'matched_settings': plan.get('matched_settings'),
                        'shared_task_slots': plan.get('shared_task_slots', plan.get('global_task_slots')),
                        'shared_server_startup': plan.get('shared_server_startup', plan.get('shared_startup')),
                        'runtime_plan_path': str(runtime_plan_path)}
    result.setdefault('provenance', 'PUBLIC TRAINING · matched RLM compaction-policy pair; training solutions remain host-side.')
    # Configuration is authoritative in the dispatched plan, even while the
    # asynchronous observer still has a snapshot from the superseded queue.
    result.update({
        'shared_task_slots': plan.get('shared_task_slots', plan.get('global_task_slots')),
        'shared_server_startup': plan.get('shared_server_startup', plan.get('shared_startup')),
        'runtime_plan_path': str(runtime_plan_path),
    })
    return result


def _crossmodel_plan():
    """Read the explicit cross-model plan without inferring a run directory."""
    control = PSEUDOCODE_CROSSMODEL_CONTROL
    plan_path = None
    plan = None
    for candidate in (control / 'bundle/PLAN.json', control / 'PLAN.json',
                      PSEUDOCODE_CROSSMODEL_PLAN):
        value = read(candidate)
        if isinstance(value, dict) and value:
            plan, plan_path = value, candidate
            break
    return control, plan or {}, plan_path


def _crossmodel_declared_path(plan, control, key, default=None):
    """Resolve an explicitly declared stage path; never scan sibling archives."""
    dashboard = plan.get('dashboard') if isinstance(plan.get('dashboard'), dict) else {}
    paths = dashboard.get('paths') if isinstance(dashboard.get('paths'), dict) else {}
    paths = {**(plan.get('paths') if isinstance(plan.get('paths'), dict) else {}), **paths}
    value = paths.get(key)
    if value is None:
        value = default
    if value is None:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = control / path
    # A future dispatch must not silently route through a symlinked directory.
    if _early_path_has_symlink(path):
        return None
    return path


def _crossmodel_panel(control, plan):
    panel = plan.get('panel') if isinstance(plan.get('panel'), dict) else {}
    candidates = []
    for value in (
        control / 'bundle/challenges.json',
        control / 'challenges.json',
        control / 'bundle' / str(plan.get('challenges')) if plan.get('challenges') else None,
        plan.get('challenges'),
        panel.get('path'),
    ):
        if value is None:
            continue
        path = Path(value)
        if not path.is_absolute():
            path = ROOT / path
        if path.is_file() and not _early_path_has_symlink(path):
            candidates.append(path)
    for path in candidates:
        challenges = read(path)
        if isinstance(challenges, dict) and challenges:
            return challenges, path
    task_ids = panel.get('task_ids') if isinstance(panel.get('task_ids'), list) else plan.get('task_ids')
    return {}, Path(candidates[0] if candidates else control / 'bundle/challenges.json')


def _crossmodel_json(path):
    if path is None or not path.is_file() or _early_path_has_symlink(path):
        return None
    return read(path)


def _crossmodel_output_root(root):
    """Return a queue stage's launcher-output directory when nested.

    The queue keeps lifecycle STATUS/CLOCK files at ``<stage>/`` and invokes
    the teacher/coder launcher with ``--output <stage>/output``.  A few native
    smoke receipts used the stage directory directly, so accept that explicit
    shape as well without walking any sibling archives.
    """
    if root is None:
        return None
    nested = root / 'output'
    if nested.is_dir() and any((nested / name).is_file() for name in ('records.json', 'submission.json')):
        return nested
    return root


def _crossmodel_records(root, *, teacher=False):
    """Normalize one stage's durable records to one record per task."""
    if root is None:
        return {}
    output_root = _crossmodel_output_root(root)
    payload = None
    for name in ('records.json', 'panel_result.json' if teacher else 'ARM_RECEIPT.json'):
        value = _crossmodel_json(output_root / name if output_root is not None else None)
        if not isinstance(value, dict) and output_root is not root:
            value = _crossmodel_json(root / name)
        if isinstance(value, dict):
            payload = value
            if name == 'records.json':
                break
    raw_records = []
    if isinstance(payload, dict):
        for key in ('records', 'tasks'):
            value = payload.get(key)
            if isinstance(value, list):
                raw_records.extend(value)
            elif isinstance(value, dict):
                for task_id, record in value.items():
                    if isinstance(record, dict):
                        item = dict(record)
                        item.setdefault('task_id', task_id)
                        raw_records.append(item)
        if not raw_records and payload.get('task_id'):
            raw_records.append(payload)
    by_task = {}
    for record in raw_records:
        if not isinstance(record, dict) or not isinstance(record.get('task_id'), str):
            continue
        task_id = record['task_id']
        # Teacher panel records wrap the actual task result.  Keep the outer
        # provenance while projecting fields from the result for the table.
        inner = record.get('result') if isinstance(record.get('result'), dict) else record
        merged = {**record, **inner, 'task_id': task_id}
        current = by_task.get(task_id)
        if current is None:
            by_task[task_id] = merged
            continue
        current_done = str(current.get('status') or '').lower() in {'complete', 'completed', 'finished', 'success'}
        new_done = str(merged.get('status') or '').lower() in {'complete', 'completed', 'finished', 'success'}
        if new_done and not current_done:
            by_task[task_id] = merged
        elif new_done == current_done and (merged.get('finished_unix') or 0) >= (current.get('finished_unix') or 0):
            by_task[task_id] = merged
    return by_task


def _crossmodel_usage(record):
    """Read measured provider usage from a single task record."""
    if not isinstance(record, dict):
        return {'prompt': 0, 'completion': 0, 'total': 0, 'available': False,
                'incomplete': False}
    usage = record.get('usage') or record.get('tokens')
    token_record = record.get('token_record')
    if not isinstance(usage, dict) and isinstance(token_record, dict):
        usage = token_record.get('root_model_usage') or token_record.get('usage')
    if not isinstance(usage, dict) and isinstance(record.get('model_result'), dict):
        usage = record['model_result'].get('usage')
    usage = usage if isinstance(usage, dict) else {}
    if not usage and isinstance(record.get('stages'), list):
        aggregate = {'prompt': 0, 'completion': 0, 'total': 0}
        for stage in record['stages']:
            if not isinstance(stage, dict):
                continue
            stage_usage = stage.get('usage')
            if not isinstance(stage_usage, dict) and isinstance(stage.get('model_result'), dict):
                stage_usage = stage['model_result'].get('usage')
            if not isinstance(stage_usage, dict):
                continue
            prompt_value = _early_number(stage_usage.get('prompt', stage_usage.get('prompt_tokens', stage_usage.get('input_tokens'))))
            completion_value = _early_number(stage_usage.get('completion', stage_usage.get('completion_tokens', stage_usage.get('output_tokens'))))
            total_value = _early_number(stage_usage.get('total', stage_usage.get('total_tokens'))) or prompt_value + completion_value
            aggregate['prompt'] += prompt_value
            aggregate['completion'] += completion_value
            aggregate['total'] += total_value
        usage = aggregate if any(aggregate.values()) else {}
    prompt = _early_number(usage.get('prompt', usage.get('prompt_tokens', usage.get('input_tokens'))))
    completion = _early_number(usage.get('completion', usage.get('completion_tokens', usage.get('output_tokens'))))
    total = _early_number(usage.get('total', usage.get('total_tokens'))) or prompt + completion
    accounting = record.get('usage_accounting')
    if not isinstance(accounting, dict) and isinstance(record.get('model_result'), dict):
        accounting = record['model_result'].get('usage_accounting')
    incomplete = isinstance(accounting, dict) and (
        (accounting.get('scope') is not None and accounting.get('scope') != 'full_generation') or
        accounting.get('interrupted_generation_tokens_included') is False
    )
    for stage in (record.get('stages') or []):
        if not isinstance(stage, dict):
            continue
        stage_accounting = stage.get('usage_accounting')
        if not isinstance(stage_accounting, dict) and isinstance(stage.get('model_result'), dict):
            stage_accounting = stage['model_result'].get('usage_accounting')
        if isinstance(stage_accounting, dict) and (
            (stage_accounting.get('scope') is not None and stage_accounting.get('scope') != 'full_generation')
            or stage_accounting.get('interrupted_generation_tokens_included') is False
        ):
            incomplete = True
    return {'prompt': prompt, 'completion': completion, 'total': total,
            'available': bool(prompt or completion or total), 'incomplete': incomplete}


def _crossmodel_stage_snapshot(name, root, task_ids, query_counts, *, teacher=False,
                               stage_payload=None):
    """Project a teacher or coder stage using only its own declared artifacts."""
    stage_key = name
    stage_payload = stage_payload if isinstance(stage_payload, dict) else {}
    records = _crossmodel_records(root, teacher=teacher)
    state = None
    output_root = _crossmodel_output_root(root)
    if root:
        # Queue stages publish STATUS.json beside the model-facing output;
        # teacher/coder launchers publish their richer panel/arm receipts
        # inside that output.  Prefer the queue status for lifecycle display,
        # then retain launcher fields for task/score details.
        for filename in ('STATUS.json', 'panel_state.json', 'ARM_RECEIPT.json', 'LIVE_STATUS.json'):
            value = _crossmodel_json(root / filename)
            if isinstance(value, dict):
                state = value
                break
    result = None
    if root:
        for filename in ('RESULT.json', 'panel_result.json', 'ARM_RECEIPT.json'):
            value = _crossmodel_json(root / filename)
            if not isinstance(value, dict) and output_root is not root:
                value = _crossmodel_json(output_root / name)
            if isinstance(value, dict):
                result = value
                break
    dispatch = _crossmodel_json(root / 'DISPATCH.json') if root else None
    clock = _crossmodel_json(root / 'CLOCK.json') if root else None
    explicit_status = stage_payload.get('status') or (result or {}).get('status') or (state or {}).get('status')
    status = str(explicit_status or '').lower()
    if status in {'started', 'active', 'dispatched', 'public_starting'}:
        status = 'running'
    elif status in {'completed', 'finished', 'success'}:
        status = 'complete'
    elif status in {'error'}:
        status = 'failed'
    if status == 'terminal':
        if isinstance(clock, dict) and clock.get('error'):
            status = 'failed'
        elif isinstance(clock, dict) and clock.get('completed_unix') is not None:
            status = 'complete'
        else:
            status = 'unfinished'
    if status not in {'prepared', 'queued', 'running', 'complete', 'failed', 'unknown'}:
        status = 'running' if records else ('queued' if dispatch else 'prepared')
    expected = len(task_ids)
    rows = []
    total_tokens = {'prompt': 0, 'completion': 0, 'total': 0}
    tokens_available = False
    tokens_incomplete = False
    complete = 0
    training_passes = 0
    top1 = 0.0
    top2 = 0.0
    stage_rows = stage_payload.get('rows') if isinstance(stage_payload.get('rows'), list) else []
    live_by_task = {row.get('task_id'): row for row in stage_rows
                    if isinstance(row, dict) and isinstance(row.get('task_id'), str)}
    for task_id in task_ids:
        record = records.get(task_id) or {}
        live = live_by_task.get(task_id) or {}
        record_status = str(live.get('status') or record.get('status') or '').lower()
        # Native coder records are terminal task receipts but intentionally do
        # not carry a top-level ``status`` field.  Treat a present coder
        # record as completed; training_ok may still be false and must remain
        # visible as a failed training verifier result.
        done = (record_status in {'complete', 'completed', 'finished', 'success'}
                or bool(live.get('complete')) or (not teacher and bool(record)))
        if done:
            complete += 1
        training_ok = live.get('training_ok', live.get('training_pass'))
        if training_ok is None:
            training_ok = record.get('training_ok_final', record.get('training_ok'))
        if training_ok is True:
            training_passes += 1
        usage = live.get('tokens') if isinstance(live.get('tokens'), dict) else _crossmodel_usage(record)
        if not isinstance(usage, dict):
            usage = _crossmodel_usage(record)
        for key in ('prompt', 'completion', 'total'):
            total_tokens[key] += _early_number(usage.get(key))
        tokens_available = tokens_available or bool(usage.get('available', usage.get('total')))
        tokens_incomplete = tokens_incomplete or bool(live.get('token_usage_incomplete', usage.get('incomplete')))
        task_top1 = live.get('training_top1_points', live.get('top1'))
        task_top2 = live.get('training_top2_points', live.get('top2'))
        if teacher:
            task_top1 = task_top2 = None
        if isinstance(task_top1, (int, float)) and done:
            top1 += float(task_top1)
        if isinstance(task_top2, (int, float)) and done:
            top2 += float(task_top2)
        artifact = record.get('teacher_artifact') if teacher else None
        artifact_valid = (live.get('teacher_artifact_valid') if teacher else None)
        if artifact_valid is None and isinstance(artifact, dict):
            artifact_valid = artifact.get('validated') is True
        if status in {'running', 'complete'} and not done:
            row_status = 'running' if (record or live) else 'queued'
        elif done:
            row_status = 'complete'
        else:
            row_status = status if status in {'failed', 'unknown'} else 'queued'
        rows.append({
            'task_id': task_id,
            'status': row_status,
            'query_count': query_counts.get(task_id, 0),
            'completed_queries': live.get('completed_queries', query_counts.get(task_id, 0) if done else 0),
            'training_ok': training_ok,
            'training_artifact_valid': artifact_valid,
            'teacher_artifact_path': artifact.get('path') if isinstance(artifact, dict) else None,
            'teacher_artifact_sha256': artifact.get('sha256') if isinstance(artifact, dict) else None,
            'training_top1_points': None if teacher else task_top1,
            'training_top2_points': None if teacher else task_top2,
            'top1': None if teacher else task_top1,
            'top2': None if teacher else task_top2,
            'tokens': {key: _early_number(usage.get(key)) for key in ('prompt', 'completion', 'total')},
            'tokens_available': bool(usage.get('available', usage.get('total'))),
            'token_usage_incomplete': bool(live.get('token_usage_incomplete', usage.get('incomplete'))),
            'seconds': live.get('seconds', record.get('seconds', record.get('elapsed_seconds'))),
            'error': live.get('error', record.get('error')),
        })
    state_status = stage_payload.get('status') or status
    stage_name = 'teacher27' if teacher else name
    return {
        'name': stage_name,
        'label': ('27B RLM pseudocode teacher' if teacher else
                  '27B OpenCode coder' if stage_key == 'coder27' else '9B OpenCode coder'),
        'model': stage_payload.get('model'),
        'status': state_status,
        'complete': complete,
        'completed_tasks': complete,
        'task_count': expected,
        'training_passes': training_passes,
        'training_top1_points': top1 if not teacher and complete else None,
        'training_top2_points': top2 if not teacher and complete else None,
        'completed_training_top1_points': top1 if not teacher else 0.0,
        'completed_training_top2_points': top2 if not teacher else 0.0,
        'tokens': {**total_tokens, 'available': tokens_available,
                   'incomplete': tokens_incomplete},
        'tokens_per_completed_task': (total_tokens['total'] / complete
                                      if tokens_available and complete else None),
        'rows': rows,
        'teacher_artifacts_valid': sum(row.get('training_artifact_valid') is True for row in rows) if teacher else None,
        'teacher_artifacts_checked': sum(row.get('training_artifact_valid') is not None for row in rows) if teacher else None,
        'dispatch': dispatch,
        'result': result,
        'state': state,
        'clock': clock,
    }


def pseudocode_crossmodel_snapshot():
    """Project the prepared/active 27B-teacher to 27B/9B-coder training run.

    This is deliberately a read-only, explicit-path projection.  A prepared
    plan is shown as ``prepared``; it does not become queued until a real
    dispatch or live-status receipt exists.  Teacher artifact validity and
    coder host-side training scores remain separate fields.
    """
    control, plan, plan_path = _crossmodel_plan()
    if not plan:
        return _apply_queue_retirement(
            {'schema_version': 'opencode-rlm-pseudocode-crossmodel-training15-dashboard-v1',
             'run': 'pseudocodecrossmodel', 'run_id': PSEUDOCODE_CROSSMODEL_CONTROL_NAME,
             'status': 'unavailable', 'scope': 'PUBLIC TRAINING', 'opt_in': False,
             'reason': 'crossmodel plan is not available'},
            control, PSEUDOCODE_CROSSMODEL_CONTROL_NAME,
        )
    challenges, challenge_path = _crossmodel_panel(control, plan)
    panel = plan.get('panel') if isinstance(plan.get('panel'), dict) else {}
    task_ids = [str(item) for item in (panel.get('task_ids') or plan.get('task_ids') or list(challenges))]
    if not task_ids and challenges:
        task_ids = list(challenges)
    query_counts = {task_id: len((challenges.get(task_id) or {}).get('test') or [])
                    for task_id in task_ids}
    expected_queries = sum(query_counts.values())
    live = read(control / 'LIVE_STATUS.json') or {}
    if not isinstance(live, dict):
        live = {}
    dashboard = plan.get('dashboard') if isinstance(plan.get('dashboard'), dict) else {}
    live_dashboard = live.get('dashboard') if isinstance(live.get('dashboard'), dict) else {}
    plan_roots = dashboard.get('stage_roots') if isinstance(dashboard.get('stage_roots'), dict) else {}
    live_roots = live_dashboard.get('stage_roots') if isinstance(live_dashboard.get('stage_roots'), dict) else {}
    roots = {**live_roots, **plan_roots}
    # The queue controller uses its frozen names (teacher/coder27b/coder9b),
    # while the dashboard uses compact display names (teacher27/coder27/coder9).
    # Accept both only when they are explicitly present in the plan.  This
    # prevents a sibling archive or a stale old arm from being guessed into a
    # live panel.
    stage_aliases = {
        'teacher27': ('teacher27', 'teacher'),
        'coder27': ('coder27', 'coder27b'),
        'coder9': ('coder9', 'coder9b'),
    }
    plan_output = plan.get('output') or plan.get('remote_output')
    def stage_root(name, default):
        value = None
        for alias in stage_aliases.get(name, (name,)):
            if alias in roots:
                value = roots.get(alias)
                break
        if value is None and isinstance(plan_output, str):
            # A local observer may copy the queue's output tree directly under
            # the explicit control directory.  Do not use this fallback for a
            # remote-only /workspace path: the dashboard cannot read it.
            candidate = Path(plan_output)
            if not candidate.is_absolute() or str(candidate).startswith(str(control)):
                queue_aliases = stage_aliases.get(name, (default,))
                value = candidate / queue_aliases[0]
        if value is None:
            # The observer's explicit archive is the only local fallback. It
            # mirrors the queue stage names and is never discovered by walking
            # unrelated run directories.
            queue_aliases = stage_aliases.get(name, (default,))
            archive_candidate = PSEUDOCODE_CROSSMODEL_ARCHIVE / queue_aliases[0]
            if archive_candidate.exists():
                value = archive_candidate
        if isinstance(value, dict):
            value = value.get('root') or value.get('path')
        if value is None:
            value = default
        path = Path(value)
        if not path.is_absolute():
            path = control / path
        return path if not _early_path_has_symlink(path) else None
    teacher_root = stage_root('teacher27', 'teacher')
    coder27_root = stage_root('coder27', 'coder27')
    coder9_root = stage_root('coder9', 'coder9')
    if isinstance(live.get('stages'), dict):
        live_stages = live.get('stages')
    elif isinstance(live.get('stages'), list):
        live_stages = {
            item.get('name'): item for item in live.get('stages')
            if isinstance(item, dict) and isinstance(item.get('name'), str)
        }
    else:
        live_stages = {}
    def live_stage(name):
        for alias in stage_aliases.get(name, (name,)):
            if alias in live_stages:
                return live_stages.get(alias)
        return None
    teacher = _crossmodel_stage_snapshot('teacher27', teacher_root, task_ids, query_counts,
                                         teacher=True, stage_payload=live_stage('teacher27'))
    coder27 = _crossmodel_stage_snapshot('coder27', coder27_root, task_ids, query_counts,
                                         stage_payload=live_stage('coder27'))
    coder9 = _crossmodel_stage_snapshot('coder9', coder9_root, task_ids, query_counts,
                                         stage_payload=live_stage('coder9'))
    stages = [teacher, coder27, coder9]
    explicit_status = str(live.get('status') or '').lower()
    if explicit_status in {'started', 'active', 'dispatched'}:
        explicit_status = 'running'
    if explicit_status in {'completed', 'finished', 'success'}:
        explicit_status = 'complete'
    if explicit_status not in {'prepared', 'queued', 'running', 'complete', 'failed', 'unknown'}:
        statuses = [stage.get('status') for stage in stages]
        if any(status == 'failed' for status in statuses):
            explicit_status = 'failed'
        elif all(status == 'complete' for status in statuses):
            explicit_status = 'complete'
        elif any(status == 'running' for status in statuses):
            explicit_status = 'running'
        elif any(status == 'queued' for status in statuses):
            explicit_status = 'queued'
        else:
            explicit_status = 'prepared'
    current_stage = live.get('current_stage')
    if isinstance(current_stage, str):
        current_stage = {
            'teacher': 'teacher27', 'coder27b': 'coder27', 'coder9b': 'coder9',
        }.get(current_stage, current_stage)
    if not isinstance(current_stage, str) or current_stage not in {'teacher27', 'coder27', 'coder9'}:
        current_stage = next((stage['name'] for stage in stages if stage.get('status') == 'running'), None)
    rows = []
    for stage in stages:
        for row in stage.get('rows') or []:
            rows.append({**row, 'stage': stage['name'], 'stage_label': stage['label'],
                         'arm': stage['name'],
                         'score_source': 'host_training_solutions' if stage['name'] != 'teacher27' else 'not_applicable'})
    plan_models = plan.get('models') if isinstance(plan.get('models'), dict) else {}
    teacher_model = plan_models.get('teacher') if isinstance(plan_models.get('teacher'), dict) else {}
    coder27_model = plan_models.get('coder_27b') if isinstance(plan_models.get('coder_27b'), dict) else {}
    coder9_model = plan_models.get('coder_9b') if isinstance(plan_models.get('coder_9b'), dict) else {}
    source = {
        'kind': 'arc2_public_training',
        'panel_source': panel.get('source_challenges') or 'frozen public training15 panel',
        'challenge_path': str(challenge_path),
        'challenge_sha256': panel.get('sha256') or plan.get('challenge_sha256'),
        'task_count': len(task_ids), 'query_count': expected_queries,
        'task_ids': task_ids,
        'query_labels_used_only_host_side': True,
        'query_outputs_on_remote': False,
        'solutions_in_generation_bundle': False,
        'remote_run_root': (
            str(plan.get('remote_output') or plan.get('remote_run_root'))
            if plan.get('remote_output') or plan.get('remote_run_root')
            else '/lambda/nfs/east-3/arc2026-drm/runs/' + PSEUDOCODE_CROSSMODEL_CONTROL_NAME
        ),
        'archive_root': str(PSEUDOCODE_CROSSMODEL_ARCHIVE),
        'plan_path': str(plan_path) if plan_path else None,
        'teacher_model': teacher_model,
        'coder_27b_model': coder27_model,
        'coder_9b_model': coder9_model,
    }
    handoff = teacher.get('result', {}).get('handoff') if isinstance(teacher.get('result'), dict) else None
    return _apply_queue_retirement({
        'schema_version': 'opencode-rlm-pseudocode-crossmodel-training15-dashboard-v1',
        'generated_utc': datetime.utcnow().isoformat() + 'Z',
        'run': 'pseudocodecrossmodel', 'run_id': PSEUDOCODE_CROSSMODEL_CONTROL_NAME,
        'title': 'PUBLIC TRAINING · 27B RLM pseudocode teacher → 27B/9B coders · 15 tasks',
        'scope': 'PUBLIC TRAINING', 'training_only': True,
        'status': explicit_status,
        'state': {'name': explicit_status, 'active': explicit_status in {'queued', 'running'},
                  'final': explicit_status in {'complete', 'failed'}},
        'model': teacher_model.get('family') or teacher_model.get('model_id'),
        'variant': 'Shared 27B RLM pseudocode handoff; matched 27B and 9B code arms',
        'concurrency': plan.get('policy', {}).get('concurrency', plan.get('concurrency', 15)),
        'expected_tasks': len(task_ids), 'expected_queries': expected_queries,
        'completed_tasks': {stage['name']: stage['completed_tasks'] for stage in stages},
        'complete': {stage['name']: stage['completed_tasks'] for stage in stages},
        'current_stage': current_stage,
        'current_stage_progress': next((stage for stage in stages if stage['name'] == current_stage), None),
        'stages': stages,
        'arms': [coder27, coder9],
        'rows': rows,
        'teacher_handoff': handoff,
        'teacher_artifact_validity': {
            'checked': teacher.get('teacher_artifacts_checked'),
            'valid': teacher.get('teacher_artifacts_valid'),
            'official_score_status': 'not_applicable',
        },
        'training_top1_points': {stage['name']: stage.get('training_top1_points') for stage in stages},
        'training_top2_points': {stage['name']: stage.get('training_top2_points') for stage in stages},
        'official_top1_points': None, 'official_top2_points': None,
        'source': source,
        'provenance': ('PUBLIC TRAINING · fixed ARC2 training15 panel. One 27B RLM teacher '
                       'freezes pseudocode before the matched 27B and 9B coder arms. '
                       'Teacher artifact validity is not a solve score; coder scores are '
                       'host-side training equivalents only. Query labels and outputs stay '
                       'off all model requests.'),
        'query_labels_deployed': False, 'query_outputs_available': False,
        'leaderboard_eligible': False, 'exploratory': True,
        'promotion_status': 'not_promoted',
        'policy': plan.get('policy') if isinstance(plan.get('policy'), dict) else {},
        'dispatch': live.get('dispatch'), 'warning': live.get('warning'),
    }, control, PSEUDOCODE_CROSSMODEL_CONTROL_NAME)


def _public_crossmodel_dispatch(control, plan_path, challenge_path, plan,
                                *, expected_run_id=PSEUDOCODE_CROSSMODEL_PUBLIC_CONTROL_NAME):
    """Return receipt presence/validity without turning a plan into a queue."""
    receipt = read(Path(control) / 'DISPATCH_RECEIPT.json')
    if not isinstance(receipt, dict):
        return {}, False, False, 'No matching dispatch receipt exists.'
    try:
        plan_sha = hashlib.sha256(Path(plan_path).read_bytes()).hexdigest()
        challenge_sha = hashlib.sha256(Path(challenge_path).read_bytes()).hexdigest()
    except OSError:
        return receipt, False, True, 'Plan or challenge file is unreadable.'
    expected_output = plan.get('remote_output') or plan.get('output')
    receipt_output = receipt.get('remote_run_root') or receipt.get('remote_output')
    try:
        pid = int(receipt.get('controller_pid') or receipt.get('pid') or 0)
    except (TypeError, ValueError):
        pid = 0
    valid = bool(
        str(receipt.get('run_id') or '') == str(expected_run_id)
        and str(receipt.get('plan_sha256') or '') == plan_sha
        and str(receipt.get('challenge_sha256') or '') == challenge_sha
        and pid > 0
        and (receipt_output is None or expected_output is None or
             str(receipt_output) == str(expected_output))
    )
    reason = 'Matching dispatch receipt verified.' if valid else 'Dispatch receipt is present but does not bind the frozen run.'
    return receipt, valid, True, reason


def pseudocode_crossmodel_public_snapshot():
    """Project the corrected public teacher/coder queue for the dashboard.

    This adapter never infers queue state from a prepared plan.  A matching
    receipt is required for ``queued``; the host observer's immutable
    ``LIVE_STATUS.json`` is accepted only after its run id and schema match.
    Query labels are used only by the host-side observer and never projected
    into remote lifecycle data.
    """
    control = PSEUDOCODE_CROSSMODEL_PUBLIC_CONTROL
    plan_path = control / 'bundle/PLAN.json'
    challenge_path = control / 'bundle/challenges.json'
    plan = read(plan_path)
    base = {
        'schema_version': 'opencode-rlm-pseudocode-public-checkpoint-observer-v1',
        'run': 'pseudocodecrossmodelpublic',
        'run_id': PSEUDOCODE_CROSSMODEL_PUBLIC_CONTROL_NAME,
        'title': 'PUBLIC EVALUATION · pseudocode teacher → 27B/9B coders · random15',
        'scope': 'PUBLIC EVALUATION', 'training_only': False,
        'leaderboard_eligible': False, 'promotion_status': 'not_promoted',
        'query_labels_deployed': False, 'query_outputs_available': False,
        'final_score_allowed': False,
    }
    if not isinstance(plan, dict) or not plan_path.is_file() or not challenge_path.is_file():
        return {**base, 'status': 'unavailable',
                'state': {'name': 'unavailable', 'active': False, 'final': False},
                'reason': 'Corrected public crossmodel plan or frozen challenge panel is unavailable.'}
    try:
        import observe_opencode_rlm_pseudocode_crossmodel_public_random15 as observer
        bound_plan, challenges, task_ids, binding = observer.validate_public_binding(
            plan_path, challenge_path, run_id=PSEUDOCODE_CROSSMODEL_PUBLIC_CONTROL_NAME,
        )
    except Exception as exc:
        return {**base, 'status': 'unavailable',
                'state': {'name': 'unavailable', 'active': False, 'final': False},
                'reason': f'Frozen public binding is invalid: {type(exc).__name__}: {exc}'}
    receipt, receipt_valid, receipt_present, receipt_reason = _public_crossmodel_dispatch(
        control, plan_path, challenge_path, bound_plan,
    )
    live = read(control / 'LIVE_STATUS.json')
    # A stale training crossmodel snapshot used to be accepted here because
    # this check compared against the older control name.  Require the public
    # observer schema and its exact frozen challenge binding before projecting
    # any live rows or scores.  An invalid receipt must also suppress a stale
    # LIVE_STATUS file entirely; the prepared fallback is intentionally score
    # empty.
    live_source = live.get('source') if isinstance(live, dict) else None
    if not (
        receipt_valid
        and isinstance(live, dict)
        and live.get('run_id') == PSEUDOCODE_CROSSMODEL_PUBLIC_CONTROL_NAME
        and live.get('schema_version') == getattr(observer, 'SCHEMA', None)
        and isinstance(live_source, dict)
        and str(live_source.get('challenge_sha256') or '') == str(binding['challenge_sha256'])
    ):
        live = {}
    if receipt_valid:
        status = str(live.get('status') or 'queued').lower()
        if status not in {'queued', 'running', 'complete', 'terminal_incomplete', 'failed'}:
            status = 'queued'
    else:
        status = 'prepared'
    source = {
        'kind': 'arc2_public_evaluation',
        'panel': (bound_plan.get('panel_selection') or {}).get('panel', 'random15'),
        'task_count': len(task_ids), 'query_count': binding['query_count'],
        'task_ids': task_ids, 'challenge_sha256': binding['challenge_sha256'],
        'query_labels_used_only_host_side': True, 'query_outputs_on_remote': False,
        'solutions_in_generation_bundle': False,
        'known_training_collection_overlap_ids': (bound_plan.get('panel_selection') or {}).get('known_training_collection_overlap_ids', []),
        'archive_root': str((live.get('source') or {}).get('archive_root') or PSEUDOCODE_CROSSMODEL_PUBLIC_ARCHIVE),
        'remote_run_root': bound_plan.get('remote_output') or bound_plan.get('output'),
        'plan_path': str(plan_path), 'observer_contract': str(control / 'bundle/OBSERVER_CONTRACT.json'),
    }
    fallback_rows = []
    for stage_name in ('teacher27', 'coder27', 'coder9'):
        label = {'teacher27': '27B RLM pseudocode teacher',
                 'coder27': '27B OpenCode pseudocode coder',
                 'coder9': '9B OpenCode pseudocode coder'}[stage_name]
        fallback_rows.append({
            'name': stage_name, 'label': label, 'status': status if status != 'prepared' else 'prepared',
            'complete': 0, 'completed_tasks': 0, 'observed_records_tasks': 0,
            'task_count': len(task_ids), 'scoreable_tasks': 0,
            'official_equivalent_top1_points': None, 'official_equivalent_top2_points': None,
            'official_top1_points': None, 'official_top2_points': None,
            'score_status': 'not_applicable' if stage_name == 'teacher27' else 'unavailable',
            'tokens': {'prompt': 0, 'completion': 0, 'total': 0, 'available': False, 'incomplete': True},
            'tokens_per_observed_task': None, 'rows': [
                {'task_id': task_id, 'status': status if status != 'prepared' else 'prepared',
                 'query_count': len((challenges.get(task_id) or {}).get('test') or []),
                 'completed_queries': 0, 'score_status': 'not_applicable' if stage_name == 'teacher27' else 'pending',
                 'official_equivalent_top1_points': None, 'official_equivalent_top2_points': None,
                 'tokens': {'prompt': 0, 'completion': 0, 'total': 0}, 'tokens_available': False,
                 'token_usage_incomplete': True}
                for task_id in task_ids
            ],
            'teacher_artifacts_valid': None, 'teacher_artifacts_checked': None,
            'clock': {}, 'timing_basis': 'not observed yet',
        })
    if live:
        # The dedicated observer owns the detailed task rows and score fields;
        # accept only its exact schema/run identity and retain source metadata
        # from the validated local plan above.
        # Start with the validated base metadata, then preserve the observer's
        # score/timing fields.  In particular, do not overwrite a valid final
        # ``final_score_allowed`` value with the prepared default False.
        result = {**base, **live}
        for key in ('schema_version', 'run', 'run_id', 'title', 'scope',
                    'training_only', 'leaderboard_eligible', 'promotion_status',
                    'query_labels_deployed', 'query_outputs_available'):
            result[key] = base[key]
        result['status'] = status
        result['state'] = {'name': status, 'active': status in {'queued', 'running'},
                           'final': status in {'complete', 'terminal_incomplete'}}
        result['dispatch_receipt_present'] = receipt_present
        result['dispatch_receipt_valid'] = receipt_valid
        result['dispatch_receipt_reason'] = receipt_reason
        result['source'] = {**source, **(live.get('source') if isinstance(live.get('source'), dict) else {})}
        result['source']['challenge_sha256'] = binding['challenge_sha256']
        result['expected_tasks'] = len(task_ids)
        result['expected_queries'] = binding['query_count']
        result['scope'] = 'PUBLIC EVALUATION'
        result['training_only'] = False
        result['title'] = base['title']
        result['provenance'] = ('PUBLIC EVALUATION fixed random15 (15 tasks / 23 queries). '
                                'A 27B teacher freezes pseudocode before matched 27B and 9B coder arms. '
                                'Coder scores are host-only official-equivalent diagnostics; final claims require '
                                'both coherent coder checkpoints and root terminal success.')
        return result
    return {
        **base, 'status': status,
        'state': {'name': status, 'active': status in {'queued', 'running'},
                  'final': status in {'complete', 'terminal_incomplete'}},
        'dispatch_receipt_present': receipt_present, 'dispatch_receipt_valid': receipt_valid,
        'dispatch_receipt_reason': receipt_reason, 'receipt': receipt if receipt_valid else None,
        'current_stage': None, 'current_stage_progress': None,
        'expected_tasks': len(task_ids), 'expected_queries': binding['query_count'],
        'completed_tasks': {stage['name']: 0 for stage in fallback_rows},
        'stages': fallback_rows, 'arms': fallback_rows[1:],
        'rows': [{**row, 'stage': stage['name'], 'stage_label': stage['label'],
                  'score_source': 'host_public_solutions' if stage['name'] != 'teacher27' else 'not_applicable'}
                 for stage in fallback_rows for row in stage['rows']],
        'official_top1_points': None, 'official_top2_points': None,
        'source': source,
        'provenance': ('PUBLIC EVALUATION fixed random15 (15 tasks / 23 queries). '
                       'Prepared plans remain inert until a matching dispatch receipt exists; '
                       'query labels stay host-side only.'),
        'timing': {'pipeline_start_unix': None, 'pipeline_elapsed_seconds': None,
                   'pipeline_time_basis': 'unavailable before a dispatched source clock',
                   'coder_only_time_basis': 'unavailable before a dispatched source clock',
                   'stage_timings': {}, 'stage_comparison_eligible': True},
    }


def _single_call_teacher_control_root():
    """Resolve the operator control, falling back to immutable preparation.

    The fallback is useful for showing a prepared card before the controller
    is staged.  It is never treated as a dispatch control merely because its
    preparation receipt exists.
    """
    control = Path(SINGLE_CALL_TEACHER_CODERS_CONTROL)
    if control.exists():
        return control
    return Path(SINGLE_CALL_TEACHER_CODERS_PREPARATION)


def single_call_teacher_coders_public_snapshot():
    """Project the prepared or dispatched single-call-teacher public run.

    This uses the same public observer contract as the ordinary cross-model
    run, but binds the v2 run id and teacher mode explicitly.  A preparation
    directory, PREPARATION_RECEIPT, or remote bundle never promotes the card
    beyond ``prepared``; only a matching DISPATCH_RECEIPT can do that.
    """
    run_id = SINGLE_CALL_TEACHER_CODERS_RUN_ID
    control = _single_call_teacher_control_root()
    plan_path = control / 'bundle/PLAN.json'
    challenge_path = control / 'bundle/challenges.json'
    base = {
        'schema_version': 'opencode-rlm-single-call-teacher-public-dashboard-v1',
        'run': 'singlecallteachercoders',
        'run_id': run_id,
        'title': 'PUBLIC EVALUATION · single-call 27B pseudocode teacher → coders · random15',
        'scope': 'PUBLIC EVALUATION', 'training_only': False,
        'leaderboard_eligible': False, 'promotion_status': 'not_promoted',
        'query_labels_deployed': False, 'query_outputs_available': False,
        'final_score_allowed': False,
    }
    if not plan_path.is_file() or not challenge_path.is_file():
        return {**base, 'status': 'unavailable',
                'state': {'name': 'unavailable', 'active': False, 'final': False},
                'prepared': False,
                'reason': 'Single-call teacher bundle is not staged.'}
    try:
        import observe_opencode_rlm_pseudocode_crossmodel_public_random15 as observer
        plan, challenges, task_ids, binding = observer.validate_public_binding(
            plan_path, challenge_path, run_id=run_id,
        )
        if plan.get('teacher_mode') != 'single_call':
            raise ValueError('plan teacher_mode is not single_call')
        if tuple(plan.get('stage_order') or ()) != ('teacher27', 'coder27', 'coder9'):
            raise ValueError('plan stage_order is not teacher27,coder27,coder9')
    except Exception as exc:
        return {**base, 'status': 'unavailable',
                'state': {'name': 'unavailable', 'active': False, 'final': False},
                'prepared': False,
                'reason': f'Frozen single-call binding is invalid: {type(exc).__name__}: {exc}'}

    receipt, receipt_valid, receipt_present, receipt_reason = _public_crossmodel_dispatch(
        control, plan_path, challenge_path, plan, expected_run_id=run_id,
    )
    live = read(control / 'LIVE_STATUS.json')
    if not isinstance(live, dict):
        live = {}
    # The observer's live file is accepted only when it is explicitly the
    # single-call run and carries the v1 public observer schema plus challenge
    # binding.  This prevents a stale training snapshot from becoming the new
    # card after a control directory is reused.
    live_source = live.get('source') if isinstance(live.get('source'), dict) else {}
    live_valid = bool(
        receipt_valid
        and live.get('run_id') == run_id
        and live.get('schema_version') == getattr(observer, 'SCHEMA', None)
        and str(live_source.get('challenge_sha256') or '') == str(binding['challenge_sha256'])
    )
    if not live_valid:
        live = {}
    if not receipt_valid:
        status = 'prepared'
    else:
        status = str(live.get('status') or 'queued').lower()
        if status not in {'queued', 'running', 'complete', 'terminal_incomplete', 'failed'}:
            status = 'queued'
    try:
        plan_digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    except OSError:
        plan_digest = None

    source = {
        'kind': 'arc2_public_evaluation',
        'panel': plan.get('panel', 'random15'),
        'task_count': len(task_ids), 'query_count': binding['query_count'],
        'task_ids': task_ids, 'challenge_sha256': binding['challenge_sha256'],
        'query_labels_used_only_host_side': True, 'query_outputs_on_remote': False,
        'solutions_in_generation_bundle': False,
        'teacher_mode': 'single_call',
        'capture_proxy_stream_mode': plan.get('capture_proxy_stream_mode'),
        'archive_root': str(SINGLE_CALL_TEACHER_CODERS_ARCHIVE),
        'remote_run_root': plan.get('remote_output') or plan.get('output'),
        'plan_path': str(plan_path),
        'preparation_root': str(SINGLE_CALL_TEACHER_CODERS_PREPARATION),
        'observer_control_root': str(control),
    }
    if live:
        result = {**base, **live}
        # These identity and label-safety fields are owned by this adapter;
        # never let a stale observer payload relabel the run.
        for key, value in base.items():
            result[key] = value
        result.update({
            'status': status,
            'state': {'name': status, 'active': status in {'queued', 'running'},
                      'final': status in {'complete', 'terminal_incomplete'}},
            'prepared': False,
            'plan_valid': True,
            'plan_sha256': plan_digest,
            'dispatch_receipt_present': receipt_present,
            'dispatch_receipt_valid': receipt_valid,
            'dispatch_receipt_reason': receipt_reason,
            'source': {**source, **(live.get('source') if isinstance(live.get('source'), dict) else {})},
            # The observer owns this terminal gate.  A live snapshot may be
            # complete and score-authorized; do not blanket it back to false
            # in the single-call adapter.
            'final_score_allowed': bool(live.get('final_score_allowed', False)),
            'provenance': (
                'PUBLIC EVALUATION fixed random15 (15 tasks / 23 queries). The 27B '
                'single-call teacher emits one pseudocode response per task before '
                'the matched 27B and 9B coder arms. Scores remain host-only diagnostics; '
                'the teacher has no solve score.'
            ),
        })
        result['source']['challenge_sha256'] = binding['challenge_sha256']
        return result

    stage_status = status if receipt_valid else 'prepared'

    def fallback_stage(name, label):
        rows = [{
            'task_id': task_id, 'status': stage_status,
            'query_count': len((challenges.get(task_id) or {}).get('test') or []),
            'completed_queries': 0, 'score_status': 'not_applicable' if name == 'teacher27' else 'pending',
            'official_equivalent_top1_points': None, 'official_equivalent_top2_points': None,
            'tokens': {'prompt': 0, 'completion': 0, 'total': 0}, 'tokens_available': False,
            'token_usage_incomplete': True,
        } for task_id in task_ids]
        return {
            'name': name, 'label': label, 'status': stage_status,
            'complete': 0, 'completed_tasks': 0, 'observed_records_tasks': 0,
            'task_count': len(task_ids), 'scoreable_tasks': 0,
            'official_equivalent_top1_points': None, 'official_equivalent_top2_points': None,
            'official_top1_points': None, 'official_top2_points': None,
            'score_status': 'not_applicable' if name == 'teacher27' else 'unavailable',
            'tokens': {'prompt': 0, 'completion': 0, 'total': 0, 'available': False, 'incomplete': True},
            'tokens_per_observed_task': None, 'rows': rows,
            'teacher_artifacts_valid': None, 'teacher_artifacts_checked': None,
            'clock': {}, 'timing_basis': 'not observed yet',
        }

    stages = [
        fallback_stage('teacher27', '27B single-call pseudocode teacher'),
        fallback_stage('coder27', '27B OpenCode pseudocode coder'),
        fallback_stage('coder9', '9B OpenCode pseudocode coder'),
    ]
    return {
        **base,
        'status': status,
        'state': {'name': status, 'active': status in {'queued', 'running'}, 'final': False},
        'prepared': not receipt_valid,
        'plan_valid': True,
        'plan_sha256': plan_digest,
        'dispatch_receipt_present': receipt_present,
        'dispatch_receipt_valid': receipt_valid,
        'dispatch_receipt_reason': receipt_reason,
        'receipt': receipt if receipt_valid else None,
        'current_stage': None, 'current_stage_progress': None,
        'expected_tasks': len(task_ids), 'expected_queries': binding['query_count'],
        'completed_tasks': {stage['name']: 0 for stage in stages},
        'stages': stages, 'arms': stages[1:],
        'rows': [{**row, 'stage': stage['name'], 'stage_label': stage['label'],
                  'score_source': 'host_public_solutions' if stage['name'] != 'teacher27' else 'not_applicable'}
                 for stage in stages for row in stage['rows']],
        'official_top1_points': None, 'official_top2_points': None,
        'source': source,
        'provenance': (
            'PUBLIC EVALUATION fixed random15 (15 tasks / 23 queries). The single-call '
            'teacher bundle is prepared only; no dispatch receipt exists, so no remote '
            'files are polled and no score is implied.'
        ),
        'timing': {'pipeline_start_unix': None, 'pipeline_elapsed_seconds': None,
                   'pipeline_elapsed_frozen': False,
                   'pipeline_time_basis': 'unavailable before a dispatched source clock',
                   'stage_timings': {}, 'stage_comparison_eligible': True},
    }


def _triage_shadow_marker(root, name):
    """Read one local shadow-screen lifecycle marker without following links."""
    path = Path(root) / name
    try:
        if path.is_symlink() or not path.is_file():
            return None
    except OSError:
        return None
    value = read(path)
    if isinstance(value, dict):
        return value
    try:
        return {'path': str(path), 'marker_file': True}
    except OSError:
        return None


def _triage_shadow_process_evidence(receipt):
    """Bind optional controller PID evidence to the queued shadow receipt.

    A live PID is evidence about the controller only.  It never promotes a
    receipt from queued to running; the controller's own lifecycle marker is
    required for that transition.  Conversely, a missing PID is retained as
    stale-process evidence rather than being hidden behind a queued label.
    """
    raw_pid = (receipt.get('pid') if isinstance(receipt, dict) else None)
    if raw_pid is None and isinstance(receipt, dict):
        raw_pid = receipt.get('controller_pid')
    try:
        pid = int(raw_pid)
    except (TypeError, ValueError):
        return {'status': 'unknown', 'pid': None, 'evidence': 'pid_missing', 'stale': bool(raw_pid)}
    proc = Path('/proc') / str(pid)
    if not proc.exists():
        return {'status': 'stopped', 'pid': pid, 'evidence': 'proc_missing', 'stale': True}
    try:
        command = proc.joinpath('cmdline').read_bytes().replace(b'\x00', b' ').decode('utf-8', 'replace')
    except OSError:
        return {'status': 'unknown', 'pid': pid, 'evidence': 'proc_command_unreadable', 'stale': False}
    expected = 'run_arc_shadow_screen_queue_20260909.py'
    if expected not in command:
        return {'status': 'mismatch', 'pid': pid, 'evidence': 'proc_command_mismatch', 'stale': True}
    return {'status': 'running', 'pid': pid, 'evidence': 'proc_command_bound', 'stale': False}


def _receipt_process_evidence(receipt, expected_script):
    """Bind one local controller PID to a known dispatcher script."""
    raw_pid = (receipt.get('pid') if isinstance(receipt, dict) else None)
    if raw_pid is None and isinstance(receipt, dict):
        raw_pid = receipt.get('controller_pid')
    try:
        pid = int(raw_pid)
    except (TypeError, ValueError):
        return {'status': 'unknown', 'pid': None, 'evidence': 'pid_missing', 'stale': bool(raw_pid)}
    proc = Path('/proc') / str(pid)
    if not proc.exists():
        return {'status': 'stopped', 'pid': pid, 'evidence': 'proc_missing', 'stale': True}
    try:
        command = proc.joinpath('cmdline').read_bytes().replace(b'\x00', b' ').decode('utf-8', 'replace')
    except OSError:
        return {'status': 'unknown', 'pid': pid, 'evidence': 'proc_command_unreadable', 'stale': False}
    if expected_script not in command:
        return {'status': 'mismatch', 'pid': pid, 'evidence': 'proc_command_mismatch', 'stale': True}
    return {'status': 'running', 'pid': pid, 'evidence': 'proc_command_bound', 'stale': False}


def original_current_source_snapshot():
    """Project the fresh original current-source control lifecycle.

    This is a scoreless pre-inference queue card.  It is intentionally kept
    separate from the historical matched-public score adapters: the plan
    disclaims a historical match and the local gate has not started a remote
    model.  Once runtime markers appear, the same projection can expose
    running/terminal state without inventing intermediate task progress.
    """
    preparation = Path(ORIGINAL_CURRENT_SOURCE_PREPARATION)
    control = Path(ORIGINAL_CURRENT_SOURCE_CONTROL)
    archive = Path(ORIGINAL_CURRENT_SOURCE_ARCHIVE)
    plan_candidates = (
        preparation / 'bundle/PLAN.json',
        control / 'bundle/PLAN.json',
        control / 'PLAN.json',
    )
    plan_path = next((path for path in plan_candidates if path.is_file()), plan_candidates[0])
    queue_path = preparation / 'LOCAL_QUEUE_RECEIPT.json'
    gate_path = preparation / 'GATE_STATUS.json'
    local_queue = read(queue_path)
    gate = read(gate_path)
    plan = read(plan_path)
    base = {
        'schema_version': 'opencode-original-current-source-dashboard-v1',
        'run': 'originalcurrentsource',
        'run_id': ORIGINAL_CURRENT_SOURCE_RUN_ID,
        'title': 'PUBLIC EVALUATION · fresh original policy · current matched source · random15',
        'label': ORIGINAL_CURRENT_SOURCE_LABEL,
        'scope': 'PUBLIC EVALUATION',
        'historical_match_claim': False,
        'score_available': False,
        'official_score_claimed': False,
        'query_labels_deployed': False,
        'query_outputs_available': False,
        'prepared': False,
        'queue_receipt_present': False,
        'queue_receipt_valid': False,
        'status': 'unavailable',
        'lifecycle': 'unavailable',
        'state': {'name': 'unavailable', 'active': False, 'final': False},
        'official_top1_points': None,
        'official_top2_points': None,
        'completed_tasks': None,
        'completed_queries': None,
        'score_status': 'unavailable',
        'predecessor': None,
        'process_evidence': {'status': 'unknown', 'pid': None, 'evidence': 'receipt_unavailable', 'stale': False},
        'source': {
            'control_root': str(control),
            'preparation_root': str(preparation),
            'archive_root': str(archive),
            'plan_path': str(plan_path),
            'queue_receipt_path': str(queue_path),
            'gate_status_path': str(gate_path),
            'unit': ORIGINAL_CURRENT_SOURCE_UNIT,
            'label': ORIGINAL_CURRENT_SOURCE_LABEL,
        },
        'provenance': (
            'PUBLIC EVALUATION fixed random15. Fresh original policy using the '
            'current matched executable source; historical match is explicitly '
            'disclaimed. Usual 1200-second stage limits are retained with no '
            'outer run deadline. Scores remain unavailable until observed.'
        ),
    }
    if not isinstance(plan, dict):
        return {**base, 'reason': 'original_current_source_plan_missing'}
    try:
        plan_digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    except OSError:
        plan_digest = None
    plan_arm = ((plan.get('arms') or [{}])[0]
                if isinstance(plan.get('arms'), list) and plan.get('arms') else {})
    source = {**base['source'],
              'plan_sha256': plan_digest,
              'challenge_sha256': plan.get('challenge_sha256'),
              'source_manifest_sha256': plan.get('source_manifest_sha256'),
              'panel_manifest_sha256': plan.get('panel_manifest_sha256'),
              'model': plan.get('model'), 'model_id': plan.get('model_id'),
              'panel': plan.get('panel'), 'seed': plan.get('seed'),
              'concurrency': plan.get('concurrency'),
              'stage_timeout_seconds': plan.get('original_stage_timeout_seconds', 1200),
              'run_deadline': plan.get('run_deadline'),
              'policy': plan_arm.get('policy'), 'vision': plan_arm.get('vision')}
    result = {
        **base,
        'source': source,
        'plan_sha256': plan_digest,
        'expected_tasks': plan.get('task_count'),
        'expected_queries': plan.get('query_count'),
        'concurrency': plan.get('concurrency'),
        'model': plan.get('model'),
        'seed': plan.get('seed'),
        'predecessor': plan.get('predecessor'),
        'local_dispatch_gate': plan.get('local_dispatch_gate'),
        'queue_status': local_queue if isinstance(local_queue, dict) else None,
        'gate_status': gate if isinstance(gate, dict) else None,
        'queue_receipt_present': isinstance(local_queue, dict),
        'process_evidence': _receipt_process_evidence(
            local_queue or {}, 'dispatch_original_after_shadow_20260909.py',
        ),
        'observed_unix': (local_queue.get('observed_unix') if isinstance(local_queue, dict)
                          else gate.get('observed_unix') if isinstance(gate, dict)
                          else None),
    }
    plan_valid = bool(
        plan.get('run_id') == ORIGINAL_CURRENT_SOURCE_RUN_ID
        and plan.get('public_eval_comparison') is True
        and plan.get('public_eval_single_arm') is True
        and plan.get('query_solutions_deployed') is False
        and plan.get('query_outputs_on_remote') is False
        and plan.get('score_claimed') is False
        and plan_arm.get('name') == 'original'
        and plan_arm.get('policy') == 'original'
        and plan_arm.get('vision') is False
    )
    queue_plan = local_queue.get('plan_sha256') if isinstance(local_queue, dict) else None
    queue_valid = bool(
        isinstance(local_queue, dict)
        and local_queue.get('plan_sha256') == plan_digest
        and local_queue.get('unit') == ORIGINAL_CURRENT_SOURCE_UNIT
        and local_queue.get('state') in {'queued_local_gate', 'running', 'complete', 'failed'}
    )
    result['plan_valid'] = plan_valid
    result['queue_receipt_valid'] = queue_valid
    result['queue_receipt_reason'] = (
        'valid' if queue_valid else 'missing_or_binding_mismatch' if isinstance(local_queue, dict)
        else 'missing'
    )
    if not plan_valid:
        result.update({
            'status': 'unavailable', 'lifecycle': 'unavailable',
            'state': {'name': 'unavailable', 'active': False, 'final': False},
            'reason': 'original_current_source_plan_identity_invalid',
        })
        return result
    if not queue_valid:
        result.update({
            'status': 'prepared', 'lifecycle': 'prepared', 'prepared': True,
            'state': {'name': 'prepared', 'active': False, 'final': False},
            'reason': 'no_matching_local_queue_receipt',
        })
        return result

    failed = _triage_shadow_marker(archive, 'FAILED') or _triage_shadow_marker(archive, 'FAILED.json')
    completed = _triage_shadow_marker(archive, 'COMPLETED') or _triage_shadow_marker(archive, 'COMPLETED.json')
    terminal = _triage_shadow_marker(archive, 'TERMINAL') or _triage_shadow_marker(archive, 'TERMINAL.json')
    started = _triage_shadow_marker(archive, 'STARTED') or _triage_shadow_marker(archive, 'STARTED.json')
    status_doc = read(archive / 'STATUS.json') or read(archive / 'LIVE_STATUS.json')
    declared_state = str((status_doc or {}).get('status') or '').strip().lower() if isinstance(status_doc, dict) else ''
    gate_state = str((gate or {}).get('state') or '').strip().lower() if isinstance(gate, dict) else ''
    if failed:
        status, lifecycle = 'failed', 'terminal'
    elif completed or terminal:
        status, lifecycle = ('complete' if completed else 'terminal_incomplete'), 'terminal'
    elif started or declared_state in {'running', 'started', 'active'}:
        status, lifecycle = 'running', 'running'
    else:
        status, lifecycle = 'queued', 'queued'
    result.update({
        'status': status, 'lifecycle': lifecycle,
        'prepared': False,
        'state': {'name': status, 'active': status in {'queued', 'running'},
                  'final': lifecycle == 'terminal'},
        'terminal_marker': bool(failed or completed or terminal),
        'queue_state': (local_queue or {}).get('state'),
        'gate_state': gate_state or None,
        'remote_model_started': (local_queue or {}).get('remote_model_started'),
        'lifecycle_marker': ('FAILED' if failed else 'COMPLETED' if completed else
                             'TERMINAL' if terminal else 'STARTED' if started else None),
    })
    if status == 'queued' and result['process_evidence'].get('stale'):
        result['warning'] = 'Local queue receipt is present but its recorded controller PID is stale or mismatched.'
    return result


def _triage_solver_clockfix2_specs():
    """Return the two receipt-bound CLOCKFIX2 arm paths.

    The controller PIDs in the dispatch receipts are remote GH200 PIDs.  They
    are retained as metadata only; local ``/proc`` checks below are restricted
    to the explicitly deployed observer processes.
    """
    specs = []
    for item in TRIAGE_SOLVER_CLOCKFIX2_ARMS:
        seed = int(item['seed'])
        run_id = str(item['run_id'])
        prepared_seed = Path(TRIAGE_SOLVER_CLOCKFIX2_PREPARED) / f'seed{seed}'
        observer_control = Path(TRIAGE_SOLVER_CLOCKFIX2_OBSERVER_ROOT) / f'seed{seed}' / 'control'
        specs.append({
            **item,
            'seed': seed,
            'run_id': run_id,
            'prepared_seed': prepared_seed,
            'control': Path(TRIAGE_SOLVER_CLOCKFIX2_CONTROL_ROOT) / run_id,
            'archive': Path(TRIAGE_SOLVER_CLOCKFIX2_ARCHIVE_ROOT) / run_id,
            'observer_control': observer_control,
        })
    return specs


def _triage_solver_clockfix2_observer_evidence(watch_launch):
    """Verify the local candidate-capture watcher, without using remote PIDs."""
    launch = watch_launch if isinstance(watch_launch, dict) else {}
    evidence = _receipt_process_evidence(
        launch, 'capture_registered_arc_candidates_20260909.py',
    )
    evidence['observer_unit'] = launch.get('observer_unit')
    evidence['watcher_role'] = launch.get('role')
    evidence['watcher_config_sha256'] = launch.get('config_sha256')
    evidence['watcher_script_sha256'] = launch.get('script_sha256')
    return evidence


def _triage_solver_clockfix2_plan_and_receipt(spec):
    """Read one arm's immutable plan and its actual queue binding."""
    plan_candidates = (
        spec['control'] / 'PLAN.json',
        spec['archive'] / 'PLAN.json',
        spec['prepared_seed'] / 'bundle' / 'PLAN.json',
    )
    plan_path = next((p for p in plan_candidates if p.is_file()), plan_candidates[-1])
    plan = read(plan_path)
    try:
        plan_digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    except OSError:
        plan_digest = None

    receipt_candidates = (
        spec['archive'] / 'DISPATCH_RECEIPT.json',
        spec['control'] / 'DISPATCH_RECEIPT.json',
        spec['prepared_seed'] / 'DISPATCH_RECEIPT.json',
    )
    receipt_path = next((p for p in receipt_candidates if p.is_file()), receipt_candidates[-1])
    receipt = read(receipt_path)
    root_dispatch = read(spec['archive'] / 'ROOT_DISPATCH.json')
    queued_marker = _triage_shadow_marker(spec['archive'], 'QUEUED')
    live_score = read(spec['control'] / 'live_score' / 'LIVE_SCORE.json')
    if not isinstance(live_score, dict):
        live_score = read(spec['archive'] / 'live_score' / 'LIVE_SCORE.json')
    observer_config = read(spec['observer_control'] / 'CONFIG.json')
    watch_launch = read(spec['observer_control'] / 'WATCH_LAUNCH.json')

    receipt_run_id = receipt.get('run_id') if isinstance(receipt, dict) else None
    receipt_valid = bool(
        isinstance(receipt, dict)
        and receipt_run_id == spec['run_id']
        and receipt.get('plan_sha256') == plan_digest
        and receipt.get('state') in {
            'queued', 'running', 'controller_started_waiting_for_predecessor',
            'complete', 'failed', 'terminal',
        }
    )
    root_dispatch_valid = bool(
        isinstance(root_dispatch, dict)
        and root_dispatch.get('run_id') == spec['run_id']
        and root_dispatch.get('state') in {
            'queued', 'running', 'controller_started_waiting_for_predecessor',
            'complete', 'failed', 'terminal',
        }
    )
    queued_bound = bool(
        isinstance(queued_marker, dict)
        or receipt_valid
        or root_dispatch_valid
    )
    config_valid = bool(
        isinstance(observer_config, dict)
        and observer_config.get('run_id') == spec['run_id']
        and observer_config.get('plan_sha256') == plan_digest
    )
    return {
        'plan': plan,
        'plan_path': plan_path,
        'plan_sha256': plan_digest,
        'receipt': receipt if isinstance(receipt, dict) else None,
        'receipt_path': receipt_path,
        'receipt_valid': receipt_valid,
        'root_dispatch': root_dispatch if isinstance(root_dispatch, dict) else None,
        'root_dispatch_valid': root_dispatch_valid,
        'queued_marker': queued_marker,
        'queued_bound': queued_bound,
        'live_score': live_score if isinstance(live_score, dict) else None,
        'observer_config': observer_config if isinstance(observer_config, dict) else None,
        'observer_config_valid': config_valid,
        'watch_launch': watch_launch if isinstance(watch_launch, dict) else None,
        'observer_process_evidence': _triage_solver_clockfix2_observer_evidence(watch_launch),
    }


def _triage_solver_clockfix2_arm_snapshot(spec):
    """Project one ordinary-RLM development arm without manufacturing scores."""
    data = _triage_solver_clockfix2_plan_and_receipt(spec)
    plan = data['plan'] if isinstance(data['plan'], dict) else {}
    archive = spec['archive']
    failed = _triage_shadow_marker(archive, 'FAILED') or _triage_shadow_marker(archive, 'FAILED.json')
    completed = _triage_shadow_marker(archive, 'COMPLETED') or _triage_shadow_marker(archive, 'COMPLETED.json')
    terminal = _triage_shadow_marker(archive, 'TERMINAL') or _triage_shadow_marker(archive, 'TERMINAL.json')
    started = _triage_shadow_marker(archive, 'STARTED') or _triage_shadow_marker(archive, 'STARTED.json')
    status_doc = read(archive / 'STATUS.json') or read(archive / 'LIVE_STATUS.json')
    declared_state = str((status_doc or {}).get('status') or '').strip().lower() if isinstance(status_doc, dict) else ''
    live_score = data['live_score'] if isinstance(data['live_score'], dict) else {}
    live_score_arms = live_score.get('arms') if isinstance(live_score.get('arms'), dict) else {}
    score_arm = live_score_arms.get('text') if isinstance(live_score_arms.get('text'), dict) else None
    remote_root = str(live_score.get('remote_run_root') or '').rstrip('/')
    score_bound = bool(
        isinstance(score_arm, dict)
        and (remote_root == spec['run_id'] or remote_root.endswith('/' + spec['run_id']))
        and live_score.get('public_eval_single_arm') is True
        and score_arm.get('arm') == 'text'
        and score_arm.get('query_labels_used_only_host_side') is True
    )
    remote_started_observed = bool(
        isinstance(score_arm, dict) and score_arm.get('started') is True
    )
    started_observed = bool(started or remote_started_observed)
    if failed:
        status, lifecycle = 'failed', 'terminal'
    elif completed:
        status, lifecycle = 'complete', 'terminal'
    elif terminal:
        status, lifecycle = 'terminal_incomplete', 'terminal'
    elif started_observed:
        status, lifecycle = 'running', 'running'
    elif data['queued_bound']:
        status, lifecycle = 'queued', 'queued'
    elif isinstance(plan, dict):
        status, lifecycle = 'prepared', 'prepared'
    else:
        status, lifecycle = 'unavailable', 'unavailable'

    receipt = data['receipt'] or data['root_dispatch'] or {}
    observer = data['observer_process_evidence']
    observer.update({
        'config_valid': data['observer_config_valid'],
        'config_path': str(spec['observer_control'] / 'CONFIG.json'),
        'watch_launch_path': str(spec['observer_control'] / 'WATCH_LAUNCH.json'),
    })
    remote_model_started = started_observed
    # A pre-start LIVE_SCORE is useful as an observer health signal, but its
    # zero-valued score fields are deliberately never copied into this card.
    observer_status = (
        score_arm.get('status') if isinstance(score_arm, dict)
        else live_score.get('status') if isinstance(live_score, dict) else None
    )
    score_available = bool(
        score_bound and remote_model_started
        and 'official_top1_points' in score_arm
        and 'official_top2_points' in score_arm
    )
    completed_tasks = (
        score_arm.get('complete_tasks') if isinstance(score_arm, dict) and remote_model_started
        else None
    )
    completed_queries = (
        score_arm.get('available_query_rows') if isinstance(score_arm, dict) and remote_model_started
        else None
    )
    development_rows = (
        score_arm.get('task_rows') if score_available and isinstance(score_arm.get('task_rows'), list)
        else []
    )
    arm = {
        'run_id': spec['run_id'],
        'seed': spec['seed'],
        'pair_role': f'seed{spec["seed"]}',
        'status': status,
        'lifecycle': lifecycle,
        'state': {
            'name': status,
            'active': status in {'queued', 'running'},
            'final': lifecycle == 'terminal',
        },
        'expected_tasks': plan.get('task_count') or 15,
        'expected_queries': plan.get('query_count') or 20,
        'completed_tasks': completed_tasks,
        'completed_queries': completed_queries,
        'official_top1_points': score_arm.get('official_top1_points') if score_available else None,
        'official_top2_points': score_arm.get('official_top2_points') if score_available else None,
        'score_available': score_available,
        'solver_scores_available': score_available,
        'development_score_available': score_available,
        'score_status': (
            'development_final' if score_available and completed else
            'development_interim' if score_available else
            'unavailable_development_measurement'
        ),
        'rows': development_rows,
        'query_labels_deployed': False,
        'query_outputs_available': False,
        'remote_model_started': remote_model_started,
        'models_started': remote_model_started,
        'observer_status': observer_status,
        'score_binding': {
            'bound': score_bound,
            'remote_run_root': live_score.get('remote_run_root') if isinstance(live_score, dict) else None,
            'query_labels_used_only_host_side': (
                score_arm.get('query_labels_used_only_host_side') if isinstance(score_arm, dict) else None
            ),
        },
        'observer_process_evidence': observer,
        'observer_unit': spec['observer_unit'],
        'dispatch_receipt_present': isinstance(data['receipt'], dict),
        'dispatch_receipt_valid': data['receipt_valid'],
        'dispatch_receipt_path': str(data['receipt_path']),
        'dispatch_state': (data['receipt'] or {}).get('state'),
        'remote_controller_pid': (data['receipt'] or {}).get('pid'),
        'remote_controller_pid_is_local_evidence': False,
        'queued_marker_present': bool(data['queued_marker']),
        'plan_valid': bool(
            plan.get('run_id') == spec['run_id']
            and plan.get('seed') == spec['seed']
            and plan.get('dataset_split') == 'public_evaluation_reassigned_development'
            and plan.get('task_count') == 15
            and plan.get('query_count') == 20
            and plan.get('screen_results_ignored_for_solver') is True
            and plan.get('query_solution_file_read') is False
            and plan.get('query_outputs_on_remote') is False
            and plan.get('unseen_claim') is False
            and plan.get('public_eval_single_arm') is True
        ),
        'plan_sha256': data['plan_sha256'],
        'source': {
            'control_root': str(spec['control']),
            'archive_root': str(spec['archive']),
            'prepared_root': str(spec['prepared_seed']),
            'plan_path': str(data['plan_path']),
            'observer_control_root': str(spec['observer_control']),
            'panel': plan.get('panel', 'development15'),
            'dataset_split': plan.get('dataset_split'),
            'prior_full120_reference_exposure': plan.get('prior_full120_reference_exposure') is True,
            'known_training_or_collection_exposure_count': plan.get('known_training_or_collection_exposure_count'),
            'known_training_collection_overlap_ids': plan.get('known_training_collection_overlap_ids'),
            'unseen_claim': plan.get('unseen_claim') is True,
            'model': plan.get('model'),
            'model_id': plan.get('model_id'),
            'concurrency': plan.get('concurrency'),
            'predecessor': plan.get('predecessor'),
        },
        'predecessor': plan.get('predecessor'),
        'observed_unix': (
            (status_doc or {}).get('observed_unix') if isinstance(status_doc, dict)
            else (data['receipt'] or {}).get('created_unix')
        ),
        'lifecycle_marker': (
            'FAILED' if failed else 'COMPLETED' if completed else
            'TERMINAL' if terminal else 'STARTED' if started else
            'REMOTE_STARTED_OBSERVED' if remote_started_observed else None
        ),
    }
    if not arm['plan_valid']:
        arm['status'] = 'unavailable'
        arm['lifecycle'] = 'unavailable'
        arm['state'] = {'name': 'unavailable', 'active': False, 'final': False}
        arm['reason'] = 'plan_identity_invalid'
    elif not data['receipt_valid'] and not data['root_dispatch_valid'] and not data['queued_marker']:
        arm['dispatch_receipt_reason'] = 'missing_or_unbound'
    else:
        arm['dispatch_receipt_reason'] = 'valid' if data['receipt_valid'] else 'root_dispatch_or_queued_marker_bound'
    return arm


def triage_solver_development_snapshot():
    """Expose the two CLOCKFIX2 solver arms as a scoreless queue/current card."""
    arms = [_triage_solver_clockfix2_arm_snapshot(spec) for spec in _triage_solver_clockfix2_specs()]
    statuses = [str(arm.get('status')) for arm in arms]
    if any(status == 'running' for status in statuses):
        status, lifecycle = 'running', 'running'
    elif any(status == 'queued' for status in statuses):
        status, lifecycle = 'queued', 'queued'
    elif statuses and all(status == 'complete' for status in statuses):
        status, lifecycle = 'complete', 'terminal'
    elif any(status == 'failed' for status in statuses):
        status, lifecycle = 'failed', 'terminal'
    elif statuses and all(status == 'prepared' for status in statuses):
        status, lifecycle = 'prepared', 'prepared'
    else:
        status, lifecycle = 'unavailable', 'unavailable'
    plan_valid = bool(arms) and all(arm.get('plan_valid') is True for arm in arms)
    receipt_valid = bool(arms) and all(arm.get('dispatch_receipt_valid') is True for arm in arms)
    model_started = any(arm.get('models_started') is True for arm in arms)
    return {
        'schema_version': 'arc2-triage-solver-development-dashboard-v1',
        'run': 'triagesolverdevelopment',
        'run_id': 'opencode_task_triage_solver_development15_20260909_clockfix2',
        'title': 'DEVELOPMENT · ordinary RLM solver measurement · 2 seeds',
        'label': TRIAGE_SOLVER_CLOCKFIX2_LABEL,
        'scope': 'DEVELOPMENT',
        'status': status,
        'lifecycle': lifecycle,
        'prepared': status == 'prepared',
        'state': {'name': status, 'active': status in {'queued', 'running'}, 'final': lifecycle == 'terminal'},
        'arms': arms,
        'seeds': [arm.get('seed') for arm in arms],
        'seed_count': len(arms),
        'expected_tasks': 15,
        'expected_queries': 20,
        'task_count': 15,
        'query_count': 20,
        'concurrency': 15,
        'score_available': False,
        'solver_scores_available': False,
        'development_score_available': any(arm.get('development_score_available') for arm in arms),
        'official_score_claimed': False,
        'official_top1_points': None,
        'official_top2_points': None,
        # The two seeds are independent 15-task measurements.  Do not add
        # them into a misleading 30/15 panel score or task counter.
        'completed_tasks': None,
        'completed_queries': None,
        'completed_task_seed_count': sum(arm.get('completed_tasks') or 0 for arm in arms),
        'completed_query_seed_count': sum(arm.get('completed_queries') or 0 for arm in arms),
        'per_seed_completed_tasks': {
            str(arm.get('seed')): arm.get('completed_tasks') for arm in arms
        },
        'per_seed_completed_queries': {
            str(arm.get('seed')): arm.get('completed_queries') for arm in arms
        },
        'models_started': model_started,
        'query_labels_deployed': False,
        'query_outputs_available': False,
        'screen_results_ignored_for_solver': True,
        'dataset_split': 'public_evaluation_reassigned_development',
        'development_only': True,
        'public_evaluation_derived': True,
        'prior_full120_reference_exposure': True,
        'known_training_or_collection_exposure_count': 6,
        'unseen_claim': False,
        'plan_valid': plan_valid,
        'dispatch_receipt_valid': receipt_valid,
        'predecessors': [arm.get('predecessor') for arm in arms],
        'provenance': (
            'Development-only ordinary text RLM measurement on public-evaluation-'
            'reassigned development15 (15 tasks / 20 queries, two seeds). The panel '
            'has prior full120 reference exposure and six known training/collection '
            'exposures; it is not unseen. Shadow-screen results are ignored by the '
            'solver. Scores and query labels are unavailable by contract.'
        ),
        'source': {
            'prepared_root': str(TRIAGE_SOLVER_CLOCKFIX2_PREPARED),
            'control_root': str(TRIAGE_SOLVER_CLOCKFIX2_CONTROL_ROOT),
            'archive_root': str(TRIAGE_SOLVER_CLOCKFIX2_ARCHIVE_ROOT),
            'observer_root': str(TRIAGE_SOLVER_CLOCKFIX2_OBSERVER_ROOT),
            'panel_root': str(TRIAGE_DEVELOPMENT_PANEL_ROOT),
            'label': TRIAGE_SOLVER_CLOCKFIX2_LABEL,
            'dataset_split': 'public_evaluation_reassigned_development',
            'prior_full120_reference_exposure': True,
            'known_training_or_collection_exposure_count': 6,
            'unseen_claim': False,
        },
        'observed_unix': time.time(),
    }


def triage_shadow_screen_snapshot():
    """Project the development15 shadow queue from its immutable local receipts.

    This card intentionally carries lifecycle and provenance only.  Shadow
    screening is not an ARC score run, so task completion, solver answers,
    and official score fields remain unavailable even if a future controller
    writes ordinary progress files.
    """
    root = Path(TRIAGE_SHADOW_SCREEN_ROOT)
    plan_path = root / 'PLAN.json'
    queue_path = root / 'QUEUE_STATUS.json'
    receipt_path = root / 'DISPATCH_RECEIPT.json'
    plan = read(plan_path)
    receipt = read(receipt_path)
    queue = read(queue_path)
    # The panel is a public-evaluation-derived development reassignment.  Keep
    # that provenance explicit in the API: ``training_only`` used to imply a
    # training split even though this shadow card never receives solver
    # labels.  The small manifest read is host-side metadata only.
    panel_manifest = read(TRIAGE_DEVELOPMENT_PANEL_ROOT / 'PANEL_MANIFEST.json')
    exposure_audit = read(TRIAGE_DEVELOPMENT_PANEL_ROOT / 'EXPOSURE_AUDIT.json')
    known_exposure_count = None
    known_exposure_ids = None
    if isinstance(exposure_audit, dict):
        known_section = exposure_audit.get('known_learning_or_collection_exposure')
        if isinstance(known_section, dict):
            known = known_section.get('triage_known_exposure_ids')
            if isinstance(known, list):
                known_exposure_ids = list(known)
                known_exposure_count = len(known)
        if known_exposure_count is None:
            known = exposure_audit.get('known_training_or_collection_exposure_ids')
            if isinstance(known, list):
                known_exposure_ids = list(known)
                known_exposure_count = len(known)
        if known_exposure_count is None and isinstance(exposure_audit.get('known_training_or_collection_exposure_count'), int):
            known_exposure_count = exposure_audit['known_training_or_collection_exposure_count']
    if known_exposure_count is None and isinstance(panel_manifest, dict):
        value = panel_manifest.get('known_training_or_collection_exposure_count')
        if isinstance(value, int):
            known_exposure_count = value
    expected_queries = None
    if isinstance(panel_manifest, dict):
        expected_queries = panel_manifest.get('expected_queries')
    base = {
        'schema_version': 'arc2-shadow-screen-dashboard-v1',
        'run': 'triageshadow',
        'run_id': TRIAGE_SHADOW_SCREEN_RUN_ID,
        'title': 'DEVELOPMENT · development15 shadow screening · 2 seeds',
        'label': TRIAGE_SHADOW_SCREEN_LABEL,
        'scope': 'DEVELOPMENT',
        'training_only': False,
        'development_only': True,
        'dataset_split': 'public_evaluation_reassigned_development',
        'public_evaluation_derived': True,
        'prior_full120_reference_exposure': True,
        'known_training_or_collection_exposure_count': known_exposure_count,
        'known_training_or_collection_exposure_ids': known_exposure_ids,
        'unseen_claim': False,
        'official_score_claimed': False,
        'score_available': False,
        'solver_scores_available': False,
        'query_labels_deployed': False,
        'query_outputs_available': False,
        'prepared': False,
        'dispatch_receipt_present': False,
        'dispatch_receipt_valid': False,
        'status': 'unavailable',
        'lifecycle': 'unavailable',
        'state': {'name': 'unavailable', 'active': False, 'final': False},
        'official_top1_points': None,
        'official_top2_points': None,
        'completed_tasks': None,
        'completed_queries': None,
        'expected_tasks': None,
        'expected_queries': expected_queries,
        'score_status': 'unavailable',
        'predecessor': None,
        'process_evidence': {'status': 'unknown', 'pid': None, 'evidence': 'receipt_unavailable', 'stale': False},
        'source': {
            'root': str(root),
            'plan_path': str(plan_path),
            'queue_status_path': str(queue_path),
            'dispatch_receipt_path': str(receipt_path),
            'unit': TRIAGE_SHADOW_SCREEN_UNIT,
            'label': TRIAGE_SHADOW_SCREEN_LABEL,
            'dataset_split': 'public_evaluation_reassigned_development',
            'expected_queries': expected_queries,
            'public_evaluation_derived': True,
            'known_training_or_collection_exposure_count': known_exposure_count,
            'known_training_or_collection_exposure_ids': known_exposure_ids,
            'unseen_claim': False,
        },
        'provenance': (
            'DEVELOPMENT15 shadow screening, two seeds, from the public '
            'evaluation source and explicitly reassigned to development. '
            'The source had prior full120 reference exposure and known '
            'training/collection overlap; this is not an unseen claim. '
            'It is a shadow triage measurement with no solver scores; '
            'score and accuracy fields remain unavailable by contract.'
        ),
    }
    if not isinstance(plan, dict):
        return {**base, 'prepared': False, 'reason': 'shadow_screen_plan_missing'}
    plan_digest = None
    try:
        plan_digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    except OSError:
        pass
    source = dict(base['source'])
    source.update({
        'plan_sha256': plan_digest,
        'panel_sha256': plan.get('panel_sha256'),
        'model': plan.get('model'),
        'hardware': plan.get('hardware'),
        'concurrency': plan.get('concurrency'),
        'screen_config_count': plan.get('screen_config_count'),
        'seed_count': len(plan.get('screen_configs') or []) if isinstance(plan.get('screen_configs'), list) else None,
        'runner': plan.get('runner'),
    })
    result = {**base, 'source': source,
              'expected_tasks': plan.get('task_count') or 15,
              'expected_queries': plan.get('query_count') or expected_queries,
              'seed_count': source.get('seed_count'),
              'seeds': [cfg.get('seed') for cfg in plan.get('screen_configs', [])
                        if isinstance(cfg, dict) and cfg.get('seed') is not None],
              'predecessor': plan.get('predecessor'),
              'plan_sha256': plan_digest,
              'queue_status': queue if isinstance(queue, dict) else None,
              'receipt': receipt if isinstance(receipt, dict) else None,
              'dispatch_receipt_present': isinstance(receipt, dict),
              'process_evidence': _triage_shadow_process_evidence(receipt or {}),
              'observed_unix': (queue.get('observed_unix') if isinstance(queue, dict)
                                else receipt.get('created_unix') if isinstance(receipt, dict)
                                else None)}
    plan_identity_valid = bool(
        plan.get('run_id') == TRIAGE_SHADOW_SCREEN_RUN_ID
        and plan.get('schema') == 'arc2-shadow-screen-queue-v1'
        and plan.get('official_score_claimed') is False
        and plan.get('query_labels_deployed') is False
        and plan.get('query_outputs_available') is False
        and isinstance(plan.get('screen_configs'), list)
        and len(plan.get('screen_configs')) == 2
    )
    receipt_state = receipt.get('state') if isinstance(receipt, dict) else None
    receipt_run_id = (receipt.get('run_id') if isinstance(receipt, dict) else None) or (
        receipt_state.get('run_id') if isinstance(receipt_state, dict) else None
    )
    receipt_valid = bool(
        isinstance(receipt, dict)
        and receipt_run_id == TRIAGE_SHADOW_SCREEN_RUN_ID
        and receipt.get('plan_sha256') == plan_digest
        and receipt.get('unit') == TRIAGE_SHADOW_SCREEN_UNIT
    )
    result['plan_valid'] = plan_identity_valid
    result['dispatch_receipt_valid'] = receipt_valid
    result['dispatch_receipt_reason'] = (
        'valid' if receipt_valid else 'missing_or_binding_mismatch' if isinstance(receipt, dict)
        else 'missing'
    )
    if not plan_identity_valid:
        result.update({
            'status': 'unavailable', 'lifecycle': 'unavailable',
            'state': {'name': 'unavailable', 'active': False, 'final': False},
            'reason': 'shadow_screen_plan_identity_invalid',
            'prepared': False,
        })
        return result
    if not receipt_valid:
        result.update({
            'status': 'prepared', 'lifecycle': 'prepared', 'prepared': True,
            'state': {'name': 'prepared', 'active': False, 'final': False},
            'reason': 'no_matching_dispatch_receipt',
        })
        return result

    failed = _triage_shadow_marker(root, 'FAILED') or _triage_shadow_marker(root, 'FAILED.json')
    completed = _triage_shadow_marker(root, 'COMPLETED') or _triage_shadow_marker(root, 'COMPLETED.json')
    terminal = _triage_shadow_marker(root, 'TERMINAL') or _triage_shadow_marker(root, 'TERMINAL.json')
    started = _triage_shadow_marker(root, 'STARTED') or _triage_shadow_marker(root, 'STARTED.json')
    declared_state = str((queue or {}).get('state') or '').strip().lower() if isinstance(queue, dict) else ''
    if failed:
        status, lifecycle = 'failed', 'terminal'
    elif completed or terminal:
        status, lifecycle = ('complete' if completed else 'terminal_incomplete'), 'terminal'
    elif started or declared_state in {'running', 'started', 'active'}:
        status, lifecycle = 'running', 'running'
    else:
        status, lifecycle = 'queued', 'queued'
    result.update({
        'status': status, 'lifecycle': lifecycle,
        'prepared': False,
        'state': {'name': status, 'active': status in {'queued', 'running'},
                  'final': lifecycle == 'terminal'},
        'terminal_marker': bool(failed or completed or terminal),
        'queue_state': declared_state or None,
        'lifecycle_marker': ('FAILED' if failed else 'COMPLETED' if completed else
                             'TERMINAL' if terminal else 'STARTED' if started else None),
    })
    if status == 'queued' and result['process_evidence'].get('stale'):
        result['warning'] = 'Dispatch receipt is queued but its recorded controller PID is stale or mismatched.'
    return result


def mixed_helper_gpu_smoke_snapshot():
    """Return the explicitly dispatched GPU preflight projection.

    The read-only adapter keeps the server free of remote lifecycle side
    effects.  A prepared PLAN without a matching DISPATCH_RECEIPT remains
    invisible to the dashboard and cannot be called a queued run.
    """
    try:
        # Prefer the package-qualified module when tests or an embedding
        # process already imported it.  Importing the same source once as
        # ``scripts.*`` and once as a bare module creates two independent
        # CONTROL/ARCHIVE globals, which made a prepared test fixture appear
        # as the real dispatched smoke.
        import importlib
        import sys
        adapter = sys.modules.get('scripts.observe_opencode_rlm_mixed_helper_gpu_smoke')
        if adapter is None:
            adapter = sys.modules.get('observe_opencode_rlm_mixed_helper_gpu_smoke')
        if adapter is None:
            adapter = importlib.import_module('observe_opencode_rlm_mixed_helper_gpu_smoke')
        result = adapter.snapshot(control=adapter.CONTROL, archive=adapter.ARCHIVE)
    except Exception as exc:
        result = {
            'schema_version': 'opencode-rlm-mixed-helper-gpu-smoke-v1',
            'run': 'mixed_helper_gpu_smoke',
            'run_id': MIXED_HELPER_GPU_SMOKE_CONTROL_NAME,
            'title': 'GPU PREFLIGHT · co-resident Qwen 27B + 9B helper smoke',
            'scope': 'RUNTIME PREFLIGHT',
            'classification': 'runtime/admission smoke',
            'visible': False,
            'activated': False,
            'status': 'unavailable',
            'activation_reason': f'{type(exc).__name__}: {exc}',
            'arc_tasks': False,
            'score_available': False,
            'tokens_available': False,
            'tasks': None,
            'scores': None,
            'tokens': None,
        }
    # Use the adapter's bound control path so isolated fixtures cannot inherit
    # a production queue-retirement marker from the shared checkout.  In the
    # managed service this is the same explicit eval_out control directory.
    retirement_control = getattr(adapter, 'CONTROL', ROOT / 'eval_out' / MIXED_HELPER_GPU_SMOKE_CONTROL_NAME)
    return _apply_queue_retirement(result, retirement_control, MIXED_HELPER_GPU_SMOKE_CONTROL_NAME)


def owned_tail_snapshot():
    """Return the receipt-gated shared-throughput tail projection.

    This adapter is intentionally separate from the ordinary RLM cards: its
    task-active seconds overlap at concurrency 15 and cannot be read as an
    isolated completion-time comparison.  The observer itself is host-only;
    it reads the explicitly mapped archive and scores only immutable task
    projections against the local evaluation solutions.
    """
    try:
        import observe_opencode_owned_tail as adapter

        return adapter.snapshot(
            control=OWNED_TAIL_CONTROL,
            bundle=OWNED_TAIL_BUNDLE,
            archive=OWNED_TAIL_ARCHIVE,
            remote_root=OWNED_TAIL_REMOTE_ROOT,
            solutions_path=ROOT / 'data/arc-agi-2_evaluation_solutions.json',
        )
    except Exception as exc:
        return {
            'schema_version': 'opencode-owned-tail-dashboard-v1',
            'run': 'ownedtail',
            'run_id': OWNED_TAIL_RUN_ID,
            'title': 'PUBLIC EVALUATION · owned-server tail/backfill · Qwen3.8-27B · random15',
            'scope': 'PUBLIC EVALUATION',
            'visible': False,
            'activated': False,
            'prepared': True,
            'status': 'unavailable',
            'activation_reason': f'{type(exc).__name__}: {exc}',
            'provenance': 'Shared throughput experiment; not an isolated time comparison.',
        }


def _helper_pid_state(pid):
    """Return local process evidence for the caller-owned helper server."""
    try:
        value = int(pid)
    except (TypeError, ValueError):
        return {'status': 'unknown', 'pid': None, 'evidence': 'invalid_pid'}
    proc = Path('/proc') / str(value)
    if not proc.exists():
        return {'status': 'stopped', 'pid': value, 'evidence': 'proc_missing'}
    try:
        command = (proc / 'cmdline').read_bytes().replace(b'\x00', b' ').decode('utf-8', 'replace')
    except OSError:
        command = ''
    if 'llama-server' not in command:
        return {'status': 'mismatch', 'pid': value, 'evidence': 'proc_command_mismatch'}
    return {'status': 'running', 'pid': value, 'evidence': 'proc_command_bound'}


def _helper_repl_state(pid, task_root, *, command=None):
    """Check that a task PID is the REPL for that exact task workspace.

    REPL children are Python processes, so they must not be checked with the
    llama-server predicate used for the shared model process.  The workspace
    path in the command line is the lifecycle binding; it prevents a stale PID
    from a different task from making this task look active.
    """
    try:
        value = int(pid)
    except (TypeError, ValueError):
        return {'status': 'unknown', 'pid': None, 'evidence': 'invalid_pid'}
    proc = Path('/proc') / str(value)
    if command is None:
        if not proc.exists():
            return {'status': 'stopped', 'pid': value, 'evidence': 'proc_missing'}
        try:
            command = proc.joinpath('cmdline').read_bytes().replace(b'\x00', b' ').decode('utf-8', 'replace')
        except OSError:
            return {'status': 'unknown', 'pid': value, 'evidence': 'proc_command_unreadable'}
    task_path = Path(task_root)
    try:
        expected_script = (task_path / 'arc_training_repl.py').resolve()
    except OSError:
        expected_script = task_path / 'arc_training_repl.py'
    if 'arc_training_repl.py' not in command:
        return {'status': 'mismatch', 'pid': value, 'evidence': 'repl_command_mismatch'}
    if str(expected_script) not in command:
        return {'status': 'mismatch', 'pid': value, 'evidence': 'repl_workspace_mismatch'}
    return {'status': 'running', 'pid': value, 'evidence': 'repl_command_bound'}


def _helper_jsonl(path):
    events = []
    try:
        lines = Path(path).read_text(encoding='utf-8').splitlines()
    except OSError:
        return events
    for line in lines:
        try:
            value = json.loads(line)
        except (TypeError, ValueError):
            continue
        if isinstance(value, dict):
            events.append(value)
    return events


def _helper_usage(event):
    raw = event.get('usage') if isinstance(event, dict) else None
    if not isinstance(raw, dict) or not raw:
        return {'available': False, 'incomplete': True, 'values': {}}
    values = {}
    for key in ('prompt_tokens', 'completion_tokens', 'total_tokens',
                'input_tokens', 'output_tokens', 'cached_tokens'):
        value = raw.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
            values[key] = value
    return {
        'available': bool(values),
        'incomplete': bool(event.get('usage_incomplete', False)) or not bool(values),
        'values': values,
    }


def _helper_task_snapshot(task_root, wave):
    task_root = Path(task_root)
    task_id = task_root.name
    receipt = read(task_root / 'TASK_RECEIPT.json')
    events = _helper_jsonl(task_root / 'rlm_calls.jsonl')
    finished = [event for event in events if event.get('event') == 'finished']
    event = finished[-1] if finished else None
    receipt_finished = False
    if isinstance(receipt, dict):
        event = receipt.get('finished_event') if isinstance(receipt.get('finished_event'), dict) else event
        receipt_finished = isinstance(receipt.get('finished_event'), dict)
        error = event.get('error') if isinstance(event, dict) else None
        content_characters = event.get('content_characters') if isinstance(event, dict) else None
        delivered = bool(
            event
            and (
                event.get('complete_answer_delivered') is True
                or (
                    event.get('response_complete') is True
                    and isinstance(content_characters, (int, float))
                    and content_characters > 0
                )
            )
        )
        status = 'failed' if error else 'complete' if delivered else 'finished_incomplete'
        elapsed = receipt.get('elapsed_seconds')
        elapsed_basis = 'task_receipt'
    else:
        pid_path = task_root / '.training-repl.pid'
        pid = read_text_number(pid_path)
        pid_state = _helper_repl_state(pid, task_root) if pid is not None else {'status': 'unknown', 'pid': None, 'evidence': 'pid_missing'}
        error = event.get('error') if isinstance(event, dict) else None
        content_characters = event.get('content_characters') if isinstance(event, dict) else None
        delivered = bool(
            event
            and (
                event.get('complete_answer_delivered') is True
                or (
                    event.get('response_complete') is True
                    and isinstance(content_characters, (int, float))
                    and content_characters > 0
                )
            )
        )
        if error:
            status = 'failed_unreceipted'
        elif delivered:
            status = 'finished_unreceipted'
        elif pid_state.get('status') == 'running':
            status = 'running'
        elif events:
            status = 'incomplete'
        else:
            status = 'queued'
        elapsed = event.get('seconds') if isinstance(event, dict) else None
        elapsed_basis = 'helper_event' if elapsed is not None else None
    usage = _helper_usage(event or {})
    return {
        'task_id': task_id,
        'wave': wave,
        'status': status,
        'call_events': max(len(events), 1 if isinstance(receipt, dict) else 0),
        'finished_events': max(len(finished), 1 if receipt_finished else 0),
        'content_delivery': 'delivered' if delivered else 'error' if error else 'incomplete' if event else 'pending',
        'content_characters': event.get('content_characters') if isinstance(event, dict) else None,
        'reasoning_characters': event.get('reasoning_characters') if isinstance(event, dict) else None,
        'finish_reason': event.get('finish_reason') if isinstance(event, dict) else None,
        'error': error,
        'elapsed_seconds': elapsed if isinstance(elapsed, (int, float)) else None,
        'elapsed_basis': elapsed_basis,
        'usage': usage,
        'receipt_present': isinstance(receipt, dict),
    }


def _autonomous_pid_state(pid, *, expected=None):
    """Return bounded process evidence for the fixed local smoke.

    The dispatch receipt is durable lifecycle provenance, while /proc is used
    only to distinguish a still-live local controller/server from a stale
    receipt.  ``expected`` is a small command-line marker, never a free-form
    command supplied by the dashboard request.
    """
    try:
        value = int(pid)
    except (TypeError, ValueError):
        return {'status': 'unknown', 'pid': None, 'evidence': 'invalid_pid'}
    proc = Path('/proc') / str(value)
    if not proc.exists():
        return {'status': 'stopped', 'pid': value, 'evidence': 'proc_missing'}
    try:
        command = proc.joinpath('cmdline').read_bytes().replace(b'\x00', b' ').decode('utf-8', 'replace')
    except OSError:
        return {'status': 'unknown', 'pid': value, 'evidence': 'proc_command_unreadable'}
    if expected and str(expected) not in command:
        return {'status': 'mismatch', 'pid': value, 'evidence': 'proc_command_mismatch'}
    return {'status': 'running', 'pid': value, 'evidence': 'proc_command_bound'}


def _autonomous_receipt_pid(receipt, role):
    item = receipt.get(role) if isinstance(receipt, dict) else None
    state = item.get('state') if isinstance(item, dict) else ''
    match = re.search(r'MainPID=(\d+)', str(state))
    return int(match.group(1)) if match else None


def _autonomous_marker(path):
    """Read a JSON marker, or return a minimal existence marker for text files."""
    value = read(path)
    if isinstance(value, dict):
        return value
    try:
        if Path(path).is_file():
            return {'path': str(path), 'marker_file': True}
    except OSError:
        pass
    return None


def _autonomous_record_usage(record):
    """Map one native record's provider usage to dashboard-safe field names."""
    usage = _early_usage(record)
    values = {}
    if usage.get('available'):
        # Native record usage normally exposes ``input_tokens`` and
        # ``output_tokens`` but omits the provider cache counters.  Keep that
        # distinction explicit: ``prompt_tokens`` remains the best provider
        # total available from the record, while ``prompt_tokens_uncached``
        # and ``uncached_total_tokens`` identify the part that is actually
        # measured.  A matching raw step_finish stream can replace these
        # provisional values below with cache-inclusive totals.
        prompt = usage.get('prompt', 0)
        completion = usage.get('completion', 0)
        for source, target in (
            ('prompt', 'prompt_tokens'),
            ('completion', 'completion_tokens'),
            ('total', 'total_tokens'),
        ):
            value = usage.get(source)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                values[target] = value
        if isinstance(prompt, (int, float)) and not isinstance(prompt, bool):
            values['prompt_tokens_uncached'] = prompt
        if (isinstance(prompt, (int, float)) and not isinstance(prompt, bool)
                and isinstance(completion, (int, float)) and not isinstance(completion, bool)):
            values['uncached_total_tokens'] = prompt + completion
    return {
        'available': bool(usage.get('available')),
        'incomplete': bool(usage.get('incomplete')) or not bool(usage.get('available')),
        'cache_available': False,
        'cache_accounting_incomplete': bool(usage.get('available')),
        'values': values,
        'basis': ('completed native record stages; cache read/write counters '
                  'unavailable until a matching raw step_finish source is observed'),
    }


def _autonomous_record_observed(record):
    """Reject preallocated query rows that contain no execution evidence."""
    if not isinstance(record, dict):
        return False
    if record.get('source_written') is True or record.get('training_verified') is True:
        return True
    if record.get('training_ok_final') is not None or record.get('error') is not None:
        return True
    if isinstance(record.get('seconds'), (int, float)):
        return True
    if isinstance(record.get('audit'), dict) or record.get('committed_candidate') is True:
        return True
    return False


def _autonomous_task_row(task_id, records):
    observed = [record for record in records if _autonomous_record_observed(record)]
    # Native grouped records can repeat a task for each test input.  This
    # smoke has one query per task, but grouping here prevents a future panel
    # from multiplying task count/tokens by query rows.
    if not observed:
        return {
            'task_id': task_id,
            'status': 'pending',
            'record_observed': False,
            'solver_delivered': False,
            'training_verified': None,
            'training_status': 'unknown',
            'protocol_clean': None,
            'seconds': None,
            'seconds_basis': None,
            'tokens': {'available': False, 'incomplete': True, 'values': {}, 'basis': None},
            'error': None,
        }
    # Keep the most informative row for display, preferring an explicit final
    # training outcome and then the latest observed record.
    record = sorted(
        observed,
        key=lambda item: (
            item.get('training_ok_final') is not None,
            item.get('training_verified') is True,
            item.get('source_written') is True,
            item.get('finished_unix', item.get('finish_unix', 0)) or 0,
        ),
    )[-1]
    training_verified = record.get('training_verified')
    if training_verified is True and record.get('training_ok_final') is True:
        training_status = 'passed'
    elif training_verified is True and record.get('training_ok_final') is False:
        training_status = 'failed'
    elif training_verified is False:
        training_status = 'checked_failed'
    else:
        training_status = 'unknown'
    error = record.get('error')
    status = 'failed' if error else 'complete'
    protocol_clean = None
    audit = record.get('audit')
    if isinstance(audit, dict) and isinstance(audit.get('protocol_clean'), bool):
        protocol_clean = audit.get('protocol_clean')
    seconds = _early_seconds(record)
    return {
        'task_id': task_id,
        'status': status,
        'record_observed': True,
        'solver_delivered': record.get('source_written') is True,
        'training_verified': training_verified if isinstance(training_verified, bool) else None,
        'training_status': training_status,
        'protocol_clean': protocol_clean,
        'seconds': seconds,
        'seconds_basis': 'completed native record' if seconds is not None else None,
        'tokens': _autonomous_record_usage(record),
        'error': str(error) if error is not None else None,
    }


def local9b_autonomous_smoke_snapshot(
    *,
    archive_root=None,
    control_root=None,
    run_id=None,
    run_name='local9b_autonomous_smoke',
    title='PUBLIC TRAINING · Local RTX3090 · Qwen3.5-9B autonomous artifact smoke · 2 tasks',
    classification='integration-only artifact delivery smoke',
    provenance=('Corrected fixed setup for a public-training artifact-delivery integration smoke. '
                'The superseded invalid setup is excluded; no public-evaluation accuracy or official ARC score is available.'),
    note=('Solver delivery, training verification, protocol cleanliness, and completed-record '
          'timing/tokens are shown. Empty/preallocated submission rows do not count as completed tasks.'),
):
    """Project the corrected two-task local artifact-delivery smoke.

    This adapter is intentionally strict: only FIXED_DISPATCH_RECEIPT.json,
    the matching frozen plan, and the matching archive are accepted.  The
    initial invalid run is never scanned for task state.  The projection
    exposes training verification and artifact-delivery health, while keeping
    query labels and official ARC scores out of the response.
    """
    archive = Path(archive_root) if archive_root is not None else LOCAL9B_AUTONOMOUS_SMOKE_ARCHIVE
    control = Path(control_root) if control_root is not None else LOCAL9B_AUTONOMOUS_SMOKE_CONTROL
    active_run_id = str(run_id or LOCAL9B_AUTONOMOUS_SMOKE_RUN_ID)
    receipt_path = control / LOCAL9B_AUTONOMOUS_SMOKE_FIXED_RECEIPT
    receipt = read(receipt_path)
    plan = read(archive / 'PLAN.json')
    server_plan = read(archive / 'SERVER_PLAN.json') or {}
    invalid_initial = str(archive.parent / 'opencode_local9b_autonomous_smoke_20260908')
    base = {
        'schema_version': 'opencode-local9b-autonomous-smoke-dashboard-v1',
        'run': run_name,
        'run_id': active_run_id,
        'title': title,
        'scope': 'PUBLIC TRAINING',
        'classification': classification,
        'visible': False,
        'activated': False,
        'fixed_receipt_valid': False,
        'status': 'unavailable',
        'state': {'name': 'unavailable', 'active': False, 'final': False},
        'arc_tasks': False,
        'score_available': False,
        'official_top1_points': None,
        'official_top2_points': None,
        'expected_tasks': 0,
        'completed_tasks': 0,
        'training_verified_tasks': 0,
        'training_passed_tasks': 0,
        'solver_delivered_tasks': 0,
        'protocol_clean_tasks': 0,
        'tasks': [],
        'rows': [],
        'usage': {'available': False, 'incomplete': True, 'values': {}, 'basis': None},
        'time': {
            'completed_item_seconds_total': None,
            'completed_item_seconds_per_task': None,
            'wall_seconds': None,
            'wall_seconds_basis': None,
        },
        'server': {},
        'source': {
            'archive_root': str(archive),
            'control_root': str(control),
            'fixed_receipt': str(receipt_path),
            'invalid_initial_attempt': invalid_initial,
            'query_inputs_in_solver_prompt': True,
            'query_labels_used': False,
            'lifecycle_basis': 'fixed dispatch receipt plus matching plan, terminal markers, records, and local process evidence',
        },
        'provenance': provenance,
        'note': note,
    }
    if not isinstance(receipt, dict) or not isinstance(plan, dict):
        base['activation_reason'] = 'fixed receipt or matching plan is missing'
        return base
    try:
        archive_match = Path(receipt.get('archive', '')).resolve() == archive.resolve()
    except (OSError, TypeError, ValueError):
        archive_match = False
    plan_hash = None
    try:
        plan_hash = hashlib.sha256((archive / 'PLAN.json').read_bytes()).hexdigest()
    except OSError:
        pass
    receipt_valid = (
        archive_match
        and receipt.get('status') == 'dispatched'
        and receipt.get('plan_sha256') == plan_hash
        and plan.get('run_id') == active_run_id
        and receipt.get('training_only') is True
        and receipt.get('public_score_claim') is False
        and str(plan.get('source', '')).lower() == 'arc-agi-2 public training'
    )
    base['fixed_receipt_valid'] = bool(receipt_valid)
    base['source'].update({
        'plan_sha256': plan_hash,
        'receipt_plan_sha256': receipt.get('plan_sha256'),
        'replaces_invalid_smoke': plan.get('replaces_invalid_smoke') or invalid_initial,
        'challenge_sha256': plan.get('challenge_sha256'),
        'task_ids': [str(value) for value in (plan.get('task_ids') or [])],
        'fixed_receipt_status': receipt.get('status'),
    })
    if not receipt_valid:
        base['activation_reason'] = 'fixed receipt does not bind the declared archive, plan, run, or training-only scope'
        return base
    task_ids = [str(value) for value in (plan.get('task_ids') or [])]
    records_payload = read(archive / 'pilot/records.json') or {}
    raw_records = records_payload.get('records') if isinstance(records_payload, dict) else []
    records_by_task = {task_id: [] for task_id in task_ids}
    if isinstance(raw_records, list):
        for record in raw_records:
            if isinstance(record, dict) and str(record.get('task_id')) in records_by_task:
                records_by_task[str(record.get('task_id'))].append(record)
    rows = [_autonomous_task_row(task_id, records_by_task[task_id]) for task_id in task_ids]
    completed = [row for row in rows if row['record_observed']]
    training_passed = [row for row in rows if row['training_status'] == 'passed']
    delivered = [row for row in rows if row['solver_delivered']]
    protocol_clean = [row for row in rows if row['protocol_clean'] is True]
    base['expected_tasks'] = len(task_ids)
    base['completed_tasks'] = len(completed)
    base['training_verified_tasks'] = sum(row['training_verified'] is True for row in rows)
    base['training_passed_tasks'] = len(training_passed)
    base['solver_delivered_tasks'] = len(delivered)
    base['protocol_clean_tasks'] = len(protocol_clean)
    base['tasks'] = rows
    base['rows'] = rows
    metadata = records_payload.get('metadata') if isinstance(records_payload, dict) else {}
    metadata = metadata if isinstance(metadata, dict) else {}
    total_tokens = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
    usage_rows = [row for row in completed if row['tokens'].get('available')]
    # A pending expected task has no measured usage yet.  Compare against the
    # frozen task denominator rather than the number of rows that happened to
    # finish, otherwise a one-of-two smoke can be mislabeled exact.
    usage_incomplete = len(usage_rows) != len(task_ids) or any(
        row['tokens'].get('incomplete') for row in usage_rows
    )
    for row in usage_rows:
        for key in total_tokens:
            value = row['tokens'].get('values', {}).get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                total_tokens[key] += value
    base['usage'] = {
        'available': bool(usage_rows),
        'incomplete': bool(usage_incomplete),
        'values': total_tokens if usage_rows else {},
        'basis': 'completed native record stages; lower bound while any expected task lacks measured usage' if usage_rows else None,
        'counted_tasks': len(usage_rows),
    }
    seconds = [row['seconds'] for row in completed if row['seconds'] is not None]
    base['time'] = {
        'completed_item_seconds_total': sum(seconds) if seconds else None,
        'completed_item_seconds_per_task': sum(seconds) / len(seconds) if seconds else None,
        'wall_seconds': None,
        'wall_seconds_basis': None,
    }
    started = read(archive / 'STARTED.json') or {}
    if not isinstance(started, dict):
        started = {}
    terminal = _autonomous_marker(archive / 'TERMINAL.json') or _autonomous_marker(archive / 'TERMINAL')
    if terminal is None:
        terminal = _autonomous_marker(archive / 'RESULT.json') or _autonomous_marker(archive / 'COMPLETED')
    server_pid = _autonomous_receipt_pid(receipt, 'server')
    controller_pid = _autonomous_receipt_pid(receipt, 'controller')
    server_state = _autonomous_pid_state(server_pid, expected='llama-server') if server_pid is not None else {'status': 'unknown', 'pid': None, 'evidence': 'receipt_pid_missing'}
    controller_state = _autonomous_pid_state(controller_pid, expected='controller.py') if controller_pid is not None else {'status': 'unknown', 'pid': None, 'evidence': 'receipt_pid_missing'}
    live = server_state.get('status') == 'running' or controller_state.get('status') == 'running'
    if isinstance(terminal, dict):
        terminal_status = str(terminal.get('status') or terminal.get('outcome') or '').lower()
        if (terminal_status in {'complete', 'completed', 'success', 'ok'} or not terminal_status) and len(completed) == len(task_ids):
            status = 'complete'
        else:
            status = 'terminal_incomplete'
        terminal_elapsed = terminal.get('elapsed_seconds')
        if (isinstance(terminal_elapsed, (int, float)) and
                not isinstance(terminal_elapsed, bool) and
                math.isfinite(float(terminal_elapsed)) and
                float(terminal_elapsed) >= 0):
            base['time']['wall_seconds'] = float(terminal_elapsed)
            base['time']['wall_seconds_basis'] = 'terminal receipt (startup-inclusive)'
        else:
            # The fixed local controller records terminal time as a unix
            # marker rather than an elapsed field.  Derive startup-inclusive
            # wall time only from the matching STARTED marker, and fail closed
            # for negative/non-finite clocks.
            terminal_unix = terminal.get('unix')
            started_unix = started.get('unix')
            try:
                delta = float(terminal_unix) - float(started_unix)
            except (TypeError, ValueError):
                delta = None
            if (delta is not None and math.isfinite(delta) and delta >= 0):
                base['time']['wall_seconds'] = delta
                base['time']['wall_seconds_basis'] = 'terminal unix minus STARTED unix (startup-inclusive)'
    elif live:
        status = 'running'
    elif completed:
        status = 'incomplete'
    else:
        status = 'unknown'
    base['status'] = status
    base['state'] = {'name': status, 'active': status == 'running', 'final': status in {'complete', 'terminal_incomplete', 'incomplete'}}
    base['visible'] = True
    base['activated'] = True
    base['server'] = {
        'model': server_plan.get('model') or 'Qwen3.5-9B Q4_K_M',
        'quantization': server_plan.get('model_quantization') or 'Q4_K_M',
        'device': 'local RTX3090',
        'parallel_slots': plan.get('concurrency') or metadata.get('concurrency') or server_plan.get('parallel_slots'),
        'ready_unix': (read(archive / 'SERVER_READY.json') or {}).get('unix') if isinstance(read(archive / 'SERVER_READY.json'), dict) else None,
        'server_process': server_state,
        'controller_process': controller_state,
    }
    base['source']['started_unix'] = started.get('unix') or metadata.get('started_unix')
    base['source']['record_count'] = len(raw_records) if isinstance(raw_records, list) else 0
    return base


def _native_repl_marker(root, *names):
    """Return the first present lifecycle marker under an explicit run root."""
    for name in names:
        marker = _autonomous_marker(Path(root) / name)
        if isinstance(marker, dict):
            return marker, str(name)
    return None, None


def _native_repl_plan_hash(path):
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def _native_repl_task_rows(archive, task_ids):
    payload = read(Path(archive) / 'pilot/records.json') or {}
    raw_records = payload.get('records') if isinstance(payload, dict) else []
    by_task = {str(task_id): [] for task_id in task_ids}
    if isinstance(raw_records, list):
        for record in raw_records:
            if not isinstance(record, dict):
                continue
            task_id = str(record.get('task_id'))
            if task_id in by_task:
                by_task[task_id].append(record)
    return (
        [_autonomous_task_row(str(task_id), by_task[str(task_id)]) for task_id in task_ids],
        payload if isinstance(payload, dict) else {},
        len(raw_records) if isinstance(raw_records, list) else 0,
    )


def _native_repl_token_values(token_data):
    """Normalize one native provider token payload without double counting.

    OpenCode's native stream reports ``input`` (uncached prompt), ``output``
    (completion), and ``cache.read`` separately.  The provider ``total``
    includes the cache read, so the dashboard keeps both prompt components
    and never adds ``reasoning`` to completion a second time.
    """
    if not isinstance(token_data, dict):
        return None
    prompt_uncached = _early_number(token_data.get(
        'input', token_data.get('prompt_tokens', token_data.get('input_tokens'))
    ))
    completion = _early_number(token_data.get(
        'output', token_data.get('completion_tokens', token_data.get('output_tokens'))
    ))
    reasoning = _early_number(token_data.get('reasoning', token_data.get('reasoning_tokens')))
    cache = token_data.get('cache')
    cache_read = None
    cache_write = None
    cache_available = False
    if isinstance(cache, dict):
        cache_read = _early_number(cache.get('read', cache.get('read_tokens')))
        cache_write = _early_number(cache.get('write', cache.get('write_tokens')))
        cache_available = any(
            key in cache for key in ('read', 'read_tokens', 'write', 'write_tokens')
        )
    else:
        # A few provider adapters flatten the cache fields.  Accept those
        # shapes, but keep cache_available false when neither shape is present.
        flat_read = token_data.get('cached_prompt_tokens', token_data.get('cache_read'))
        flat_write = token_data.get('cache_write_tokens', token_data.get('cache_write'))
        if flat_read is not None or flat_write is not None:
            cache_read = _early_number(flat_read)
            cache_write = _early_number(flat_write)
            cache_available = True
    prompt_total = prompt_uncached + (cache_read or 0)
    total = _early_number(token_data.get('total', token_data.get('total_tokens')))
    if not total:
        total = prompt_total + completion
    values = {
        'prompt_tokens': prompt_total,
        'prompt_tokens_uncached': prompt_uncached,
        'completion_tokens': completion,
        'uncached_total_tokens': prompt_uncached + completion,
        'total_tokens': total,
        'reasoning_tokens': reasoning,
    }
    if cache_available:
        values['cached_prompt_tokens'] = cache_read or 0
        values['cache_write_tokens'] = cache_write or 0
    return {
        'values': values,
        'cache_available': cache_available,
        'cache_accounting_incomplete': not cache_available,
    }


def _native_repl_token_streams_match(record_tokens, raw_tokens):
    """Whether record and raw streams describe the same uncached work."""
    record_values = record_tokens.get('values') if isinstance(record_tokens, dict) else {}
    raw_values = raw_tokens.get('values') if isinstance(raw_tokens, dict) else {}
    if not isinstance(record_values, dict) or not isinstance(raw_values, dict):
        return False
    record_prompt = record_values.get('prompt_tokens_uncached', record_values.get('prompt_tokens'))
    raw_prompt = raw_values.get('prompt_tokens_uncached')
    record_completion = record_values.get('completion_tokens')
    raw_completion = raw_values.get('completion_tokens')
    return (
        isinstance(record_prompt, (int, float)) and not isinstance(record_prompt, bool)
        and isinstance(raw_prompt, (int, float)) and not isinstance(raw_prompt, bool)
        and isinstance(record_completion, (int, float)) and not isinstance(record_completion, bool)
        and isinstance(raw_completion, (int, float)) and not isinstance(raw_completion, bool)
        and record_prompt == raw_prompt
        and record_completion == raw_completion
    )


def _native_repl_partial_cache_merge(record_tokens, raw_tokens):
    """Retain cache reads when a raw tail covers only part of a record.

    Final native records can include compaction/setup steps that are absent
    from the bounded raw tail.  In that case exact stream reconciliation is
    impossible, but the task-local raw stream still provides a useful lower
    bound on cached reads.  Combine that cache lower bound with the record's
    complete uncached input/output totals and mark the result incomplete.
    """
    record_values = record_tokens.get('values') if isinstance(record_tokens, dict) else {}
    raw_values = raw_tokens.get('values') if isinstance(raw_tokens, dict) else {}
    if not isinstance(record_values, dict) or not isinstance(raw_values, dict):
        return None
    if not raw_tokens.get('cache_available'):
        return None
    record_prompt = record_values.get('prompt_tokens_uncached', record_values.get('prompt_tokens'))
    record_completion = record_values.get('completion_tokens')
    raw_prompt = raw_values.get('prompt_tokens_uncached')
    raw_completion = raw_values.get('completion_tokens')
    cached_read = raw_values.get('cached_prompt_tokens')
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool)
               for value in (record_prompt, record_completion, raw_prompt,
                             raw_completion, cached_read)):
        return None
    # A raw tail is safe to use as a lower bound only when it is a subset of
    # the record's task-local uncached/completion counters.  Never merge a
    # different execution or an out-of-order stream into the final record.
    if raw_prompt > record_prompt or raw_completion > record_completion:
        return None
    base_uncached_total = record_values.get('uncached_total_tokens')
    if not isinstance(base_uncached_total, (int, float)) or isinstance(base_uncached_total, bool):
        base_uncached_total = record_prompt + record_completion
    merged = dict(record_tokens)
    merged_values = dict(record_values)
    merged_values['prompt_tokens'] = record_prompt + cached_read
    merged_values['cached_prompt_tokens'] = cached_read
    if isinstance(raw_values.get('cache_write_tokens'), (int, float)):
        merged_values['cache_write_tokens'] = raw_values['cache_write_tokens']
    merged_values['total_tokens'] = base_uncached_total + cached_read
    merged['values'] = merged_values
    merged['cache_available'] = True
    merged['cache_accounting_incomplete'] = True
    merged['incomplete'] = True
    merged['basis'] = (
        'completed native record uncached totals plus bounded raw cache reads; '
        'raw stream coverage is incomplete, so totals are a lower bound'
    )
    return merged


def _native_repl_live_evidence(archive, task_id, *, started_unix=None, max_bytes=524288):
    """Read bounded event metadata for one still-running native task.

    The raw OpenCode stream contains model text, tool arguments, and grids.
    Only event type/timestamps and completed-step token counters are retained
    here; no content is copied into the dashboard response.  A task record can
    lag the sandbox stream, so this gives the live card an honest ``running``
    row without promoting it to a completed task.
    """
    task_root = Path(archive) / 'pilot' / 'scratch' / f'scratch_{task_id}' / '.sandbox'
    candidates = (task_root / 'opencode.raw.stdout', task_root / 'opencode.events.jsonl')
    event_path = next((path for path in candidates if path.is_file()), None)
    result = {
        'available': False,
        'event_count': 0,
        'finished_step_count': 0,
        'latest_event_type': None,
        'latest_event_unix': None,
        'latest_event_age_seconds': None,
        'tokens': {'available': False, 'incomplete': True, 'values': {}, 'basis': None},
    }
    if event_path is None:
        return result
    try:
        size = event_path.stat().st_size
        with event_path.open('rb') as handle:
            if size > max_bytes:
                handle.seek(size - max_bytes)
            data = handle.read(max_bytes)
    except OSError:
        return result
    value_keys = (
        'prompt_tokens', 'prompt_tokens_uncached', 'cached_prompt_tokens',
        'cache_write_tokens', 'completion_tokens', 'uncached_total_tokens',
        'total_tokens', 'reasoning_tokens',
    )
    values = {key: 0 for key in value_keys}
    seen_steps = set()
    latest_unix = None
    latest_type = None
    observed = False
    cache_accounting_incomplete = False
    cache_observed = False
    for ordinal, line in enumerate(data.splitlines()):
        try:
            event = json.loads(line)
        except (TypeError, ValueError):
            continue
        if not isinstance(event, dict):
            continue
        event_type = str(event.get('type') or '')
        if not event_type:
            continue
        observed = True
        result['event_count'] += 1
        latest_type = event_type
        timestamp = event.get('timestamp')
        try:
            event_unix = float(timestamp) / 1000.0
            if not math.isfinite(event_unix):
                event_unix = None
        except (TypeError, ValueError):
            event_unix = None
        if event_unix is not None and (latest_unix is None or event_unix >= latest_unix):
            latest_unix = event_unix
            latest_type = event_type
        if event_type != 'step_finish':
            continue
        part = event.get('part') if isinstance(event.get('part'), dict) else {}
        step_key = part.get('id') or event.get('id') or f'{timestamp}:{ordinal}'
        if step_key in seen_steps:
            continue
        seen_steps.add(step_key)
        result['finished_step_count'] += 1
        token_data = part.get('tokens') if isinstance(part.get('tokens'), dict) else event.get('tokens')
        if not isinstance(token_data, dict):
            continue
        normalized = _native_repl_token_values(token_data)
        if normalized is None:
            cache_accounting_incomplete = True
            continue
        cache_observed = cache_observed or normalized['cache_available']
        cache_accounting_incomplete = (
            cache_accounting_incomplete or normalized['cache_accounting_incomplete']
        )
        for key in value_keys:
            value = normalized['values'].get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                values[key] += value
    if not observed:
        return result
    result['available'] = True
    result['latest_event_type'] = latest_type
    result['latest_event_unix'] = latest_unix
    if latest_unix is not None:
        result['latest_event_age_seconds'] = max(0.0, time.time() - latest_unix)
    if result['finished_step_count'] and any(values.values()):
        result['tokens'] = {
            'available': True,
            'incomplete': True,
            'values': values,
            'cache_available': cache_observed,
            'cache_accounting_incomplete': cache_accounting_incomplete,
            'basis': ('bounded raw step_finish events; lower bound while task is live'
                      + ('; cache counters observed' if cache_observed
                         else '; cache counters unavailable')),
        }
    return result


def _native_repl_apply_live_evidence(rows, archive, *, started_unix=None):
    live_count = 0
    for row in rows:
        # Completed records are allowed a larger bounded read so a terminal
        # event stream can reconcile after its final compaction steps.  Live
        # rows retain the smaller tail read for dashboard responsiveness.
        evidence = _native_repl_live_evidence(
            archive,
            row.get('task_id'),
            started_unix=started_unix,
            max_bytes=2 * 1024 * 1024 if row.get('record_observed') else 524288,
        )
        row['live_evidence'] = evidence
        if not evidence.get('available'):
            continue
        was_unfinished = row.get('status') in {'pending', 'running'}
        if was_unfinished:
            live_count += 1
        if row.get('status') == 'pending':
            row['status'] = 'running'
            latest_unix = evidence.get('latest_event_unix')
            elapsed = None
            if latest_unix is not None and started_unix is not None:
                try:
                    candidate = float(latest_unix) - float(started_unix)
                    if math.isfinite(candidate) and candidate >= 0:
                        elapsed = candidate
                except (TypeError, ValueError):
                    pass
            row['seconds'] = elapsed
            row['seconds_basis'] = 'latest raw event minus STARTED unix (live)'
        raw_tokens = evidence.get('tokens') or {}
        if raw_tokens.get('available'):
            current_tokens = row.get('tokens') or {}
            if not current_tokens.get('available'):
                row['tokens'] = raw_tokens
            elif _native_repl_token_streams_match(current_tokens, raw_tokens):
                # The completed record and raw step stream describe the same
                # execution.  Take cache-inclusive counters from the raw
                # stream, while retaining the record's completion-scope flag;
                # never add both views together.
                merged = dict(raw_tokens)
                merged['incomplete'] = bool(
                    current_tokens.get('incomplete') or raw_tokens.get('incomplete')
                )
                # The matching raw stream is the authoritative cache source;
                # a record's prior ``cache_accounting_incomplete`` flag is
                # precisely what this merge resolves.  Keep the separate
                # ``incomplete`` flag for completed-step/interrupt scope.
                merged['cache_accounting_incomplete'] = bool(
                    raw_tokens.get('cache_accounting_incomplete')
                )
                merged['basis'] = (
                    'completed native record stages plus matching raw step_finish '
                    'cache counters; same task stream counted once'
                )
                row['tokens'] = merged
            else:
                partial = _native_repl_partial_cache_merge(current_tokens, raw_tokens)
                if partial is not None:
                    row['tokens'] = partial
                    continue
                # A lagging or truncated raw tail must not be mixed into a
                # completed record.  Keep the record totals and disclose that
                # its cache component could not be reconciled.
                retained = dict(current_tokens)
                retained['cache_accounting_incomplete'] = True
                retained['basis'] = (
                    str(retained.get('basis') or 'completed native record stages')
                    + '; raw step_finish counters did not match record'
                )
                row['tokens'] = retained
    return live_count


def _native_repl_arm_status(root, task_ids, *, allow_plan=False):
    """Project one pair arm from explicit markers and native records.

    A PLAN alone is deliberately insufficient to claim an arm queued or
    running.  The controller writes one of the small lifecycle markers before
    inference; records are used only for task-level progress and training
    verification, never for an ARC score.
    """
    root = Path(root)
    started, started_name = _native_repl_marker(root, 'STARTED.json', 'STARTED')
    ready, ready_name = _native_repl_marker(root, 'SERVER_READY.json', 'SERVER_READY')
    terminal, terminal_name = _native_repl_marker(root, 'TERMINAL.json', 'TERMINAL', 'RESULT.json', 'RESULT')
    queued, queued_name = _native_repl_marker(
        root, 'QUEUED.json', 'CONTROL_QUEUED.json', 'QUEUE.json',
        'DISPATCH_RECEIPT.json', 'DISPATCH.json',
    )
    invalid_marker, invalid_name = _native_repl_marker(
        root, 'KNOWN_INTEGRATION_INVALID.json', 'INVALID_SETUP.json',
    )
    rows, records_payload, record_count = _native_repl_task_rows(root, task_ids)
    started_unix = (started or {}).get('unix') if isinstance(started, dict) else None
    live_count = _native_repl_apply_live_evidence(rows, root, started_unix=started_unix)
    observed_rows = [row for row in rows if row.get('record_observed')]
    # A task record may lag its sandbox stream.  Include bounded raw
    # step_finish totals for live rows, but each task contributes through only
    # one row so records and raw events are never summed twice.
    usage_rows = [row for row in rows if row.get('tokens', {}).get('available')]
    value_keys = (
        'prompt_tokens', 'prompt_tokens_uncached', 'cached_prompt_tokens',
        'cache_write_tokens', 'completion_tokens', 'uncached_total_tokens',
        'total_tokens', 'reasoning_tokens',
    )
    values = {key: 0 for key in value_keys}
    usage_incomplete = len(usage_rows) != len(task_ids) or any(
        row.get('tokens', {}).get('incomplete')
        or row.get('tokens', {}).get('cache_accounting_incomplete')
        for row in usage_rows
    )
    cache_rows = [row for row in usage_rows if row.get('tokens', {}).get('cache_available')]
    for row in usage_rows:
        for key in values:
            value = row.get('tokens', {}).get('values', {}).get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                values[key] += value
    usage = {
        'available': bool(usage_rows),
        'incomplete': bool(usage_incomplete),
        'values': values if usage_rows else {},
        'basis': ('completed native record stages plus bounded raw step_finish '
                  'events; lower bound while record usage scope is partial or '
                  'any expected task lacks final usage; cache-inclusive only '
                  'where raw counters reconcile') if usage_rows else None,
        'counted_tasks': len(usage_rows),
        'cache_available': bool(cache_rows),
        'cache_accounting_incomplete': bool(usage_rows) and any(
            row.get('tokens', {}).get('cache_accounting_incomplete')
            for row in usage_rows
        ),
    }
    seconds = [row.get('seconds') for row in observed_rows if row.get('seconds') is not None]
    status_text = str((terminal or {}).get('status') or (terminal or {}).get('outcome') or '').lower()
    if invalid_marker is not None:
        status = 'invalid_setup'
    elif terminal is not None:
        if status_text in {'complete', 'completed', 'success', 'ok', ''}:
            status = 'complete' if len(observed_rows) == len(task_ids) else 'terminal_incomplete'
        else:
            status = 'terminal_incomplete'
    elif started is not None or ready is not None or observed_rows:
        status = 'running'
    elif queued is not None:
        status = 'queued'
    else:
        status = 'prepared' if allow_plan else 'not_started'
    terminal_unix = (terminal or {}).get('unix') if isinstance(terminal, dict) else None
    wall_seconds = (terminal or {}).get('elapsed_seconds') if isinstance(terminal, dict) else None
    wall_basis = 'terminal receipt (startup-inclusive)' if isinstance(wall_seconds, (int, float)) else None
    if wall_seconds is None:
        if terminal is not None:
            try:
                delta = float(terminal_unix) - float(started_unix)
                if math.isfinite(delta) and delta >= 0:
                    wall_seconds = delta
                    wall_basis = 'terminal unix minus STARTED unix (startup-inclusive)'
            except (TypeError, ValueError):
                pass
        elif started_unix is not None:
            try:
                delta = time.time() - float(started_unix)
                if math.isfinite(delta) and delta >= 0:
                    wall_seconds = delta
                    wall_basis = 'observation unix minus STARTED unix (startup-inclusive; live)'
            except (TypeError, ValueError):
                pass
    server_pid = None
    controller_pid = None
    for marker in (ready, started, terminal):
        if not isinstance(marker, dict):
            continue
        server_pid = server_pid or marker.get('server_pid') or marker.get('server_pid')
        controller_pid = controller_pid or marker.get('controller_pid') or marker.get('pid')
    server_state = (
        _autonomous_pid_state(server_pid, expected='llama-server')
        if server_pid is not None else {'status': 'unknown', 'pid': None, 'evidence': 'marker_pid_missing'}
    )
    controller_state = (
        _autonomous_pid_state(controller_pid)
        if controller_pid is not None else {'status': 'unknown', 'pid': None, 'evidence': 'marker_pid_missing'}
    )
    return {
        'status': status,
        'active': status == 'running',
        'final': status in {'complete', 'terminal_incomplete'},
        'started': started is not None,
        'server_ready': ready is not None,
        'terminal': terminal is not None,
        'invalid_setup': invalid_marker is not None,
        'invalid_marker': invalid_name,
        'queued_evidence': queued is not None,
        'lifecycle_marker': invalid_name or terminal_name or started_name or ready_name or queued_name,
        'rows': rows,
        'records': records_payload,
        'record_count': record_count,
        'live_tasks': live_count,
        'completed_tasks': len(observed_rows),
        'training_verified_tasks': sum(row.get('training_verified') is True for row in rows),
        'training_passed_tasks': sum(row.get('training_status') == 'passed' for row in rows),
        'solver_delivered_tasks': sum(row.get('solver_delivered') is True for row in rows),
        'protocol_clean_tasks': sum(row.get('protocol_clean') is True for row in rows),
        'usage': usage,
        'time': {
            'completed_item_seconds_total': sum(seconds) if seconds else None,
            'completed_item_seconds_per_task': sum(seconds) / len(seconds) if seconds else None,
            'wall_seconds': wall_seconds if isinstance(wall_seconds, (int, float)) else None,
            'wall_seconds_basis': wall_basis,
        },
        'server_process': server_state,
        'controller_process': controller_state,
    }


def _native_repl_direct_arm_status(archive, queue_root, task_ids):
    """Project the explicitly dispatched direct-prompt arm.

    The direct arm has a separate queue controller.  Its frozen PLAN is not
    enough to make it queued: the dashboard requires the controller's
    positive PID dispatch receipt, a matching PAIR_PLAN hash/root, and a
    queued/running STATUS marker.  Once the arm writes its own lifecycle
    markers, those records take precedence over the queue status.
    """
    archive = Path(archive)
    queue_root = Path(queue_root)
    plan = read(archive / 'PLAN.json') or {}
    dispatch = read(queue_root / 'DISPATCH.json') or {}
    pair_plan = read(queue_root / 'PAIR_PLAN.json') or {}
    queue_status = read(queue_root / 'STATUS.json') or {}
    plan_hash = _native_repl_plan_hash(archive / 'PLAN.json')
    pair_plan_hash = _native_repl_plan_hash(queue_root / 'PAIR_PLAN.json')
    arms = pair_plan.get('arms') if isinstance(pair_plan, dict) else []
    arm_binding = arms[0] if isinstance(arms, list) and len(arms) == 1 and isinstance(arms[0], dict) else {}
    task_ids = [str(value) for value in (plan.get('task_ids') or task_ids)]
    plan_valid = (
        isinstance(plan, dict)
        and plan.get('run_id') == LOCAL9B_NATIVE_REPL_DIRECT_RUN_ID
        and str(plan.get('source', '')).lower() == 'arc-agi-2 public training'
        and plan.get('query_labels_provided') is False
        and bool(task_ids)
        and isinstance(pair_plan, dict)
        and pair_plan.get('schema') == 'local9b-native-repl-pair-v1'
        and arm_binding.get('root') == str(archive)
        and arm_binding.get('plan_sha256') == plan_hash
    )
    dispatch_valid = (
        isinstance(dispatch, dict)
        and str(dispatch.get('status') or '') == 'queue_controller_dispatched'
        and isinstance(dispatch.get('pid'), int)
        and dispatch.get('pid') > 0
        and dispatch.get('pair_plan_sha256') == pair_plan_hash
        and dispatch.get('predecessor') == LOCAL9B_NATIVE_REPL_PAIR_RUN_ID
    )
    arm = _native_repl_arm_status(archive, task_ids, allow_plan=plan_valid)
    declared_queue_status = str((queue_status or {}).get('status') or '').lower()
    explicit_queue = dispatch_valid and declared_queue_status in {'queued', 'running', 'complete', 'completed', 'terminal', 'failed'}
    if not plan_valid:
        status = 'invalid_metadata'
    elif arm.get('invalid_setup'):
        status = 'invalid_setup'
    elif arm.get('started') or arm.get('terminal'):
        status = arm.get('status')
    elif explicit_queue:
        status = 'running' if declared_queue_status == 'running' else 'queued' if declared_queue_status == 'queued' else 'terminal_incomplete'
    else:
        status = 'prepared'
    visible = bool(plan_valid and explicit_queue and status != 'invalid_setup')
    return {
        'name': 'native_repl_direct',
        'label': 'native REPL · direct prompt',
        'status': status,
        'active': status == 'running',
        'final': status in {'complete', 'terminal_incomplete'},
        'visible': visible,
        'dispatch_valid': dispatch_valid,
        'plan_valid': plan_valid,
        'queue_status': declared_queue_status or None,
        'queue_waiting_for': (queue_status or {}).get('waiting_for') if isinstance(queue_status, dict) else None,
        'dispatch_pid': dispatch.get('pid') if isinstance(dispatch, dict) else None,
        'rows': arm.get('rows') or [],
        'completed_tasks': arm.get('completed_tasks', 0),
        'live_tasks': arm.get('live_tasks', 0),
        'training_verified_tasks': arm.get('training_verified_tasks', 0),
        'training_passed_tasks': arm.get('training_passed_tasks', 0),
        'solver_delivered_tasks': arm.get('solver_delivered_tasks', 0),
        'protocol_clean_tasks': arm.get('protocol_clean_tasks', 0),
        'usage': arm.get('usage') or {'available': False, 'incomplete': True, 'values': {}, 'basis': None},
        'time': arm.get('time') or {
            'completed_item_seconds_total': None,
            'completed_item_seconds_per_task': None,
            'wall_seconds': None,
            'wall_seconds_basis': None,
        },
        'source': {
            'archive_root': str(archive),
            'queue_root': str(queue_root),
            'plan_sha256': plan_hash,
            'pair_plan_sha256': pair_plan_hash,
            'dispatch_status': dispatch.get('status') if isinstance(dispatch, dict) else None,
            'status_asof_unix': queue_status.get('unix') if isinstance(queue_status, dict) else None,
            'waiting_for': (queue_status or {}).get('waiting_for') if isinstance(queue_status, dict) else None,
            'prompt_factor': '--rlm-native-repl-prompt direct',
        },
        'activation_reason': None if visible else (
            'waiting for a matching direct-arm dispatch/queue receipt'
            if plan_valid else 'direct-arm plan, pair binding, or training-only metadata is invalid'
        ),
    }


def local9b_native_repl_snapshot(
    *, archive_root=None, control_root=None,
    run_id=None, control_run_id=None,
):
    """Project the native-REPL treatment and its queued same-runtime control.

    This is a public-training, two-task diagnostic.  The treatment archive is
    activated only by an observed STARTED/SERVER_READY/terminal marker; a
    frozen plan by itself remains hidden.  The response intentionally has no
    prediction, label, or official-score fields beyond explicit ``None``
    values so the card cannot be mistaken for a public ARC evaluation.
    """
    archive = Path(archive_root) if archive_root is not None else LOCAL9B_NATIVE_REPL_ARCHIVE
    control = Path(control_root) if control_root is not None else LOCAL9B_NATIVE_REPL_CONTROL
    control_archive = LOCAL9B_NATIVE_REPL_CONTROL_ARCHIVE
    # The control PLAN is mirrored under eval_out for dashboard provenance,
    # while its runtime markers/records are archived on 8T.  Do not select the
    # archive merely because its frozen PLAN exists; switch only when it has
    # explicit lifecycle or record evidence.  This keeps prepared state inert
    # and also makes the adapter fixture-friendly.
    control_runtime = control
    for marker_name in (
        'STARTED.json', 'SERVER_READY.json', 'TERMINAL.json', 'QUEUED.json',
        'CONTROL_QUEUED.json', 'DISPATCH_RECEIPT.json',
        'KNOWN_INTEGRATION_INVALID.json', 'INVALID_SETUP.json',
        'pilot/records.json',
    ):
        if (control_archive / marker_name).exists():
            control_runtime = control_archive
            break
    pair_root = LOCAL9B_NATIVE_REPL_PAIR_ARCHIVE
    native_id = str(run_id or LOCAL9B_NATIVE_REPL_RUN_ID)
    control_id = str(control_run_id or LOCAL9B_NATIVE_REPL_CONTROL_RUN_ID)
    native_plan = read(archive / 'PLAN.json')
    control_plan = read(control / 'PLAN.json') or read(control_runtime / 'PLAN.json')
    server_plan = read(archive / 'SERVER_PLAN.json') or read(control / 'SERVER_PLAN.json') or {}
    if not isinstance(native_plan, dict):
        native_plan = {}
    if not isinstance(control_plan, dict):
        control_plan = {}
    task_ids = [str(value) for value in (native_plan.get('task_ids') or control_plan.get('task_ids') or [])]
    native_task_ids = [str(value) for value in (native_plan.get('task_ids') or [])]
    control_task_ids = [str(value) for value in (control_plan.get('task_ids') or [])]
    plan_valid = (
        native_plan.get('run_id') == native_id
        and control_plan.get('run_id') == control_id
        and bool(task_ids)
        and native_task_ids == task_ids
        and (not control_task_ids or control_task_ids == task_ids)
        and str(native_plan.get('source', '')).lower() == 'arc-agi-2 public training'
        and str(control_plan.get('source', native_plan.get('source', ''))).lower() == 'arc-agi-2 public training'
        and native_plan.get('query_labels_provided') is False
        and control_plan.get('query_labels_provided', False) is False
    )
    native = _native_repl_arm_status(archive, task_ids, allow_plan=plan_valid)
    # The control arm is intentionally not inferred from the frozen plan.  It
    # becomes queued only after the controller writes an explicit marker after
    # the native treatment reaches its terminal boundary.
    control_arm = _native_repl_arm_status(control_runtime, task_ids, allow_plan=False)
    direct_arm = _native_repl_direct_arm_status(
        LOCAL9B_NATIVE_REPL_DIRECT_ARCHIVE,
        LOCAL9B_NATIVE_REPL_DIRECT_QUEUE,
        task_ids,
    )
    pair_invalid, pair_invalid_name = _native_repl_marker(
        pair_root, 'KNOWN_INTEGRATION_INVALID.json', 'INVALID_SETUP.json'
    )
    native_started = native['started'] or native['server_ready'] or native['terminal']
    explicit_lifecycle = (
        native_started
        or control_arm['queued_evidence'] or control_arm['started'] or control_arm['terminal']
        or direct_arm.get('visible')
    )
    invalid_setup = native.get('invalid_setup') or control_arm.get('invalid_setup') or pair_invalid is not None
    base_status = 'prepared'
    if invalid_setup:
        base_status = 'invalid_setup'
    elif explicit_lifecycle and not plan_valid:
        base_status = 'invalid_metadata'
    elif explicit_lifecycle:
        if native['status'] == 'running':
            base_status = 'running'
        elif control_arm['status'] in {'queued', 'running'}:
            base_status = 'running'
        elif direct_arm.get('status') in {'queued', 'running'}:
            base_status = 'running'
        elif control_arm['status'] == 'complete' and native['status'] == 'complete':
            base_status = 'complete'
        elif native['status'] in {'complete', 'terminal_incomplete'}:
            base_status = 'terminal_incomplete' if native['status'] == 'terminal_incomplete' else 'native_complete_control_pending'
        else:
            base_status = native['status']
    native_rows = native['rows']
    current_rows = native_rows if native['status'] in {'running', 'complete', 'terminal_incomplete'} else control_arm['rows']
    expected = len(task_ids)
    total_usage = native['usage'] if native['completed_tasks'] else control_arm['usage']
    base = {
        'schema_version': 'opencode-local9b-native-repl-pair-dashboard-v1',
        'run': 'local9b_native_repl_pair',
        'run_id': native_id,
        'control_run_id': control_id,
        'title': 'PUBLIC TRAINING · Local RTX3090 · Qwen3.5-9B native persistent REPL · 2 tasks',
        'scope': 'PUBLIC TRAINING',
        'classification': 'native persistent REPL adoption diagnostic',
        'visible': bool(explicit_lifecycle and plan_valid and not invalid_setup),
        'activated': bool(explicit_lifecycle and plan_valid and not invalid_setup),
        'status': base_status if (plan_valid or not explicit_lifecycle) and not invalid_setup else ('invalid_setup' if invalid_setup else 'invalid_metadata'),
        'state': {
            'name': base_status if (plan_valid or not explicit_lifecycle) and not invalid_setup else ('invalid_setup' if invalid_setup else 'invalid_metadata'),
            'active': base_status == 'running' and plan_valid and not invalid_setup,
            'final': base_status in {'complete', 'terminal_incomplete'},
        },
        'arc_tasks': False,
        'score_available': False,
        'official_top1_points': None,
        'official_top2_points': None,
        'expected_tasks': expected,
        'completed_tasks': native['completed_tasks'] if native['status'] != 'prepared' else 0,
        'live_tasks': native['live_tasks'],
        'training_verified_tasks': native['training_verified_tasks'],
        'training_passed_tasks': native['training_passed_tasks'],
        'solver_delivered_tasks': native['solver_delivered_tasks'],
        'protocol_clean_tasks': native['protocol_clean_tasks'],
        'tasks': current_rows,
        'rows': current_rows,
        'usage': total_usage,
        'time': native['time'],
        'concurrency': native_plan.get('concurrency') or control_plan.get('concurrency') or server_plan.get('parallel_slots') or 2,
        'server': {
            'model': server_plan.get('model') or 'Qwen3.5-9B Q4_K_M',
            'quantization': server_plan.get('model_quantization') or 'Q4_K_M',
            'device': 'local RTX3090',
            'parallel_slots': server_plan.get('parallel_slots') or 2,
            'fresh_cold_per_arm': True,
            'native': {
                'status': native['status'],
                'server_ready': native['server_ready'],
                'process': native['server_process'],
            },
            'control': {
                'status': control_arm['status'],
                'server_ready': control_arm['server_ready'],
                'process': control_arm['server_process'],
            },
        },
        'arms': [
            {'name': 'native_repl', 'label': 'native persistent REPL', **{key: native[key] for key in ('status', 'completed_tasks', 'training_verified_tasks', 'training_passed_tasks', 'rows', 'time', 'usage')}},
            {'name': 'control', 'label': 'same-runtime control (queued after native)', **{key: control_arm[key] for key in ('status', 'completed_tasks', 'training_verified_tasks', 'training_passed_tasks', 'rows', 'time', 'usage')}},
            direct_arm,
        ],
        'direct_arm': direct_arm,
        'source': {
            'archive_root': str(archive),
            'control_root': str(control_runtime),
            'control_metadata_root': str(control),
            'native_plan_sha256': _native_repl_plan_hash(archive / 'PLAN.json'),
            'control_plan_sha256': _native_repl_plan_hash(control / 'PLAN.json'),
            'challenge_sha256': native_plan.get('challenge_sha256') or control_plan.get('challenge_sha256'),
            'task_ids': task_ids,
            'query_inputs_in_solver_prompt': True,
            'query_labels_used': False,
            'lifecycle_basis': 'explicit STARTED/SERVER_READY/TERMINAL or queued marker; frozen plans alone stay hidden',
            'native_marker': native.get('lifecycle_marker'),
            'control_marker': control_arm.get('lifecycle_marker'),
            'pair_root': str(pair_root),
            'pair_invalid_marker': pair_invalid_name,
            'direct_archive_root': str(LOCAL9B_NATIVE_REPL_DIRECT_ARCHIVE),
            'direct_queue_root': str(LOCAL9B_NATIVE_REPL_DIRECT_QUEUE),
            'direct_plan_sha256': direct_arm['source'].get('plan_sha256'),
            'direct_dispatch_valid': direct_arm.get('dispatch_valid'),
        },
        'provenance': (
            'Two public-training tasks on a local RTX3090 Qwen3.5-9B Q4_K_M. '
            'The native persistent-REPL treatment runs first; a fresh same-runtime '
            'control is queued afterward, with a separately queued direct-prompt '
            'native arm. This is an adoption/timing diagnostic, '
            'not a public ARC evaluation.'
        ),
        'note': (
            'Training verification, solver delivery, per-task timing, and lower-bound '
            'provider usage are shown when records exist. No query labels, predictions, '
            'official accuracy, or ARC score are read into this panel.'
        ),
    }
    if invalid_setup:
        base['activation_reason'] = 'run was marked KNOWN_INTEGRATION_INVALID; setup failure is hidden from the training result card'
    elif not plan_valid:
        base['activation_reason'] = 'native/control plans are missing, mismatched, or not training-only'
    elif not explicit_lifecycle:
        base['activation_reason'] = 'waiting for explicit native dispatch/start marker'
    elif base_status == 'native_complete_control_pending':
        base['activation_reason'] = 'native treatment terminal; waiting for explicit control queue marker'
    return base


def local9b_state_ledger_snapshot():
    """Project the optional local REPL state-ledger training diagnostic.

    The ledger flag is the only intended treatment difference from the fixed
    two-task autonomous smoke.  This remains a public-training integration
    diagnostic with no ARC score and uses the same fixed-receipt gate.
    """
    result = local9b_autonomous_smoke_snapshot(
        archive_root=LOCAL9B_STATE_LEDGER_ARCHIVE,
        control_root=LOCAL9B_STATE_LEDGER_CONTROL,
        run_id=LOCAL9B_STATE_LEDGER_RUN_ID,
        run_name='local9b_state_ledger_smoke',
        title='PUBLIC TRAINING · Local RTX3090 · Qwen3.5-9B REPL state-ledger diagnostic · 2 tasks',
        classification='reasoning-efficiency integration diagnostic',
        provenance=(
            'Public-training two-task integration diagnostic for the optional '
            'REPL state ledger. It compares the baseline autonomous artifact '
            'contract with persisted ledger state; no public-evaluation accuracy '
            'or official ARC score is available.'
        ),
        note=(
            'The state-ledger flag is the sole planned treatment change. '
            'Solver delivery, training verification, protocol cleanliness, '
            'completed-record timing and tokens remain separate signals; '
            'preallocated rows do not count as completed tasks.'
        ),
    )
    plan = read(LOCAL9B_STATE_LEDGER_ARCHIVE / 'PLAN.json') or read(
        LOCAL9B_STATE_LEDGER_CONTROL / 'PLAN.json'
    ) or {}
    commands = plan.get('commands') if isinstance(plan, dict) else []
    ledger_declared = isinstance(commands, list) and '--rlm-state-ledger' in commands
    result['state_ledger'] = {
        'enabled': ledger_declared,
        'declared_in_plan': ledger_declared,
        'flag': '--rlm-state-ledger',
        'baseline_run_id': LOCAL9B_AUTONOMOUS_SMOKE_RUN_ID,
        'comparison_scope': 'same two public-training tasks and autonomous config',
    }
    result['source']['state_ledger'] = ledger_declared
    result['source']['baseline_run_id'] = LOCAL9B_AUTONOMOUS_SMOKE_RUN_ID
    if not ledger_declared:
        result['fixed_receipt_valid'] = False
        result['visible'] = False
        result['activated'] = False
        result['activation_reason'] = 'plan does not declare --rlm-state-ledger'
    result['score_available'] = False
    result['official_top1_points'] = None
    result['official_top2_points'] = None
    return result


def local9b_helper_delivery_snapshot(
    *,
    archive_root=None,
    control_root=None,
    run_id=None,
    schema_version='opencode-local9b-helper-delivery-dashboard-v1',
    run_name='local9b_helper_delivery',
    title='LOCAL TRAINING · helper DELIVERY test · Qwen3.5-9B Q4_K_M · RTX3090',
    classification='helper delivery test',
    provenance='Training-only helper delivery and throughput test. No public-evaluation accuracy, ARC score, or query-label feedback is available.',
    note='3 training tasks × 2 waves × 1 helper call; final content delivery, errors, finish reason, elapsed time, and usage are shown when receipts provide them.',
):
    """Project the caller-owned 9B helper delivery smoke from live artifacts.

    Only bounded task metadata is returned.  Prompts, reasoning bodies,
    training grids, and model output remain in the archive and are not copied
    into the dashboard API.  The plan is used for expected shape and labels;
    lifecycle state comes from SERVER_READY, task journals/receipts, and the
    local server PID.
    """
    parent_archive = Path(archive_root) if archive_root is not None else LOCAL9B_HELPER_ARCHIVE
    control = Path(control_root) if control_root is not None else LOCAL9B_HELPER_CONTROL
    active_run_id = str(run_id or LOCAL9B_HELPER_RUN_ID)
    archive = parent_archive
    # The first local run was explicitly marked as an invalid driver setup.
    # A corrected attempt is published below the same archive root and bound
    # by a pointer.  Prefer it when its receipt matches this run; otherwise
    # retain the initial artifacts for an honest partial/prepared projection.
    pointer = read(archive / 'CORRECTED_ATTEMPT_POINTER.json')
    corrected_root = None
    if isinstance(pointer, dict):
        candidate = pointer.get('corrected_root')
        if candidate:
            try:
                candidate_path = Path(candidate).resolve()
                archive_path = archive.resolve()
                candidate_path.relative_to(archive_path)
                candidate_plan = read(candidate_path / 'PLAN.json')
                candidate_result = read(candidate_path / 'RESULT.json') or read(candidate_path / 'TERMINAL.json')
                if (
                    candidate_path.is_dir()
                    and isinstance(candidate_plan, dict)
                    and candidate_plan.get('run_id') == active_run_id
                    and isinstance(candidate_result, dict)
                    and candidate_result.get('run_id') == active_run_id
                ):
                    corrected_root = candidate_path
                    archive = candidate_path
            except (OSError, TypeError, ValueError):
                corrected_root = None
    plan = read(archive / 'PLAN.json') or read(control / 'PLAN.json') or {}
    # SERVER_PLAN/READY belong to the shared local server and may remain at
    # the parent archive when a corrected attempt only copies run artifacts.
    server_plan = (
        read(archive / 'SERVER_PLAN.json')
        or read(parent_archive / 'SERVER_PLAN.json')
        or read(control / 'SERVER_PLAN.json')
        or {}
    )
    ready = (
        read(archive / 'SERVER_READY.json')
        or read(parent_archive / 'SERVER_READY.json')
        or {}
    )
    terminal = read(archive / 'RESULT.json') or read(archive / 'TERMINAL.json')
    task_ids = [str(value) for value in (plan.get('task_ids') or [])]
    wave_specs = plan.get('waves') if isinstance(plan.get('waves'), list) else []
    if not task_ids:
        task_ids = ['332efdb3', 'd4c90558', '18286ef8']
    waves = []
    all_rows = []
    observed_evidence = bool(ready) or isinstance(terminal, dict)
    for raw_spec in wave_specs or [{'name': 'wall90', 'helper_wall_seconds': 90.0}, {'name': 'uncapped', 'helper_wall_seconds': None}]:
        if not isinstance(raw_spec, dict):
            continue
        wave = str(raw_spec.get('name') or '')
        if not wave:
            continue
        wave_root = archive / 'waves' / wave
        rows = []
        for task_id in task_ids:
            task_root = wave_root / 'tasks' / task_id
            row = _helper_task_snapshot(task_root, wave) if task_root.is_dir() else {
                'task_id': task_id, 'wave': wave, 'status': 'not_started',
                'call_events': 0, 'finished_events': 0, 'content_delivery': 'pending',
                'content_characters': None, 'reasoning_characters': None,
                'finish_reason': None, 'error': None, 'elapsed_seconds': None,
                'elapsed_basis': None, 'usage': {'available': False, 'incomplete': True, 'values': {}},
                'receipt_present': False,
            }
            rows.append(row)
            all_rows.append(row)
            observed_evidence = observed_evidence or row['call_events'] > 0 or row['receipt_present']
        wave_receipt = read(wave_root / 'WAVE_RECEIPT.json')
        counts = {
            'complete': sum(row['status'] == 'complete' for row in rows),
            'failed': sum(row['status'].startswith('failed') for row in rows),
            'running': sum(row['status'] == 'running' for row in rows),
            'finished': sum(row['finished_events'] > 0 for row in rows),
        }
        terminal_task_states = {
            'complete', 'failed', 'failed_unreceipted',
            'finished_unreceipted', 'finished_incomplete', 'incomplete',
        }
        if isinstance(wave_receipt, dict):
            wave_status = 'complete' if counts['complete'] == len(rows) else 'complete_with_failures'
            elapsed = wave_receipt.get('elapsed_seconds')
        elif rows and all(row['status'] in terminal_task_states for row in rows):
            wave_status = 'complete' if counts['complete'] == len(rows) else 'complete_with_failures'
            elapsed = None
        elif counts['running'] or counts['finished'] or counts['failed']:
            wave_status = 'running'
            elapsed = None
        elif any(row['status'] != 'not_started' for row in rows):
            wave_status = 'incomplete'
            elapsed = None
        else:
            wave_status = 'queued'
            elapsed = None
        token_caps = plan.get('token_caps')
        token_cap = (
            raw_spec.get('token_cap')
            or raw_spec.get('max_tokens')
            or raw_spec.get('max_completion_tokens')
            or raw_spec.get('helper_max_tokens')
            or (token_caps.get(wave) if isinstance(token_caps, dict) else None)
            or (plan.get('helper_max_tokens_by_wave') or {}).get(wave)
            or plan.get('helper_max_tokens')
        )
        waves.append({
            'name': wave,
            'status': wave_status,
            'helper_wall_seconds': raw_spec.get('helper_wall_seconds'),
            'token_cap': token_cap,
            'concurrency': plan.get('concurrency'),
            'task_count': len(rows),
            'completed_tasks': counts['complete'],
            'failed_tasks': counts['failed'],
            'finished_tasks': counts['finished'],
            'elapsed_seconds': elapsed,
            'rows': rows,
            'receipt_present': isinstance(wave_receipt, dict),
        })
    server_pid = (
        (ready.get('server_pid') or ready.get('pid'))
        if isinstance(ready, dict)
        else None
    )
    server_state = _helper_pid_state(server_pid) if server_pid is not None else {'status': 'unknown', 'pid': None, 'evidence': 'server_ready_missing'}
    expected_calls = plan.get('expected_total_calls')
    finished_calls = sum(row['finished_events'] for row in all_rows)
    terminal_status = terminal.get('status') if isinstance(terminal, dict) else None
    if terminal_status:
        status = str(terminal_status)
    elif any(row['status'] == 'running' for row in all_rows):
        status = 'running'
    elif observed_evidence:
        status = 'incomplete'
    elif server_state['status'] == 'running':
        status = 'starting'
    else:
        status = 'prepared'
    if status == 'prepared':
        visible = False
    else:
        visible = True
    usage_available = any(row['usage'].get('available') for row in all_rows)
    usage_incomplete = not usage_available or any(row['usage'].get('incomplete') for row in all_rows)
    usage_values = {}
    for row in all_rows:
        for key, value in row['usage'].get('values', {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                usage_values[key] = usage_values.get(key, 0) + value
    return {
        'schema_version': schema_version,
        'run': run_name,
        'run_id': active_run_id,
        'title': title,
        'scope': 'PUBLIC TRAINING',
        'classification': classification,
        'visible': visible,
        'activated': visible,
        'status': status,
        'state': {'name': status, 'active': status in {'starting', 'running'}, 'final': status in {'completed', 'completed_with_failures'}},
        'arc_tasks': False,
        'score_available': False,
        'official_top1_points': None,
        'official_top2_points': None,
        'model': server_plan.get('model') or 'Qwen3.5-9B Q4_K_M',
        'device': server_plan.get('gpu') or 'local RTX3090',
        'concurrency': plan.get('concurrency'),
        'server_parallel_slots': server_plan.get('parallel_slots'),
        'expected_tasks': len(task_ids),
        'expected_waves': len(waves),
        'expected_calls': expected_calls,
        'finished_calls': finished_calls,
        'server': {**server_state, 'ready_unix': ready.get('ready_unix') if isinstance(ready, dict) else None},
        'usage': {
            'available': usage_available,
            'incomplete': usage_incomplete,
            'basis': 'helper event receipts only; summed across distinct task-wave calls',
            'values': usage_values,
        },
        'waves': waves,
        'rows': all_rows,
        'source': {
            'archive_root': str(archive),
            'parent_archive_root': str(parent_archive),
            'corrected_attempt': corrected_root is not None,
            'invalid_initial_attempt': str(parent_archive / 'ATTEMPT1_DRIVER_FAILURE.json'),
            'corrected_attempt_pointer': str(parent_archive / 'CORRECTED_ATTEMPT_POINTER.json'),
            'control_root': str(control),
            'task_ids': task_ids,
            'query_inputs_used': False,
            'query_labels_used': False,
            'lifecycle_basis': 'SERVER_READY plus per-task journals/receipts and local /proc server PID; PLAN status is not lifecycle evidence',
        },
        'provenance': provenance,
        'note': note,
    }


def local9b_helper_token_budget_snapshot():
    """Project the separate local 9B token-budget diagnostic.

    The archive contract is intentionally shared with the delivery smoke, but
    the run id and card remain distinct.  This endpoint reports delivery and
    usage metadata only; it never exposes ARC scores or query labels.
    """
    snapshot = local9b_helper_delivery_snapshot(
        archive_root=LOCAL9B_HELPER_TOKEN_ARCHIVE,
        control_root=LOCAL9B_HELPER_TOKEN_CONTROL,
        run_id=LOCAL9B_HELPER_TOKEN_RUN_ID,
        schema_version='opencode-local9b-helper-token-budget-dashboard-v1',
        run_name='local9b_helper_token_budget',
        title='LOCAL TRAINING · helper TOKEN budget diagnostic · Qwen3.5-9B Q4_K_M · RTX3090',
        classification='helper token-budget diagnostic',
        provenance='Training-only helper token-budget diagnostic. No public-evaluation accuracy, ARC score, or query-label feedback is available.',
        note='3 training tasks × 2 uncapped waves; token ceilings are shown per wave. This isolates output-budget effects and is not ARC accuracy evidence.',
    )
    caps = [wave.get('token_cap') for wave in snapshot.get('waves', [])]
    snapshot['token_budget'] = {
        'caps': caps,
        'distinct_caps': sorted({cap for cap in caps if isinstance(cap, (int, float))}),
        'basis': 'frozen wave plan; per-call provider usage remains separately reported',
    }
    return snapshot


def _rlm_eval_snapshot_base():
    """Project the exploratory public-evaluation RLM run.

    The finite observer owns synchronization and host-side scoring.  Until its
    first receipt arrives, the dispatch receipt is enough to show that the
    public run is live and to expose the frozen panel without inventing task
    scores.  Official-equivalent totals are released only by the observer
    after all query records are complete.
    """
    run_name = current_rlm_eval_name()
    control = ROOT / 'eval_out' / run_name
    plan = read(control / 'bundle/PLAN.json') or {}
    live = read(control / 'LIVE_STATUS.json') or {}
    receipt = read(control / 'DISPATCH_RECEIPT.json') or {}
    challenges = read(control / 'bundle/challenges.json') or {}
    task_ids = [str(task_id) for task_id in (plan.get('task_ids') or list(challenges))]
    expected_queries = int(plan.get('query_count') or sum(
        len((challenges.get(task_id) or {}).get('test') or [])
        for task_id in task_ids
    ))
    source = {
        'kind': 'arc2_public_evaluation',
        'panel_source': plan.get('selection'),
        'task_count': len(task_ids),
        'query_count': expected_queries,
        'task_ids': task_ids,
        'challenge_sha256': plan.get('public_panel_challenges_sha256'),
        'source_sha256': plan.get('source_sha256'),
        'query_outputs_on_remote': plan.get('query_outputs_on_remote'),
        'query_labels_used_only_host_side': True,
        'solutions_in_generation_bundle': False,
        'archive_root': str(Path('/media/jcole75/8T/arc2026-runs') / run_name),
        'remote_run_root': str(receipt.get('remote_run') or ''),
        'runner_pid': receipt.get('runner_pid'),
    }
    if not isinstance(live, dict) or not live:
        receipt_status = str(receipt.get('status') or '').lower()
        status = 'running' if receipt_status in {'running', 'started', 'active'} else 'queued'
        rows = []
        for task_id in task_ids:
            task = challenges.get(task_id) if isinstance(challenges, dict) else {}
            rows.append({
                'task_id': task_id,
                'status': status,
                'complete': False,
                'query_count': len((task or {}).get('test') or []),
                'completed_queries': 0,
                'official_top1_points': None,
                'official_top2_points': None,
                'top1': None,
                'top2': None,
                'prediction_available': False,
            })
        return {
            'schema_version': 'opencode-rlm-exploratory-random-eval15-dashboard-v1',
            'generated_utc': datetime.utcnow().isoformat() + 'Z',
            'run': 'rlmeval',
            'run_id': run_name,
            'title': f'PUBLIC EVALUATION · RLM · no root task/run deadline · {len(task_ids)} tasks',
            'scope': 'PUBLIC EVALUATION',
            'status': status,
            'state': {'name': status, 'active': status in {'queued', 'running'}, 'final': False},
            'model': plan.get('model'),
            'variant': 'Exploratory RLM external context',
            'concurrency': plan.get('concurrency'),
            'expected_tasks': len(task_ids),
            'completed_tasks': 0,
            'complete': 0,
            'completed_queries': 0,
            'expected_queries': expected_queries,
            'official_top1_points': None,
            'official_top2_points': None,
            'completed_official_top1_points': 0.0,
            'completed_official_top2_points': 0.0,
            'tokens': {'available': False, 'exact': False, 'incomplete': False,
                       'prompt': None, 'completion': None, 'total': None,
                       'helper_calls': 0, 'helper_calls_observed': 0,
                       'helper_active_calls': 0, 'helper_calls_timed_out': 0},
            'total_tokens': None,
            'tokens_per_completed_task': None,
            'helper_calls': 0,
            'helper_calls_observed': 0,
            'helper_active_calls': 0,
            'helper_calls_timed_out': 0,
            'helper_failed_calls': 0,
            'helper_usage_incomplete': False,
            'stage_seconds': plan.get('stage_seconds'),
            'analysis_seconds': plan.get('analysis_seconds'),
            'delivery_reserve_seconds': plan.get('delivery_reserve_seconds'),
            'helper_max_tokens': (plan.get('rlm') or {}).get('helper_max_tokens'),
            'helper_timeout_seconds': (plan.get('rlm') or {}).get('helper_timeout_seconds'),
            'max_depth': (plan.get('rlm') or {}).get('max_depth'),
            'max_calls': (plan.get('rlm') or {}).get('max_helper_calls_per_task'),
            'wall_seconds_startup_inclusive': None,
            'wall_time_basis': 'awaiting the first synced run receipt',
            'rows': rows,
            'source': source,
            'provenance': (
                'PUBLIC EVALUATION · uniform random15 from the 105 public-evaluation IDs '
                'remaining after the prior smallest15; 23 queries; exploratory RLM '
                'external-context run on the GH200. Generation uses no query labels or '
                'query outputs; official-equivalent scores are computed only on this workstation.'
            ),
            'training_only': False,
            'labels_used_only_host_side': True,
            'exploratory': True,
            'promotion_status': 'not_promoted',
            'warning': 'Public run is live; scores and output details appear as records are synced.',
            'dispatch': receipt,
        }
    result = dict(live)
    result['queued_next'] = ('Full 120 public-evaluation tasks queued next' if len(task_ids) == 15 else '')
    result['deadline_note'] = 'No root task or run deadline; helper 90s and code-execution guards retained.'
    result.update({
        'schema_version': result.get('schema_version', 'opencode-rlm-exploratory-random-eval15-dashboard-v1'),
        'run': 'rlmeval',
        'run_id': run_name,
        'title': f'PUBLIC EVALUATION · RLM · no root task/run deadline · {len(task_ids)} tasks',
        'scope': 'PUBLIC EVALUATION',
        'training_only': False,
        'labels_used_only_host_side': True,
        'exploratory': True,
        'promotion_status': 'not_promoted',
    })
    result.setdefault('expected_tasks', len(task_ids))
    result.setdefault('completed_tasks', result.get('complete', 0))
    result.setdefault('rows', [])
    result['source'] = {**source, **(result.get('source') or {})}
    result['source']['task_ids'] = task_ids
    result['source']['task_count'] = result.get('expected_tasks', len(task_ids))
    result['source']['query_count'] = result.get('expected_queries', expected_queries)
    result.setdefault('provenance', 'PUBLIC EVALUATION · exploratory RLM run; labels remain host-side.')
    result.setdefault('dispatch', receipt)
    return result


def _dashboard_user_stop_override(payload):
    """Apply the full120 user-stop boundary without changing other panels."""
    if not isinstance(payload, dict):
        return payload
    run_id = str(payload.get('run_id') or '')
    if run_id != 'opencode_rlm_public_eval120_uncapped_20260907':
        return payload
    try:
        from observe_opencode_rlm_exploratory_random_eval15 import apply_user_requested_stop
        archive = Path('/media/jcole75/8T/arc2026-runs') / run_id
        control = ROOT / 'eval_out' / run_id
        return apply_user_requested_stop(
            payload, control=control, archive=archive, run_id=run_id,
        )
    except Exception:
        # The dashboard must continue serving the last ordinary snapshot if
        # the optional lifecycle adapter is unavailable; it must never invent
        # a stop state from an import or filesystem error.
        return payload


def rlm_eval_snapshot():
    return _dashboard_user_stop_override(_rlm_eval_snapshot_base())


def _single_arm_public_eval_plan(control, expected_run_id, expected_arm_name='text'):
    """Resolve an explicitly bound single-arm public plan.

    A dispatch receipt may point at a corrected runtime bundle; that path is
    considered only when it is explicitly declared there. The caller chooses
    the exact run and arm identity, so one arm cannot accidentally project
    another experiment's score files.
    """
    control = Path(control)
    receipt = read(control / 'DISPATCH_RECEIPT.json')
    receipt = receipt if isinstance(receipt, dict) else {}
    candidates = []
    runtime = receipt.get('runtime_bundle')
    if isinstance(runtime, dict):
        runtime = runtime.get('path') or runtime.get('root')
    if isinstance(runtime, str) and runtime:
        candidate = Path(runtime)
        if not candidate.is_absolute():
            candidate = control / candidate
        candidates.append(candidate / 'PLAN.json' if candidate.suffix != '.json' else candidate)
    candidates.extend((control / 'bundle/PLAN.json', control / 'PLAN.json'))
    seen = set()
    first_plan = ({}, None)
    for candidate in candidates:
        try:
            candidate = candidate.resolve()
        except OSError:
            continue
        if candidate in seen or not candidate.is_file():
            continue
        seen.add(candidate)
        plan = read(candidate)
        if not isinstance(plan, dict) or not plan:
            continue
        if not first_plan[0]:
            first_plan = (plan, candidate)
        arms = plan.get('arms') if isinstance(plan.get('arms'), list) else []
        names = (tuple(arm.get('name') for arm in arms)
                 if len(arms) == 1 and isinstance(arms[0], dict) else ())
        if (plan.get('public_eval_single_arm') is True and
                plan.get('public_eval_comparison') is not True and
                str(plan.get('run_id') or '') ==
                expected_run_id and names == (expected_arm_name,)):
            return plan, candidate, True, receipt
    return first_plan[0], first_plan[1], False, receipt


def _all9b_public_eval_plan(control):
    return _single_arm_public_eval_plan(
        control, RLM_ALL9B_PUBLIC_EVAL_CONTROL_NAME, 'text',
    )


def _all9b_public_eval_challenges(control, plan, plan_path):
    candidates = []
    if isinstance(plan_path, Path):
        candidates.append(plan_path.parent / 'challenges.json')
    candidates.extend((Path(control) / 'bundle/challenges.json',
                       Path(control) / 'challenges.json'))
    seen = set()
    for candidate in candidates:
        try:
            candidate = candidate.resolve()
        except OSError:
            continue
        if candidate in seen or not candidate.is_file():
            continue
        seen.add(candidate)
        value = read(candidate)
        if isinstance(value, dict) and value:
            return value, candidate
    return {}, candidates[0] if candidates else Path(control) / 'challenges.json'


def _single_arm_public_eval_snapshot(*, control, control_name, archive, expected_arm_name,
                                     run_key, fallback_model, title, variant, arm_label,
                                     compaction_policy=None, vision=False):
    """Project one receipt-gated single-arm public random15 run.

    This is a single-arm public evaluation.  The host-side score is accepted
    only from a coherent observer ``LIVE_SCORE.json`` produced under a plan
    that explicitly declares ``public_eval_single_arm`` and exactly one text
    arm.  The older prepared bundle lacks that declaration and therefore
    remains prepared historical provenance rather than a usable run.
    """
    plan, plan_path, plan_valid, receipt = _single_arm_public_eval_plan(
        control, control_name, expected_arm_name,
    )
    challenges, challenge_path = _all9b_public_eval_challenges(control, plan, plan_path)
    plan_shape_valid = plan_valid
    try:
        challenge_digest = hashlib.sha256(challenge_path.read_bytes()).hexdigest()
    except (OSError, AttributeError):
        challenge_digest = None
    plan_challenge_valid = bool(
        plan_shape_valid and plan.get('challenge_sha256') and
        challenge_digest == str(plan.get('challenge_sha256'))
    )
    plan_valid = plan_shape_valid and plan_challenge_valid
    if vision:
        arm_spec = (plan.get('arms') or [{}])[0] if isinstance(plan.get('arms'), list) else {}
        plan_valid = bool(
            plan_valid
            and plan.get('public_eval_vision_single_arm') is True
            and isinstance(arm_spec, dict)
            and arm_spec.get('name') == 'vision_public'
            and arm_spec.get('vision') is True
            and str(arm_spec.get('presentation') or '') == 'text+image'
        )
    try:
        plan_digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    except (OSError, AttributeError):
        plan_digest = None
    if plan_valid:
        task_ids = [str(task_id) for task_id in
                    (plan.get('task_ids') or list(challenges))]
        expected_tasks = int(plan.get('task_count') or len(task_ids) or 15)
        expected_queries = int(plan.get('query_count') or sum(
            len((challenges.get(task_id) or {}).get('test') or [])
            for task_id in task_ids
        ) or 23)
    else:
        # Do not use the old bundle's task IDs or score records while the
        # corrected public single-arm plan is still being prepared.
        task_ids = []
        expected_tasks = 15
        expected_queries = 23
    try:
        receipt_pid = int(receipt.get('pid') or receipt.get('controller_pid') or 0)
    except (TypeError, ValueError):
        receipt_pid = 0
    receipt_run_id = receipt.get('run_id')
    receipt_plan_valid = bool(
        plan_valid and receipt.get('plan_sha256') and
        str(receipt.get('plan_sha256')) == plan_digest
    )
    receipt_challenge_valid = bool(
        plan_valid and receipt.get('challenge_sha256') and
        str(receipt.get('challenge_sha256')) == challenge_digest
    ) if vision else True
    receipt_valid = (receipt_plan_valid and
                     receipt_challenge_valid and
                     receipt_run_id == control_name and
                     receipt_pid > 0)
    score = read(control / 'live_score/LIVE_SCORE.json')
    score = score if isinstance(score, dict) else {}
    live = read(control / 'LIVE_STATUS.json')
    live = live if isinstance(live, dict) else {}
    if not plan_valid or not receipt_valid:
        status = 'prepared'
    else:
        raw_status = str(score.get('status') or live.get('status') or
                         receipt.get('status') or 'queued').lower()
        status = {
            'started': 'running', 'active': 'running', 'dispatched': 'running',
            'completed': 'complete', 'finished': 'complete', 'success': 'complete',
            'succeeded': 'complete', 'terminal': 'terminal_incomplete',
        }.get(raw_status, raw_status)
        if status not in {'queued', 'running', 'complete', 'failed',
                          'terminal_incomplete', 'provider_interrupted'}:
            status = 'running' if live.get('started') else 'queued'
    score_panel_present = 'panel_ids' in score
    score_panel_ids = score.get('panel_ids') if isinstance(score.get('panel_ids'), list) else []
    expected_score_panel_ids = list(task_ids)
    score_binding_valid = (not score_panel_present or
                           score_panel_ids == expected_score_panel_ids)
    if not score_binding_valid:
        # A stale score file from another prepared arm must never replace the
        # frozen panel IDs or contribute points to this run.
        score = {}
        if receipt_valid:
            raw_status = str(live.get('status') or receipt.get('status') or 'queued').lower()
            status = {
                'started': 'running', 'active': 'running', 'dispatched': 'running',
                'completed': 'complete', 'finished': 'complete', 'success': 'complete',
                'succeeded': 'complete', 'terminal': 'terminal_incomplete',
            }.get(raw_status, raw_status)
            if status not in {'queued', 'running', 'complete', 'failed',
                              'terminal_incomplete', 'provider_interrupted'}:
                status = 'queued'
    score_arms = score.get('arms') if isinstance(score.get('arms'), dict) else {}
    payload = score_arms.get(expected_arm_name) if isinstance(score_arms.get(expected_arm_name), dict) else {}
    task_rows = payload.get('task_rows') if isinstance(payload.get('task_rows'), list) else []
    by_task = {str(row.get('task_id')): row for row in task_rows
               if isinstance(row, dict) and row.get('task_id')}
    completed = int(payload.get('complete_tasks') or payload.get('completed_tasks') or
                    sum(1 for row in task_rows if row.get('ready') is True))

    # A score writer can be behind the generation controller when the last
    # records are still being copied.  Once the receipt is valid, the
    # run-scoped terminal markers are stronger lifecycle evidence than an old
    # LIVE_SCORE.status=running.  Keep the banked score visible, but expose a
    # terminal-incomplete state until the complete task denominator is present.
    archive_root = Path(archive)
    arm_archive = archive_root / expected_arm_name
    terminal_marker = next((candidate for candidate in (
        archive_root / 'TERMINAL',
        arm_archive / 'TERMINAL',
        arm_archive / 'GENERATION_TERMINAL',
    ) if candidate.is_file()), None)
    completed_marker = next((candidate for candidate in (
        archive_root / 'COMPLETED',
        arm_archive / 'COMPLETED',
    ) if candidate.is_file()), None)

    def _marker_unix(path):
        if path is None:
            return None
        try:
            value = float(path.read_text(encoding='utf-8').strip())
            if math.isfinite(value) and value > 0:
                return value
        except (OSError, TypeError, ValueError):
            pass
        try:
            value = float(path.stat().st_mtime)
            return value if math.isfinite(value) and value > 0 else None
        except (OSError, TypeError, ValueError):
            return None

    terminal_marker_present = bool(receipt_valid and terminal_marker is not None)
    completed_marker_present = bool(receipt_valid and completed_marker is not None)
    terminal_observed_unix = (_marker_unix(terminal_marker)
                              if terminal_marker_present else None)
    if terminal_marker_present:
        status = ('complete' if completed_marker_present and completed >= expected_tasks
                  else 'terminal_incomplete')
    arm_status = str(payload.get('status') or status)
    if terminal_marker_present and status in {'complete', 'terminal_incomplete'}:
        arm_status = status
    elif status in {'terminal_incomplete', 'provider_interrupted'} and arm_status in {'queued', 'running'}:
        arm_status = status
    top1 = _matched_pair_arm_score(payload, 'top1') if payload else None
    top2 = _matched_pair_arm_score(payload, 'top2') if payload else None
    tokens = _matched_pair_arm_tokens(payload)
    clock = _matched_pair_arm_clock(payload)

    # Prefer the immutable arm CLOCK written by the generation runner.  This
    # also makes a terminal snapshot useful before LIVE_SCORE catches up.
    if receipt_valid and clock['startup_inclusive_elapsed_seconds'] is None:
        for clock_path in (arm_archive / 'CLOCK.json', archive_root / 'CLOCK.json'):
            raw_clock = read(clock_path)
            if not isinstance(raw_clock, dict):
                continue
            archived_clock = _matched_pair_arm_clock({'clock': raw_clock})
            if archived_clock['startup_inclusive_elapsed_seconds'] is None:
                continue
            clock.update(archived_clock)
            break
    if receipt_valid and status == 'running' and clock['startup_inclusive_elapsed_seconds'] is None:
        try:
            started = float((arm_archive / 'GLOBAL_STARTED_UNIX').read_text())
            observed = datetime.fromisoformat(str(score['generated_utc']).replace('Z', '+00:00'))
            elapsed = observed.timestamp() - started
            if math.isfinite(started) and started > 0 and math.isfinite(elapsed) and elapsed >= 0:
                clock.update(startup_inclusive_elapsed_seconds=elapsed,
                             global_started_unix=started,
                             elapsed_observed_utc=score['generated_utc'], provisional=True)
        except (OSError, KeyError, TypeError, ValueError):
            pass
    rows = []
    for task_id in task_ids:
        row = by_task.get(task_id, {})
        ready = row.get('ready') is True
        rows.append({
            'task_id': task_id,
            'status': 'complete' if ready else arm_status,
            'ready': ready,
            **({key: row.get(key) for key in ('seconds', 'seconds_basis', 'tokens',
                  'tokens_available', 'token_usage_incomplete', 'training_ok', 'source_written')} if ready else {}),
            'top1_points': row.get('top1_points') if ready else None,
            'top2_points': row.get('top2_points') if ready else None,
            'query_count': len((challenges.get(task_id) or {}).get('test') or [])
                           if task_id in challenges else None,
        })
    score_status = ('final' if status == 'complete' and top2 is not None else
                    'interim' if top2 is not None else 'unavailable')
    overlap_ids = (plan.get('known_training_collection_overlap_ids', plan.get('learning_exposure', []))
                   if plan_valid else [])
    overlap_ids = [str(item) for item in overlap_ids] if isinstance(overlap_ids, list) else []
    model = plan.get('model') if plan_valid else fallback_model
    concurrency = plan.get('concurrency') if plan_valid else 15
    arm = {
        'name': expected_arm_name, 'arm': expected_arm_name, 'policy': 'rlm',
        'label': arm_label, 'model': model,
        'status': arm_status if receipt_valid else 'prepared',
        'completed_tasks': completed if receipt_valid else 0,
        'task_count': expected_tasks,
        'available_query_rows': payload.get('available_query_rows') if receipt_valid else 0,
        'official_top1_points': top1 if receipt_valid else None,
        'official_top2_points': top2 if receipt_valid else None,
        'official_top1_rate': payload.get('official_top1_rate') if receipt_valid else None,
        'official_top2_rate': payload.get('official_top2_rate') if receipt_valid else None,
        'score_status': score_status if receipt_valid else 'unavailable',
        'submission_snapshot': payload.get('submission_snapshot') if receipt_valid else None,
        'checkpoint_unix': payload.get('checkpoint_unix') if receipt_valid else None,
        'checkpoint_sequence': payload.get('checkpoint_sequence') if receipt_valid else None,
        'submission_sha256': payload.get('submission_sha256') if receipt_valid else None,
        'clock': clock if receipt_valid else _matched_pair_arm_clock({}),
        'run_terminal': terminal_marker_present,
        'terminal_marker_present': terminal_marker_present,
        'completed_marker_present': completed_marker_present,
        'terminal_observed_unix': terminal_observed_unix,
        'tokens': tokens if receipt_valid else _matched_pair_arm_tokens({}),
        'rows': rows if receipt_valid else [dict(row, status='prepared') for row in rows],
    }
    source = {
        'kind': 'arc2_public_evaluation',
        'panel': plan.get('panel', 'random15') if plan_valid else 'random15',
        'panel_label': 'uniform random15',
        'task_count': expected_tasks, 'query_count': expected_queries,
        'task_ids': task_ids,
        'challenge_sha256': plan.get('challenge_sha256') if plan_valid else None,
        'challenge_path': str(challenge_path),
        'query_labels_used_only_host_side': True,
        'query_outputs_on_remote': False,
        'solutions_in_generation_bundle': False,
        'known_training_collection_overlap_ids': overlap_ids,
        'prior_training_overlap_count': len(overlap_ids),
        'prior_training_overlap_disclosure': (
            plan.get('exposure_limitation') if plan_valid else
            'Corrected single-arm plan pending; prior-training overlap will be disclosed from its frozen manifest.'
        ),
        'archive_root': str(archive),
        'remote_run_root': plan.get('remote_output') if plan_valid else None,
        'plan_path': str(plan_path) if plan_path else None,
    }
    return {
        'schema_version': 'opencode-rlm-single-arm-public-random15-dashboard-v1',
        'generated_utc': score.get('generated_utc') or datetime.utcnow().isoformat() + 'Z',
        'run': run_key,
        'run_id': control_name,
        'title': title,
        'scope': 'PUBLIC EVALUATION', 'training_only': False,
        'labels_used_only_host_side': True, 'exploratory': True,
        'promotion_status': 'not_promoted',
        'status': status,
        'state': {'name': status, 'active': status in {'queued', 'running'},
                  'final': status in {'complete', 'failed', 'terminal_incomplete',
                                      'provider_interrupted'}},
        'run_terminal': terminal_marker_present,
        'terminal_marker_present': terminal_marker_present,
        'completed_marker_present': completed_marker_present,
        'terminal_observed_unix': terminal_observed_unix,
        'prepared': not receipt_valid, 'plan_valid': plan_valid,
        'plan_challenge_valid': plan_challenge_valid,
        'plan_sha256': plan_digest,
        'receipt_plan_valid': receipt_plan_valid,
        'receipt_challenge_valid': receipt_challenge_valid,
        'score_binding_valid': score_binding_valid,
        'dispatch_receipt_present': bool(receipt),
        'dispatch_receipt_valid': receipt_valid,
        'model': model, 'variant': variant,
        'concurrency': concurrency,
        'expected_tasks': expected_tasks, 'completed_tasks': completed if receipt_valid else 0,
        'complete': completed if receipt_valid else 0,
        'completed_queries': arm.get('available_query_rows') if receipt_valid else 0,
        'expected_queries': expected_queries,
        'official_top1_points': arm['official_top1_points'],
        'official_top2_points': arm['official_top2_points'],
        'official_top1_rate': arm['official_top1_rate'],
        'official_top2_rate': arm['official_top2_rate'],
        'completed_official_top1_points': arm['official_top1_points'],
        'completed_official_top2_points': arm['official_top2_points'],
        'tokens': arm['tokens'], 'total_tokens': arm['tokens'].get('total'),
        'tokens_per_completed_task': (
            arm['tokens'].get('total') / completed
            if completed and arm['tokens'].get('total') is not None else None
        ),
        'wall_seconds_startup_inclusive': arm['clock'].get('startup_inclusive_elapsed_seconds'),
        'wall_time_basis': 'startup-inclusive arm clock; unavailable until a clock receipt is synced',
        'arms': [arm], 'rows': rows if receipt_valid else [],
        'source': source,
        'dispatch': {
            'run_id': receipt_run_id if receipt_valid else control_name,
            'pid': receipt_pid if receipt_valid else None,
            'controller_pid': receipt.get('controller_pid') if receipt_valid else None,
            'plan_sha256': receipt.get('plan_sha256') if receipt_valid else None,
            'status': receipt.get('status') if receipt_valid else None,
            'dispatched_unix': receipt.get('dispatched_unix') if receipt_valid else None,
            'remote_output': receipt.get('remote_output') if receipt_valid else source['remote_run_root'],
        },
       'provenance': (
           f'{title}. Arm {arm_label} at concurrency {concurrency}; official task-macro '
            + ('Preregistered compaction policy: ' + str(compaction_policy) + '. Root thinking policy remains unchanged. ' if compaction_policy else '')
            + 'top-1/top-2 equivalents are scored host-side from coherent immutable checkpoints. '
            + f'Prior training overlap disclosure: {len(overlap_ids)} explicitly listed task IDs '
            + '(see source metadata); query labels and outputs stay out of model requests.'
       ) if plan_valid else (
            f'{title} is prepared but its matching plan/dispatch receipt is not accepted yet. '
            'It is retained as historical provenance and is not treated as a queued run or score.'
        ),
        'warning': ('No matching corrected single-arm plan and dispatch receipt; prepared only.'
                    if not receipt_valid else None),
        'score_is_diagnostic_until_frozen': not bool(score.get('all_arms_frozen')),
    }


def rlm_all9b_public_eval_snapshot():
    return _single_arm_public_eval_snapshot(
        control=RLM_ALL9B_PUBLIC_EVAL_CONTROL,
        control_name=RLM_ALL9B_PUBLIC_EVAL_CONTROL_NAME,
        archive=RLM_ALL9B_PUBLIC_EVAL_ARCHIVE,
        expected_arm_name='text',
        run_key='rlmall9bpublic',
        fallback_model='Qwen3.5-9B BF16',
        title='PUBLIC EVALUATION · Qwen3.5-9B BF16 RLM · random15 · single text arm',
        variant='Single-arm Qwen3.5-9B BF16 direct RLM text policy',
        arm_label='Qwen3.5-9B RLM',
    )


def _autonomous_public_remote_evidence(archive):
    """Return small remote-run evidence without treating a frozen bundle as live."""
    archive = Path(archive)
    candidates = (
        archive / 'DISPATCH.json', archive / 'DISPATCH_RECEIPT.json', archive / 'QUEUED',
        archive / 'STARTED', archive / 'STARTED.json',
        archive / 'SERVER_READY.json', archive / 'LIVE_STATUS.json',
        archive / 'TERMINAL', archive / 'TERMINAL.json', archive / 'CLOCK.json',
        archive / 'text' / 'LIVE_STATUS.json', archive / 'text' / 'STARTED.json',
        archive / 'text' / 'TERMINAL', archive / 'text' / 'TERMINAL.json',
        archive / 'text' / 'pilot' / 'records.json',
        archive / 'text' / 'pilot' / 'submission.json',
    )
    observed = []
    for candidate in candidates:
        try:
            if candidate.is_file():
                observed.append(str(candidate))
        except OSError:
            continue
    return {'present': bool(observed), 'paths': observed, 'basis': 'synced remote runtime marker/output'}


def rlm_all9b_autonomous_public_eval_snapshot():
    """Project the receipt-gated autonomous-contract random15 ablation."""
    snapshot = _single_arm_public_eval_snapshot(
        control=RLM_ALL9B_AUTONOMOUS_PUBLIC_EVAL_CONTROL,
        control_name=RLM_ALL9B_AUTONOMOUS_PUBLIC_EVAL_CONTROL_NAME,
        archive=RLM_ALL9B_AUTONOMOUS_PUBLIC_EVAL_ARCHIVE,
        expected_arm_name='text',
        run_key='rlmall9bautonomouspublic',
        fallback_model='Qwen3.5-9B BF16',
        title='PUBLIC EVALUATION · Qwen3.5-9B autonomous artifact contract · random15 · single text arm',
        variant='Single-arm Qwen3.5-9B BF16 RLM with autonomous artifact contract',
        arm_label='Qwen3.5-9B RLM · autonomous artifact contract',
    )
    plan = read(RLM_ALL9B_AUTONOMOUS_PUBLIC_EVAL_CONTROL / 'bundle/PLAN.json') or {}
    remote_evidence = _autonomous_public_remote_evidence(RLM_ALL9B_AUTONOMOUS_PUBLIC_EVAL_ARCHIVE)
    snapshot['treatment'] = {
        'name': 'autonomous_artifact_contract',
        'enabled': plan.get('autonomous_artifact_contract') is True,
        'schema': 'opencode-autonomous-artifact-contract-v1',
        'single_factor': plan.get('single_factor_treatment') if isinstance(plan, dict) else None,
    }
    snapshot['autonomous_artifact_contract'] = plan.get('autonomous_artifact_contract') is True
    snapshot['remote_evidence'] = remote_evidence
    snapshot['source']['remote_evidence'] = remote_evidence
    snapshot['source']['inherited_panel'] = 'random15 / 15 tasks / 23 prompt-only queries'
    snapshot['source']['query_labels_used_only_host_side'] = True
    # The host scorer emits a zero-filled task table before the first complete
    # record.  That is an initialization value, not an observed zero score.
    # Keep the autonomous card scoreless until at least one immutable task
    # checkpoint is ready; later all-zero task scores remain valid.
    if snapshot.get('dispatch_receipt_valid') and not snapshot.get('completed_tasks'):
        snapshot['official_top1_points'] = None
        snapshot['official_top2_points'] = None
        snapshot['official_top1_rate'] = None
        snapshot['official_top2_rate'] = None
        snapshot['completed_official_top1_points'] = None
        snapshot['completed_official_top2_points'] = None
        snapshot['score_is_diagnostic_until_frozen'] = True
        for arm in snapshot.get('arms') or []:
            arm['official_top1_points'] = None
            arm['official_top2_points'] = None
            arm['official_top1_rate'] = None
            arm['official_top2_rate'] = None
            arm['score_status'] = 'unavailable'
    if snapshot.get('dispatch_receipt_valid') and not remote_evidence['present']:
        # A local dispatch receipt proves queue admission only.  Do not expose
        # a running state or stale score until a marker/output from the remote
        # run is actually synchronized into the declared archive.
        snapshot['status'] = 'queued'
        snapshot['state'] = {'name': 'queued', 'active': True, 'final': False}
        snapshot['completed_tasks'] = 0
        snapshot['complete'] = 0
        snapshot['completed_queries'] = 0
        snapshot['official_top1_points'] = None
        snapshot['official_top2_points'] = None
        snapshot['completed_official_top1_points'] = None
        snapshot['completed_official_top2_points'] = None
        snapshot['wall_seconds_startup_inclusive'] = None
        snapshot['rows'] = []
        for arm in snapshot.get('arms') or []:
            arm['status'] = 'queued'
            arm['completed_tasks'] = 0
            arm['available_query_rows'] = 0
            arm['official_top1_points'] = None
            arm['official_top2_points'] = None
            arm['score_status'] = 'unavailable'
            arm['rows'] = []
        snapshot['warning'] = 'Dispatch receipt verified; waiting for synchronized remote runtime evidence.'
    snapshot['provenance'] = (
        str(snapshot.get('provenance') or '') +
        ' Autonomous artifact contract is the sole treatment change; model, server, panel, '
        'concurrency, prompt policy and budgets are inherited from the frozen all-9B random15 arm.'
    )
    return snapshot


def rlm_27b_autonomous_public_eval_snapshot():
    """Project the receipt-gated 27B autonomous-contract random15 ablation.

    The nonthinking compaction policy is part of this arm's frozen treatment;
    it must remain fixed while the autonomous artifact contract is evaluated.
    The card therefore stays inert for a prepared bundle until a matching
    single-arm plan, receipt, and (after dispatch) synchronized runtime marker
    are present.
    """
    snapshot = _single_arm_public_eval_snapshot(
        control=RLM_27B_AUTONOMOUS_PUBLIC_EVAL_CONTROL,
        control_name=RLM_27B_AUTONOMOUS_PUBLIC_EVAL_CONTROL_NAME,
        archive=RLM_27B_AUTONOMOUS_PUBLIC_EVAL_ARCHIVE,
        expected_arm_name='text',
        run_key='rlm27bautonomouspublic',
        fallback_model='Qwen3.8-27B NVFP4',
        title=(
            'PUBLIC EVALUATION · Qwen3.8-27B NVFP4 autonomous artifact '
            'contract · random15 · nonthinking compaction'
        ),
        variant=(
            'Single-arm Qwen3.8-27B NVFP4 RLM with autonomous artifact '
            'contract and qwen27_nonthinking_matched compaction'
        ),
        arm_label='Qwen3.8-27B RLM · autonomous artifact contract',
        compaction_policy='qwen27_nonthinking_matched',
    )
    plan_path = snapshot.get('source', {}).get('plan_path')
    plan = read(Path(plan_path)) if plan_path else {}
    if not isinstance(plan, dict) or not plan:
        plan = read(RLM_27B_AUTONOMOUS_PUBLIC_EVAL_CONTROL / 'bundle/PLAN.json') or {}
    arm_spec = ((plan.get('arms') or [{}])[0]
                if isinstance(plan.get('arms'), list) else {})
    compaction = plan.get('compaction_policy')
    if not compaction and isinstance(arm_spec, dict):
        compaction = arm_spec.get('compaction_policy')
    contract = plan.get('autonomous_artifact_contract') is True
    treatment_valid = bool(
        snapshot.get('plan_valid') is True
        and contract
        and compaction == 'qwen27_nonthinking_matched'
    )
    if not treatment_valid:
        # A syntactically valid public plan with the wrong treatment is still
        # not a usable run.  Preserve the receipt's presence for audit, but
        # do not expose its score or present it as queued/running.
        snapshot['plan_valid'] = False
        snapshot['prepared'] = True
        snapshot['dispatch_receipt_valid'] = False
        snapshot['status'] = 'prepared'
        snapshot['state'] = {'name': 'prepared', 'active': False, 'final': False}
        snapshot['completed_tasks'] = 0
        snapshot['complete'] = 0
        snapshot['completed_queries'] = 0
        snapshot['official_top1_points'] = None
        snapshot['official_top2_points'] = None
        snapshot['official_top1_rate'] = None
        snapshot['official_top2_rate'] = None
        snapshot['completed_official_top1_points'] = None
        snapshot['completed_official_top2_points'] = None
        snapshot['wall_seconds_startup_inclusive'] = None
        snapshot['rows'] = []
        for arm in snapshot.get('arms') or []:
            arm['status'] = 'prepared'
            arm['completed_tasks'] = 0
            arm['available_query_rows'] = 0
            arm['official_top1_points'] = None
            arm['official_top2_points'] = None
            arm['score_status'] = 'unavailable'
            arm['rows'] = []
        snapshot['warning'] = (
            'Prepared plan rejected: autonomous artifact contract and '
            'qwen27_nonthinking_matched compaction must both be declared.'
        )

    remote_evidence = _autonomous_public_remote_evidence(
        RLM_27B_AUTONOMOUS_PUBLIC_EVAL_ARCHIVE
    )
    snapshot['treatment'] = {
        'name': 'autonomous_artifact_contract',
        'enabled': contract,
        'schema': 'opencode-autonomous-artifact-contract-v1',
        'compaction_policy': compaction,
        'compaction_fixed': compaction == 'qwen27_nonthinking_matched',
        'single_factor': plan.get('single_factor_treatment') if isinstance(plan, dict) else None,
    }
    snapshot['autonomous_artifact_contract'] = contract
    snapshot['compaction_policy'] = compaction
    snapshot['remote_evidence'] = remote_evidence
    snapshot['source']['remote_evidence'] = remote_evidence
    snapshot['source']['inherited_panel'] = 'random15 / 15 tasks / 23 prompt-only queries'
    snapshot['source']['query_labels_used_only_host_side'] = True
    snapshot['source']['compaction_policy'] = compaction
    snapshot['source']['model'] = plan.get('model', 'Qwen3.8-27B NVFP4')
    snapshot['source']['known_training_collection_overlap_ids'] = (
        plan.get('known_training_collection_overlap_ids', plan.get('learning_exposure', []))
        if isinstance(plan, dict) else []
    )
    # Do not treat a local dispatch receipt as generation evidence.  This is
    # especially important for the prepared card, whose archive may contain
    # only the frozen bundle until the remote output is synchronized.
    if (treatment_valid and snapshot.get('dispatch_receipt_valid')
            and not remote_evidence['present']):
        snapshot['status'] = 'queued'
        snapshot['state'] = {'name': 'queued', 'active': True, 'final': False}
        snapshot['completed_tasks'] = 0
        snapshot['complete'] = 0
        snapshot['completed_queries'] = 0
        snapshot['official_top1_points'] = None
        snapshot['official_top2_points'] = None
        snapshot['completed_official_top1_points'] = None
        snapshot['completed_official_top2_points'] = None
        snapshot['wall_seconds_startup_inclusive'] = None
        snapshot['rows'] = []
        for arm in snapshot.get('arms') or []:
            arm['status'] = 'queued'
            arm['completed_tasks'] = 0
            arm['available_query_rows'] = 0
            arm['official_top1_points'] = None
            arm['official_top2_points'] = None
            arm['score_status'] = 'unavailable'
            arm['rows'] = []
        snapshot['warning'] = (
            'Dispatch receipt verified; waiting for synchronized remote runtime evidence.'
        )
    startup = read(RLM_27B_AUTONOMOUS_PUBLIC_EVAL_ARCHIVE / 'text/STARTUP_STATUS.json') or {}
    snapshot['startup_status'] = startup
    if (snapshot.get('status') == 'running' and not snapshot.get('completed_tasks')
            and startup.get('status') == 'waiting_for_health'):
        snapshot['status'] = 'starting'
        snapshot['state'] = {'name': 'starting', 'active': True, 'final': False}
        for arm in snapshot.get('arms') or []:
            arm['status'] = 'starting'
        for row in snapshot.get('rows') or []:
            if not row.get('ready'):
                row['status'] = 'waiting_for_server'
    snapshot['provenance'] = (
        str(snapshot.get('provenance') or '')
        + ' Autonomous artifact contract is the sole treatment change; '
        + 'qwen27_nonthinking_matched compaction is fixed and root thinking '
        + 'policy remains unchanged. This 27B arm is separate from the 9B '
        + 'autonomous panel.'
    )
    return snapshot


def rlm_nonthinking_public_eval_snapshot():
    return _single_arm_public_eval_snapshot(
        control=RLM_NONTHINKING_PUBLIC_EVAL_CONTROL,
        control_name=RLM_NONTHINKING_PUBLIC_EVAL_CONTROL_NAME,
        archive=RLM_NONTHINKING_PUBLIC_EVAL_ARCHIVE,
        expected_arm_name='text',
        run_key='rlmnonthinkingpublic',
        fallback_model='Qwen3.8-27B NVFP4',
        title='PUBLIC EVALUATION · Qwen3.8-27B NVFP4 RLM · random15 · nonthinking compaction',
        variant='Single-arm Qwen3.8-27B NVFP4 RLM with qwen27_nonthinking_matched compaction policy',
        arm_label='Qwen3.8-27B RLM · nonthinking compaction',
        compaction_policy='qwen27_nonthinking_matched',
    )


def _early_hypothesis_plan_source(role):
    """Resolve the dispatched control directory for one early-hypothesis arm."""
    if role == 'control':
        control = RLM_EARLY_HYPOTHESIS_CONTROL
        expected_run_id = RLM_EARLY_HYPOTHESIS_CONTROL_NAME
    elif role == 'treatment':
        control = RLM_EARLY_HYPOTHESIS_TREATMENT
        expected_run_id = RLM_EARLY_HYPOTHESIS_TREATMENT_NAME
    else:
        raise ValueError('unknown early-hypothesis arm role')
    candidates = (control / 'bundle/PLAN.json', control / 'PLAN.json')
    for candidate in candidates:
        if candidate.is_file():
            return control, candidate, expected_run_id
    return control, candidates[0], expected_run_id


def _early_hypothesis_plan_valid(plan, plan_path, role, expected_run_id):
    """Validate the prepared pair's single factor before showing lifecycle state."""
    if not isinstance(plan, dict) or not isinstance(plan_path, Path):
        return False, 'plan_missing'
    if not plan_path.is_file():
        return False, 'plan_missing'
    if plan.get('metadata_revision') != 'early-runnable-hypothesis-v1':
        return False, 'metadata_revision_mismatch'
    if plan.get('run_id') != expected_run_id:
        return False, 'run_id_mismatch'
    if plan.get('matched_pair_id') != RLM_EARLY_HYPOTHESIS_PAIR_ID:
        return False, 'matched_pair_id_mismatch'
    if plan.get('matched_pair_role') != role:
        return False, 'matched_pair_role_mismatch'
    if plan.get('public_eval_single_arm') is not True or plan.get('public_eval_comparison') is True:
        return False, 'single_arm_identity_mismatch'
    arms = plan.get('arms')
    if not isinstance(arms, list) or len(arms) != 1 or not isinstance(arms[0], dict):
        return False, 'arm_shape_mismatch'
    arm = arms[0]
    if arm.get('name') != 'text' or arm.get('vision') is not False:
        return False, 'text_arm_mismatch'
    if plan.get('single_arm_command_reference') != 'matched_public_rlm_plus_compaction':
        return False, 'command_reference_mismatch'
    if plan.get('predecessor_gate') is not None:
        return False, 'unexpected_operational_predecessor_gate'
    if plan.get('predecessor_success_marker') != 'COMPLETED':
        return False, 'predecessor_success_marker_mismatch'
    if plan.get('predecessor_terminal_marker') != 'TERMINAL':
        return False, 'predecessor_terminal_marker_mismatch'
    if plan.get('autonomous_artifact_contract') is not True:
        return False, 'autonomous_contract_missing'
    if plan.get('compaction_policy') != 'qwen27_nonthinking_matched':
        return False, 'compaction_policy_mismatch'
    if plan.get('native_compaction_continue') is not False:
        return False, 'native_compaction_factor_mismatch'
    expected_early = role == 'treatment'
    if plan.get('early_runnable_hypothesis') is not expected_early:
        return False, 'early_hypothesis_factor_mismatch'
    effective_prompt = plan.get('early_runnable_hypothesis_effective_prompt_sha256')
    if expected_early and not isinstance(effective_prompt, str):
        return False, 'treatment_prompt_hash_missing'
    if not expected_early and effective_prompt is not None:
        return False, 'control_prompt_hash_present'
    if plan.get('seed') != 20260910 or plan.get('concurrency') != 15:
        return False, 'matched_resource_identity_mismatch'
    challenge = plan_path.parent / 'challenges.json'
    try:
        challenge_sha = hashlib.sha256(challenge.read_bytes()).hexdigest()
    except OSError:
        return False, 'challenge_missing'
    if challenge_sha != plan.get('challenge_sha256'):
        return False, 'challenge_hash_mismatch'
    return True, None


def _early_hypothesis_arm_snapshot(role):
    control, plan_path, run_id = _early_hypothesis_plan_source(role)
    plan = read(plan_path) or {}
    plan_valid, plan_reason = _early_hypothesis_plan_valid(
        plan, plan_path, role, run_id,
    )
    if role == 'control':
        archive = RLM_EARLY_HYPOTHESIS_CONTROL_ARCHIVE
        title = 'PUBLIC EVALUATION · Qwen3.8-27B early-hypothesis control · random15'
        variant = '27B RLM control with the frozen solver prompt'
        label = 'Qwen3.8-27B RLM · early-hypothesis control'
    else:
        archive = RLM_EARLY_HYPOTHESIS_TREATMENT_ARCHIVE
        title = 'PUBLIC EVALUATION · Qwen3.8-27B early-hypothesis treatment · random15'
        variant = '27B RLM with the early runnable hypothesis prompt addendum'
        label = 'Qwen3.8-27B RLM · early runnable hypothesis'
    snapshot = _single_arm_public_eval_snapshot(
        control=control,
        control_name=run_id,
        archive=archive,
        expected_arm_name='text',
        run_key='rlmearlyhypothesis' + role,
        fallback_model='Qwen3.8-27B NVFP4',
        title=title,
        variant=variant,
        arm_label=label,
        compaction_policy='qwen27_nonthinking_matched',
    )
    snapshot['early_runnable_hypothesis'] = role == 'treatment'
    snapshot['pair_role'] = role
    snapshot['metadata_revision'] = plan.get('metadata_revision') if plan_valid else None
    snapshot['plan_validation_reason'] = plan_reason
    evidence = _native_compaction_remote_evidence(archive)
    remote_status = _native_compaction_remote_status(archive)
    snapshot['remote_evidence'] = evidence
    snapshot['remote_status'] = remote_status
    snapshot['source']['remote_evidence'] = evidence
    snapshot['source']['remote_status'] = remote_status
    snapshot['source']['provenance_bundle'] = str(plan_path.parent)
    snapshot['source']['control_root'] = str(control)
    snapshot['source']['archive_root'] = str(archive)
    snapshot['source']['early_runnable_hypothesis'] = role == 'treatment'
    snapshot['source']['prompt_sha256'] = plan.get('early_runnable_hypothesis_effective_prompt_sha256')
    snapshot['source']['pair_preparation_root'] = str(RLM_EARLY_HYPOTHESIS_PREPARATION)
    snapshot['predecessor'] = {
        'path': plan.get('predecessor') if plan_valid else None,
        'terminal_marker': plan.get('predecessor_terminal_marker') if plan_valid else None,
        'success_marker': plan.get('predecessor_success_marker') if plan_valid else None,
        'gate_operational': plan.get('predecessor_gate') if plan_valid else None,
    }
    if not plan_valid:
        snapshot['dispatch_receipt_valid'] = False
        snapshot['prepared'] = True
        _native_compaction_waiting_arm(
            snapshot, role=role, plan=plan,
            reason='prepared_invalid_pair_metadata:' + str(plan_reason),
        )
    elif snapshot.get('dispatch_receipt_valid') and not evidence['present']:
        _native_compaction_waiting_arm(
            snapshot, role=role, plan=plan,
            reason='awaiting_remote_marker',
        )
    elif not snapshot.get('dispatch_receipt_valid'):
        snapshot['status'] = 'prepared'
        snapshot['state'] = {'name': 'prepared', 'active': False, 'final': False}
        snapshot['prepared'] = True
    elif (evidence['present'] and
          str(remote_status.get('status') or '').strip().lower() in
          {'starting', 'started', 'running', 'active'} and
          snapshot.get('status') not in {'complete', 'failed', 'terminal_incomplete'}):
        lifecycle = str(remote_status.get('status')).strip().lower()
        lifecycle = 'running' if lifecycle in {'started', 'active'} else lifecycle
        snapshot['status'] = lifecycle
        snapshot['state'] = {'name': lifecycle, 'active': True, 'final': False}
        snapshot['prepared'] = False
        for arm in snapshot.get('arms') or []:
            arm['status'] = lifecycle
    # The generic single-arm projector can inherit the observer's cold
    # zero-filled score fields while a queued controller has no task
    # checkpoint.  A zero before the first ready task is initialization, not
    # an observed official score; keep the backend contract explicit so every
    # consumer sees unavailable=null rather than guessing from status.
    if int(snapshot.get('completed_tasks') or 0) == 0:
        snapshot['official_top1_points'] = None
        snapshot['official_top2_points'] = None
        snapshot['official_top1_rate'] = None
        snapshot['official_top2_rate'] = None
        snapshot['completed_official_top1_points'] = None
        snapshot['completed_official_top2_points'] = None
        snapshot['score_status'] = 'unavailable'
        for arm in snapshot.get('arms') or []:
            arm['official_top1_points'] = None
            arm['official_top2_points'] = None
            arm['official_top1_rate'] = None
            arm['official_top2_rate'] = None
            arm['completed_official_top1_points'] = None
            arm['completed_official_top2_points'] = None
            arm['score_status'] = 'unavailable'
            for row in arm.get('rows') or []:
                if not row.get('ready'):
                    for key in ('top1_points', 'top2_points',
                                'official_top1_points', 'official_top2_points'):
                        row[key] = None
    return snapshot


def _rlm_early_hypothesis_pair_snapshot_unshared():
    """Expose the early-hypothesis pair with native-pair lifecycle semantics."""
    control = _early_hypothesis_arm_snapshot('control')
    treatment = _early_hypothesis_arm_snapshot('treatment')
    # Candidate capture is a separate host-only sidecar.  Keep it independent
    # from canonical task rows and accept a score only when it matches the
    # exact immutable latest snapshot for the same fixed arm.
    from dashboard_local_research_status import early_hypothesis_early_snapshot
    early_predictions = {
        role: early_hypothesis_early_snapshot(role)
        for role in ('control', 'treatment')
    }
    control['early_predictions'] = early_predictions['control']
    treatment['early_predictions'] = early_predictions['treatment']
    plans = []
    for arm in (control, treatment):
        source = arm.get('source') if isinstance(arm.get('source'), dict) else {}
        plan = read(Path(source['plan_path'])) if source.get('plan_path') else {}
        plans.append(plan if isinstance(plan, dict) else {})
    metadata_valid = all(
        arm.get('plan_validation_reason') is None for arm in (control, treatment)
    )
    arm_snapshots = []
    for role, snap in (('control', control), ('treatment', treatment)):
        projected = dict((snap.get('arms') or [{}])[0])
        role_run_key = ('rlmearlyhypothesiscontrol' if role == 'control'
                        else 'rlmearlyhypothesistreatment')
        role_plan = plans[0] if role == 'control' else plans[1]
        projected.update({
            'name': role,
            'arm': role,
            'pair_role': role,
            'run': role_run_key,
            'run_id': role_plan.get('run_id') if isinstance(role_plan, dict) else None,
            'early_runnable_hypothesis': role == 'treatment',
            'status': snap.get('status'),
            'generated_utc': snap.get('generated_utc'),
            'concurrency': role_plan.get('concurrency') if isinstance(role_plan, dict) else None,
            'expected_tasks': snap.get('expected_tasks'),
            'completed_tasks': snap.get('completed_tasks', 0),
            'dispatch_receipt_present': snap.get('dispatch_receipt_present', False),
            'dispatch_receipt_valid': snap.get('dispatch_receipt_valid', False),
            'source': snap.get('source'),
            'predecessor': snap.get('predecessor'),
            'remote_evidence': snap.get('remote_evidence'),
            'remote_status': snap.get('remote_status'),
            'early_predictions': snap.get('early_predictions'),
            'task_route': {'api': '/api/research-task', 'run': role_run_key, 'arm': 'text'},
        })
        arm_snapshots.append(projected)
    if (control.get('dispatch_receipt_valid') and control.get('remote_evidence', {}).get('present')
            and not treatment.get('dispatch_receipt_present')):
        treatment['status'] = 'waiting_predecessor'
        treatment['state'] = {'name': 'waiting_predecessor', 'active': False, 'final': False}
        treatment['warning'] = 'Control arm has synchronized runtime evidence; treatment awaits its chained predecessor gate.'
        arm_snapshots[1]['status'] = 'waiting_predecessor'
    receipt_present = bool(control.get('dispatch_receipt_present') or treatment.get('dispatch_receipt_present'))
    receipts_valid = bool(control.get('dispatch_receipt_valid') and treatment.get('dispatch_receipt_valid'))
    if not metadata_valid or not receipt_present:
        status = 'prepared'
    elif (control.get('dispatch_receipt_valid') and control.get('remote_evidence', {}).get('present')
          and not treatment.get('dispatch_receipt_present')):
        status = ('running' if control.get('status') in {'running', 'starting'}
                  else 'waiting_predecessor')
    elif not receipts_valid:
        status = 'awaiting_dispatch_receipt'
    elif any(arm.get('status') == 'awaiting_remote_marker' for arm in (control, treatment)):
        status = 'awaiting_remote_marker'
    else:
        statuses = [str(arm.get('status')) for arm in (control, treatment)]
        if any(value in {'running', 'starting'} for value in statuses):
            status = 'running'
        elif any(value == 'failed' for value in statuses):
            status = 'failed'
        elif all(value == 'complete' for value in statuses):
            status = 'complete'
        elif any(value == 'terminal_incomplete' for value in statuses):
            status = 'terminal_incomplete'
        elif any(value == 'queued' for value in statuses):
            status = 'queued'
        elif any(value == 'waiting_predecessor' for value in statuses):
            status = 'waiting_predecessor'
        else:
            status = 'prepared'
    task_count = next((p.get('task_count') for p in plans if isinstance(p.get('task_count'), int)), 15)
    query_count = next((p.get('query_count') for p in plans if isinstance(p.get('query_count'), int)), 23)
    source_plan = plans[0] if plans and isinstance(plans[0], dict) else {}
    source = {
        'kind': 'arc2_public_evaluation',
        'panel': source_plan.get('panel', 'random15'),
        'panel_label': 'uniform random15',
        'task_count': task_count,
        'query_count': query_count,
        'task_ids': source_plan.get('task_ids', []),
        'challenge_sha256': source_plan.get('challenge_sha256'),
        'model': source_plan.get('model'),
        'seed': source_plan.get('seed'),
        'query_labels_used_only_host_side': True,
        'query_outputs_on_remote': False,
        'solutions_in_generation_bundle': False,
        'provenance_root': str(RLM_EARLY_HYPOTHESIS_PREPARATION),
        'control_root': str(RLM_EARLY_HYPOTHESIS_CONTROL),
        'treatment_root': str(RLM_EARLY_HYPOTHESIS_TREATMENT),
        'archives': {
            'control': str(RLM_EARLY_HYPOTHESIS_CONTROL_ARCHIVE),
            'treatment': str(RLM_EARLY_HYPOTHESIS_TREATMENT_ARCHIVE),
        },
        'task_routes': {
            'control': {'run': 'rlmearlyhypothesiscontrol', 'arm': 'text'},
            'treatment': {'run': 'rlmearlyhypothesistreatment', 'arm': 'text'},
        },
    }
    metadata_reasons = [str(arm.get('plan_validation_reason'))
                        for arm in (control, treatment)
                        if arm.get('plan_validation_reason')]
    if metadata_reasons:
        pair_warning = 'prepared_invalid_pair_metadata:' + ';'.join(metadata_reasons)
    elif status == 'prepared':
        pair_warning = 'Prepared metadata or dispatch receipt is present; no synchronized execution evidence has been accepted.'
    elif status in {'awaiting_remote_marker', 'awaiting_dispatch_receipt'}:
        pair_warning = 'Lifecycle is not promoted until explicit arm receipts and remote markers are present.'
    else:
        pair_warning = None
    pair_active = status in {'queued', 'running'}
    pair_terminal = status in {'complete', 'failed', 'terminal_incomplete'}
    return {
        'schema_version': 'opencode-rlm-early-hypothesis-pair-dashboard-v1',
        'generated_utc': datetime.utcnow().isoformat() + 'Z',
        'run': 'rlmearlyhypothesis',
        'run_id': RLM_EARLY_HYPOTHESIS_PAIR_ID,
        'title': 'PUBLIC EVALUATION · Qwen3.8-27B early runnable hypothesis pair · random15',
        'scope': 'PUBLIC EVALUATION',
        'training_only': False,
        'labels_used_only_host_side': True,
        'exploratory': True,
        'promotion_status': 'not_promoted',
        'status': status,
        'state': {'name': status, 'active': pair_active, 'final': pair_terminal},
        'prepared': status == 'prepared',
        'metadata_revision': 'early-runnable-hypothesis-v1' if metadata_valid else None,
        'plan_valid': metadata_valid,
        'dispatch_receipt_present': receipt_present,
        'dispatch_receipt_valid': receipts_valid,
        'expected_tasks': task_count,
        'completed_tasks': sum(int(arm.get('completed_tasks') or 0) for arm in (control, treatment)),
        'expected_queries': query_count,
        'completed_queries': sum(int(arm.get('completed_queries') or 0) for arm in (control, treatment)),
        'model': source_plan.get('model'),
        'concurrency': source_plan.get('concurrency'),
        'run_terminal': pair_terminal,
        'score_status': 'unavailable',
        'official_top1_points': None,
        'official_top2_points': None,
        'completed_official_top1_points': None,
        'completed_official_top2_points': None,
        'wall_seconds_startup_inclusive': None,
        'tokens': {'available': False, 'exact': False, 'incomplete': False,
                   'prompt': None, 'completion': None, 'total': None},
        'total_tokens': None,
        'arms': arm_snapshots,
        'early_predictions': early_predictions,
        'rows': [],
        'source': source,
        'dispatch': {
            'control': control.get('dispatch'),
            'treatment': treatment.get('dispatch'),
            'remote_evidence': {
                'control': control.get('remote_evidence'),
                'treatment': treatment.get('remote_evidence'),
            },
        },
        'predecessor_chain': {
            'control': control.get('predecessor'),
            'treatment': treatment.get('predecessor'),
            'transport_canary_used_as_gate': False,
        },
        'provenance': (
            'Fresh matched 27B early-runnable-hypothesis control/treatment pair. Both arms '
            'share the prompt-only random15 panel, qwen27_nonthinking_matched policy, '
            'model, seed, concurrency and server settings; treatment alone enables the '
            'early runnable hypothesis addendum. Scores are host-only from coherent '
            'checkpoints; prepared bundles do not imply queue admission or execution.'
        ),
        'warning': pair_warning,
    }


def rlm_early_hypothesis_pair_snapshot():
    """Project explicit shared-reference retirement without inventing a run score."""
    snapshot = _rlm_early_hypothesis_pair_snapshot_unshared()
    receipt_path = RLM_EARLY_HYPOTHESIS_CONTROL_ARCHIVE / 'SKIPPED_REFERENCE.json'
    if not receipt_path.is_file():
        return snapshot
    receipt = read(receipt_path) or {}
    _, skipped_plan, _ = _early_hypothesis_plan_source('control')
    _, reference_plan, _ = _native_compaction_plan_source('control')
    valid = (
        receipt.get('status') == 'SKIPPED_REFERENCE'
        and receipt.get('started_before_skip') is False
        and receipt.get('skipped_run_id') == RLM_EARLY_HYPOTHESIS_CONTROL_NAME
        and receipt.get('treatment_run_id') == RLM_EARLY_HYPOTHESIS_TREATMENT_NAME
        and receipt.get('reference_run_id') == RLM_NATIVE_COMPACTION_CONTROL_NAME
        and not any((RLM_EARLY_HYPOTHESIS_CONTROL_ARCHIVE / name).exists()
                    for name in ('STARTED', 'text/STARTED', 'COMPLETED', 'TERMINAL'))
    )
    try:
        valid = valid and (
            receipt.get('reference_plan_sha256') == hashlib.sha256(reference_plan.read_bytes()).hexdigest()
            and receipt.get('skipped_plan_sha256') == hashlib.sha256(skipped_plan.read_bytes()).hexdigest()
        )
    except OSError:
        valid = False
    if not valid:
        snapshot['warning'] = 'Shared-reference receipt is invalid; no retirement or reused score accepted.'
        snapshot['shared_reference_valid'] = False
        return snapshot
    skipped, treatment = snapshot['arms']
    # Never copy reference points into a run which did not execute. The native
    # reference retains its own timing, task links, and score on its own card.
    skipped.update(status='skipped_reference', completed_tasks=0, rows=[],
                   official_top1_points=None, official_top2_points=None,
                   official_top1_rate=None, official_top2_rate=None,
                   score_status='unavailable', tokens={'available': False, 'total': None},
                   clock={}, early_predictions={'available': False})
    snapshot['early_predictions']['control'] = {'available': False}
    snapshot['shared_reference_valid'] = True
    snapshot['shared_reference'] = {
        'run_id': receipt['reference_run_id'], 'run': 'rlmnativecompactioncontrol',
        'plan_sha256': receipt['reference_plan_sha256'],
        'independent_replication': False, 'score_copied_to_skipped_run': False,
    }
    snapshot['status'] = treatment['status']
    snapshot['state'] = {'name': treatment['status'],
                         'active': treatment['status'] in {'running', 'starting', 'queued'},
                         'final': treatment['status'] in {'complete', 'failed', 'terminal_incomplete'}}
    snapshot['run_terminal'] = snapshot['state']['final']
    snapshot['completed_tasks'] = treatment.get('completed_tasks', 0)
    snapshot['completed_queries'] = treatment.get('available_query_rows')
    snapshot['dispatch_receipt_valid'] = treatment.get('dispatch_receipt_valid', False)
    snapshot['provenance'] = 'Exploratory early-hypothesis treatment with reused native-control reference; not an independent matched replication.'
    snapshot['warning'] = ('Duplicate control skipped before inference. Reference results remain on the native-compaction control card. '
                           'Model-facing settings match, but source snapshots differ; final confirmation requires a fresh matched comparison.')
    return snapshot


def _native_compaction_plan_source(role):
    """Resolve one arm's explicit control or immutable importfix1 plan."""
    if role == 'control':
        control = RLM_NATIVE_COMPACTION_CONTROL
        provenance = RLM_NATIVE_COMPACTION_PROVENANCE / 'control_bundle'
        expected_run_id = RLM_NATIVE_COMPACTION_CONTROL_NAME
    elif role == 'treatment':
        control = RLM_NATIVE_COMPACTION_TREATMENT
        provenance = RLM_NATIVE_COMPACTION_PROVENANCE / 'bundle'
        expected_run_id = RLM_NATIVE_COMPACTION_TREATMENT_NAME
    else:
        raise ValueError('unknown native-compaction arm role')
    candidates = (control / 'bundle/PLAN.json', control / 'PLAN.json')
    for candidate in candidates:
        if candidate.is_file():
            return control, candidate, expected_run_id
    return provenance, provenance / 'PLAN.json', expected_run_id


def _native_compaction_plan_valid(plan, plan_path, role, expected_run_id):
    """Validate only immutable pair identity and prompt-only routing fields."""
    if not isinstance(plan, dict) or not isinstance(plan_path, Path):
        return False, 'plan_missing'
    if not plan_path.is_file():
        return False, 'plan_missing'
    if plan.get('metadata_revision') != 'importfix1':
        return False, 'metadata_revision_mismatch'
    if plan.get('run_id') != expected_run_id:
        return False, 'run_id_mismatch'
    if plan.get('matched_pair_id') != RLM_NATIVE_COMPACTION_PAIR_ID:
        return False, 'matched_pair_id_mismatch'
    if plan.get('matched_pair_role') != role:
        return False, 'matched_pair_role_mismatch'
    if plan.get('public_eval_single_arm') is not True or plan.get('public_eval_comparison') is True:
        return False, 'single_arm_identity_mismatch'
    arms = plan.get('arms')
    if not isinstance(arms, list) or len(arms) != 1 or not isinstance(arms[0], dict):
        return False, 'arm_shape_mismatch'
    arm = arms[0]
    if arm.get('name') != 'text' or arm.get('vision') is not False:
        return False, 'text_arm_mismatch'
    if plan.get('single_arm_command_reference') != 'matched_public_rlm_plus_compaction':
        return False, 'command_reference_mismatch'
    if plan.get('predecessor_gate') is not None:
        return False, 'unexpected_operational_predecessor_gate'
    if plan.get('predecessor_success_marker') != 'COMPLETED':
        return False, 'predecessor_success_marker_mismatch'
    if plan.get('predecessor_terminal_marker') != 'TERMINAL':
        return False, 'predecessor_terminal_marker_mismatch'
    expected_native = role == 'treatment'
    if plan.get('native_compaction_continue') is not expected_native:
        return False, 'native_compaction_factor_mismatch'
    if plan.get('autonomous_artifact_contract') is not True:
        return False, 'autonomous_contract_missing'
    if plan.get('compaction_policy') != 'qwen27_nonthinking_matched':
        return False, 'compaction_policy_mismatch'
    if plan.get('seed') != 20260910 or plan.get('concurrency') != 15:
        return False, 'matched_resource_identity_mismatch'
    challenge = plan_path.parent / 'challenges.json'
    try:
        challenge_sha = hashlib.sha256(challenge.read_bytes()).hexdigest()
    except OSError:
        return False, 'challenge_missing'
    if challenge_sha != plan.get('challenge_sha256'):
        return False, 'challenge_hash_mismatch'
    return True, None


def _native_compaction_remote_evidence(archive):
    """Observe explicit synchronized runtime markers, excluding frozen plans."""
    archive = Path(archive)
    candidates = (
        archive / 'QUEUED', archive / 'QUEUED.json',
        archive / 'STARTED', archive / 'STARTED.json',
        archive / 'SERVER_READY', archive / 'SERVER_READY.json',
        archive / 'LIVE_STATUS.json', archive / 'CLOCK.json',
        archive / 'TERMINAL', archive / 'TERMINAL.json',
        archive / 'COMPLETED', archive / 'FAILED', archive / 'FAILED.json',
        archive / 'text' / 'QUEUED', archive / 'text' / 'STARTED',
        archive / 'text' / 'SERVER_READY', archive / 'text' / 'SERVER_READY.json',
        archive / 'text' / 'LIVE_STATUS.json', archive / 'text' / 'CLOCK.json',
        archive / 'text' / 'TERMINAL', archive / 'text' / 'TERMINAL.json',
        archive / 'text' / 'COMPLETED', archive / 'text' / 'FAILED',
    )
    observed = []
    for candidate in candidates:
        try:
            if candidate.is_file() and not candidate.is_symlink():
                observed.append(str(candidate))
        except OSError:
            continue
    return {
        'present': bool(observed),
        'paths': observed,
        'basis': 'synchronized arm runtime marker/output',
    }


def _native_compaction_remote_status(archive):
    """Read an explicit remote lifecycle status without scanning the archive.

    The local control directory is deliberately allowed to contain the plan
    and dispatch receipt before the remote controller has synchronized its
    status.  Once the remote archive has a LIVE_STATUS receipt, that receipt
    is the authoritative lifecycle observation for the dashboard arm.
    """
    for candidate in (Path(archive) / 'LIVE_STATUS.json',
                      Path(archive) / 'text' / 'LIVE_STATUS.json'):
        try:
            if candidate.is_file() and not candidate.is_symlink():
                value = read(candidate)
                if isinstance(value, dict) and value:
                    return value
        except OSError:
            continue
    return {}


def _native_shadow_priority_gate():
    """Read the optional scheduler gate without changing solver lifecycle state.

    The native treatment's ``predecessor`` remains the frozen control path from
    its PLAN.  The shadow screen is a separate scheduling prerequisite recorded
    by a local gate.  A plan hash and run ID are checked against the actual
    target plan before this sidecar is exposed; a stale or mismatched gate is
    diagnostic only and cannot promote the treatment to running or complete.
    """
    config_path = RLM_NATIVE_SHADOW_PRIORITY_GATE_CONFIG
    status_path = RLM_NATIVE_SHADOW_PRIORITY_GATE_STATUS
    base = {
        'schema_version': RLM_NATIVE_SHADOW_PRIORITY_GATE_SCHEMA,
        'present': False,
        'valid': False,
        'state': 'not_configured',
        'config_path': str(config_path),
        'status_path': str(status_path),
        'target': None,
        'shadow': None,
        'gate_pid': None,
        'gate_pid_alive': False,
        'fresh': False,
        'age_seconds': None,
        'reason': 'gate_not_configured',
    }
    if not config_path.is_file():
        return base
    base['present'] = True
    try:
        config_bytes = config_path.read_bytes()
        config = json.loads(config_bytes.decode('utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        base['reason'] = 'invalid_config:' + type(exc).__name__
        return base
    if not isinstance(config, dict):
        base['reason'] = 'config_not_object'
        return base
    config_sha = hashlib.sha256(config_bytes).hexdigest()
    base['config_sha256'] = config_sha
    if config.get('schema') not in RLM_NATIVE_SHADOW_PRIORITY_GATE_CONFIG_SCHEMAS:
        base['reason'] = 'schema_mismatch'
        return base
    target = config.get('target')
    shadow = config.get('shadow')
    if not isinstance(target, dict) or not isinstance(shadow, dict):
        base['reason'] = 'target_or_shadow_missing'
        return base
    target_path_value = target.get('plan_path')
    if not isinstance(target_path_value, str):
        local_bundle = target.get('local_bundle')
        if isinstance(local_bundle, str):
            target_path_value = str(Path(local_bundle) / 'PLAN.json')
    target_plan_sha = target.get('plan_sha256')
    target_run_id = target.get('run_id')
    if (not isinstance(target_path_value, str) or not Path(target_path_value).is_absolute()
            or not isinstance(target_plan_sha, str) or not re.fullmatch(r'[0-9a-f]{64}', target_plan_sha)
            or target_run_id != RLM_NATIVE_COMPACTION_TREATMENT_NAME):
        base['reason'] = 'target_identity_invalid'
        return base
    target_path = Path(target_path_value)
    try:
        actual_plan_bytes = target_path.read_bytes()
        actual_plan = json.loads(actual_plan_bytes.decode('utf-8'))
        actual_plan_sha = hashlib.sha256(actual_plan_bytes).hexdigest()
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        base['reason'] = 'target_plan_unreadable:' + type(exc).__name__
        return base
    target_plan_run_id = actual_plan.get('run_id') if isinstance(actual_plan, dict) else None
    target_identity_valid = (
        actual_plan_sha == target_plan_sha
        and target_plan_run_id == target_run_id
    )
    base['target'] = {
        'run_id': target_run_id,
        'plan_path': str(target_path),
        'plan_sha256': target_plan_sha,
        'actual_plan_sha256': actual_plan_sha,
        'actual_plan_run_id': target_plan_run_id,
    }
    shadow_run_id = shadow.get('run_id')
    shadow_root = shadow.get('root') or shadow.get('queue_root')
    base['shadow'] = {
        'run_id': shadow_run_id,
        'root': shadow_root,
        'plan_sha256': shadow.get('plan_sha256'),
    }
    if shadow_run_id != RLM_NATIVE_SHADOW_SCREEN_RUN_ID:
        base['reason'] = 'shadow_run_id_mismatch'
        return base
    if not target_identity_valid:
        base['reason'] = 'target_plan_binding_mismatch'
        return base
    if not status_path.is_file():
        base['reason'] = 'status_missing'
        return base
    try:
        status_bytes = status_path.read_bytes()
        status = json.loads(status_bytes.decode('utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        base['reason'] = 'invalid_status:' + type(exc).__name__
        return base
    if not isinstance(status, dict):
        base['reason'] = 'status_not_object'
        return base
    base['status_config_sha256'] = status.get('config_sha256')
    if status.get('config_sha256') != config_sha:
        base['reason'] = 'status_config_hash_mismatch'
        return base
    status_schema = status.get('schema')
    if status_schema not in (None, *RLM_NATIVE_SHADOW_PRIORITY_GATE_STATUS_SCHEMAS):
        base['reason'] = 'status_schema_mismatch'
        return base
    state = status.get('state') or status.get('status') or 'unknown'
    if not isinstance(state, str) or not state.strip():
        state = 'unknown'
    state = state.strip().lower().replace(' ', '_')
    base['state'] = state
    base['status'] = status
    status_target = status.get('target') if isinstance(status.get('target'), dict) else {}
    status_target_run = status.get(
        'target_run_id', status_target.get('run_id', status.get('run_id')),
    )
    status_target_sha = status.get('target_plan_sha256', status_target.get('plan_sha256'))
    if status_target_run is not None and status_target_run != target_run_id:
        base['reason'] = 'status_target_run_id_mismatch'
        return base
    if status_target_sha is not None and status_target_sha != target_plan_sha:
        base['reason'] = 'status_target_plan_hash_mismatch'
        return base
    pid = status.get('gate_pid', status.get('pid'))
    if type(pid) is int and pid > 0:
        base['gate_pid'] = pid
        try:
            os.kill(pid, 0)
        except (OSError, ProcessLookupError):
            base['gate_pid_alive'] = False
        else:
            base['gate_pid_alive'] = True
    observed = status.get('observed_unix', status.get('updated_unix'))
    try:
        observed = float(observed)
        age = max(0.0, time.time() - observed)
    except (TypeError, ValueError):
        observed = None
        age = None
    base['observed_unix'] = observed
    base['age_seconds'] = age
    base['fresh'] = age is not None and age <= 120.0
    # A terminal status is useful historical scheduling evidence even without
    # a live gate PID.  For an active wait, stale status or a dead PID must be
    # visible as invalid so the dashboard never implies that treatment is
    # safely held by a running scheduler.
    terminal_state = state in {
        'complete', 'completed', 'failed', 'cancelled', 'stopped',
        'remote_runner_dispatched',
    }
    active_state = state in {
        'prepared', 'queued', 'waiting', 'waiting_shadow', 'waiting_shadow_screen',
        'waiting_for_shadow', 'screen_running', 'shadow_running', 'running',
        'relaunch_ready', 'ready', 'ready_to_relaunch', 'dispatching',
        'treatment_dispatched', 'treatment_running',
    }
    if active_state and not base['fresh']:
        base['reason'] = 'status_stale'
        return base
    if active_state and pid is not None and not base['gate_pid_alive']:
        base['reason'] = 'gate_pid_not_live'
        return base
    if not active_state and not terminal_state:
        base['reason'] = 'unknown_gate_state'
        return base
    base['valid'] = True
    base['reason'] = 'verified'
    return base


def _native_compaction_waiting_arm(snapshot, *, role, plan, reason):
    """Hide score/progress while preserving an explicit waiting state."""
    snapshot['status'] = reason
    snapshot['state'] = {'name': reason, 'active': False, 'final': False}
    snapshot['completed_tasks'] = 0
    snapshot['complete'] = 0
    snapshot['completed_queries'] = 0
    snapshot['official_top1_points'] = None
    snapshot['official_top2_points'] = None
    snapshot['official_top1_rate'] = None
    snapshot['official_top2_rate'] = None
    snapshot['completed_official_top1_points'] = None
    snapshot['completed_official_top2_points'] = None
    snapshot['wall_seconds_startup_inclusive'] = None
    snapshot['rows'] = []
    for arm in snapshot.get('arms') or []:
        arm['status'] = reason
        arm['completed_tasks'] = 0
        arm['available_query_rows'] = 0
        arm['official_top1_points'] = None
        arm['official_top2_points'] = None
        arm['score_status'] = 'unavailable'
        arm['rows'] = []
    snapshot['warning'] = reason
    snapshot['arm_role'] = role
    # Keep the frozen solver predecessor as a structured contract while an arm
    # is waiting.  The scheduler-side shadow gate is exposed separately and
    # must never overwrite this CONTROL dependency.
    snapshot['predecessor'] = {
        'path': plan.get('predecessor') if isinstance(plan, dict) else None,
        'terminal_marker': (plan.get('predecessor_terminal_marker')
                            if isinstance(plan, dict) else None),
        'success_marker': (plan.get('predecessor_success_marker')
                           if isinstance(plan, dict) else None),
        'gate_operational': (plan.get('predecessor_gate')
                             if isinstance(plan, dict) else None),
    }
    return snapshot


def _native_compaction_arm_snapshot(role):
    control, plan_path, run_id = _native_compaction_plan_source(role)
    plan = read(plan_path) or {}
    plan_valid, plan_reason = _native_compaction_plan_valid(
        plan, plan_path, role, run_id,
    )
    if role == 'control':
        archive = RLM_NATIVE_COMPACTION_CONTROL_ARCHIVE
        title = 'PUBLIC EVALUATION · Qwen3.8-27B native compaction control · random15'
        variant = '27B RLM control with qwen27_nonthinking_matched compaction'
        label = 'Qwen3.8-27B RLM · native-compaction control'
    else:
        archive = RLM_NATIVE_COMPACTION_TREATMENT_ARCHIVE
        title = 'PUBLIC EVALUATION · Qwen3.8-27B native compaction treatment · random15'
        variant = '27B RLM with project-local native compaction continuation'
        label = 'Qwen3.8-27B RLM · native-compaction treatment'
    # The generic projector performs challenge/receipt/score binding.  When a
    # dispatch control has not yet been created, use the immutable provenance
    # bundle as its read-only source; it cannot contain a dispatch receipt.
    snapshot = _single_arm_public_eval_snapshot(
        control=control,
        control_name=run_id,
        archive=archive,
        expected_arm_name='text',
        run_key='rlmnativecompaction' + role,
        fallback_model='Qwen3.8-27B NVFP4',
        title=title,
        variant=variant,
        arm_label=label,
        compaction_policy='qwen27_nonthinking_matched',
    )
    snapshot['native_compaction_continue'] = role == 'treatment'
    snapshot['pair_role'] = role
    snapshot['metadata_revision'] = plan.get('metadata_revision') if plan_valid else None
    snapshot['plan_validation_reason'] = plan_reason
    evidence = _native_compaction_remote_evidence(archive)
    remote_status = _native_compaction_remote_status(archive)
    snapshot['remote_evidence'] = evidence
    snapshot['remote_status'] = remote_status
    snapshot['source']['remote_evidence'] = evidence
    snapshot['source']['remote_status'] = remote_status
    snapshot['source']['provenance_bundle'] = str(plan_path.parent)
    snapshot['source']['control_root'] = str(control)
    snapshot['source']['archive_root'] = str(archive)
    snapshot['predecessor'] = {
        'path': plan.get('predecessor') if plan_valid else None,
        'terminal_marker': plan.get('predecessor_terminal_marker') if plan_valid else None,
        'success_marker': plan.get('predecessor_success_marker') if plan_valid else None,
        'gate_operational': plan.get('predecessor_gate') if plan_valid else None,
    }
    if not plan_valid:
        snapshot['dispatch_receipt_valid'] = False
        snapshot['prepared'] = True
        _native_compaction_waiting_arm(
            snapshot, role=role, plan=plan,
            reason='prepared_invalid_pair_metadata:' + str(plan_reason),
        )
    elif snapshot.get('dispatch_receipt_valid') and not evidence['present']:
        _native_compaction_waiting_arm(
            snapshot, role=role, plan=plan,
            reason='awaiting_remote_marker',
        )
    elif not snapshot.get('dispatch_receipt_valid'):
        snapshot['status'] = 'prepared'
        snapshot['state'] = {'name': 'prepared', 'active': False, 'final': False}
        snapshot['prepared'] = True
    elif (evidence['present'] and
          str(remote_status.get('status') or '').strip().lower() in
          {'starting', 'started', 'running', 'active'} and
          snapshot.get('status') not in {'complete', 'failed', 'terminal_incomplete'}):
        # The remote controller may be live while the local control copy has
        # not received its LIVE_STATUS mirror.  Promote the arm from the
        # receipt-gated queued state using only that explicit remote marker.
        lifecycle = str(remote_status.get('status')).strip().lower()
        lifecycle = 'running' if lifecycle in {'started', 'active'} else lifecycle
        snapshot['status'] = lifecycle
        snapshot['state'] = {'name': lifecycle, 'active': True, 'final': False}
        snapshot['prepared'] = False
        for arm in snapshot.get('arms') or []:
            arm['status'] = lifecycle
    return snapshot


def rlm_native_compaction_pair_snapshot():
    """Expose the receipt/remote-marker-gated native-compaction pair."""
    control = _native_compaction_arm_snapshot('control')
    treatment = _native_compaction_arm_snapshot('treatment')
    # Candidate capture is a separate host-only sidecar.  Keep its projection
    # independent from the canonical task rows and bind it to each arm's
    # immutable latest snapshot before exposing any score.
    from dashboard_local_research_status import native_compaction_early_snapshot
    early_predictions = {
        role: native_compaction_early_snapshot(role)
        for role in ('control', 'treatment')
    }
    control['early_predictions'] = early_predictions['control']
    treatment['early_predictions'] = early_predictions['treatment']
    plans = []
    for arm in (control, treatment):
        source = arm.get('source') if isinstance(arm.get('source'), dict) else {}
        plan = read(Path(source['plan_path'])) if source.get('plan_path') else {}
        plans.append(plan if isinstance(plan, dict) else {})
    metadata_valid = all(
        arm.get('plan_validation_reason') is None for arm in (control, treatment)
    )
    arm_snapshots = []
    for role, snap in (('control', control), ('treatment', treatment)):
        projected = (snap.get('arms') or [{}])[0]
        projected = dict(projected)
        role_run_key = ('rlmnativecompactioncontrol' if role == 'control'
                        else 'rlmnativecompactiontreatment')
        role_plan = plans[0] if role == 'control' else plans[1]
        projected.update({
            'name': role,
            'arm': role,
            'pair_role': role,
            'run': role_run_key,
            'run_id': (role_plan.get('run_id')
                       if isinstance(role_plan, dict) else None),
            'native_compaction_continue': role == 'treatment',
            'status': snap.get('status'),
            'generated_utc': snap.get('generated_utc'),
            'concurrency': (role_plan.get('concurrency')
                            if isinstance(role_plan, dict) else None),
            'expected_tasks': snap.get('expected_tasks'),
            'completed_tasks': snap.get('completed_tasks', 0),
            'dispatch_receipt_present': snap.get('dispatch_receipt_present', False),
            'dispatch_receipt_valid': snap.get('dispatch_receipt_valid', False),
            'source': snap.get('source'),
            'predecessor': snap.get('predecessor'),
            'remote_evidence': snap.get('remote_evidence'),
            'remote_status': snap.get('remote_status'),
            'early_predictions': snap.get('early_predictions'),
            'task_route': {
                'api': '/api/research-task',
                'run': role_run_key,
                'arm': 'text',
            },
        })
        arm_snapshots.append(projected)
    # This scheduler-side gate is intentionally additional metadata.  Keep the
    # treatment's frozen solver predecessor below unchanged; consumers can see
    # both the CONTROL dependency from PLAN.json and the temporary shadow
    # screening dependency that delays admission.
    scheduler_gate = _native_shadow_priority_gate()
    if scheduler_gate.get('present'):
        treatment['scheduler_predecessor'] = scheduler_gate
        arm_snapshots[1]['scheduler_predecessor'] = scheduler_gate
    # Treatment may be waiting on a dispatched control.  This is only exposed
    # after a real control receipt and synchronized marker exist; preparation
    # files alone never manufacture a queue state.
    if (control.get('dispatch_receipt_valid') and control.get('remote_evidence', {}).get('present')
            and not treatment.get('dispatch_receipt_present')):
        treatment['status'] = 'waiting_predecessor'
        treatment['state'] = {'name': 'waiting_predecessor', 'active': False, 'final': False}
        treatment['warning'] = 'Control arm has synchronized runtime evidence; treatment awaits its chained predecessor gate.'
        arm_snapshots[1]['status'] = 'waiting_predecessor'
    receipt_present = bool(control.get('dispatch_receipt_present') or treatment.get('dispatch_receipt_present'))
    receipts_valid = bool(control.get('dispatch_receipt_valid') and treatment.get('dispatch_receipt_valid'))
    if not metadata_valid:
        status = 'prepared'
    elif not receipt_present:
        status = 'prepared'
    elif (control.get('dispatch_receipt_valid')
          and control.get('remote_evidence', {}).get('present')
          and not treatment.get('dispatch_receipt_present')):
        # Keep the pair visibly active while the chained treatment receipt is
        # being created.  The successor's absence must not hide a live
        # control arm behind a waiting state.
        status = ('running' if control.get('status') in {'running', 'starting'}
                  else 'waiting_predecessor')
    elif not receipts_valid:
        status = 'awaiting_dispatch_receipt'
    elif any(arm.get('status') == 'awaiting_remote_marker' for arm in (control, treatment)):
        status = 'awaiting_remote_marker'
    else:
        statuses = [str(arm.get('status')) for arm in (control, treatment)]
        if any(value in {'running', 'starting'} for value in statuses):
            status = 'running'
        elif any(value == 'failed' for value in statuses):
            status = 'failed'
        elif all(value == 'complete' for value in statuses):
            status = 'complete'
        elif any(value == 'terminal_incomplete' for value in statuses):
            status = 'terminal_incomplete'
        elif any(value == 'queued' for value in statuses):
            status = 'queued'
        elif any(value == 'waiting_predecessor' for value in statuses):
            status = 'waiting_predecessor'
        else:
            status = 'prepared'
    task_count = next((p.get('task_count') for p in plans if isinstance(p.get('task_count'), int)), 15)
    query_count = next((p.get('query_count') for p in plans if isinstance(p.get('query_count'), int)), 23)
    source_plan = plans[0] if plans and isinstance(plans[0], dict) else {}
    source = {
        'kind': 'arc2_public_evaluation',
        'panel': source_plan.get('panel', 'random15'),
        'panel_label': 'uniform random15',
        'task_count': task_count,
        'query_count': query_count,
        'task_ids': source_plan.get('task_ids', []),
        'challenge_sha256': source_plan.get('challenge_sha256'),
        'model': source_plan.get('model'),
        'seed': source_plan.get('seed'),
        'query_labels_used_only_host_side': True,
        'query_outputs_on_remote': False,
        'solutions_in_generation_bundle': False,
        'provenance_root': str(RLM_NATIVE_COMPACTION_PROVENANCE),
        'control_root': str(RLM_NATIVE_COMPACTION_CONTROL),
        'treatment_root': str(RLM_NATIVE_COMPACTION_TREATMENT),
        'archives': {
            'control': str(RLM_NATIVE_COMPACTION_CONTROL_ARCHIVE),
            'treatment': str(RLM_NATIVE_COMPACTION_TREATMENT_ARCHIVE),
        },
        'task_routes': {
            'control': {'run': 'rlmnativecompactioncontrol', 'arm': 'text'},
            'treatment': {'run': 'rlmnativecompactiontreatment', 'arm': 'text'},
        },
    }
    metadata_reasons = [str(arm.get('plan_validation_reason'))
                        for arm in (control, treatment)
                        if arm.get('plan_validation_reason')]
    if metadata_reasons:
        pair_warning = 'prepared_invalid_pair_metadata:' + ';'.join(metadata_reasons)
    elif status == 'prepared':
        pair_warning = 'Metadata-only provenance; no dispatch receipt and synchronized runtime marker has been accepted for both arms.'
    elif status in {'awaiting_remote_marker', 'awaiting_dispatch_receipt'}:
        pair_warning = 'Lifecycle is not promoted until explicit arm receipts and remote markers are present.'
    else:
        pair_warning = None
    if scheduler_gate.get('present'):
        if scheduler_gate.get('valid') and scheduler_gate.get('state') in {
                'waiting', 'waiting_shadow', 'waiting_shadow_screen',
                'waiting_for_shadow', 'screen_running', 'shadow_running',
                'running', 'relaunch_ready', 'ready', 'ready_to_relaunch',
                'dispatching', 'treatment_dispatched', 'treatment_running'}:
            pair_warning = (
                (pair_warning + ' ' if pair_warning else '')
                + 'Native treatment is held by the label-free shadow-screen scheduler; '
                + 'its frozen CONTROL predecessor remains unchanged.'
            )
        elif not scheduler_gate.get('valid'):
            pair_warning = (
                (pair_warning + ' ' if pair_warning else '')
                + 'Shadow-screen scheduler gate is present but not verified: '
                + str(scheduler_gate.get('reason') or 'invalid') + '.'
            )
    pair_active = status in {'queued', 'running'}
    pair_terminal = status in {'complete', 'failed', 'terminal_incomplete'}
    predecessor_chain = {
        'control': control.get('predecessor'),
        'treatment': treatment.get('predecessor'),
        'transport_canary_used_as_gate': False,
    }
    if scheduler_gate.get('present'):
        predecessor_chain['treatment_scheduler'] = scheduler_gate
    result = {
        'schema_version': 'opencode-rlm-native-compaction-pair-dashboard-v1',
        'generated_utc': datetime.utcnow().isoformat() + 'Z',
        'run': 'rlmnativecompaction',
        'run_id': RLM_NATIVE_COMPACTION_PAIR_ID,
        'title': 'PUBLIC EVALUATION · Qwen3.8-27B native compaction pair · random15',
        'scope': 'PUBLIC EVALUATION',
        'training_only': False,
        'labels_used_only_host_side': True,
        'exploratory': True,
        'promotion_status': 'not_promoted',
        'status': status,
        'state': {'name': status, 'active': pair_active,
                  'final': pair_terminal},
        'prepared': status == 'prepared',
        'metadata_revision': 'importfix1' if metadata_valid else None,
        'plan_valid': metadata_valid,
        'dispatch_receipt_present': receipt_present,
        'dispatch_receipt_valid': receipts_valid,
        'expected_tasks': task_count,
        'completed_tasks': sum(int(arm.get('completed_tasks') or 0) for arm in (control, treatment)),
        'expected_queries': query_count,
        'completed_queries': sum(int(arm.get('completed_queries') or 0) for arm in (control, treatment)),
        'model': source_plan.get('model'),
        'concurrency': source_plan.get('concurrency'),
        'run_terminal': pair_terminal,
        'score_status': 'unavailable',
        'official_top1_points': None,
        'official_top2_points': None,
        'completed_official_top1_points': None,
        'completed_official_top2_points': None,
        'wall_seconds_startup_inclusive': None,
        'tokens': {'available': False, 'exact': False, 'incomplete': False,
                   'prompt': None, 'completion': None, 'total': None},
        'total_tokens': None,
        'arms': arm_snapshots,
        'early_predictions': early_predictions,
        'rows': [],
        'source': source,
        'dispatch': {
            'control': control.get('dispatch'),
            'treatment': treatment.get('dispatch'),
            'remote_evidence': {
                'control': control.get('remote_evidence'),
                'treatment': treatment.get('remote_evidence'),
            },
        },
        'predecessor_chain': predecessor_chain,
        'provenance': (
            'Fresh matched 27B native-compaction control/treatment pair. Both arms '
            'share the prompt-only random15 panel and qwen27_nonthinking_matched '
            'policy; treatment alone adds native compaction continuation. Prepared '
            'metadata and frozen bundles do not imply queue admission or execution.'
        ),
        'warning': pair_warning,
    }
    if scheduler_gate.get('present'):
        result['scheduler_gate'] = scheduler_gate
    return result


def rlm_public_vision_eval_snapshot():
    return _single_arm_public_eval_snapshot(
        control=RLM_PUBLIC_VISION_EVAL_CONTROL,
        control_name=RLM_PUBLIC_VISION_EVAL_CONTROL_NAME,
        archive=RLM_PUBLIC_VISION_EVAL_ARCHIVE,
        expected_arm_name='vision_public',
        run_key='rlmvisionpublic',
        fallback_model='Qwen3.8-27B NVFP4',
        title='PUBLIC EVALUATION · Qwen3.8-27B NVFP4 RLM · random15 · vision presentation',
        variant='Single-arm Qwen3.8-27B NVFP4 RLM with deterministic board images',
        arm_label='Qwen3.8-27B RLM · vision_public',
        vision=True,
    )


def vast_l4_current_snapshot():
    """Select the newest active/final Vast run for the current dashboard panel.

    The FP8 9B matrix is a public-training throughput/accuracy study.  It is
    deliberately selected only from its own receipt and is labelled as
    training so it cannot be mistaken for the GH200 public-evaluation panels.
    """
    latest = read(ROOT / 'eval_out/vast_l4_27b_streamed_20260907/LIVE_STATUS.json') or {}
    current = read(ROOT / 'eval_out/vast_l4_deadline_20260907/LIVE_STATUS.json') or {}
    if latest.get('status') in ('running', 'complete', 'failed'):
        current = latest
    elif latest.get('status') == 'queued':
        current['queued_next'] = '27B: two replicas across two L4s each, eight slots per replica, 15 tasks'
    next_run = read(ROOT / 'eval_out/vast_l4_9b_streamed_20260907/LIVE_STATUS.json') or {}
    if next_run.get('status') in ('running', 'complete', 'failed'):
        current = next_run
    elif next_run.get('status') == 'queued':
        current['queued_next'] = '9B with streaming: four replicas, 15 tasks; vLLM setup also in progress'
    replay = read(ROOT / 'eval_out/vast_l4_9b_code_replay_20260907/LIVE_STATUS.json') or {}
    if replay.get('status') in ('running', 'complete', 'failed'):
        current = replay
    matrix = read(ROOT / 'eval_out/vast_l4_9b_fp8_matrix_20260907/LIVE_STATUS.json') or {}
    visual = read(ROOT / 'eval_out/vast_l4_27b_vllm_visual_20260907/LIVE_STATUS.json') or {}
    if visual.get('status') in ('starting', 'running', 'complete', 'failed'):
        current = visual
    elif visual:
        current['queued_next'] = '27B vLLM visual ARC training15 after graph benchmark'
    # The 9B matrix is newer than the historical 27B visual run whenever it is
    # active or complete.  Apply it last so a stale completed visual receipt
    # cannot hide a live matrix.
    if matrix.get('status') in ('starting', 'running', 'complete', 'failed'):
        current = dict(matrix)
        current['run'] = 'l49matrix'
        current['scope'] = 'PUBLIC TRAINING'
        matrix_provenance = matrix.get('provenance') or (
            'ARC-AGI-2 public TRAINING15: Qwen3.5-9B FP8 image/text crossed with MTP off/on. '
            'Each arm has 15 concurrent requests and its own startup-inclusive budget; '
            'host-only verification and scoring.')
        current['provenance'] = (matrix_provenance if 'PUBLIC TRAINING' in matrix_provenance
                                 else 'PUBLIC TRAINING · ' + matrix_provenance)
    elif matrix.get('status') == 'queued':
        current['queued_next'] = 'Qwen3.5-9B FP8 image/text × MTP matrix on public TRAINING15'
    original = read(ROOT / 'eval_out/vast_l4_original_eval15_20260907/LIVE_STATUS.json') or {}
    original_plan = read(ROOT / 'eval_out/vast_l4_original_eval15_20260907/bundle/PLAN.json') or {}
    original_label = (
        'PUBLIC EVALUATION · uniform random15 from the 105 public-evaluation IDs '
        'remaining after the prior smallest15; 23 queries; Qwen3.8-27B original '
        'structured executable OpenCode on four L4s; query labels scored locally only.'
    )
    # A running marker from the retired 4×L4 instance is not proof that work
    # is still generating.  Once the connectivity receipt records a later
    # failed SSH/API observation, surface the run as explicitly unconfirmed
    # and keep all scores/timing unknown until a terminal receipt arrives.
    original_connectivity = read(ROOT / 'eval_out/vast_l4_original_eval15_20260907/REMOTE_CONNECTIVITY_20260907.json') or {}
    connectivity_observed = str(original_connectivity.get('observed_utc') or '')
    live_generated = str(original.get('generated_utc') or '')
    connectivity_stale = bool(
        original.get('status') == 'running' and
        original_connectivity.get('instance_id') == 50192591 and
        connectivity_observed and
        (not live_generated or connectivity_observed >= live_generated) and
        ('timed out' in str(original_connectivity.get('interpretation') or '').lower() or
         any('timed out' in str(item.get('result') or '').lower()
             for item in original_connectivity.get('ssh_observations', [])
             if isinstance(item, dict)))
    )
    if connectivity_stale:
        last_known_status = original.get('status')
        original = dict(original)
        original['status'] = 'connection_lost'
        original['phase'] = 'remote connection lost; terminal status unknown'
        original['terminal_status'] = 'unknown'
        original['last_known_status'] = last_known_status
        original['last_known_generated_utc'] = original.get('generated_utc')
        original['last_updated_utc'] = original_connectivity.get('observed_utc')
        original['warning'] = (
            'Connection to retired Vast instance 50192591 was unavailable after the last '
            'running snapshot. Terminal run status is unconfirmed; no score is reported.'
        )
        original['remote_connectivity'] = {
            'observed_utc': original_connectivity.get('observed_utc'),
            'instance_id': original_connectivity.get('instance_id'),
            'ssh_status': 'unavailable',
            'api_status': original_connectivity.get('api_status'),
        }
        arms = []
        for arm in original.get('arms') or []:
            if not isinstance(arm, dict):
                continue
            arm = dict(arm)
            arm['status'] = 'connection_lost'
            arm['phase'] = 'terminal status unknown'
            for field in ('top1', 'top2', 'official_top1', 'official_top2',
                          'top1_points', 'top2_points', 'points_per_startup_inclusive_hour'):
                arm[field] = None
            arms.append(arm)
        original['arms'] = arms
        rows = []
        for row in original.get('rows') or []:
            if not isinstance(row, dict):
                continue
            row = dict(row)
            row['status'] = 'connection_lost'
            row['phase'] = 'terminal status unknown'
            for field in ('top1', 'top2', 'top1_points', 'top2_points'):
                row[field] = None
            rows.append(row)
        original['rows'] = rows
    if original.get('status') in ('starting', 'public_starting', 'running', 'complete', 'failed', 'connection_lost'):
        current = dict(original)
        current['run'] = 'l4originaleval'
        current['scope'] = 'PUBLIC EVALUATION'
        current['provenance'] = original_label
    elif original.get('status') == 'preflight_failed':
        current['queued_next'] = 'Original OpenCode random evaluation awaits runtime-canary repair; no public evaluation attempted. ' + str(original.get('error') or '')
    elif original.get('status') == 'queued' or original_plan:
        if current:
            current['queued_next'] = original_label
        else:
            current = {
                'status': 'queued', 'run': 'l4originaleval',
                'scope': 'PUBLIC EVALUATION', 'concurrency': original_plan.get('concurrency', 15),
                'arms': [{'name': 'original_digits', 'status': 'queued', 'complete': 0,
                          'task_count': original_plan.get('task_count', 15), 'top1': 0, 'top2': 0}],
                'rows': [], 'provenance': original_label,
            }
    native_control = ROOT / 'eval_out/opencode_original_random15_l4_native_tools_verified_20260908'
    native = read(native_control / 'LIVE_STATUS.json') or {}
    native_plan = read(native_control / 'PLAN.json') or read(native_control / 'PLAN_DRAFT.json') or {}
    native_dispatch = read(native_control / 'DISPATCH_RECEIPT.json') or {}
    native_label = (
        'PUBLIC EVALUATION · uniform random15 from the 105 public-evaluation IDs '
        'remaining after the prior smallest15; 23 queries; Qwen3.8-27B original '
        'structured executable OpenCode on four L4s with verified native tools; '
        'query labels scored locally only.'
    )
    # Apply the corrected native-tools control last.  It is a separate run
    # identity and must win only after a live observer status or real dispatch
    # receipt exists; PLAN_DRAFT alone remains review-only.
    if native.get('status') in ('starting', 'public_starting', 'running', 'unknown',
                                'synced', 'complete', 'failed', 'connection_lost'):
        current = dict(native)
        current['run'] = 'l4originalnative'
        current['scope'] = 'PUBLIC EVALUATION'
        current['provenance'] = native.get('provenance') or native_label
    elif native.get('status') == 'queued' or native_dispatch:
        if current:
            current['queued_next'] = native_label
        else:
            current = {
                'status': 'queued', 'run': 'l4originalnative',
                'scope': 'PUBLIC EVALUATION', 'concurrency': native_plan.get('concurrency', 15),
                'arms': [{'name': 'original_native', 'status': 'queued', 'complete': 0,
                          'task_count': native_plan.get('task_count', 15), 'top1': 0, 'top2': 0}],
                'rows': [], 'provenance': native_label,
            }
    # Vast's provider receipt outranks any stale local LIVE_STATUS or
    # controller marker for the retired L4 hosts.  Preserve the banked arm and
    # row predictions while removing a misleading running/final state.
    current_instance = None
    if isinstance(native_plan, dict):
        current_instance = native_plan.get('instance_id')
    if current_instance is None and isinstance(original_plan, dict):
        current_instance = original_plan.get('instance_id')
    if current_instance is None:
        current_instance = current.get('provider_instance_id') if isinstance(current, dict) else None
    if current_instance is None and isinstance(current, dict) and current.get('run') in {
            'l4originaleval', 'l4originalnative'}:
        current_instance = 50192591
    provider_stop = _vast_provider_stop_for_instance(current_instance)
    if provider_stop and isinstance(current, dict):
        current = _mark_l4_provider_interrupted(current, provider_stop)
    current['backend_test'] = read(ROOT / 'eval_out/vast_l4_vllm_v3_20260907/LIVE_STATUS.json') or read(ROOT / 'eval_out/vast_l4_vllm_v2_20260907/LIVE_STATUS.json') or {}
    graphs = read(ROOT / 'eval_out/vast_l4_vllm_graphs_20260907/LIVE_STATUS.json') or {}
    if graphs.get('status') in ('running', 'complete', 'failed'):
        current['backend_test'] = graphs
        current['backend_test']['variant'] = 'compiled/CUDA graphs'
    elif graphs:
        current['backend_test']['queued_next'] = 'compiled/CUDA graphs'
    return current


def failure_replay_snapshot():
    """Return a compact, label-free view of the frozen GH200 replay.

    ``records.json`` contains model outputs and source programs, so this view
    deliberately projects it to run metadata and verifier outcome classes.
    The dashboard can show whether the diagnostic completed and where time was
    spent without exposing hidden query targets or implying an official score.
    """
    archive = FAILURE_REPLAY_ARCHIVE
    run = archive / 'run'
    records_payload = read(run / 'results' / 'records.json')
    settings = read(run / 'EXECUTION_SETTINGS.json') or {}
    receipt = read(archive / 'ARCHIVE_RECEIPT.json') or {}
    if not isinstance(records_payload, dict):
        return {
            'schema_version': 'opencode-failure-replay-dashboard-v1',
            'run_id': 'failure-replay14-retry2',
            'title': 'GH200 failure replay · retry 2',
            'state': {'name': 'unavailable', 'active': False, 'final': False},
            'source': {'archive_root': str(archive), 'kind': 'frozen_training_diagnostic'},
            'warning': 'Frozen replay records are not available yet.',
            'scheduled_jobs': 42, 'completed_jobs': 0, 'rows': [], 'arms': [],
        }

    def outcome(error, training_ok):
        text = str(error or '')
        if training_ok is True:
            return 'training pass'
        if 'MISMATCH' in text:
            return 'training mismatch'
        if 'no complete Python transform' in text:
            return 'no complete code'
        if text:
            return 'runtime/invalid'
        return 'unknown'

    rows = []
    for record in records_payload.get('records', []):
        if not isinstance(record, dict):
            continue
        usage = {'prompt': 0, 'completion': 0, 'total': 0}
        for stage in record.get('stages') or []:
            result = stage.get('model_result') if isinstance(stage, dict) else None
            u = result.get('usage') if isinstance(result, dict) else None
            if not isinstance(u, dict):
                continue
            prompt = u.get('prompt_tokens', u.get('input_tokens', 0)) or 0
            completion = u.get('completion_tokens', u.get('output_tokens', 0)) or 0
            usage['prompt'] += int(prompt)
            usage['completion'] += int(completion)
        usage['total'] = usage['prompt'] + usage['completion']
        rows.append({
            'task_id': record.get('task_id'),
            'arm': record.get('arm'),
            'status': 'pass' if record.get('training_ok') is True else 'failed',
            'outcome': outcome(record.get('error'), record.get('training_ok')),
            'training_ok': record.get('training_ok'),
            'seconds': record.get('seconds'),
            'tokens': usage,
            'within_budget': record.get('training_ok_within_budget', record.get('finished_within_budget')),
            'query_inputs_executed': bool(record.get('query_inputs_executed')),
        })
    arm_names = sorted({row['arm'] for row in rows if row.get('arm')})
    arms = []
    for arm in arm_names:
        selected = [row for row in rows if row.get('arm') == arm]
        seconds = [row['seconds'] for row in selected if isinstance(row.get('seconds'), (int, float))]
        arms.append({
            'name': arm,
            'completed_jobs': len(selected),
            'training_passes': sum(row.get('training_ok') is True for row in selected),
            'mean_seconds': sum(seconds) / len(seconds) if seconds else None,
            'outcomes': {name: sum(row.get('outcome') == name for row in selected)
                         for name in sorted({row.get('outcome') for row in selected})},
        })
    scheduled = int(records_payload.get('settings', {}).get('scheduled_jobs',
                  records_payload.get('completed_jobs', len(rows))) or len(rows))
    completed = int(records_payload.get('completed_jobs', len(rows)) or len(rows))
    final = bool((run / 'COMPLETED').exists() and completed >= scheduled)
    generation_exit = (run / 'GENERATION_EXIT_CODE').read_text().strip() if (run / 'GENERATION_EXIT_CODE').exists() else None
    runner_exit = (run / 'RUNNER_EXIT_CODE').read_text().strip() if (run / 'RUNNER_EXIT_CODE').exists() else None
    return {
        'schema_version': 'opencode-failure-replay-dashboard-v1',
        'run_id': 'failure-replay14-retry2',
        'title': 'GH200 failure replay · retry 2',
        'state': {'name': 'complete' if final else 'running', 'active': not final, 'final': final},
        'source': {
            'archive_root': str(archive),
            'kind': 'frozen_training_diagnostic',
            'receipt_schema': receipt.get('schema'),
        },
        'scheduled_jobs': scheduled,
        'completed_jobs': completed,
        'interrupted': bool(records_payload.get('interrupted')),
        'late_jobs': int(records_payload.get('late_jobs', 0) or 0),
        'concurrency': settings.get('concurrency'),
        'budget_seconds': records_payload.get('settings', {}).get('budget_seconds'),
        'server_startup_seconds': settings.get('server_startup_seconds'),
        'query_inputs_executed': bool(settings.get('query_inputs_executed')),
        'generation_exit_code': generation_exit,
        'runner_exit_code': runner_exit,
        'arms': arms,
        'rows': rows,
        'note': 'Training-only verification diagnostic; no official ARC-2 score and no query labels were used.',
    }


def gh200_handoff14_snapshot():
    """Project the frozen 27B code-handoff records for the live dashboard.

    The handoff contains visible training pairs and query *inputs* for
    reproducibility, but query outputs and labels were never deployed.  Keep
    this projection label-safe and explicit about the absence of an official
    score.  Model output and verifier feedback remain available in the
    selected-row detail view so a failed handoff can be diagnosed without
    treating it as evaluation evidence.
    """
    archive = GH200_HANDOFF14_ARCHIVE
    run = archive / 'run'
    records_payload = read(run / 'results' / 'records.json')
    plan = read(run / 'PLAN.json') or read(archive / 'bundle' / 'PLAN.json') or {}
    settings = read(run / 'EXECUTION_SETTINGS.json') or {}
    if not isinstance(records_payload, dict):
        return {
            'schema_version': 'opencode-reasoning-code-handoff-dashboard-v1',
            'run_id': 'opencode-reasoning-code-handoff14-20260907',
            'title': 'GH200 code handoff · c14',
            'state': {'name': 'unavailable', 'active': False, 'final': False},
            'source': {
                'archive_root': str(archive),
                'kind': 'training_verifier_only',
                'query_inputs_visible': True,
                'query_labels_deployed': False,
                'query_outputs_available': False,
                'official_score_status': 'not_applicable',
            },
            'scheduled_jobs': 14,
            'completed_jobs': 0,
            'concurrency': 14,
            'rows': [],
            'note': 'Training-only code handoff; no official ARC-2 score is applicable.',
        }

    def usage_for_stage(stage):
        result = stage.get('model_result') if isinstance(stage, dict) else None
        usage = result.get('usage') if isinstance(result, dict) else None
        if not isinstance(usage, dict):
            return {'prompt': 0, 'completion': 0, 'total': 0}
        prompt = int(usage.get('prompt_tokens', usage.get('input_tokens', 0)) or 0)
        completion = int(usage.get('completion_tokens', usage.get('output_tokens', 0)) or 0)
        total = int(usage.get('total_tokens', prompt + completion) or prompt + completion)
        return {'prompt': prompt, 'completion': completion, 'total': total}

    def outcome(error, training_ok):
        text = str(error or '')
        if training_ok is True:
            return 'training pass'
        if 'MISMATCH' in text:
            return 'training mismatch'
        if 'no complete Python transform' in text:
            return 'no complete code'
        if text:
            return 'runtime/invalid'
        return 'unknown'

    started_path = run / 'GLOBAL_STARTED_UNIX'
    try:
        global_started = float(started_path.read_text().strip())
    except (OSError, ValueError):
        global_started = None
    rows = []
    for record in records_payload.get('records', []):
        if not isinstance(record, dict):
            continue
        stages = []
        usage = {'prompt': 0, 'completion': 0, 'total': 0}
        for stage in record.get('stages') or []:
            if not isinstance(stage, dict):
                continue
            stage_usage = usage_for_stage(stage)
            for key in usage:
                usage[key] += stage_usage[key]
            model_result = stage.get('model_result') or {}
            stages.append({
                'name': stage.get('name'),
                'seconds': stage.get('seconds'),
                'tokens': stage_usage,
                'finish_reason': model_result.get('finish_reason'),
            })
        started_unix = record.get('started_unix')
        finished_unix = record.get('finished_unix')
        rows.append({
            'task_id': record.get('task_id'),
            'arm': record.get('arm'),
            'status': 'pass' if record.get('training_ok') is True else 'failed',
            'outcome': outcome(record.get('error'), record.get('training_ok')),
            'training_ok': record.get('training_ok'),
            'finished_within_budget': record.get('finished_within_budget'),
            'seconds': record.get('seconds'),
            'started_elapsed_seconds': (started_unix - global_started
                                        if isinstance(started_unix, (int, float))
                                        and isinstance(global_started, (int, float)) else None),
            'finished_elapsed_seconds': (finished_unix - global_started
                                         if isinstance(finished_unix, (int, float))
                                         and isinstance(global_started, (int, float)) else None),
            'tokens': usage,
            'stages': stages,
            # These are training-only artifacts.  Do not include the source
            # task object or any query target in this dashboard projection.
            'prior_arm': record.get('prior_arm'),
            'prior_completion_tokens': record.get('prior_completion_tokens'),
            'prior_training_ok': record.get('prior_training_ok'),
            'prior_source': record.get('source'),
            'output': ((record.get('stages') or [{}])[-1].get('content')
                       if isinstance((record.get('stages') or [{}])[-1], dict) else None),
            'error': record.get('error'),
        })
    scheduled = int(records_payload.get('settings', {}).get('scheduled_jobs',
                  records_payload.get('completed_jobs', len(rows))) or len(rows))
    completed = int(records_payload.get('completed_jobs', len(rows)) or len(rows))
    final = bool((run / 'COMPLETED').exists() and completed >= scheduled)
    if rows and not final:
        state_name = 'running'
    else:
        state_name = 'complete' if final else 'unavailable'
    finish_times = [row['finished_elapsed_seconds'] for row in rows
                    if isinstance(row.get('finished_elapsed_seconds'), (int, float))]
    total_tokens = sum((row.get('tokens') or {}).get('total', 0) for row in rows)
    startup_seconds = read_text_number(run / 'SERVER_STARTUP_SECONDS')
    wall_seconds = max(finish_times) if finish_times else None
    return {
        'schema_version': 'opencode-reasoning-code-handoff-dashboard-v1',
        'run_id': 'opencode-reasoning-code-handoff14-20260907',
        'title': 'GH200 code handoff · c14',
        'state': {'name': state_name, 'active': state_name == 'running', 'final': final},
        'source': {
            'archive_root': str(archive),
            'kind': 'training_verifier_only',
            'query_inputs_visible': bool(settings.get('query_inputs_visible', True)),
            'query_labels_deployed': bool(settings.get('query_labels_deployed', False)),
            'query_outputs_available': bool(settings.get('query_outputs_available', False)),
            'official_score_status': 'not_applicable',
            'model_id': settings.get('model_id') or (plan.get('execution') or {}).get('model_id'),
            'prior_arm': settings.get('prior_arm'),
        },
        'scheduled_jobs': scheduled,
        'completed_jobs': completed,
        'training_passes': sum(row.get('training_ok') is True for row in rows),
        'concurrency': settings.get('concurrency', (plan.get('cohort') or {}).get('concurrency', 14)),
        'budget_seconds': settings.get('budget_seconds', (plan.get('execution') or {}).get('budget_seconds_before_server_start')),
        'server_startup_seconds': startup_seconds,
        'wall_seconds_startup_inclusive': wall_seconds,
        'total_tokens': total_tokens,
        'tokens_per_completed_item': total_tokens / len(rows) if rows else None,
        'rows': rows,
        'note': 'Training-only code handoff after the repair pass; no official ARC-2 score and no query labels were used.',
    }


def official_equivalents(submission, solutions, task_ids):
    totals = [0.0, 0.0]
    for tid in task_ids:
        targets = solutions[tid]
        rows = submission.get(tid, [{} for _ in targets])
        if len(rows) != len(targets) or not targets:
            raise ValueError('Scoring query count differs')
        totals[0] += sum(row.get('attempt_1') == target for row, target in zip(rows, targets)) / len(targets)
        totals[1] += sum(any(row.get(k) == target for k in ('attempt_1', 'attempt_2')) for row, target in zip(rows, targets)) / len(targets)
    return {'top1': totals[0] / len(task_ids), 'top2': totals[1] / len(task_ids),
            'top1_points': totals[0], 'top2_points': totals[1], 'tasks': len(task_ids)}


def score_view(archive, panel):
    # Additional viewer metrics use only the already-frozen, assessed snapshots.
    assessment = read(archive / panel / 'assessment.json')
    scores = read(archive / panel / 'scores.json') if assessment else None
    if not scores or not scores.get('labels_used_only_after_all_arms_frozen'):
        return None
    if (assessment.get('status') != 'ENCODING_STAGE_ASSESSED'
            or assessment.get('panel') != panel or scores.get('panel') != panel
            or assessment.get('scores_sha256') != hashlib.sha256((archive / panel / 'scores.json').read_bytes()).hexdigest()):
        return None
    results = {name: [dict(row) for row in rows if row['cutoff_seconds'] == 3600]
               for name, rows in scores['results'].items()}
    if results:
        def verified(path):
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != scores['source_sha256'].get(str(path)):
                raise ValueError('Scored source identity changed')
            return json.loads(raw)
        solutions = verified(Path(scores['solutions_path']))
        for name, rows in results.items():
            root = archive / panel / name
            task_ids = verified(root / 'panel.json')['dev_task_ids' if panel == 'development' else 'confirm_task_ids']
            started = scores['arm_metadata'][name]['global_started_unix']
            eligible = []
            for receipt in sorted((root / 'publication_observations').glob('*.receipt.json')):
                item = verified(receipt)
                if item['observed_unix'] <= started + 3600:
                    eligible.append((item['observed_unix'], receipt))
            submission = {}
            if eligible:
                receipt = sorted(eligible, key=lambda x: x[0])[-1][1]
                submission = verified(receipt.with_name(receipt.name.replace('.receipt.json', '.submission.json')))
            metrics = official_equivalents(submission, solutions, task_ids)
            if abs(metrics['top2'] - rows[0]['task_macro']) > 1e-12:
                raise ValueError('Viewer top-2 differs from audited score')
            rows[0].update(metrics)
    return {'selected_encoding': assessment['selected_encoding'],
            'candidate_results': assessment['candidate_results'],
            'results': results}


def score_completed_tasks(arm, source):
    solutions = None
    completed = {}
    for task in arm['tasks']:
        predictions = task.get('committed_predictions')
        if predictions is None or task['phase'] != 'complete':
            continue
        if solutions is None:
            solutions = (read(ROOT / 'eval_out/qwen38_27b_stage_aligned_grpo_rollouts_v1_20260907/local_scoring/solutions.json')
                         if source == 'eval_support_stagealigned' else
                         read(ROOT / 'eval_out/qwen35_9b_reasoning_distill_hard_mixed16_v1_20260907/local_scoring/solutions.json')
                         if source == 'hard_mixed' else
                         read(ROOT / 'eval_out/arc2_eval_support_fold_hard15_v1_20260907/local_scoring/solutions.json')
                         if source == 'eval_support_fold' else
                         read(ROOT / f'data/arc-agi-2_{source}_solutions.json'))
        completed[task['task_id']] = predictions
        metrics = official_equivalents(completed, solutions, [task['task_id']])
        task['test_top1'], task['test_top2'] = metrics['top1'], metrics['top2']
    if solutions is not None:
        arm['live_scores'] = official_equivalents(completed, solutions, [t['task_id'] for t in arm['tasks']])


def score_consensus_ensemble(progress, source='training'):
    """Score a label-free top-two vote across all currently completed arms."""
    arms = progress.get('arms') or []
    if not arms:
        return None
    task_ids = [task['task_id'] for task in arms[0].get('tasks') or []]
    solutions = read(ROOT / f'data/arc-agi-2_{source}_solutions.json')
    submission = {}
    completed_attempts = 0
    for task_id in task_ids:
        per_arm = []
        for arm in arms:
            task = next((item for item in arm.get('tasks', []) if item['task_id'] == task_id), None)
            predictions = task.get('committed_predictions') if task else None
            if predictions is not None and task.get('phase') == 'complete':
                completed_attempts += 1
                per_arm.append(predictions)
        rows = []
        for query_index in range(len(solutions[task_id])):
            counts = {}
            grids = {}
            for predictions in per_arm:
                for slot in ('attempt_1', 'attempt_2'):
                    grid = predictions[query_index].get(slot)
                    if grid is None:
                        continue
                    key = json.dumps(grid, separators=(',', ':'))
                    counts[key] = counts.get(key, 0) + 1
                    grids[key] = grid
            ranked = sorted(counts, key=lambda key: (-counts[key], key))
            rows.append({'attempt_1': grids[ranked[0]] if ranked else None,
                         'attempt_2': grids[ranked[1]] if len(ranked) > 1 else None})
        submission[task_id] = rows
    metrics = official_equivalents(submission, solutions, task_ids)
    oracle_points = 0.0
    for task_id in task_ids:
        hits = []
        for query_index, target in enumerate(solutions[task_id]):
            hit = False
            for arm in arms:
                task = next((item for item in arm.get('tasks', []) if item['task_id'] == task_id), None)
                predictions = task.get('committed_predictions') if task else None
                if predictions is not None and any(predictions[query_index].get(slot) == target for slot in ('attempt_1', 'attempt_2')):
                    hit = True
                    break
            hits.append(hit)
        oracle_points += sum(hits) / len(hits)
    elapsed = max((arm.get('elapsed_seconds') or 0 for arm in arms), default=0)
    return {**metrics, 'oracle_union_points': oracle_points,
            'elapsed_seconds': elapsed, 'completed_task_attempts': completed_attempts,
            'task_attempts_per_hour': completed_attempts * 3600 / elapsed if elapsed else 0,
            'consensus_solves_per_hour': metrics['top2_points'] * 3600 / elapsed if elapsed else 0,
            'oracle_solves_per_hour': oracle_points * 3600 / elapsed if elapsed else 0}


def score_outer_airv_ensemble(progress, source='training'):
    result = score_consensus_ensemble(progress, source)
    if result is None:
        return None
    stats = [arm.get('outer_airv') for arm in progress.get('arms') or []]
    stats = [item for item in stats if item]
    if not stats:
        return result
    attempts = sum(item['attempt_count'] for item in stats)
    verified_attempts = sum(item['training_verified_attempt_count'] for item in stats)
    token_rows = [item.get('tokens') or {} for item in stats]
    total_tokens = sum(item.get('total', 0) for item in token_rows)
    reported_attempts = sum(item.get('reported_attempts', 0) for item in token_rows)
    elapsed = result['elapsed_seconds']
    result.update({
        'completed_task_attempts': attempts,
        'training_verified_attempts': verified_attempts,
        'task_attempts_per_hour': attempts * 3600 / elapsed if elapsed else 0,
        'active_workers': sum(item['active_workers_after_refill'] for item in stats),
        'high_priority_queued': sum(item['high_priority_queued'] for item in stats),
        'diversity_queued': sum(item['diversity_queued'] for item in stats),
        'reported_tokens': total_tokens,
        'reported_token_attempts': reported_attempts,
        'tokens_per_reported_attempt': total_tokens / reported_attempts if reported_attempts else None,
    })
    return result


def annotate_research_holds(snapshot):
    """A prepared experiment is not queued when the launcher is held for review."""
    hold = read(ROOT / 'eval_out/qwen38_27b_stage_aligned_balanced_grpo_train_v1_20260907/RESEARCH_HOLD.json')
    if not hold or hold.get('status') != 'held_for_matched_control':
        return
    for key in ('evalsupportstagealignedbalancedtrain', 'evalsupporthard15stagealignedbalancedgrpo27'):
        panel = snapshot.get('panels', {}).get(key, {})
        if panel.get('service', {}).get('ActiveState') in ('active', 'activating'):
            continue  # Live service evidence takes precedence over a planning note.
        for arm in panel.get('arms', []):
            if arm.get('status') == 'queued' and not arm.get('started_unix'):
                arm['status'] = 'held'
                arm['status_reason'] = hold['reason']
                for task in arm.get('tasks', []):
                    if task.get('phase') == 'queued':
                        task['phase'] = 'held'


def refresh():
    global state
    while True:
        try:
            proc = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
                '-i', '/home/jcole75/.ssh/tpu_key', 'ubuntu@192.222.56.189', 'python3 -'],
                input=(ROOT / 'scripts/collect_opencode_encoding_progress.py').read_text(),
                text=True, capture_output=True, timeout=45, check=True)
            snapshot = json.loads(proc.stdout)
            snapshot['scores'] = {p: score_view(ARCHIVE, p) for p in ('development', 'confirmation')}
            snapshot['scores']['eval15'] = score_view(EVAL_ARCHIVE, 'confirmation')
            snapshot['scores']['wave2dev'] = score_view(WAVE2_ARCHIVE, 'development')
            snapshot['scores']['wave2eval'] = score_view(WAVE2_ARCHIVE, 'confirmation')
            for key, panel in (('pseudodev', 'development'), ('pseudoeval', 'confirmation')):
                snapshot['scores'][key] = read(PSEUDO_ARCHIVE / panel / 'pseudocode_scores.json')
            for key, panel in (('fastdev', 'development'), ('fasteval', 'confirmation')):
                snapshot['scores'][key] = read(EFFICIENCY_ARCHIVE / panel / 'efficiency_scores.json')
            snapshot['scores']['singledev'] = None
            snapshot['scores']['relaxeddev'] = None
            snapshot['scores']['strategydev'] = None
            snapshot['scores']['portfoliodev'] = None
            snapshot['scores']['airvdev'] = None
            snapshot['scores']['arclangdev'] = None
            snapshot['scores']['revalidateddev'] = None
            snapshot['scores']['compileddev'] = None
            snapshot['scores']['twopassdev'] = None
            snapshot['scores']['iterativedev'] = None
            snapshot['scores']['generaldev'] = None
            snapshot['scores']['fullcodedev'] = None
            snapshot['scores']['hybriddev'] = None
            snapshot['scores']['guideddev'] = None
            snapshot['scores']['seededdev'] = None
            snapshot['scores']['evalmatcheddev'] = None
            snapshot['scores']['dualairvdev'] = None
            snapshot['scores']['residualdev'] = None
            snapshot['scores']['dualeval15'] = None
            snapshot['scores']['thirdseeddev'] = None
            snapshot['scores']['tripleeval15'] = None
            snapshot['scores']['originaleval15'] = None
            snapshot['scores']['inventorydev'] = None
            snapshot['scores']['seededconfirm'] = None
            snapshot['scores']['seededeval'] = None
            snapshot['scores']['parserdev'] = None
            snapshot['scores']['headroomdev'] = None
            snapshot['scores']['rewritedev'] = None
            snapshot['scores']['qwen9bdev'] = None
            snapshot['scores']['qwen9bthroughput'] = None
            snapshot['scores']['qwen9bdirect'] = None
            snapshot['scores']['qwen9bairv'] = None
            snapshot['scores']['qwen27bairv'] = None
            snapshot['scores']['distillteacher'] = None
            snapshot['scores']['distillteachergrpo'] = None
            snapshot['scores']['reasondistilleval'] = None
            snapshot['scores']['hardmixeddev'] = None
            snapshot['scores']['evalsupporthard15'] = None
            snapshot['scores']['evalsupporthard15base27'] = None
            snapshot['scores']['evalsupporthard15base27rewrite'] = None
            snapshot['scores']['evalsupporthard15grpo27'] = None
            snapshot['scores']['evalsupporthard15matchedbase27'] = None
            snapshot['scores']['evalsupporthard15stageonly27'] = None
            snapshot['scores']['evalsupporthard15stagealignedgrpo27'] = None
            snapshot['scores']['evalsupporthard15stagealignedbalancedgrpo27'] = None
            snapshot['scores']['evalsupportstagealigned'] = None
            snapshot['scores']['evalsupportstagealignedtrain'] = None
            snapshot['scores']['evalsupportstagealignedbalancedtrain'] = None
            snapshot['scores']['evalsupportgrpo'] = None
            snapshot['scores']['evalsupportgrpotrain'] = None
            snapshot['scores']['reasondistilleval15'] = None
            snapshot['scores']['direct27eval'] = None
            snapshot['scores']['concise9beval'] = None
            snapshot['scores']['distillfrontiereval15'] = None
            snapshot['scores']['distilleval'] = None
            snapshot['scores']['distill32'] = None
            snapshot['scores']['distilllong'] = None
            snapshot['scores']['distilldirect'] = None
            snapshot['scores']['distillepoch1'] = None
            snapshot['scores']['distilldpo'] = None
            snapshot['scores']['grpoeval'] = None
            snapshot['scores']['grpo27eval'] = None
            snapshot['scores']['joint27eval15'] = None
            snapshot['scores']['airveval15'] = None
            for panel in SEEDED_EVAL_PANELS:
                snapshot['scores'][panel] = None
            for panel in SEEDED_HOLDOUT_PANELS:
                snapshot['scores'][panel] = None
            # User-requested completed-arm visibility. Decisions still come only
            # from the immutable whole-stage coordinator and its original gate.
            for panel, progress in snapshot['panels'].items():
                preview = {}
                solutions = None
                for arm in progress['arms']:
                    score_completed_tasks(arm, 'eval_support_stagealigned' if panel == 'evalsupportstagealigned' else 'hard_mixed' if panel == 'hardmixeddev' else 'eval_support_fold' if panel in ('evalsupporthard15', 'evalsupporthard15base27', 'evalsupporthard15base27rewrite', 'evalsupporthard15grpo27', 'evalsupporthard15stagealignedgrpo27', 'evalsupporthard15matchedbase27', 'evalsupporthard15stageonly27', 'evalsupporthard15stagealignedbalancedgrpo27') else ('evaluation' if panel in ('eval15', 'wave2eval', 'pseudoeval', 'fasteval', 'seededeval', 'dualeval15', 'tripleeval15', 'originaleval15', 'joint27eval15', 'airveval15', 'reasondistilleval15', 'distillfrontiereval15', *SEEDED_EVAL_PANELS, *SEEDED_HOLDOUT_PANELS) else 'training'))
                    final_submission = arm.pop('final_submission', None)
                    frozen = arm.pop('frozen_snapshot', None)
                    if frozen is None:
                        continue
                    if solutions is None:
                        source = 'eval_support_stagealigned' if panel == 'evalsupportstagealigned' else 'hard_mixed' if panel == 'hardmixeddev' else 'eval_support_fold' if panel in ('evalsupporthard15', 'evalsupporthard15base27', 'evalsupporthard15base27rewrite', 'evalsupporthard15grpo27', 'evalsupporthard15stagealignedgrpo27', 'evalsupporthard15matchedbase27', 'evalsupporthard15stageonly27', 'evalsupporthard15stagealignedbalancedgrpo27') else ('evaluation' if panel in ('eval15', 'wave2eval', 'pseudoeval', 'fasteval', 'seededeval', 'dualeval15', 'tripleeval15', 'originaleval15', 'joint27eval15', 'airveval15', 'reasondistilleval15', 'distillfrontiereval15', *SEEDED_EVAL_PANELS, *SEEDED_HOLDOUT_PANELS) else 'training')
                        solutions = (read(ROOT / 'eval_out/qwen38_27b_stage_aligned_grpo_rollouts_v1_20260907/local_scoring/solutions.json')
                                     if source == 'eval_support_stagealigned' else
                                     read(ROOT / 'eval_out/qwen35_9b_reasoning_distill_hard_mixed16_v1_20260907/local_scoring/solutions.json')
                                     if source == 'hard_mixed' else
                                     read(ROOT / 'eval_out/arc2_eval_support_fold_hard15_v1_20260907/local_scoring/solutions.json')
                                     if source == 'eval_support_fold' else
                                     read(ROOT / f'data/arc-agi-2_{source}_solutions.json'))
                    metrics = official_equivalents(frozen['submission'], solutions, [t['task_id'] for t in arm['tasks']])
                    if final_submission is not None:
                        final_metrics = official_equivalents(final_submission, solutions, [t['task_id'] for t in arm['tasks']])
                        metrics['final_top1'] = final_metrics['top1']
                        metrics['final_top2'] = final_metrics['top2']
                        metrics['final_top1_points'] = final_metrics['top1_points']
                        metrics['final_top2_points'] = final_metrics['top2_points']
                        for task in arm['tasks']:
                            task_metrics = official_equivalents(final_submission, solutions, [task['task_id']])
                            task['test_top1'] = task_metrics['top1']
                            task['test_top2'] = task_metrics['top2']
                    preview[arm['name']] = [{'cutoff_seconds': 3600, **metrics,
                        'provenance': {k: v for k, v in frozen.items() if k != 'submission'}}]
                if preview and snapshot['scores'][panel] is None:
                    snapshot['scores'][panel] = {'preliminary': True, 'selected_encoding': None,
                        'candidate_results': {}, 'results': preview}
                if panel == 'qwen9bthroughput':
                    snapshot['throughput_ensemble'] = score_consensus_ensemble(progress)
                if panel == 'qwen9bdirect':
                    snapshot['direct_ensemble'] = score_consensus_ensemble(progress)
                if panel == 'qwen9bairv':
                    snapshot['outer_airv_ensemble'] = score_outer_airv_ensemble(progress)
                if panel == 'qwen27bairv':
                    snapshot['outer_airv_27b'] = score_outer_airv_ensemble(progress)
                for arm in progress['arms']:
                    for task in arm['tasks']:
                        task.pop('committed_predictions', None)
            preview_path = ROOT / 'eval_out/opencode_encoding_completed_arm_preview_20260905.json'
            preview_path.write_text(json.dumps({'observed_unix': snapshot['observed_unix'],
                'status': 'COMPLETED_ARM_VIEW_ONLY', 'scores': snapshot['scores'],
                'selection_rules_changed': False, 'labels_sent_to_gh200': False}, indent=2) + '\n')
            snapshot['eval15_decision'] = read(EVAL_ARCHIVE / 'EVAL15_DECISION.json')
            snapshot['eval15_completion'] = read(EVAL_ARCHIVE / 'COMPLETE.json')
            snapshot['wave2_completion'] = read(WAVE2_ARCHIVE / 'COMPLETE.json')
            snapshot['efficiency_completion'] = read(EFFICIENCY_ARCHIVE / 'COMPLETE.json')
            snapshot['pseudocode_completion'] = read(PSEUDO_ARCHIVE / 'COMPLETE.json')
            snapshot['wave2_queued'] = read(WAVE2_ARCHIVE / 'QUEUED.json')
            snapshot['border_token_screen'] = read(ROOT / 'docs/experiments/opencode_board_encoding_border_token_screen_20260905.json')
            snapshot['decision'] = read(ARCHIVE / 'DEVELOPMENT_DECISION.json')
            snapshot['completion'] = read(ARCHIVE / 'COMPLETE.json')
            snapshot['token_counts'] = read(ROOT / 'docs/experiments/opencode_board_encoding_retry1_token_counts_20260905.json')
            annotate_research_holds(snapshot)
            # Reflect the active study in the header.  The older coordinators are
            # already complete, so showing one of them as "inactive" while a
            # newer panel is running makes the dashboard look stale.
            live_panels = [
                (panel, progress) for panel, progress in snapshot['panels'].items()
                if progress.get('service', {}).get('ActiveState') in ('active', 'activating')
                and any(arm.get('status') == 'running' for arm in progress.get('arms', []))
            ]
            if live_panels:
                panel, progress = live_panels[0]
                snapshot['coordinator'] = {**progress['service'], 'panel': panel}
            else:
                snapshot['coordinator'] = {'ActiveState': 'inactive', 'MainPID': '0', 'Result': 'success'}
            with lock:
                state = snapshot
        except Exception as exc:
            with lock:
                state = {**state, 'error': f'Progress refresh failed ({type(exc).__name__}: {exc}); last observation retained.'}
        time.sleep(10)


def task_detail(panel, arm, tid):
    if panel not in ('development', 'confirmation', 'eval15', 'wave2dev', 'wave2eval', 'pseudodev', 'pseudoeval', 'fastdev', 'fasteval', 'singledev', 'relaxeddev', 'strategydev', 'arclangdev', 'revalidateddev', 'compileddev', 'twopassdev', 'iterativedev', 'generaldev', 'fullcodedev', 'hybriddev', 'guideddev', 'seededdev', 'inventorydev', 'seededconfirm', 'seededeval', *SEEDED_EVAL_PANELS, 'parserdev', *SEEDED_HOLDOUT_PANELS, 'headroomdev', 'rewritedev', 'qwen9bdev', 'qwen9bthroughput', 'qwen9bdirect', 'qwen9bairv', 'qwen27bairv', 'distillteacher', 'distillteachergrpo', 'reasondistilleval', 'reasondistilleval15', 'hardmixeddev', 'evalsupporthard15', 'evalsupporthard15base27', 'evalsupporthard15base27rewrite', 'evalsupporthard15grpo27', 'evalsupporthard15stagealignedgrpo27', 'evalsupporthard15matchedbase27', 'evalsupporthard15stageonly27', 'evalsupporthard15stagealignedbalancedgrpo27', 'evalsupportstagealigned', 'evalsupportstagealignedtrain', 'evalsupportstagealignedbalancedtrain', 'evalsupportgrpo', 'evalsupportgrpotrain', 'direct27eval', 'concise9beval', 'distillfrontiereval15', 'distilleval', 'distill32', 'distilllong', 'distilldirect', 'distillepoch1', 'distilldpo', 'grpoeval', 'grpo27eval', 'joint27eval15', 'airveval15', 'evalmatcheddev', 'dualairvdev', 'residualdev', 'dualeval15', 'thirdseeddev', 'tripleeval15', 'originaleval15', 'portfoliodev', 'airvdev') or not re.fullmatch(r'(digits|lowercase|uppercase|border_case|punctuation|pseudocode|fast|screened|single|integrated|review|portfolio|rot90|flip_h|transpose|arclang|revalidated|compiled|two_pass|iterative|general|original|hybrid|guided|seeded|inventory|seededc|seedede[2-6]?|parser|holdout[12]|headroom|rewrite|original9b|best9b|mixed27to9|direct9to27|digits9b|punctuation9b|lowercase9b|uppercase9b|teacher27b|teachergrpo27|reasondistill|reasoning64_(?:8k|4k)|step5|direct27u(?:16|32)|concise9b|base27|base27rewrite|evalsupport-?grpo27|stagealigned-?grpo27|stagealignedmatchedbase27|stagealignedstageonly27|stagealigned-balanced-grpo27-g(?:008|016|024|032)|stagealigned-base27|stagealignedtrain|stagealignedbalancedtrain|evalsupportgrpo|evalsupportgrpotrain|base9b|distill5|distill10|epoch1think|epoch1direct|dpo|grpo12|grpo27|evalmatched|candidate|airv27b|residual)-r[01]', arm) or not re.fullmatch(r'[0-9a-f]{8}', tid):
        raise ValueError('Invalid task selection')
    proc = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
        '-i', '/home/jcole75/.ssh/tpu_key', 'ubuntu@192.222.56.189',
        f'python3 - {panel} {arm} {tid}'],
        input=(ROOT / 'scripts/collect_opencode_encoding_progress.py').read_text(),
        text=True, capture_output=True, timeout=45, check=True)
    result = json.loads(proc.stdout)
    result['gold'] = None
    # User-requested task completion scoring is local viewer-only feedback.
    archive, score_panel, source = (EVAL_ARCHIVE, 'confirmation', 'evaluation') if panel == 'eval15' else (ARCHIVE, panel, 'training')
    if panel in ('evalsupportgrpo', 'evalsupportgrpotrain'):
        source = 'eval_support_grpo'
    if panel.startswith(('seededeval', 'seededholdout')) or panel in ('dualeval15', 'tripleeval15', 'originaleval15', 'joint27eval15', 'airveval15', 'reasondistilleval15', 'distillfrontiereval15'):
        source = 'evaluation'
    if panel in ('evalsupporthard15', 'evalsupporthard15base27', 'evalsupporthard15base27rewrite', 'evalsupporthard15grpo27', 'evalsupporthard15stagealignedgrpo27', 'evalsupporthard15matchedbase27', 'evalsupporthard15stageonly27', 'evalsupporthard15stagealignedbalancedgrpo27'):
        source = 'eval_support_fold'
    if panel in ('evalsupportstagealigned', 'evalsupportstagealignedtrain', 'evalsupportstagealignedbalancedtrain'):
        source = 'eval_support_stagealigned'
    if panel in ('wave2dev', 'wave2eval'):
        archive, score_panel, source = WAVE2_ARCHIVE, ('development' if panel == 'wave2dev' else 'confirmation'), ('training' if panel == 'wave2dev' else 'evaluation')
    if panel in ('pseudodev', 'pseudoeval'):
        archive, score_panel, source = PSEUDO_ARCHIVE, ('development' if panel == 'pseudodev' else 'confirmation'), ('training' if panel == 'pseudodev' else 'evaluation')
    if panel in ('fastdev', 'fasteval'):
        archive, score_panel, source = EFFICIENCY_ARCHIVE, ('development' if panel == 'fastdev' else 'confirmation'), ('training' if panel == 'fastdev' else 'evaluation')
    task_complete = (bool(result.get('task'))
                     and (len(result.get('records', [])) == len(result['task']['test'])
                          or (panel == 'evalsupportstagealignedtrain'
                              and bool(result.get('outer_airv_attempts')))))
    if task_complete or result.get('generation_frozen') or score_view(archive, score_panel) is not None:
        result['gold'] = (read(ROOT / 'eval_out/qwen38_27b_stage_aligned_grpo_rollouts_v1_20260907/local_scoring/solutions.json').get(tid)
                          if source == 'eval_support_stagealigned' else
                          read(ROOT / 'eval_out/qwen38_27b_eval_support_grpo_v1_20260907/data/host_only_support_solutions.json').get(tid)
                          if source == 'eval_support_grpo' else
                          read(ROOT / 'eval_out/arc2_eval_support_fold_hard15_v1_20260907/local_scoring/solutions.json').get(tid)
                          if source == 'eval_support_fold' else
                          read(ROOT / f'data/arc-agi-2_{source}_solutions.json').get(tid))
    return result


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split('?', 1)[0]
        if path == '/api/local-research-status':
            from dashboard_local_research_status import local_research_snapshot
            body = json.dumps(local_research_snapshot()).encode()
            content_type = 'application/json'
        elif path == '/api/recovery-coders-status':
            from dashboard_local_research_status import recovery_coder_snapshot
            body = json.dumps(recovery_coder_snapshot()).encode()
            content_type = 'application/json'
        elif path == '/api/state':
            with lock:
                body = json.dumps(state).encode()
            content_type = 'application/json'
        elif path == '/api/gh200-diffusiongemma-current':
            from diffusiongemma_current_status import diffusiongemma_current_snapshot
            body = json.dumps(diffusiongemma_current_snapshot()).encode()
            content_type = 'application/json'
        elif path == '/api/vastl4fix4':
            body = json.dumps(vast_l4fix4_snapshot()).encode()
            content_type = 'application/json'
        elif path == '/api/gh200-eval15-current':
            body = json.dumps(gh200_eval15_snapshot()).encode()
            content_type = 'application/json'
        elif path == '/api/gh200-reserved-canary':
            current = read(ROOT / 'eval_out/opencode_reserved_delivery_canary_20260907/LIVE_STATUS.json') or {}
            analysis = read(ROOT / 'eval_out/opencode_training_analysis_train15_20260907/LIVE_STATUS.json') or {}
            if analysis.get('status') in ('running', 'complete', 'failed'):
                current = analysis
                current['run'] = 'trainanalysis'
            elif analysis:
                current['queued_next'] = 'matched original-code arm permitting training-only Python inspection'
            repl = read(ROOT / 'eval_out/opencode_training_repl_train15_20260907/LIVE_STATUS.json') or {}
            if repl.get('status') in ('running', 'complete', 'failed'):
                current = dict(repl, run='trainrepl')
            elif repl:
                current['queued_next'] = 'matched persistent training-only Python REPL arm'
            evaluation = read(ROOT / 'eval_out/opencode_training_inspection_selected_eval15_20260907/LIVE_STATUS.json') or {}
            if evaluation.get('status') in ('running', 'complete', 'failed'):
                current = dict(evaluation, run='inspectioneval', scope='PUBLIC EVALUATION')
            elif evaluation:
                current['queued_next'] = 'training-selected executable policy on uniform random public evaluation15'
            control = read(ROOT / 'eval_out/opencode_original_random_eval15_control_20260907/LIVE_STATUS.json') or {}
            if control.get('status') in ('running', 'complete', 'failed'):
                current = dict(control, run='originalrandom', scope='PUBLIC EVALUATION')
            elif control:
                current['queued_next'] = 'matched original-code control on the same random public evaluation15'
            if evaluation or control:
                current['paired_runs'] = [dict(label=label, status=data.get('status', 'prepared'), complete=data.get('complete', 0), top2=sum(r.get('top2') or 0 for r in data.get('rows', []))) for label, data in [('Training-inspection candidate', evaluation), ('Original-code control', control)]]
            native9b = read(ROOT / 'eval_out/opencode_9b_native_training15_20260907/LIVE_STATUS.json') or {}
            if native9b.get('status') in ('running', 'complete', 'failed'):
                current = dict(native9b, run='native9b', scope='PUBLIC TRAINING')
            elif native9b:
                current['queued_next'] = (current.get('queued_next', '') + '; then Qwen3.5-9B native-code training15').lstrip('; ')
            tool_delivery = read(ROOT / 'eval_out/opencode_tool_delivery_training15_20260907/LIVE_STATUS.json') or {}
            if tool_delivery.get('status') in ('running', 'complete', 'failed'):
                current = dict(tool_delivery, run='tooldelivery', scope='PUBLIC TRAINING')
            elif tool_delivery:
                current['queued_next'] = (current.get('queued_next', '') + '; then native-tool delivery training15 after random visual evaluation').lstrip('; ')
            body = json.dumps(current).encode()
            content_type = 'application/json'
        elif path == '/api/gh200-residual-tools':
            current = read(ROOT / 'eval_out/opencode_visual_residual_tools_20260907/LIVE_STATUS.json') or {}
            seeded = read(ROOT / 'eval_out/opencode_visual_seeded_tools_20260907/LIVE_STATUS.json') or {}
            body = json.dumps(seeded if seeded.get('status') in ('running', 'complete', 'failed') else current).encode()
            content_type = 'application/json'
        elif path == '/api/gh200-visual-pair':
            current = read(ROOT / 'eval_out/opencode_visual_cascade_train15_20260907/LIVE_STATUS.json') or {}
            if current:
                current['run'] = 'cascade'
                current['provenance'] = 'ARC-AGI-2 public TRAINING: frozen 15-task integrated visual-to-executable cascade, 1380 seconds including startup. Route on training verification only. Query scoring is local. Intermediate candidates may change during refinement.'
            else:
                current = read(ROOT / 'eval_out/opencode_visual_pair_v2_20260907/LIVE_STATUS.json') or {}
            body = json.dumps(current).encode()
            content_type = 'application/json'
        elif path == '/api/gh200-visual-eval15':
            current = read(ROOT / 'eval_out/opencode_visual_cascade_eval15_20260907/LIVE_STATUS.json') or {}
            if current:
                current['run'] = 'evalcascade'
                current['provenance'] = 'ARC-AGI-2 public EVALUATION: fixed smallest15 outside holdout30, 19 queries; integrated visual-to-executable cascade, 1380 seconds including startup. Training-verifier routing only; query labels scored locally.'
            else:
                current = read(ROOT / 'eval_out/opencode_visual_eval15_20260907/LIVE_STATUS.json') or {}
            random_panel = read(ROOT / 'eval_out/opencode_visual_random_eval15_20260907/LIVE_STATUS.json') or {}
            if random_panel:
                current = dict(random_panel, run='randomvisual', title='GH200 · uniform random 15 · visual pseudocode-to-code')
            body = json.dumps(current).encode()
            content_type = 'application/json'
        elif path == '/api/vast-l4-current':
            body = json.dumps(vast_l4_current_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/nvarc-current', '/api/nvarc-replacement2-current'):
            body = json.dumps(nvarc_current_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/gh200-rlm-training15', '/api/rlm-training-current'):
            body = json.dumps(rlm_training_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/gh200-rlm-vision-pair', '/api/rlm-vision-pair-current'):
            body = json.dumps(rlm_vision_pair_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/gh200-rlm-all9b-training15',
                      '/api/rlm-all9b-training15-current'):
            body = json.dumps(rlm_all9b_training_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/gh200-rlm-all9b-public-eval15',
                      '/api/rlm-all9b-public-eval15-current'):
            body = json.dumps(rlm_all9b_public_eval_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/gh200-rlm-all9b-autonomous-public-eval15',
                      '/api/rlm-all9b-autonomous-public-eval15-current'):
            body = json.dumps(rlm_all9b_autonomous_public_eval_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/gh200-rlm-27b-autonomous-public-eval15',
                      '/api/rlm-27b-autonomous-public-eval15-current'):
            body = json.dumps(rlm_27b_autonomous_public_eval_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/gh200-rlm-nonthinking-public-eval15',
                      '/api/rlm-nonthinking-public-eval15-current'):
            body = json.dumps(rlm_nonthinking_public_eval_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/gh200-rlm-native-compaction-pair',
                      '/api/rlm-native-compaction-pair-current'):
            body = json.dumps(rlm_native_compaction_pair_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/gh200-rlm-early-hypothesis-pair',
                      '/api/rlm-early-hypothesis-pair-current'):
            body = json.dumps(rlm_early_hypothesis_pair_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/gh200-rlm-public-vision-eval15',
                      '/api/rlm-public-vision-eval15-current'):
            body = json.dumps(rlm_public_vision_eval_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/gh200-rlm-summary-pair', '/api/rlm-summary-pair-current'):
            body = json.dumps(rlm_summary_pair_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/gh200-rlm-pseudocode-crossmodel',
                      '/api/rlm-pseudocode-crossmodel-current'):
            body = json.dumps(pseudocode_crossmodel_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/gh200-rlm-pseudocode-crossmodel-public',
                      '/api/rlm-pseudocode-crossmodel-public-current'):
            body = json.dumps(pseudocode_crossmodel_public_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/gh200-rlm-single-call-teacher-coders-public',
                      '/api/rlm-single-call-teacher-coders-public-current'):
            body = json.dumps(single_call_teacher_coders_public_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/triage-shadow-screen-current',
                      '/api/opencode-task-triage-shadow-screen-current'):
            body = json.dumps(triage_shadow_screen_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/opencode-original-current-source-random15',
                      '/api/original-current-source-random15'):
            body = json.dumps(original_current_source_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/triage-solver-development-current',
                      '/api/opencode-task-triage-solver-development-current'):
            body = json.dumps(triage_solver_development_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/gh200-mixed-helper-gpu-smoke',
                      '/api/mixed-helper-gpu-smoke-current'):
            body = json.dumps(mixed_helper_gpu_smoke_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/local9b-helper-delivery',
                      '/api/local9b-helper-delivery-current'):
            body = json.dumps(local9b_helper_delivery_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/local9b-helper-token-budget',
                      '/api/local9b-helper-token-budget-current'):
            body = json.dumps(local9b_helper_token_budget_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/local9b-autonomous-smoke',
                      '/api/local9b-autonomous-smoke-current'):
            body = json.dumps(local9b_autonomous_smoke_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/local9b-state-ledger-smoke',
                      '/api/local9b-state-ledger-smoke-current'):
            body = json.dumps(local9b_state_ledger_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/local9b-native-repl',
                      '/api/local9b-native-repl-current'):
            body = json.dumps(local9b_native_repl_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/gh200-owned-tail',
                      '/api/gh200-owned-tail-current'):
            body = json.dumps(owned_tail_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/gh200-rlm-eval15', '/api/rlm-eval-current'):
            body = json.dumps(rlm_eval_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/gh200-rlm-matched-public-pairs',
                      '/api/rlm-matched-public-pairs-current'):
            body = json.dumps(gh200_rlm_matched_public_pairs_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/opencode-early-submission', '/api/early-submission-current'):
            query = parse_qs(urlsplit(self.path).query)
            run_key = query.get('run', [None])[0]
            body = json.dumps(early_submission_snapshot(run_key=run_key)).encode()
            content_type = 'application/json'
        elif path in ('/api/opencode-early-submission-runs',
                      '/api/early-submission-runs'):
            body = json.dumps(early_submission_registry_snapshot()).encode()
            content_type = 'application/json'
        elif path == '/api/research-task':
            query = parse_qs(urlsplit(self.path).query)
            try:
                body = json.dumps(research_task_detail(*(query.get(k, [''])[0] for k in ('run', 'arm', 'task')))).encode()
            except ValueError:
                self.send_error(400, 'Invalid task selection')
                return
            content_type = 'application/json'
        elif path == '/api/failure-replay14':
            body = json.dumps(failure_replay_snapshot()).encode()
            content_type = 'application/json'
        elif path == '/api/gh200-handoff14':
            body = json.dumps(gh200_handoff14_snapshot()).encode()
            content_type = 'application/json'
        elif path == '/api/task':
            query = parse_qs(urlsplit(self.path).query)
            try:
                body = json.dumps(task_detail(*(query.get(k, [''])[0] for k in ('panel', 'arm', 'task')))).encode()
            except ValueError:
                self.send_error(400, 'Invalid task selection')
                return
            except Exception:
                self.send_error(503, 'Task details temporarily unavailable')
                return
            content_type = 'application/json'
        elif path in ('/', '/grouped.html', '/grouped-encodings.html'):
            body = (ROOT / 'dashboard/opencode-encodings.html').read_bytes()
            content_type = 'text/html; charset=utf-8'
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Type', content_type)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except BrokenPipeError:
            # A browser refresh may abandon the previous request.  This is not
            # a dashboard failure and should not pollute the service status.
            pass

    def log_message(self, *_):
        pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8792)
    args = parser.parse_args()
    threading.Thread(target=refresh, daemon=True).start()
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()
