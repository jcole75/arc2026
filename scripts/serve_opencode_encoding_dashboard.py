#!/usr/bin/env python3
"""Serve live encoding progress and already-frozen local scoring artifacts."""
import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import stat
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

from qwen38_gh200_dashboard_current import snapshot as qwen38_gh200_snapshot, detail as qwen38_gh200_detail
from rlvr_dashboard_views import public_dashboard_payload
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
# Final read-only execution observation for the treatment.  The observer keeps
# only lifecycle metadata and completed native step token counters, so it can
# supplement a lagging host score without exposing model output or labels.
RLM_NATIVE_COMPACTION_TREATMENT_EXECUTION_OBSERVATION = Path(
    '/media/jcole75/8T/arc2026-runs/opencode_native_treatment_efficiency_20260909/'
    'FINAL_EXECUTION_OBSERVATION.json'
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
# Current GH200 27B-teacher -> 9B-coder public random15 pilot.  The live card
# is receipt/observer gated and reads only the local host-observer snapshot;
# the prepared bundle and remote output never become dashboard state by
# themselves.
TEACHER_ANALYSIS_9B_RUN_ID = 'opencode_teacher_analysis_to_9b_random15_20260909_hashfix1'
TEACHER_ANALYSIS_9B_CONTROL = ROOT / 'eval_out' / TEACHER_ANALYSIS_9B_RUN_ID
TEACHER_ANALYSIS_9B_PREPARATION = Path(
    '/media/jcole75/8T/arc2026-runs/' + TEACHER_ANALYSIS_9B_RUN_ID + '_prepared'
)
TEACHER_ANALYSIS_9B_ARCHIVE = Path(
    '/media/jcole75/8T/arc2026-runs/' + TEACHER_ANALYSIS_9B_RUN_ID
)
# Current GH200 27B-teacher -> 27B-coder public random15 control queued
# behind the 9B arm.  It uses the same host-only observer contract, with the
# frozen 27B server profile and coder27 stage kept separate from the 9B route.
TEACHER_ANALYSIS_27B_RUN_ID = 'opencode_teacher_analysis_to_27b_random15_20260909'
TEACHER_ANALYSIS_27B_CONTROL = ROOT / 'eval_out' / TEACHER_ANALYSIS_27B_RUN_ID
TEACHER_ANALYSIS_27B_PREPARATION = Path(
    '/media/jcole75/8T/arc2026-runs/' + TEACHER_ANALYSIS_27B_RUN_ID + '_prepared'
)
TEACHER_ANALYSIS_27B_ARCHIVE = Path(
    '/media/jcole75/8T/arc2026-runs/' + TEACHER_ANALYSIS_27B_RUN_ID
)
# Successor 27B tool-first queue. It reuses the same observer contract but
# has its own receipt/control/archive roots so the current run remains the
# primary route until this predecessor finishes.
TEACHER_ANALYSIS_27B_TOOLFIRST_RUN_ID = 'opencode_teacher_analysis_to_27b_toolfirst_random15_20260909'
TEACHER_ANALYSIS_27B_TOOLFIRST_CONTROL = ROOT / 'eval_out' / TEACHER_ANALYSIS_27B_TOOLFIRST_RUN_ID
TEACHER_ANALYSIS_27B_TOOLFIRST_PREPARATION = Path(
    '/media/jcole75/8T/arc2026-runs/' + TEACHER_ANALYSIS_27B_TOOLFIRST_RUN_ID + '_prepared'
)
TEACHER_ANALYSIS_27B_TOOLFIRST_ARCHIVE = Path(
    '/media/jcole75/8T/arc2026-runs/' + TEACHER_ANALYSIS_27B_TOOLFIRST_RUN_ID
)
# Recovery's successor is a distinct run and therefore needs its own
# receipt/archive identity.  The recovery snapshot exposes this arm through
# ``next_experiments``; keeping the paths explicit lets task details and the
# score timeline follow it once it starts without collapsing the terminal
# recovery run into the new current route.
TEACHER_ANALYSIS_27B_RECOVERY_TOOLFIRST_RUN_ID = (
    'opencode_teacher_analysis_to_27b_recovery_toolfirst_random15_20260910'
)
TEACHER_ANALYSIS_27B_RECOVERY_TOOLFIRST_CONTROL = (
    ROOT / 'eval_out' / TEACHER_ANALYSIS_27B_RECOVERY_TOOLFIRST_RUN_ID
)
TEACHER_ANALYSIS_27B_RECOVERY_TOOLFIRST_PREPARATION = Path(
    '/media/jcole75/8T/arc2026-runs/'
    + TEACHER_ANALYSIS_27B_RECOVERY_TOOLFIRST_RUN_ID + '_prepared'
)
TEACHER_ANALYSIS_27B_RECOVERY_TOOLFIRST_ARCHIVE = Path(
    '/media/jcole75/8T/arc2026-runs/'
    + TEACHER_ANALYSIS_27B_RECOVERY_TOOLFIRST_RUN_ID
)
# Successor recovery arm for the response-limit continuation.  This uses the
# same frozen teacher-analysis observer contract as the control/tool-first
# arms, but has an independent receipt, preparation, archive, and dashboard
# route.  Until its matching bundle and queue receipt exist it must remain
# unavailable/prepared; a sibling bundle never activates it.
TEACHER_ANALYSIS_27B_RECOVERY_RUN_ID = 'opencode_teacher_analysis_to_27b_recovery_random15_20260909'
TEACHER_ANALYSIS_27B_RECOVERY_CONTROL = ROOT / 'eval_out' / TEACHER_ANALYSIS_27B_RECOVERY_RUN_ID
TEACHER_ANALYSIS_27B_RECOVERY_PREPARATION = Path(
    '/media/jcole75/8T/arc2026-runs/' + TEACHER_ANALYSIS_27B_RECOVERY_RUN_ID + '_prepared'
)
TEACHER_ANALYSIS_27B_RECOVERY_ARCHIVE = Path(
    '/media/jcole75/8T/arc2026-runs/' + TEACHER_ANALYSIS_27B_RECOVERY_RUN_ID
)
# Current admitted direct 27B text-RLM public run.  The dashboard delegates
# lifecycle/scoring semantics to the bounded host observer; this route never
# starts a service or infers queue state from the prepared bundle alone.
RLM27_EARLYCODE_RECOVERY_RUN_ID = (
    'opencode_rlm27_first_candidate_executable_first_training_repair_halfbudget_random15_20260910'
)
RLM27_EARLYCODE_RECOVERY_CONTROL = ROOT / 'eval_out' / RLM27_EARLYCODE_RECOVERY_RUN_ID
RLM27_EARLYCODE_RECOVERY_PREPARATION = Path(
    '/media/jcole75/8T/arc2026-runs/' + RLM27_EARLYCODE_RECOVERY_RUN_ID + '_prepared'
)
RLM27_EARLYCODE_RECOVERY_ARCHIVE = Path(
    '/media/jcole75/8T/arc2026-runs/' + RLM27_EARLYCODE_RECOVERY_RUN_ID
)
# The completed predecessor remains an explicit historical direct-RLM entry
# after the executable-first training-repair run is promoted to current.  Its
# own host final receipt is the only source for its final timeline point.
RLM27_EARLYCODE_RECOVERY_COMMIT_ONLY_RUN_ID = (
    'opencode_rlm27_commit_only_rescue_halfbudget_random15_20260910'
)
RLM27_EARLYCODE_RECOVERY_COMMIT_ONLY_CONTROL = (
    ROOT / 'eval_out' / RLM27_EARLYCODE_RECOVERY_COMMIT_ONLY_RUN_ID
)
RLM27_EARLYCODE_RECOVERY_COMMIT_ONLY_PREPARATION = Path(
    '/media/jcole75/8T/arc2026-runs/'
    + RLM27_EARLYCODE_RECOVERY_COMMIT_ONLY_RUN_ID + '_prepared'
)
RLM27_EARLYCODE_RECOVERY_COMMIT_ONLY_ARCHIVE = Path(
    '/media/jcole75/8T/arc2026-runs/'
    + RLM27_EARLYCODE_RECOVERY_COMMIT_ONLY_RUN_ID
)
# Prepared step12 first-candidate control.  Keep this independent of the
# current executable-first training-repair pointer until root records its own
# remote STARTED/admission receipt.
RLM27_EARLYCODE_RECOVERY_STEP12_RUN_ID = (
    'opencode_rlm27_first_candidate_step12_halfbudget_random15_20260910'
)
RLM27_EARLYCODE_RECOVERY_STEP12_CONTROL = (
    ROOT / 'eval_out' / RLM27_EARLYCODE_RECOVERY_STEP12_RUN_ID
)
RLM27_EARLYCODE_RECOVERY_STEP12_PREPARATION = Path(
    '/media/jcole75/8T/arc2026-runs/'
    + RLM27_EARLYCODE_RECOVERY_STEP12_RUN_ID + '_prepared'
)
RLM27_EARLYCODE_RECOVERY_STEP12_ARCHIVE = Path(
    '/media/jcole75/8T/arc2026-runs/'
    + RLM27_EARLYCODE_RECOVERY_STEP12_RUN_ID
)
# Prepared executable-first plus initial-training-repair successor. Keep this
# identity separate until its own queue/admission receipts authorize promotion
# of the current dashboard route.
RLM27_EARLYCODE_RECOVERY_INITIAL_TRAINING_REPAIR_RUN_ID = (
    'opencode_rlm27_first_candidate_executable_first_training_repair_halfbudget_random15_20260910'
)
RLM27_EARLYCODE_RECOVERY_INITIAL_TRAINING_REPAIR_CONTROL = (
    ROOT / 'eval_out' / RLM27_EARLYCODE_RECOVERY_INITIAL_TRAINING_REPAIR_RUN_ID
)
RLM27_EARLYCODE_RECOVERY_INITIAL_TRAINING_REPAIR_PREPARATION = Path(
    '/media/jcole75/8T/arc2026-runs/'
    + RLM27_EARLYCODE_RECOVERY_INITIAL_TRAINING_REPAIR_RUN_ID + '_prepared'
)
RLM27_EARLYCODE_RECOVERY_INITIAL_TRAINING_REPAIR_ARCHIVE = Path(
    '/media/jcole75/8T/arc2026-runs/'
    + RLM27_EARLYCODE_RECOVERY_INITIAL_TRAINING_REPAIR_RUN_ID
)
# The completed corrected text-only v2 run remains an explicit historical
# direct-RLM entry after the commit-only rescue run is admitted.
RLM27_EARLYCODE_RECOVERY_TEXT_ONLY_V2_RUN_ID = (
    'opencode_rlm27_first_candidate_text_only_runtime_v2_halfbudget_random15_20260910'
)
RLM27_EARLYCODE_RECOVERY_TEXT_ONLY_V2_CONTROL = (
    ROOT / 'eval_out' / RLM27_EARLYCODE_RECOVERY_TEXT_ONLY_V2_RUN_ID
)
RLM27_EARLYCODE_RECOVERY_TEXT_ONLY_V2_PREPARATION = Path(
    '/media/jcole75/8T/arc2026-runs/'
    + RLM27_EARLYCODE_RECOVERY_TEXT_ONLY_V2_RUN_ID + '_prepared'
)
RLM27_EARLYCODE_RECOVERY_TEXT_ONLY_V2_ARCHIVE = Path(
    '/media/jcole75/8T/arc2026-runs/'
    + RLM27_EARLYCODE_RECOVERY_TEXT_ONLY_V2_RUN_ID
)
# The completed executable-first successor remains an explicit historical
# direct-RLM entry after the corrected text-only v2 run is admitted. Keep its
# identities separate so current-route changes cannot hide its final score.
RLM27_EARLYCODE_RECOVERY_EXECUTABLE_FIRST_RUN_ID = (
    'opencode_rlm27_first_candidate_executable_first_halfbudget_random15_20260910'
)
RLM27_EARLYCODE_RECOVERY_EXECUTABLE_FIRST_CONTROL = (
    ROOT / 'eval_out' / RLM27_EARLYCODE_RECOVERY_EXECUTABLE_FIRST_RUN_ID
)
RLM27_EARLYCODE_RECOVERY_EXECUTABLE_FIRST_ARCHIVE = Path(
    '/media/jcole75/8T/arc2026-runs/'
    + RLM27_EARLYCODE_RECOVERY_EXECUTABLE_FIRST_RUN_ID
)
# The completed continuous-AIRV seed09 run remains an immutable historical
# entry after the text-only successor is admitted.  Keep its identity explicit
# so history never depends on archive discovery or the current pointer.
RLM27_EARLYCODE_RECOVERY_OUTER_SEED09_RUN_ID = (
    'opencode_rlm27_first_candidate_outer_airv_max2_halfbudget_seed09_random15_20260910'
)
# The immediately preceding text-only admission attempt failed before model
# execution with an HTTP 400; retain its identity for provenance without
# allowing it to become a current or scored experiment.
RLM27_EARLYCODE_RECOVERY_TEXT_ONLY_FAILED_RUN_ID = (
    'opencode_rlm27_first_candidate_text_only_runtime_halfbudget_random15_20260910'
)
# Direct-RLM half-budget repeat and its completed seed10 sibling.  These are
# explicit host-observer identities, not archive discovery; the timeline keeps
# seed09 current while retaining seed10's immutable budget-censored result.
RLM27_EARLYCODE_RECOVERY_SEED10_RUN_ID = (
    'opencode_rlm27_earlycode_recovery_halfbudget_random15_20260910_importfix1'
)
RLM27_EARLYCODE_RECOVERY_SEED10_CONTROL = ROOT / 'eval_out' / RLM27_EARLYCODE_RECOVERY_SEED10_RUN_ID
RLM27_EARLYCODE_RECOVERY_SEED10_ARCHIVE = Path(
    '/media/jcole75/8T/arc2026-runs/' + RLM27_EARLYCODE_RECOVERY_SEED10_RUN_ID
)
# Explicit identities for the six-step no-write-resume pair.  The seed09
# control remains the current direct-RLM pointer above; these aliases make the
# matched history unambiguous without changing which run drives the live card.
RLM27_NOWRITE6_SEED10_RUN_ID = (
    'opencode_rlm27_nowrite6_resume_halfbudget_random15_20260910'
)
RLM27_NOWRITE6_SEED10_CONTROL = ROOT / 'eval_out' / RLM27_NOWRITE6_SEED10_RUN_ID
RLM27_NOWRITE6_SEED10_ARCHIVE = Path(
    '/media/jcole75/8T/arc2026-runs/' + RLM27_NOWRITE6_SEED10_RUN_ID
)
RLM27_NOWRITE6_SEED09_RUN_ID = (
    'opencode_rlm27_nowrite6_resume_halfbudget_seed09_random15_20260910'
)
RLM27_NOWRITE6_SEED09_CONTROL = ROOT / 'eval_out' / RLM27_NOWRITE6_SEED09_RUN_ID
RLM27_NOWRITE6_SEED09_ARCHIVE = Path(
    '/media/jcole75/8T/arc2026-runs/' + RLM27_NOWRITE6_SEED09_RUN_ID
)
# A later rescue-only nonthinking phase is prepared by the recovery queue.  It
# is deliberately not the current pointer; once its observer publishes a
# label-safe curve, the timeline can include it using the explicit variant and
# treatment fields copied from its PLAN/LIVE_STATUS.
RLM27_NOWRITE6_NONTHINKING_RUN_ID = (
    'opencode_rlm27_nowrite6_nonthinking_resume_halfbudget_random15_20260910_validationfix2'
)
RLM27_NOWRITE6_NONTHINKING_CONTROL = ROOT / 'eval_out' / RLM27_NOWRITE6_NONTHINKING_RUN_ID
RLM27_NOWRITE6_NONTHINKING_ARCHIVE = Path(
    '/media/jcole75/8T/arc2026-runs/' + RLM27_NOWRITE6_NONTHINKING_RUN_ID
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
# Current Kaggle full-public-evaluation L4x4 diagnostic.  The provider receipt
# and host score are separate: this visible-public run was never submitted for
# a hidden competition rerun, so its score must never be labelled a leaderboard
# result.  Keep the earlier September 9 run as an explicit history source.
KAGGLE_FULL_EVAL_CONTROL = ROOT / 'eval_out/opencode_public2h_c16_bounded_20260919'
KAGGLE_FULL_EVAL_STATUS = KAGGLE_FULL_EVAL_CONTROL / 'PROVIDER_STATUS.json'
KAGGLE_LEGACY_FULL_EVAL_CONTROL = ROOT / 'eval_out/opencode_kaggle_l4_full_eval_c16_20260909'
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
# A second seed-matched original arm is launched independently so the score
# timeline can show repeat-run variance without replacing the first run's
# immutable record.  Its plan, archive, and score paths are all explicit;
# dashboard discovery never scans the run archive.
ORIGINAL_CURRENT_SOURCE_SEED09_RUN_ID = (
    'opencode_original_current_source_random15_seed09_20260909_seedfix1'
)
ORIGINAL_CURRENT_SOURCE_SEED09_CONTROL = (
    ROOT / 'eval_out' / ORIGINAL_CURRENT_SOURCE_SEED09_RUN_ID
)
ORIGINAL_CURRENT_SOURCE_SEED09_ARCHIVE = Path(
    '/media/jcole75/8T/arc2026-runs/' + ORIGINAL_CURRENT_SOURCE_SEED09_RUN_ID
)
EARLY_RESCUE2_RUN_ID = 'opencode_original_early_rescue2_random15_20260909'
EARLY_RESCUE2_CONTROL = ROOT / 'eval_out' / EARLY_RESCUE2_RUN_ID
EARLY_RESCUE2_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / EARLY_RESCUE2_RUN_ID
# Optional fixed-path L4 host score and its execution curve.  A diagnostic
# score is included only after its self-contained panel/timing binding
# validates; provider status alone never manufactures a chart point.  The
# curve is nested under the immutable live archive because the provider export
# keeps the run directory there rather than at the archive root.
SCORE_TIMELINE_L4_HOST_SCORE = Path(
    '/media/jcole75/8T/arc2026-runs/'
    'opencode_kaggle_l4_diagnostic_20260909_proot_v5_live/HOST_SCORE.json'
)
SCORE_TIMELINE_L4_CURVE = Path(
    '/media/jcole75/8T/arc2026-runs/'
    'opencode_kaggle_l4_diagnostic_20260909_proot_v5_live/'
    'opencode_kaggle_l4_solver3_training_public_diagnostic_20260909_proot_v5/'
    'L4_SCORE_TIME_CURVE_20260909.json'
)
SCORE_TIMELINE_L4_RUN_ID = 'opencode_kaggle_l4_solver3_training_public_diagnostic_20260909_proot_v5'
# One-off pre-inference scheduling revision.  The immutable prepared bundle
# remains the default for tests and history; production selects this binding
# only when its receipt and plan hashes agree.  The terminal revision is the
# currently dispatched queue; the earlier ``schedule_revision_early`` tree is
# preserved as history and must not continue to drive the live card.
ORIGINAL_CURRENT_SOURCE_DEFAULT_PREPARATION = ORIGINAL_CURRENT_SOURCE_PREPARATION
ORIGINAL_CURRENT_SOURCE_REVISION_ROOT = Path(
    '/media/jcole75/8T/arc2026-runs/'
    'opencode_original_current_source_random15_20260909_schedule_revision_terminal'
)
ORIGINAL_CURRENT_SOURCE_UNIT = 'arc-original-after-shadow-20260909.service'
ORIGINAL_CURRENT_SOURCE_LABEL = 'fresh original policy · current matched source · random15'
# Live GH200 original OpenCode full-120 public eval with 1200s stage timeout.
# Explicit paths only; dashboard discovery never scans the run archive.
ORIGINAL_FULL120_STAGE1200_RUN_ID = 'opencode_original_full120_stage1200_20260910'
ORIGINAL_FULL120_RUN_ID = 'opencode_original_full120_stage1826_rescue261_20260911'
ORIGINAL_FULL120_CONTROL = ROOT / 'eval_out' / ORIGINAL_FULL120_RUN_ID
ORIGINAL_FULL120_ARCHIVE = Path(
    '/media/jcole75/8T/arc2026-runs/' + ORIGINAL_FULL120_RUN_ID
)
ORIGINAL_FULL120_PREPARED = Path(
    '/media/jcole75/8T/arc2026-runs/' + ORIGINAL_FULL120_RUN_ID + '_prepared'
)
ORIGINAL_FULL120_LABEL = (
    'Original OpenCode · full120 · 30.4 min stage + 4.4 min rescue'
)
RLM30_RUN_ID = 'opencode_rlm27_fc_thinking_repair_n30_seed1846_20260912'
RLM30_CONTROL = ROOT / 'eval_out' / RLM30_RUN_ID
RLM30_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / RLM30_RUN_ID
RLM30_C8_RUN_ID = 'opencode_rlm27_fc_thinking_repair_n30_c8_seed1846_20260912'
RLM30_C8_CONTROL = ROOT / 'eval_out' / RLM30_C8_RUN_ID
RLM30_C8_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / RLM30_C8_RUN_ID
RLM30_C12_RUN_ID = 'opencode_rlm27_fc_thinking_repair_n30_c12_seed1846_20260912'
RLM30_C12_CONTROL = ROOT / 'eval_out' / RLM30_C12_RUN_ID
RLM30_C12_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / RLM30_C12_RUN_ID
RLM30_CTX65_RUN_ID = 'opencode_rlm27_ctx65k_n30_c12_seed1846_20260912'
RLM30_CTX65_CONTROL = ROOT / 'eval_out' / RLM30_CTX65_RUN_ID
RLM30_CTX65_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / RLM30_CTX65_RUN_ID
RLM30_CTX65_C15_RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_seed1846_20260912'
RLM30_CTX65_C15_CONTROL = ROOT / 'eval_out' / RLM30_CTX65_C15_RUN_ID
RLM30_CTX65_C15_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / RLM30_CTX65_C15_RUN_ID
RLM30_CTX65_C15_RESCUE50_RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_rescue50_seed1846_20260912'
RLM30_CTX65_C15_RESCUE50_CONTROL = ROOT / 'eval_out' / RLM30_CTX65_C15_RESCUE50_RUN_ID
RLM30_CTX65_C15_RESCUE50_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / RLM30_CTX65_C15_RESCUE50_RUN_ID
RLM30_CTX65_C15_DISJOINT_RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_disjoint_seed20260912_20260912'
RLM30_CTX65_C15_DISJOINT_CONTROL = ROOT / 'eval_out' / RLM30_CTX65_C15_DISJOINT_RUN_ID
RLM30_CTX65_C15_DISJOINT_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / RLM30_CTX65_C15_DISJOINT_RUN_ID
RLM30_MATCHED_CONTROL = ROOT / 'eval_out/opencode_original_n30_s2700_r261_20260911'
ORIGINAL_DISJOINT30_RUN_ID = 'opencode_original_n30_disjoint_seed20260913_20260913'
ORIGINAL_DISJOINT30_CONTROL = ROOT / 'eval_out' / ORIGINAL_DISJOINT30_RUN_ID
ORIGINAL_DISJOINT30_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / ORIGINAL_DISJOINT30_RUN_ID
ORIGINAL_CHALLENGEORDER30_RUN_ID = 'opencode_original_n30_challengeorder_20260913'
ORIGINAL_CHALLENGEORDER30_CONTROL = ROOT / 'eval_out' / ORIGINAL_CHALLENGEORDER30_RUN_ID
ORIGINAL_CHALLENGEORDER30_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / ORIGINAL_CHALLENGEORDER30_RUN_ID
RLM30_CTX65_C16_DISJOINT_RUN_ID = 'opencode_rlm27_ctx65k_n30_c16_disjoint_20260913_v4'
RLM30_CTX65_C16_DISJOINT_CONTROL = ROOT / 'eval_out' / RLM30_CTX65_C16_DISJOINT_RUN_ID
RLM30_CTX65_C16_DISJOINT_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / RLM30_CTX65_C16_DISJOINT_RUN_ID
RLM30_CTX65_C16_SJF_RUN_ID = 'opencode_rlm27_ctx65k_n30_c16_sjf_disjoint_20260913_v1'
RLM30_CTX65_C16_SJF_CONTROL = ROOT / 'eval_out' / RLM30_CTX65_C16_SJF_RUN_ID
RLM30_CTX65_C16_SJF_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / RLM30_CTX65_C16_SJF_RUN_ID
RLM30_BATCH8192_RUN_ID = 'opencode_rlm27_ctx65k_n30_c16_sjf_batch8192_20260913_v1'
RLM30_BATCH8192_CONTROL = ROOT / 'eval_out' / RLM30_BATCH8192_RUN_ID
RLM30_BATCH8192_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / RLM30_BATCH8192_RUN_ID


def rlm30_dashboard_selection():
    if ((RLM30_BATCH8192_ARCHIVE / 'STARTED').is_file() or
            (RLM30_CTX65_C16_SJF_ARCHIVE / 'TERMINAL').is_file() and
            (RLM30_BATCH8192_ARCHIVE / 'QUEUED').is_file()):
        return RLM30_BATCH8192_RUN_ID, RLM30_BATCH8192_CONTROL, RLM30_BATCH8192_ARCHIVE, RLM30_CTX65_C16_SJF_CONTROL
    if ((RLM30_CTX65_C16_SJF_ARCHIVE / 'STARTED').is_file() or
            (RLM30_CTX65_C16_DISJOINT_ARCHIVE / 'TERMINAL').is_file() and
            (RLM30_CTX65_C16_SJF_ARCHIVE / 'QUEUED').is_file()):
        return RLM30_CTX65_C16_SJF_RUN_ID, RLM30_CTX65_C16_SJF_CONTROL, RLM30_CTX65_C16_SJF_ARCHIVE, RLM30_CTX65_C16_DISJOINT_CONTROL
    if ((RLM30_CTX65_C16_DISJOINT_ARCHIVE / 'STARTED').is_file() or
            (ORIGINAL_CHALLENGEORDER30_ARCHIVE / 'TERMINAL').is_file() and
            (RLM30_CTX65_C16_DISJOINT_ARCHIVE / 'QUEUED').is_file()):
        return RLM30_CTX65_C16_DISJOINT_RUN_ID, RLM30_CTX65_C16_DISJOINT_CONTROL, RLM30_CTX65_C16_DISJOINT_ARCHIVE, RLM30_CTX65_C15_DISJOINT_CONTROL
    if ((ORIGINAL_CHALLENGEORDER30_ARCHIVE / 'STARTED').is_file() or
            (ORIGINAL_DISJOINT30_ARCHIVE / 'TERMINAL').is_file() and
            (ORIGINAL_CHALLENGEORDER30_ARCHIVE / 'QUEUED').is_file()):
        return ORIGINAL_CHALLENGEORDER30_RUN_ID, ORIGINAL_CHALLENGEORDER30_CONTROL, ORIGINAL_CHALLENGEORDER30_ARCHIVE, RLM30_CTX65_C15_DISJOINT_CONTROL
    if (ORIGINAL_DISJOINT30_ARCHIVE / 'STARTED').is_file():
        return ORIGINAL_DISJOINT30_RUN_ID, ORIGINAL_DISJOINT30_CONTROL, ORIGINAL_DISJOINT30_ARCHIVE, RLM30_CTX65_C15_DISJOINT_CONTROL
    if (RLM30_CTX65_C15_DISJOINT_ARCHIVE / 'STARTED').is_file():
        return RLM30_CTX65_C15_DISJOINT_RUN_ID, RLM30_CTX65_C15_DISJOINT_CONTROL, RLM30_CTX65_C15_DISJOINT_ARCHIVE, RLM30_CTX65_C15_CONTROL
    if (RLM30_CTX65_C15_RESCUE50_ARCHIVE / 'STARTED').is_file():
        return RLM30_CTX65_C15_RESCUE50_RUN_ID, RLM30_CTX65_C15_RESCUE50_CONTROL, RLM30_CTX65_C15_RESCUE50_ARCHIVE, RLM30_CTX65_C15_CONTROL
    if (RLM30_CTX65_C15_ARCHIVE / 'STARTED').is_file():
        return RLM30_CTX65_C15_RUN_ID, RLM30_CTX65_C15_CONTROL, RLM30_CTX65_C15_ARCHIVE, RLM30_CTX65_CONTROL
    if (RLM30_CTX65_ARCHIVE / 'STARTED').is_file():
        return RLM30_CTX65_RUN_ID, RLM30_CTX65_CONTROL, RLM30_CTX65_ARCHIVE, RLM30_C12_CONTROL
    if (RLM30_C12_ARCHIVE / 'STARTED').is_file():
        return RLM30_C12_RUN_ID, RLM30_C12_CONTROL, RLM30_C12_ARCHIVE, RLM30_C8_CONTROL
    if (RLM30_C8_ARCHIVE / 'STARTED').is_file():
        return RLM30_C8_RUN_ID, RLM30_C8_CONTROL, RLM30_C8_ARCHIVE, RLM30_CONTROL
    return RLM30_RUN_ID, RLM30_CONTROL, RLM30_ARCHIVE, RLM30_MATCHED_CONTROL


def rlm30_current_snapshot():
    """Host-scored, label-safe status for the fixed public-evaluation 30."""
    run_id, control, archive, matched_control = rlm30_dashboard_selection()
    original_disjoint = run_id in (ORIGINAL_DISJOINT30_RUN_ID, ORIGINAL_CHALLENGEORDER30_RUN_ID)
    arm_name = 'original' if original_disjoint else 'text'
    next_status = read(RLM30_C12_ARCHIVE / 'EXTERNAL_BUDGET_STATUS.json') or {}
    c12_queued = (
        run_id == RLM30_C8_RUN_ID and
        next_status.get('run_id') == RLM30_C12_RUN_ID and
        next_status.get('status') == 'waiting_for_controller_started' and
        isinstance(next_status.get('observed_unix'), (int, float)) and
        0 <= time.time() - next_status['observed_unix'] < 90 and
        not (RLM30_C12_ARCHIVE / 'STARTED').is_file()
    )
    ctx65_status = read(RLM30_CTX65_ARCHIVE / 'EXTERNAL_BUDGET_STATUS.json') or {}
    ctx65_queued = (
        run_id == RLM30_C12_RUN_ID and
        ctx65_status.get('run_id') == RLM30_CTX65_RUN_ID and
        ctx65_status.get('status') == 'waiting_for_controller_started' and
        isinstance(ctx65_status.get('observed_unix'), (int, float)) and
        0 <= time.time() - ctx65_status['observed_unix'] < 90 and
        not (RLM30_CTX65_ARCHIVE / 'STARTED').is_file()
    )
    c15_status = read(RLM30_CTX65_C15_ARCHIVE / 'EXTERNAL_BUDGET_STATUS.json') or {}
    c15_queued = (
        run_id == RLM30_CTX65_RUN_ID and
        c15_status.get('run_id') == RLM30_CTX65_C15_RUN_ID and
        c15_status.get('status') == 'waiting_for_controller_started' and
        isinstance(c15_status.get('observed_unix'), (int, float)) and
        0 <= time.time() - c15_status['observed_unix'] < 90 and
        not (RLM30_CTX65_C15_ARCHIVE / 'STARTED').is_file()
    )
    rescue50_status = read(RLM30_CTX65_C15_RESCUE50_ARCHIVE / 'EXTERNAL_BUDGET_STATUS.json') or {}
    rescue50_queued = (
        run_id == RLM30_CTX65_C15_RUN_ID and
        rescue50_status.get('run_id') == RLM30_CTX65_C15_RESCUE50_RUN_ID and
        rescue50_status.get('status') == 'waiting_for_controller_started' and
        isinstance(rescue50_status.get('observed_unix'), (int, float)) and
        0 <= time.time() - rescue50_status['observed_unix'] < 90 and
        not (RLM30_CTX65_C15_RESCUE50_ARCHIVE / 'STARTED').is_file()
    )
    disjoint_status = read(RLM30_CTX65_C15_DISJOINT_ARCHIVE / 'EXTERNAL_BUDGET_STATUS.json') or {}
    disjoint_queued = (
        run_id == RLM30_CTX65_C15_RESCUE50_RUN_ID and
        disjoint_status.get('run_id') == RLM30_CTX65_C15_DISJOINT_RUN_ID and
        disjoint_status.get('status') == 'waiting_for_controller_started' and
        isinstance(disjoint_status.get('observed_unix'), (int, float)) and
        0 <= time.time() - disjoint_status['observed_unix'] < 90 and
        not (RLM30_CTX65_C15_DISJOINT_ARCHIVE / 'STARTED').is_file()
    )
    challenge_order_queued = (
        run_id == ORIGINAL_DISJOINT30_RUN_ID and
        (ORIGINAL_CHALLENGEORDER30_ARCHIVE / 'QUEUED').is_file() and
        not (ORIGINAL_CHALLENGEORDER30_ARCHIVE / 'STARTED').is_file()
    )
    c16_disjoint_status = read(RLM30_CTX65_C16_DISJOINT_ARCHIVE / 'EXTERNAL_BUDGET_STATUS.json') or {}
    c16_disjoint_queued = (
        run_id == ORIGINAL_CHALLENGEORDER30_RUN_ID and
        c16_disjoint_status.get('run_id') == RLM30_CTX65_C16_DISJOINT_RUN_ID and
        c16_disjoint_status.get('status') == 'waiting_for_controller_started' and
        isinstance(c16_disjoint_status.get('observed_unix'), (int, float)) and
        0 <= time.time() - c16_disjoint_status['observed_unix'] < 90 and
        not (RLM30_CTX65_C16_DISJOINT_ARCHIVE / 'STARTED').is_file()
    )
    c16_sjf_status = read(RLM30_CTX65_C16_SJF_ARCHIVE / 'EXTERNAL_BUDGET_STATUS.json') or {}
    c16_sjf_waiting = (
        c16_sjf_status.get('run_id') == RLM30_CTX65_C16_SJF_RUN_ID and
        c16_sjf_status.get('status') == 'waiting_for_controller_started' and
        isinstance(c16_sjf_status.get('observed_unix'), (int, float)) and
        0 <= time.time() - c16_sjf_status['observed_unix'] < 90 and
        not (RLM30_CTX65_C16_SJF_ARCHIVE / 'STARTED').is_file()
    )
    c16_sjf_queued = run_id == RLM30_CTX65_C16_DISJOINT_RUN_ID and c16_sjf_waiting
    plan = read(control / 'PLAN.json') or {}
    score = read(control / 'live_score/LIVE_SCORE.json') or {}
    query_score = read(control / 'live_score/OFFICIAL_QUERY_SCORE.json') or {}
    matched_plan = read(matched_control / 'PLAN.json') or {}
    matched_query_score = read(matched_control / 'live_score/OFFICIAL_QUERY_SCORE.json') or {}
    if matched_plan.get('challenge_sha256') != plan.get('challenge_sha256'):
        matched_query_score = {}
    admission = read(control / 'live_score/ADMISSION_STATE.json') or {}
    arm = (score.get('arms') or {}).get(arm_name) or {}
    rows = arm.get('task_rows') or []
    query_current = (query_score.get('current') or {}) if query_score.get('run_id') == run_id else {}
    query_curve = (query_score.get('curve') or []) if query_score.get('run_id') == run_id else []
    task_macro_curve = []
    for path in sorted((control / 'live_score/checkpoints' / arm_name).glob('*.json')):
        point = read(path) or {}
        if isinstance(point.get('checkpoint_startup_inclusive_seconds'), (int, float)):
            task_macro_curve.append({
                'seconds': point['checkpoint_startup_inclusive_seconds'],
                'top1_points': point.get('official_top1_points', 0),
                'top2_points': point.get('official_top2_points', 0),
                'complete_tasks': point.get('complete_tasks', 0),
            })
    curve = [{
        'seconds': point.get('elapsed_seconds'),
        'top1_points': point.get('top1_query_hits'),
        'top2_points': point.get('top2_query_hits'),
        'complete_tasks': point.get('complete_tasks'),
    } for point in query_curve]
    return {
        'run_id': run_id,
        'arm_name': arm_name,
        'policy_label': (
            'GH200 L4 batch calibration · c16 · SJF · 8192 batch tokens' if run_id == RLM30_BATCH8192_RUN_ID else
            'RLM · c16 · 65k context · visible SJF' if run_id == RLM30_CTX65_C16_SJF_RUN_ID else
            'RLM · c16 · 65k context' if run_id == RLM30_CTX65_C16_DISJOINT_RUN_ID else
            'original OpenCode · challenge order' if run_id == ORIGINAL_CHALLENGEORDER30_RUN_ID else
            'original OpenCode · visible SJF' if original_disjoint else 'RLM'
        ),
        'panel': (
            'ARC-AGI-2 public evaluation, disjoint seed-20260912 30-task panel'
            if run_id in (RLM30_CTX65_C15_DISJOINT_RUN_ID, RLM30_CTX65_C16_DISJOINT_RUN_ID,
                           RLM30_BATCH8192_RUN_ID,
                           RLM30_CTX65_C16_SJF_RUN_ID,
                           ORIGINAL_DISJOINT30_RUN_ID,
                           ORIGINAL_CHALLENGEORDER30_RUN_ID) else
            'ARC-AGI-2 public evaluation, seed-1846 30-task prefix'
        ),
        'plan_valid': bool(plan.get('run_id') == run_id and len(rows) == 30),
        'status': (
            'starting' if score.get('status') == 'running' and
            not (archive / arm_name / 'READY').is_file() else
            score.get('status', 'awaiting host observation')
        ),
        'generated_utc': score.get('generated_utc'),
        'run_terminal': bool(score.get('run_terminal')),
        'expected_tasks': 30,
        'concurrency': plan.get('concurrency'),
        'root_context_size': plan.get('root_context_size'),
        'rescue_step_cap': plan.get('no_write_rescue_max_steps'),
        'completed_tasks': arm.get('complete_tasks', 0),
        'recorded_tasks': arm.get('recorded_tasks', 0),
        'official_top1_points': query_current.get('top1_query_hits'),
        'official_top2_points': query_current.get('top2_query_hits'),
        'official_query_count': query_current.get('query_count'),
        'task_macro_top1_points': arm.get('official_top1_points', 0),
        'task_macro_top2_points': arm.get('official_top2_points', 0),
        'row_score_basis': 'per-task mean of query correctness; macro diagnostic',
        'startup_inclusive_seconds': (
            max(0.0, time.time() - (
                arm['checkpoint_unix'] - arm['checkpoint_startup_inclusive_seconds']))
            if not score.get('run_terminal') and
               isinstance(arm.get('checkpoint_unix'), (int, float)) and
               isinstance(arm.get('checkpoint_startup_inclusive_seconds'), (int, float))
            else arm.get('checkpoint_startup_inclusive_seconds')
        ),
        'rows': rows,
        'admission': admission if admission.get('run_id') == run_id else {},
        'curve': curve,
        'task_macro_curve': task_macro_curve,
        'query_score': query_score if query_score.get('run_id') == run_id else {},
        'matched_control_query_score': matched_query_score,
        'matched_control_label': (
            'GH200 RLM c16 · same SJF policy · 32768 batch tokens' if run_id == RLM30_BATCH8192_RUN_ID else
            'RLM c16 · 65k context · challenge order · same disjoint panel' if run_id == RLM30_CTX65_C16_SJF_RUN_ID else
            'RLM c15 · 65k context · same disjoint panel' if run_id == RLM30_CTX65_C16_DISJOINT_RUN_ID else
            'RLM c15 · 65k context · same disjoint panel' if original_disjoint else
            'RLM c15 · 65k context · different task panel (score comparison unavailable)' if run_id == RLM30_CTX65_C15_DISJOINT_RUN_ID else
            'RLM c15 · 65k context · unbounded rescue' if run_id == RLM30_CTX65_C15_RESCUE50_RUN_ID else
            'RLM c12 · 65k context' if run_id == RLM30_CTX65_C15_RUN_ID else
            'RLM c12 · 262k context' if run_id == RLM30_CTX65_RUN_ID else
            'RLM c8' if run_id == RLM30_C12_RUN_ID else
            'RLM c15' if run_id == RLM30_C8_RUN_ID else 'original c15'
        ),
        'queued_next_run': (
            RLM30_CTX65_C16_SJF_RUN_ID if c16_sjf_queued else
            RLM30_CTX65_C16_DISJOINT_RUN_ID if c16_disjoint_queued else
            ORIGINAL_CHALLENGEORDER30_RUN_ID if challenge_order_queued else
            RLM30_CTX65_C15_DISJOINT_RUN_ID if disjoint_queued else
            RLM30_CTX65_C15_RESCUE50_RUN_ID if rescue50_queued else
            RLM30_CTX65_C15_RUN_ID if c15_queued else
            RLM30_CTX65_RUN_ID if ctx65_queued else
            RLM30_C12_RUN_ID if c12_queued else
            RLM30_C8_RUN_ID if run_id == RLM30_RUN_ID and
            (RLM30_C8_ARCHIVE / 'bundle/PLAN.json').is_file() else None
        ),
        'queued_after_next_run': (
            RLM30_CTX65_C16_SJF_RUN_ID
            if c16_disjoint_queued and c16_sjf_waiting else None
        ),
        'queued_next_concurrency': 16 if c16_sjf_queued or c16_disjoint_queued else 15 if challenge_order_queued or disjoint_queued or rescue50_queued or c15_queued else 12 if ctx65_queued or c12_queued else 8 if run_id == RLM30_RUN_ID else None,
        'queued_next_context_size': 65536 if c16_sjf_queued or c16_disjoint_queued or challenge_order_queued or disjoint_queued or rescue50_queued or c15_queued or ctx65_queued else 262144 if c12_queued else None,
        'queued_next_rescue_step_cap': 50 if rescue50_queued else None,
        'runtime_metrics': (score.get('vllm_runtime_metrics') or {}).get(arm_name),
        'source': 'host-side public evaluation scoring; remote challenge inputs have no query labels',
    }
ORIGINAL_FULL120_STAGE1200_CONTROL = ROOT / 'eval_out' / ORIGINAL_FULL120_STAGE1200_RUN_ID
ORIGINAL_FULL120_STAGE1200_ARCHIVE = Path(
    '/media/jcole75/8T/arc2026-runs/' + ORIGINAL_FULL120_STAGE1200_RUN_ID
)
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
# Budgeted ordinary-RLM validation.  This is deliberately a separate source
# family from CLOCKFIX2: the queue dispatch marker is the opt-in boundary, and
# the two arm plans/receipts retain their own run IDs and hashes.  A prepared
# bundle alone must therefore never replace the historical dashboard card.
TRIAGE_SOLVER_BUDGETED_PREPARED = Path(
    '/media/jcole75/8T/arc2026-runs/'
    'opencode_task_triage_budgeted15_20260909_prepared'
)
TRIAGE_SOLVER_BUDGETED_CONTROL_ROOT = ROOT / 'eval_out'
TRIAGE_SOLVER_BUDGETED_ARCHIVE_ROOT = Path('/media/jcole75/8T/arc2026-runs')
TRIAGE_SOLVER_BUDGETED_OBSERVER_ROOT = Path(
    '/media/jcole75/8T/arc2026-runs/opencode_task_triage_budgeted_host_candidates_20260909'
)
TRIAGE_SOLVER_BUDGETED_QUEUE_DISPATCH = Path(
    '/media/jcole75/8T/arc2026-runs/opencode_budgeted_triage_queue_20260909/QUEUE_DISPATCH.json'
)
TRIAGE_SOLVER_BUDGETED_ARMS = (
    {
        'seed': 20260909,
        'run_id': 'opencode_task_triage_budgeted15_seed20260909_20260909',
        'observer_unit': 'arc-triage-budgeted-20260909-observer-20260909.service',
    },
    {
        'seed': 20260910,
        'run_id': 'opencode_task_triage_budgeted15_seed20260910_20260909',
        'observer_unit': 'arc-triage-budgeted-20260910-observer-20260909.service',
    },
)
TRIAGE_SOLVER_BUDGETED_LABEL = 'Budgeted ordinary RLM validation · 2 seeds'
TRIAGE_SOLVER_BUDGET_SECONDS = 1050.2663223743439
TRIAGE_SOLVER_BUDGET_DRAIN_SECONDS = 20.0
TRIAGE_SOLVER_BUDGET_GUARD_SECONDS = 2400.0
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
    # Cross-model cards use ``stages`` rather than ``arms``.  A deliberate
    # pre-inference deferral must clear both shapes so a parked teacher/coder
    # cannot retain an apparent queued score or task count.
    for stage in result.get('stages') or []:
        if not isinstance(stage, dict):
            continue
        stage['status'] = 'deferred'
        stage['completed_tasks'] = 0
        stage['official_top1_points'] = None
        stage['official_top2_points'] = None
        stage['score_status'] = 'unavailable'
        for row in stage.get('rows') or []:
            if isinstance(row, dict):
                row['status'] = 'deferred'
                row['ready'] = False
                row['top1_points'] = None
                row['top2_points'] = None
    for row in result.get('rows') or []:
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
_qwen38_snapshot_lock = threading.Lock()
_qwen38_snapshot_cache = {
    'body': None, 'expires': 0.0, 'last_good': None, 'refreshing': False,
}
_score_timelines_lock = threading.Lock()
_score_timelines_cache = {'body': None, 'expires': 0.0}
_rlvr_public_lock = threading.Lock()
_rlvr_public_cache = {'key': None, 'snapshot': {}}


def rlvr_public_snapshot():
    path = ROOT / 'eval_out/rlvr_public15_live.json'
    if not path.exists():
        return {}
    stat_result = path.stat()
    key = (str(path), stat_result.st_mtime_ns, stat_result.st_size)
    with _rlvr_public_lock:
        if _rlvr_public_cache['key'] != key:
            snapshot = public_dashboard_payload(json.loads(path.read_text()))
            _rlvr_public_cache.update(key=key, snapshot=snapshot)
        return _rlvr_public_cache['snapshot']


def _qwen38_snapshot_is_complete(snapshot):
    """Reject a transient partial archive scan before it replaces live state."""
    if not isinstance(snapshot, dict):
        return False
    arms = snapshot.get('arms')
    if not isinstance(arms, list) or len(arms) < 10:
        return False
    identities = {
        arm.get('run_id') for arm in arms
        if isinstance(arm, dict) and isinstance(arm.get('run_id'), str)
    }
    return len(identities) == len(arms)


def _build_qwen38_snapshot():
    snapshot = qwen38_gh200_snapshot()
    if not _qwen38_snapshot_is_complete(snapshot):
        retry = qwen38_gh200_snapshot()
        if len(retry.get('arms') or []) > len(snapshot.get('arms') or []):
            snapshot = retry
    return snapshot


def _store_qwen38_snapshot_locked(snapshot):
    if _qwen38_snapshot_is_complete(snapshot):
        _qwen38_snapshot_cache['last_good'] = snapshot
    elif isinstance(_qwen38_snapshot_cache.get('last_good'), dict):
        snapshot = dict(_qwen38_snapshot_cache['last_good'])
        snapshot['snapshot_warning'] = (
            'A transient incomplete archive scan was rejected; showing the last complete snapshot.'
        )
    else:
        snapshot = dict(snapshot) if isinstance(snapshot, dict) else {'arms': []}
        snapshot['snapshot_warning'] = (
            'The archive scan is incomplete; live state will retry without replacing prior browser data.'
        )
    body = json.dumps(snapshot).encode()
    _qwen38_snapshot_cache.update(
        body=body, expires=time.monotonic() + 10.0, refreshing=False,
    )
    return body


def _refresh_qwen38_snapshot_in_background():
    try:
        snapshot = _build_qwen38_snapshot()
        with _qwen38_snapshot_lock:
            _store_qwen38_snapshot_locked(snapshot)
    except Exception:
        with _qwen38_snapshot_lock:
            _qwen38_snapshot_cache['refreshing'] = False


def qwen38_snapshot_body():
    live_path = ROOT / 'eval_out/rlvr_public15_live.json'
    if live_path.exists():
        live = rlvr_public_snapshot()
        if live.get('arms'):
            prior = _qwen38_snapshot_cache.get('last_good') or {}
            live_ids = {arm.get('arm') for arm in live['arms']}
            age = max(0, time.time() - float(live.get('generated_unix') or 0))
            return json.dumps({**prior, 'generated_unix': live.get('generated_unix'),
                'arms': live['arms'] + [a for a in prior.get('arms', []) if a.get('arm') not in live_ids and not (a.get('training_history') and any(x.get('training_history') for x in live['arms'])) and not a.get('arm', '').startswith(('untimed_', 'dev8_', 'rlvr_dev32_'))],
                'running_now': next((a for a in live['arms'] if a['status'] in ('running', 'starting_server')), None),
                'rlvr_current_work': live.get('current_work'),
                'recent_evaluations': live.get('recent_evaluations'),
                'training_status': live.get('training_status'),
                'snapshot_warning': f'RLVR collector stale ({int(age)}s); showing last known state.' if age > 120 else None,
                'note': 'Live RLVR training and checkpoint evaluations; historical archive loading is independent.'}).encode()
    """Return cached run state immediately and refresh expensive history off-thread."""
    now = time.monotonic()
    with _qwen38_snapshot_lock:
        body = _qwen38_snapshot_cache['body']
        if body is not None and now < _qwen38_snapshot_cache['expires']:
            return body
        if body is not None:
            if not _qwen38_snapshot_cache.get('refreshing'):
                _qwen38_snapshot_cache['refreshing'] = True
                threading.Thread(
                    target=_refresh_qwen38_snapshot_in_background,
                    daemon=True,
                ).start()
            return body
        return _store_qwen38_snapshot_locked(_build_qwen38_snapshot())


def score_timelines_body():
    """Cache the archive-heavy historical projection across dashboard tabs."""
    now = time.monotonic()
    if (_score_timelines_cache['body'] is not None
            and now < _score_timelines_cache['expires']):
        return _score_timelines_cache['body']
    with _score_timelines_lock:
        now = time.monotonic()
        if (_score_timelines_cache['body'] is not None
                and now < _score_timelines_cache['expires']):
            return _score_timelines_cache['body']
        body = json.dumps(score_timelines_snapshot()).encode()
        _score_timelines_cache.update(body=body, expires=time.monotonic() + 30.0)
        return body
SEEDED_EVAL_PANELS = tuple(f'seededeval{i}' for i in range(2, 7))
SEEDED_HOLDOUT_PANELS = tuple(f'seededholdout{i}' for i in range(1, 3))


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def kaggle_full_eval_snapshot():
    """Return the explicit Kaggle provider receipt without inventing results."""
    receipt = read(KAGGLE_FULL_EVAL_STATUS)
    if not isinstance(receipt, dict):
        return {
            'provider': 'Kaggle',
            'status': 'unavailable',
            'provider_status_only': True,
            'source_path': str(KAGGLE_FULL_EVAL_STATUS),
            'message': 'No provider status receipt has been written yet.',
            'official_score_available': False,
            'per_task_progress_available': False,
        }
    allowed = {
        'run_id', 'status', 'kernel_id', 'version', 'url', 'observed_utc',
        'concurrency', 'max_seconds', 'scope', 'no_task_timeout',
    }
    result = {key: receipt[key] for key in allowed if key in receipt}
    result.update({
        'provider': 'Kaggle',
        'provider_status_only': True,
        'source_path': str(KAGGLE_FULL_EVAL_STATUS),
        'official_score_available': False,
        'per_task_progress_available': False,
    })
    score = read(KAGGLE_FULL_EVAL_CONTROL / 'HOST_FINAL_SCORE.json')
    if (isinstance(score, dict) and score.get('run_id') == receipt.get('run_id')
            and score.get('task_count') == 120 and score.get('leaderboard_score') is False):
        result.update(provider_status_only=False, official_score_available=True,
                      per_task_progress_available=True, host_score=score,
                      message='Visible public test scored host-side; solver stopped at its global budget. This is not a leaderboard score.')
    if not isinstance(result.get('status'), str) or not result['status']:
        result['status'] = 'unknown'
    return result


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


_PENDING_TASK_ID_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,127}\Z')
_OUTER_AIRV_SAMPLE_RE = re.compile(
    r'(?:identity|rot90|rot180|rot270|hmirror|vmirror|dmirror|cmirror)-[0-9]{4}\Z'
)
_PENDING_ARTIFACT_MAX_BYTES = 256 * 1024
_PENDING_ARTIFACT_MAX_TOTAL_BYTES = 1024 * 1024
_PENDING_ARTIFACT_MAX_JSONL_ENTRIES = 2048


def _pending_task_id_is_safe(task_id):
    """Return whether a task id is safe to use below a task scratch root."""
    return isinstance(task_id, str) and bool(_PENDING_TASK_ID_RE.fullmatch(task_id))


def _pending_regular_file_bytes(path, *, max_bytes=_PENDING_ARTIFACT_MAX_BYTES):
    """Read one allowlisted task artifact without following a symlink.

    The live scratch tree is written by a separate process and can disappear
    between the directory scan and the read.  Treat every such race as an
    unavailable artifact rather than allowing the dashboard to escape its
    task root or fail the whole task-detail request.
    """
    path = Path(path)
    try:
        if path.is_symlink() or _early_path_has_symlink(path):
            return None
        flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
        fd = os.open(path, flags)
        try:
            stat_result = os.fstat(fd)
            if not stat.S_ISREG(stat_result.st_mode):
                return None
            chunks = []
            remaining = int(max_bytes) + 1
            while remaining > 0:
                chunk = os.read(fd, min(65536, remaining))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            data = b''.join(chunks)
        finally:
            os.close(fd)
    except (OSError, ValueError, TypeError):
        return None
    return {
        'data': data[:max_bytes],
        'bytes_read': min(len(data), max_bytes),
        'truncated': len(data) > max_bytes,
    }


def _pending_artifact_text(path, *, max_bytes=_PENDING_ARTIFACT_MAX_BYTES):
    value = _pending_regular_file_bytes(path, max_bytes=max_bytes)
    if value is None:
        return None
    value['text'] = value.pop('data').decode('utf-8', errors='replace')
    return value


def _pending_jsonl_entries(text):
    entries = []
    for line in str(text or '').splitlines()[:_PENDING_ARTIFACT_MAX_JSONL_ENTRIES]:
        try:
            value = json.loads(line)
        except (TypeError, ValueError):
            continue
        if isinstance(value, dict):
            entries.append(value)
    return entries


def _pending_task_scratch_root(record_dir, task_id):
    """Return the exact task scratch root, or None for unsafe/unavailable data."""
    if not _pending_task_id_is_safe(task_id):
        return None
    record_dir = Path(record_dir)
    if _early_path_has_symlink(record_dir):
        return None
    root = record_dir / 'scratch' / f'scratch_{task_id}'
    try:
        if not (_early_path_has_symlink(root) or not root.is_dir() or root.is_symlink()):
            root.resolve().relative_to(record_dir.resolve())
            return root
    except (OSError, ValueError):
        pass

    # Outer AIRV keeps each independent sample in a task-local view directory:
    # ``scratch/airv_views/<task>/<sample_key>/scratch_<task>``.  Select the
    # highest numeric sample key after validating every path component.  The
    # direct layout above remains authoritative when present for older runs.
    outer_root = record_dir / 'scratch' / 'airv_views' / task_id
    try:
        if (_early_path_has_symlink(outer_root) or not outer_root.is_dir()
                or outer_root.is_symlink()):
            return None
        candidates = []
        for sample_dir in outer_root.iterdir():
            if len(candidates) >= 32:
                break
            if (sample_dir.is_symlink() or not sample_dir.is_dir()
                    or not _OUTER_AIRV_SAMPLE_RE.fullmatch(sample_dir.name)
                    or _early_path_has_symlink(sample_dir)):
                continue
            candidate = sample_dir / f'scratch_{task_id}'
            if (candidate.is_symlink() or not candidate.is_dir()
                    or _early_path_has_symlink(candidate)):
                continue
            candidate.resolve().relative_to(record_dir.resolve())
            try:
                sample_index = int(sample_dir.name.rsplit('-', 1)[1])
            except (IndexError, ValueError):
                continue
            candidates.append((sample_index, sample_dir.name, candidate))
        if candidates:
            return max(candidates, key=lambda item: (item[0], item[1]))[2]
    except (OSError, ValueError):
        return None
    return None


def _pending_task_artifacts(record_dir, task_id):
    """Read bounded, allowlisted artifacts for a live/censored task.

    This intentionally excludes the OpenCode database, caches, configuration,
    and arbitrary workspace files.  It returns model-generated source and
    stream material only; score evidence comes separately from immutable
    host-observer checkpoints and never from this live artifact fallback.
    """
    root = _pending_task_scratch_root(record_dir, task_id)
    result = {
        'available': False,
        'provisional': True,
        'root': str(root) if root is not None else None,
        'files': {},
        'events': [],
        'raw_stdout': None,
        'stderr': None,
        'solver_source': None,
        'training_repl_journal': None,
    }
    if root is None:
        return result
    allowed = [root / 'solver.py', root / 'training_repl_journal.jsonl']
    sandbox = root / '.sandbox'
    try:
        if sandbox.is_dir() and not sandbox.is_symlink() and not _early_path_has_symlink(sandbox):
            for child in sorted(sandbox.iterdir(), key=lambda item: item.name):
                if (child.name.endswith('.events.jsonl') or
                        child.name.endswith('.stderr') or
                        child.name.endswith('.stdout')):
                    allowed.append(child)
    except OSError:
        pass
    total = 0
    for path in allowed:
        try:
            path.relative_to(root)
        except ValueError:
            continue
        if total >= _PENDING_ARTIFACT_MAX_TOTAL_BYTES:
            break
        remaining = min(_PENDING_ARTIFACT_MAX_BYTES,
                        _PENDING_ARTIFACT_MAX_TOTAL_BYTES - total)
        value = _pending_artifact_text(path, max_bytes=remaining)
        if value is None:
            continue
        total += int(value.get('bytes_read') or 0)
        relative = str(path.relative_to(root))
        result['files'][relative] = {
            'path': str(path),
            'bytes_read': value['bytes_read'],
            'truncated': value['truncated'],
            'text': value['text'],
        }
        result['available'] = True
        if relative == 'solver.py':
            result['solver_source'] = value['text']
        elif relative == 'training_repl_journal.jsonl':
            result['training_repl_journal'] = {
                'scope': 'training_only',
                'path': str(path),
                'entries': _pending_jsonl_entries(value['text']),
                'truncated': value['truncated'],
            }
        elif relative.startswith('.sandbox/'):
            if relative.endswith('.events.jsonl'):
                result['events'].extend(_pending_jsonl_entries(value['text']))
            elif relative.endswith('.stdout'):
                result['raw_stdout'] = value['text']
            elif relative.endswith('.stderr'):
                result['stderr'] = value['text']
    return result


def _host_checkpoint_task_score(archive, arm, task_id):
    """Return the latest immutable host score row for one task.

    The host observer writes one receipt per content-addressed submission
    checkpoint.  Those receipts contain only aggregate per-task scores and
    timing metadata; they do not contain query targets.  Keep this lookup
    separate from the worker ``records.json`` path so a live task can become
    scoreable as soon as its host checkpoint is complete, without treating a
    missing worker record as a completed task.
    """
    if not _pending_task_id_is_safe(task_id):
        return None
    checkpoint_root = Path(archive) / 'host_observer' / 'live_score' / 'checkpoints' / str(arm)
    if _early_path_has_symlink(checkpoint_root) or not checkpoint_root.is_dir():
        return None
    candidates = []
    try:
        candidates = [path for path in checkpoint_root.glob('*.receipt.json')
                      if path.is_file() and not path.is_symlink()
                      and not _early_path_has_symlink(path)]
    except OSError:
        return None

    def ordering(value):
        sequence = value.get('checkpoint_sequence')
        try:
            sequence = int(sequence)
        except (TypeError, ValueError):
            sequence = -1
        observed = value.get('observed_unix')
        try:
            observed = float(observed)
        except (TypeError, ValueError):
            observed = float('-inf')
        return sequence, observed

    latest = None
    for path in candidates:
        receipt = read(path)
        if not isinstance(receipt, dict):
            continue
        rows = receipt.get('task_scores')
        if not isinstance(rows, list):
            continue
        row = next((item for item in rows
                    if isinstance(item, dict) and str(item.get('task_id')) == str(task_id)), None)
        if row is None:
            continue
        value = {
            'checkpoint_id': receipt.get('checkpoint_id'),
            'checkpoint_sequence': receipt.get('checkpoint_sequence'),
            'observed_unix': receipt.get('observed_unix'),
            'observed_utc': receipt.get('observed_utc'),
            'score_status': receipt.get('score_status') or 'interim',
            'receipt_path': str(path),
            'complete': bool(row.get('complete')) or row.get('status') == 'complete',
            'status': row.get('status'),
            'query_count': row.get('query_count', row.get('expected_queries')),
            'completed_queries': row.get('completed_queries'),
            'top1_points': row.get('top1_points'),
            'top2_points': row.get('top2_points'),
        }
        if latest is None or ordering(value) > ordering(latest):
            latest = value
    return latest


def read_training_repl_journal(record_dir, task_id):
    """Read the optional training-only REPL journal for one task.

    The REPL server writes ``training_repl_journal.jsonl`` inside the task's
    scratch workspace.  Keep the lookup deliberately narrow: a journal from a
    different task must never be shown in this task's detail view, and a
    run-level journal without task identifiers cannot be safely attributed.
    """
    if not _pending_task_id_is_safe(task_id):
        return None
    record_dir = Path(record_dir)
    task_dir = _pending_task_scratch_root(record_dir, task_id)
    candidates = [
        task_dir / 'training_repl_journal.jsonl'
        for task_dir in (task_dir,) if task_dir is not None
    ]
    candidates.extend((
        record_dir / 'scratch' / f'scratch_{task_id}' / 'training_repl_journal.jsonl',
        record_dir / f'scratch_{task_id}' / 'training_repl_journal.jsonl',
        record_dir / 'scratch' / task_id / 'training_repl_journal.jsonl',
    ))
    for path in candidates:
        value = _pending_artifact_text(path)
        if value is None:
            continue
        entries = _pending_jsonl_entries(value['text'])
        return {
            'scope': 'training_only',
            'path': str(path),
            'entries': entries,
            'truncated': value['truncated'],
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


def rlm27_earlycode_recovery_snapshot():
    """Return the read-only host projection for the current direct-RLM run."""
    try:
        from watch_opencode_rlm_public_run import snapshot as observer_snapshot

        control = Path(RLM27_EARLYCODE_RECOVERY_CONTROL)
        preparation = Path(RLM27_EARLYCODE_RECOVERY_PREPARATION) / 'bundle'
        plan = control / 'PLAN.json'
        challenges = control / 'challenges.json'
        if not plan.is_file():
            plan = preparation / 'PLAN.json'
        if not challenges.is_file():
            challenges = preparation / 'challenges.json'
        result = observer_snapshot(
            run_id=RLM27_EARLYCODE_RECOVERY_RUN_ID,
            plan_path=plan,
            challenges_path=challenges,
            archive_root=Path(RLM27_EARLYCODE_RECOVERY_ARCHIVE),
            control_root=control,
            solutions_path=ROOT / 'data/arc-agi-2_evaluation_solutions.json',
        )
        # The shared observer also serves sequential teacher/coder routes and
        # leaves their generic timing prose in the live document.  This route
        # is a single direct text arm: keep the numeric clock unchanged but
        # state exactly what its root STARTED interval covers.
        timing = result.get('timing') if isinstance(result.get('timing'), dict) else None
        if isinstance(timing, dict):
            timing['pipeline_time_basis'] = (
                'local observation minus root STARTED; includes direct model '
                'startup, generation, and cleanup'
            )
        next_path = control / 'NEXT_EXPERIMENT.json'
        if next_path.is_file():
            result['next_experiments'] = [json.loads(next_path.read_text())]
        salvage_path = control / 'HOST_SALVAGE_SCORE_CURVE.json'
        if salvage_path.is_file() and result.get('treatment', {}).get('candidate_salvage_shadow'):
            result['candidate_salvage'] = json.loads(salvage_path.read_text())
        telemetry_path = control / 'RUNTIME_TELEMETRY.json'
        if telemetry_path.is_file():
            result['runtime_telemetry'] = json.loads(telemetry_path.read_text())
        return result
    except Exception as exc:
        return {
            'schema_version': 'opencode-rlm-public-run-observer-v1',
            'run': 'rlm27earlycoderecovery',
            'run_id': RLM27_EARLYCODE_RECOVERY_RUN_ID,
            'title': 'PUBLIC EVALUATION · direct27B RLM · executable hypothesis first · initial training repair · random15',
            'variant': 'direct27B RLM · executable hypothesis first · initial training repair',
            'variant_key': 'initial_candidate_training_repair',
            'treatment': {
                'terminal_artifact_recovery': False,
                'max_unmodified_solver_steps': 6,
                'no_write_rescue_max_steps': 0,
                'no_write_rescue_timeout': 'inf',
                'initial_candidate_training_repair': {
                    'enabled': True,
                    'natural_nonstub_only': True,
                    'same_session': True,
                    'training_only_feedback': True,
                    'variant': 'xhigh',
                },
                'initial_root_thinking_retained': True,
                'helpers_unchanged': True,
            },
            'scope': 'PUBLIC EVALUATION',
            'metadata_revision': 'executable-first-plus-failed-nonstub-training-repair-v1',
            'status': 'unavailable',
            'state': {'name': 'unavailable', 'active': False, 'final': False},
            'expected_tasks': 15,
            'expected_queries': 23,
            'completed_tasks': 0,
            'completed_queries': 0,
            'rows': [],
            'official_top1_points': None,
            'official_top2_points': None,
            'completed_official_top1_points': None,
            'completed_official_top2_points': None,
            'budget': {
                'solver_cutoff_seconds': 990.0,
                'startup_inclusive_acceptance_seconds': 1049.0468481779099,
                'shutdown_records_reserve_seconds': 59.04684817790985,
                'status': 'unknown',
            },
            'prepared': False,
            'plan_valid': False,
            'archive_root': str(RLM27_EARLYCODE_RECOVERY_ARCHIVE),
            'provenance': 'Host observer unavailable; no score is displayed.',
            'warning': f'{type(exc).__name__}: {exc}',
        }


def research_task_detail(run, arm, task_id):
    """Local dashboard-only boards and traces; never consumed by inference."""
    if run in ('qwen38swift', 'qwen38base'):
        expected_arm = 'swift' if run == 'qwen38swift' else 'base'
        if arm != expected_arm:
            raise ValueError('GH200 run arm mismatch')
        return qwen38_gh200_detail(arm, task_id)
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
             'teacheranalysis9b': TEACHER_ANALYSIS_9B_RUN_ID,
             'teacheranalysis27b': TEACHER_ANALYSIS_27B_RUN_ID,
             'teacheranalysis27btoolfirst': TEACHER_ANALYSIS_27B_TOOLFIRST_RUN_ID,
             'teacheranalysis27brecovery': TEACHER_ANALYSIS_27B_RECOVERY_RUN_ID,
             'teacheranalysis27brecoverytoolfirst': TEACHER_ANALYSIS_27B_RECOVERY_TOOLFIRST_RUN_ID,
             'rlm27earlycoderecovery': RLM27_EARLYCODE_RECOVERY_RUN_ID,
             'rlm27commitonly': RLM27_EARLYCODE_RECOVERY_COMMIT_ONLY_RUN_ID,
             'rlm27step12': RLM27_EARLYCODE_RECOVERY_STEP12_RUN_ID,
             'rlm27initialtrainingrepair': RLM27_EARLYCODE_RECOVERY_INITIAL_TRAINING_REPAIR_RUN_ID,
             'rlm27textonlyv2': RLM27_EARLYCODE_RECOVERY_TEXT_ONLY_V2_RUN_ID,
             'rlm27executablefirst': RLM27_EARLYCODE_RECOVERY_EXECUTABLE_FIRST_RUN_ID,
             'rlmeval': current_rlm_eval_name(),
             'originalcurrentsource': ORIGINAL_CURRENT_SOURCE_RUN_ID,
             'originalseed09': ORIGINAL_CURRENT_SOURCE_SEED09_RUN_ID,
             'earlyrescue2': EARLY_RESCUE2_RUN_ID,
             'originalfull120': ORIGINAL_FULL120_RUN_ID,
             'rlm30current': rlm30_dashboard_selection()[0],
             'originalfull120stage1200': ORIGINAL_FULL120_STAGE1200_RUN_ID}
    if run not in names:
        raise ValueError('Unknown research run')
    control = ROOT / 'eval_out' / names[run]
    if run == 'pseudocoderecoverypublic':
        control = Path('/media/jcole75/8T/arc2026-runs') / names[run]
    if run == 'singlecallteachercoders':
        control = _single_call_teacher_control_root()
    if run == 'teacheranalysis9b':
        control = TEACHER_ANALYSIS_9B_CONTROL
    if run == 'teacheranalysis27b':
        control = TEACHER_ANALYSIS_27B_CONTROL
    if run == 'teacheranalysis27btoolfirst':
        control = TEACHER_ANALYSIS_27B_TOOLFIRST_CONTROL
    if run == 'teacheranalysis27brecovery':
        control = TEACHER_ANALYSIS_27B_RECOVERY_CONTROL
    if run == 'rlm27earlycoderecovery':
        control = RLM27_EARLYCODE_RECOVERY_CONTROL
    if run == 'rlm27commitonly':
        control = RLM27_EARLYCODE_RECOVERY_COMMIT_ONLY_CONTROL
    if run == 'rlm27step12':
        control = RLM27_EARLYCODE_RECOVERY_STEP12_CONTROL
    if run == 'rlm27textonlyv2':
        control = RLM27_EARLYCODE_RECOVERY_TEXT_ONLY_V2_CONTROL
    if run == 'rlm27executablefirst':
        control = RLM27_EARLYCODE_RECOVERY_EXECUTABLE_FIRST_CONTROL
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
             else read(TEACHER_ANALYSIS_9B_PREPARATION / 'bundle/challenges.json') or {}
             if run == 'teacheranalysis9b'
             else read((TEACHER_ANALYSIS_27B_RECOVERY_TOOLFIRST_PREPARATION if run == 'teacheranalysis27brecoverytoolfirst'
                        else TEACHER_ANALYSIS_27B_TOOLFIRST_PREPARATION if run == 'teacheranalysis27btoolfirst'
                        else TEACHER_ANALYSIS_27B_RECOVERY_PREPARATION if run == 'teacheranalysis27brecovery'
                        else TEACHER_ANALYSIS_27B_PREPARATION) / 'bundle/challenges.json') or {}
             if run in ('teacheranalysis27b', 'teacheranalysis27btoolfirst',
                        'teacheranalysis27brecovery', 'teacheranalysis27brecoverytoolfirst')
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
    if run in (
        'rlm27earlycoderecovery',
        'rlm27commitonly',
        'rlm27step12',
        'rlm27initialtrainingrepair',
        'rlm27textonlyv2',
        'rlm27executablefirst',
    ):
        direct_preparation = (
            RLM27_EARLYCODE_RECOVERY_PREPARATION
            if run == 'rlm27earlycoderecovery'
            else RLM27_EARLYCODE_RECOVERY_COMMIT_ONLY_PREPARATION
            if run == 'rlm27commitonly'
            else RLM27_EARLYCODE_RECOVERY_STEP12_PREPARATION
            if run == 'rlm27step12'
            else RLM27_EARLYCODE_RECOVERY_INITIAL_TRAINING_REPAIR_PREPARATION
            if run == 'rlm27initialtrainingrepair'
            else RLM27_EARLYCODE_RECOVERY_TEXT_ONLY_V2_PREPARATION
            if run == 'rlm27textonlyv2'
            else Path(
                '/media/jcole75/8T/arc2026-runs/'
                + RLM27_EARLYCODE_RECOVERY_EXECUTABLE_FIRST_RUN_ID + '_prepared'
            )
        )
        tasks = read(direct_preparation / 'bundle/challenges.json') or tasks
    if run == 'rlm30current':
        tasks = read(control / 'challenges.json') or {}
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
        external_tail_stop = _native_compaction_external_tail_stop(
            archive,
            expected_run_id=expected_run_id,
            task_ids=tasks.keys(),
        )
        execution_observation = _native_compaction_execution_observation(
            expected_run_id=expected_run_id,
            expected_plan_sha256=_native_repl_plan_hash(plan_path),
            task_ids=tasks.keys(),
        )
        observed_execution_tokens = (
            execution_observation.get('tasks', {}).get(str(task_id))
            if execution_observation.get('valid') else None
        )
        externally_censored = bool(
            external_tail_stop.get('valid')
            and str(external_tail_stop.get('task_id')) == str(task_id)
        )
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
            'tokens': observed_execution_tokens,
            'observed_execution_tokens': observed_execution_tokens,
            'execution_observation': {
                key: execution_observation.get(key)
                for key in (
                    'present', 'valid', 'path', 'source_sha256', 'task_count',
                    'deduplicated_step_count', 'duplicate_step_count',
                    'malformed_step_count', 'incomplete', 'reason',
                )
            },
            'status': ('externally_stopped_censored' if externally_censored else
                       ('complete' if record else 'pending')),
            'external_tail_stop': external_tail_stop if externally_censored else None,
            'externally_censored': externally_censored,
            'natural_completion_time_claim_allowed': (
                False if externally_censored else None
            ),
            'final_duration_is_natural_completion': (
                False if externally_censored else None
            ),
            'duration_basis': (
                'external stop time; not natural completion'
                if externally_censored else None
            ),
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
    if run in (
        'rlm27earlycoderecovery',
        'rlm27commitonly',
        'rlm27step12',
        'rlm27initialtrainingrepair',
        'rlm27textonlyv2',
        'rlm27executablefirst',
    ):
        if arm != 'text':
            raise ValueError('Unknown direct-RLM arm')
        direct_control = (
            RLM27_EARLYCODE_RECOVERY_CONTROL
            if run == 'rlm27earlycoderecovery'
            else RLM27_EARLYCODE_RECOVERY_COMMIT_ONLY_CONTROL
            if run == 'rlm27commitonly'
            else RLM27_EARLYCODE_RECOVERY_STEP12_CONTROL
            if run == 'rlm27step12'
            else RLM27_EARLYCODE_RECOVERY_INITIAL_TRAINING_REPAIR_CONTROL
            if run == 'rlm27initialtrainingrepair'
            else RLM27_EARLYCODE_RECOVERY_TEXT_ONLY_V2_CONTROL
            if run == 'rlm27textonlyv2'
            else RLM27_EARLYCODE_RECOVERY_EXECUTABLE_FIRST_CONTROL
        )
        direct_preparation = (
            RLM27_EARLYCODE_RECOVERY_PREPARATION
            if run == 'rlm27earlycoderecovery'
            else RLM27_EARLYCODE_RECOVERY_COMMIT_ONLY_PREPARATION
            if run == 'rlm27commitonly'
            else RLM27_EARLYCODE_RECOVERY_STEP12_PREPARATION
            if run == 'rlm27step12'
            else RLM27_EARLYCODE_RECOVERY_INITIAL_TRAINING_REPAIR_PREPARATION
            if run == 'rlm27initialtrainingrepair'
            else RLM27_EARLYCODE_RECOVERY_TEXT_ONLY_V2_PREPARATION
            if run == 'rlm27textonlyv2'
            else Path(
                '/media/jcole75/8T/arc2026-runs/'
                + RLM27_EARLYCODE_RECOVERY_EXECUTABLE_FIRST_RUN_ID + '_prepared'
            )
        )
        direct_run_id = (
            RLM27_EARLYCODE_RECOVERY_RUN_ID
            if run == 'rlm27earlycoderecovery'
            else RLM27_EARLYCODE_RECOVERY_COMMIT_ONLY_RUN_ID
            if run == 'rlm27commitonly'
            else RLM27_EARLYCODE_RECOVERY_STEP12_RUN_ID
            if run == 'rlm27step12'
            else RLM27_EARLYCODE_RECOVERY_INITIAL_TRAINING_REPAIR_RUN_ID
            if run == 'rlm27initialtrainingrepair'
            else RLM27_EARLYCODE_RECOVERY_TEXT_ONLY_V2_RUN_ID
            if run == 'rlm27textonlyv2'
            else RLM27_EARLYCODE_RECOVERY_EXECUTABLE_FIRST_RUN_ID
        )
        direct_archive = (
            RLM27_EARLYCODE_RECOVERY_ARCHIVE
            if run == 'rlm27earlycoderecovery'
            else RLM27_EARLYCODE_RECOVERY_COMMIT_ONLY_ARCHIVE
            if run == 'rlm27commitonly'
            else RLM27_EARLYCODE_RECOVERY_STEP12_ARCHIVE
            if run == 'rlm27step12'
            else RLM27_EARLYCODE_RECOVERY_INITIAL_TRAINING_REPAIR_ARCHIVE
            if run == 'rlm27initialtrainingrepair'
            else RLM27_EARLYCODE_RECOVERY_TEXT_ONLY_V2_ARCHIVE
            if run == 'rlm27textonlyv2'
            else RLM27_EARLYCODE_RECOVERY_EXECUTABLE_FIRST_ARCHIVE
        )
        archive = Path(direct_archive)
        record_dir = archive / 'text' / 'pilot'
        records_payload = read(record_dir / 'records.json') or {}
        raw_records = records_payload.get('records') if isinstance(records_payload, dict) else []
        raw_records = raw_records if isinstance(raw_records, list) else []
        task_records = [row for row in raw_records
                        if isinstance(row, dict) and str(row.get('task_id')) == str(task_id)]
        submission = read(record_dir / 'submission.json') or {}
        attempts = submission.get(task_id) if isinstance(submission, dict) else None
        attempts = attempts if isinstance(attempts, list) else []
        expected = len(tasks[task_id].get('test') or [])
        if len(attempts) < expected:
            by_index = {
                int(row.get('test_index')): row for row in task_records
                if row.get('test_index') is not None
            }
            attempts = [
                {'attempt_1': by_index[index].get('attempt_1') if index in by_index else None,
                 'attempt_2': by_index[index].get('attempt_2') if index in by_index else None}
                for index in range(expected)
            ]
        candidates = [row.get('attempt_1') if isinstance(row, dict) else None
                      for row in attempts]
        record = next((row for row in task_records if row.get('test_index') == 0),
                      task_records[0] if task_records else {})
        terminal = any((archive / marker).is_file() for marker in ('TERMINAL', 'COMPLETED'))
        solutions = read(ROOT / 'data/arc-agi-2_evaluation_solutions.json') or {} if terminal else {}
        artifacts = _pending_task_artifacts(record_dir, task_id)
        training_repl_journal = read_training_repl_journal(record_dir, task_id)
        if training_repl_journal is None:
            training_repl_journal = artifacts.get('training_repl_journal')
        has_record = bool(task_records)
        expected_query_count = len(tasks[task_id].get('test') or [])
        recorded_indices = {
            row.get('test_index') for row in task_records
            if isinstance(row.get('test_index'), int)
            and not isinstance(row.get('test_index'), bool)
        }
        records_complete = bool(expected_query_count) and all(
            index in recorded_indices for index in range(expected_query_count)
        )
        # A worker record says that model output exists; the immutable host
        # checkpoint says whether the complete task was actually scored.  A
        # live checkpoint is valid evidence for an interim score, even before
        # the run's terminal marker.  Keep the record requirement so a
        # checkpoint cannot make a missing/censored worker look complete.
        host_score = _host_checkpoint_task_score(archive, arm, task_id)
        host_score_complete = bool(host_score and host_score.get('complete'))
        scored = bool(records_complete and host_score_complete)
        top1_points = host_score.get('top1_points') if scored else None
        top2_points = host_score.get('top2_points') if scored else None
        score_outcome = None
        if scored and top2_points is not None:
            try:
                top2_value = float(top2_points)
            except (TypeError, ValueError):
                top2_value = None
            if top2_value is not None:
                score_outcome = (
                    'pass' if math.isclose(top2_value, 1.0) else
                    'partial' if top2_value > 0.0 else 'fail'
                )
        # A terminal run can still lack a task record when the global budget
        # censors that worker.  Keep that state visibly distinct from a normal
        # completed record: the source/event fallback is useful for debugging,
        # but it is not a prediction and cannot receive an official score.
        task_status = 'complete' if scored else ('censored' if terminal and not has_record else 'pending')
        task_score_status = (
            'official_equivalent_available' if scored and terminal else
            'interim' if scored else
            'censored_unscored' if terminal else 'pending_unscored'
        )
        fallback_source = artifacts.get('solver_source')
        fallback_events = artifacts.get('events') or None
        fallback_output = artifacts.get('raw_stdout')
        plan_path = Path(direct_control) / 'PLAN.json'
        if not plan_path.is_file():
            plan_path = Path(direct_preparation) / 'bundle/PLAN.json'
        plan = read(plan_path) or {}
        return {
            'schema_version': 'opencode-rlm-public-task-detail-v1',
            'run': run,
            'run_id': direct_run_id,
            'arm': arm,
            'task_id': task_id,
            'task': tasks[task_id],
            'candidates': candidates,
            'rlm_attempts': attempts,
            'provenance': (
                'Public EVALUATION task · direct Qwen3.8-27B text RLM; '
                'host-only labels and immutable full-panel scoring'
            ),
            'gold': solutions.get(task_id),
            'prompts': {'solver': record.get('prompt')} if record.get('prompt') else {},
            'reasoning': record.get('reasoning'),
            'output': record.get('content') or fallback_output,
            'source': record.get('solver_source_final') or record.get('source') or fallback_source,
            'tool_trace': record.get('tool_trace') or fallback_events,
            'error': record.get('error') or artifacts.get('stderr'),
            'training_ok': record.get('training_ok_final', record.get('training_ok')),
            'training_repl_journal': training_repl_journal,
            'rlm': record.get('rlm'),
            'helper_stages': [stage for stage in (record.get('stages') or [])
                             if isinstance(stage, dict) and stage.get('depth') == 1],
            'tokens': record.get('tokens') or record.get('usage'),
            'seconds': record.get('seconds'),
            'status': task_status,
            'provisional': not scored,
            'records_complete': records_complete,
            'scored': scored,
            'score_status': task_score_status,
            'official_score_claim': bool(scored and terminal),
            'official_equivalent_top1_points': top1_points,
            'official_equivalent_top2_points': top2_points,
            'top1_points': top1_points,
            'top2_points': top2_points,
            'score_outcome': score_outcome,
            'host_score_checkpoint': host_score,
            'query_labels_released': bool(terminal),
            'artifact_status': (
                'live_provisional' if artifacts.get('available') and not has_record else
                'record_backed' if has_record else 'unavailable'
            ),
            'artifacts': artifacts,
            'plan_path': str(plan_path),
            'archive_root': str(archive),
            'concurrency': plan.get('concurrency'),
            'generated_utc': record.get('generated_utc'),
        }
    if run in ('originalcurrentsource', 'originalseed09', 'earlyrescue2',
               'originalfull120', 'originalfull120stage1200', 'rlm30current'):
        if arm not in ('original', 'text'):
            raise ValueError('Unknown current-source original arm')
        # The current-source observer archives one record per public query
        # under original/pilot.  Keep this route read-only and use the frozen
        # local challenge/solution files only for dashboard rendering.
        archive = RESEARCH_ARCHIVE_ROOT / names[run]
        current_arm = ('original' if run == 'rlm30current' and names[run] in
                       (ORIGINAL_DISJOINT30_RUN_ID, ORIGINAL_CHALLENGEORDER30_RUN_ID)
                       else 'text' if run == 'rlm30current' else 'original')
        record_dir = archive / current_arm / 'pilot'
        records_payload = read(record_dir / 'records.json') or {}
        raw_records = records_payload.get('records') if isinstance(records_payload, dict) else []
        raw_records = raw_records if isinstance(raw_records, list) else []
        task_records = [row for row in raw_records
                        if isinstance(row, dict) and str(row.get('task_id')) == str(task_id)]
        expected = len(tasks[task_id].get('test') or [])
        submission = read(record_dir / 'submission.json') or {}
        attempts = submission.get(task_id) if isinstance(submission, dict) else None
        attempts = attempts if isinstance(attempts, list) else []
        if len(attempts) < expected:
            by_index = {
                int(row.get('test_index')): row for row in task_records
                if row.get('test_index') is not None
            }
            attempts = [
                {
                    'attempt_1': by_index[index].get('attempt_1') if index in by_index else None,
                    'attempt_2': by_index[index].get('attempt_2') if index in by_index else None,
                }
                for index in range(expected)
            ]
        candidates = [row.get('attempt_1') if isinstance(row, dict) else None
                      for row in attempts]
        record = next((row for row in task_records if row.get('test_index') == 0),
                      task_records[0] if task_records else {})
        prompts = {'solver': record.get('prompt')} if record.get('prompt') else {}
        reasoning_parts = [str(row.get('reasoning') or '') for row in task_records
                           if row.get('reasoning')]
        output_parts = [str(row.get('content') or '') for row in task_records
                        if row.get('content')]
        source = next((row.get('solver_source_final') or row.get('source')
                       for row in reversed(task_records)
                       if row.get('solver_source_final') or row.get('source')), None)
        errors = [str(row.get('error')) for row in task_records if row.get('error')]
        plan = read(control / 'PLAN.json') or {}
        return {
            'schema_version': 'opencode-original-current-source-task-detail-v1',
            'task_id': task_id,
            'run': run,
            'run_id': names[run],
            'arm': current_arm,
            'task': tasks[task_id],
            'candidates': candidates,
            'rlm_attempts': attempts,
            'provenance': (
                ('Public EVALUATION · fixed seed-20260912 disjoint 30-task panel · '
                 + ('original 27B OpenCode' if names[run] in (
                     ORIGINAL_DISJOINT30_RUN_ID, ORIGINAL_CHALLENGEORDER30_RUN_ID)
                    else '27B RLM') + '; labels host-side'
                 if names[run] in (ORIGINAL_DISJOINT30_RUN_ID, ORIGINAL_CHALLENGEORDER30_RUN_ID,
                                   RLM30_BATCH8192_RUN_ID,
                                   RLM30_CTX65_C16_DISJOINT_RUN_ID,
                                   RLM30_CTX65_C16_SJF_RUN_ID) else
                 'Public EVALUATION · fixed seed-1846 30-task prefix · 27B RLM; labels host-side')
                if run == 'rlm30current' else
                'Public EVALUATION task · fresh original OpenCode policy using the '
                'current matched executable source · random15; labels remain host-side'
            ),
            'gold': (read(ROOT / 'data/arc-agi-2_evaluation_solutions.json') or {}).get(task_id),
            'prompts': prompts,
            'reasoning': '\n\n'.join(reasoning_parts) or None,
            'output': '\n\n'.join(output_parts) or None,
            'source': source,
            'tool_trace': record.get('tool_trace'),
            'error': '\n\n'.join(errors) or None,
            'training_ok': record.get('training_ok_final', record.get('training_ok')),
            'training_repl_journal': None,
            'rlm': record.get('rlm'),
            'helper_stages': [stage for stage in (record.get('stages') or [])
                             if isinstance(stage, dict) and stage.get('depth') == 1],
            'seconds': record.get('seconds'),
            'tokens': record.get('tokens') or record.get('usage'),
            'plan_path': str(control / 'PLAN.json'),
            'archive_root': str(archive),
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
    if run == 'teacheranalysis9b':
        if arm != 'coder9':
            raise ValueError('Unknown teacher-analysis coder stage')
        archive = Path(TEACHER_ANALYSIS_9B_ARCHIVE)
        stage_root = archive / 'coder9'
        if _early_path_has_symlink(stage_root):
            raise ValueError('Teacher-analysis coder path crosses a symlink')
        teacher_stage_output = lambda root: root
        try:
            from observe_opencode_rlm_pseudocode_crossmodel_public_random15 import (
                _record_map as teacher_record_map,
                _records_payload as teacher_records_payload,
                _stage_output as teacher_stage_output,
            )
            record = teacher_record_map(teacher_records_payload(stage_root)).get(task_id) or {}
        except Exception:
            record = {}
        output_root = teacher_stage_output(stage_root)
        submission = read(output_root / 'submission.json')
        attempts = submission.get(task_id) if isinstance(submission, dict) else None
        attempts = attempts if isinstance(attempts, list) else []
        expected = len(tasks[task_id].get('test') or [])
        candidates = [item.get('attempt_1') if isinstance(item, dict) else None
                      for item in attempts]
        if not candidates and isinstance(record.get('attempt_1'), list):
            candidates = record.get('attempt_1')
        # The coder's top-level usage is often an empty compatibility field;
        # the measured provider usage lives under stages[].model_result.usage.
        # Reuse the dashboard's nested-stage extractor so task details expose
        # the same accounting as the current-run table.
        usage = _crossmodel_usage(record)
        return {
            'schema_version': 'opencode-teacher-analysis-9b-task-detail-v1',
            'task_id': task_id, 'run': run, 'run_id': TEACHER_ANALYSIS_9B_RUN_ID,
            'arm': arm, 'task': tasks[task_id], 'candidates': candidates,
            'rlm_attempts': attempts,
            'provenance': (
                'Public EVALUATION task · 9B coder using frozen 27B teacher-analysis '
                'context; labels remain host-side'
            ),
            'gold': (read(ROOT / 'data/arc-agi-2_evaluation_solutions.json') or {}).get(task_id),
            'prompts': {'solver': record.get('prompt')} if record.get('prompt') else {},
            'reasoning': record.get('reasoning') or '\n\n'.join(
                stage.get('reasoning') or '' for stage in record.get('stages') or []
                if isinstance(stage, dict)
            ),
            'output': record.get('content'),
            'source': record.get('solver_source_final') or record.get('source'),
            'tool_trace': record.get('tool_trace'), 'error': record.get('error'),
            'training_ok': record.get('training_ok_final', record.get('training_ok')),
            'training_repl_journal': None, 'rlm': record.get('rlm'),
            'helper_stages': [stage for stage in (record.get('stages') or [])
                             if isinstance(stage, dict) and stage.get('depth') == 1],
            'tokens': usage,
            'seconds': record.get('seconds', record.get('elapsed_seconds')),
            'archive_root': str(archive), 'records_path': str(output_root / 'records.json'),
            'submission_path': str(output_root / 'submission.json'),
        }
    if run in ('teacheranalysis27b', 'teacheranalysis27btoolfirst',
               'teacheranalysis27brecovery', 'teacheranalysis27brecoverytoolfirst'):
        if arm != 'coder27':
            raise ValueError('Unknown teacher-analysis coder stage')
        recovery_toolfirst = run == 'teacheranalysis27brecoverytoolfirst'
        toolfirst = run in ('teacheranalysis27btoolfirst', 'teacheranalysis27brecoverytoolfirst')
        recovery = run in ('teacheranalysis27brecovery', 'teacheranalysis27brecoverytoolfirst')
        run_id = (TEACHER_ANALYSIS_27B_RECOVERY_TOOLFIRST_RUN_ID if recovery_toolfirst
                  else TEACHER_ANALYSIS_27B_TOOLFIRST_RUN_ID if toolfirst
                  else TEACHER_ANALYSIS_27B_RECOVERY_RUN_ID if recovery
                  else TEACHER_ANALYSIS_27B_RUN_ID)
        archive = Path(TEACHER_ANALYSIS_27B_RECOVERY_TOOLFIRST_ARCHIVE if recovery_toolfirst
                       else TEACHER_ANALYSIS_27B_TOOLFIRST_ARCHIVE if toolfirst
                       else TEACHER_ANALYSIS_27B_RECOVERY_ARCHIVE if recovery
                       else TEACHER_ANALYSIS_27B_ARCHIVE)
        stage_root = archive / 'coder27'
        if _early_path_has_symlink(stage_root):
            raise ValueError('Teacher-analysis coder path crosses a symlink')
        teacher_stage_output = lambda root: root
        try:
            from observe_opencode_rlm_pseudocode_crossmodel_public_random15 import (
                _record_map as teacher_record_map,
                _records_payload as teacher_records_payload,
                _stage_output as teacher_stage_output,
            )
            record = teacher_record_map(teacher_records_payload(stage_root)).get(task_id) or {}
        except Exception:
            record = {}
        output_root = teacher_stage_output(stage_root)
        submission = read(output_root / 'submission.json')
        attempts = submission.get(task_id) if isinstance(submission, dict) else None
        attempts = attempts if isinstance(attempts, list) else []
        expected = len(tasks[task_id].get('test') or [])
        candidates = [item.get('attempt_1') if isinstance(item, dict) else None
                      for item in attempts]
        if not candidates and isinstance(record.get('attempt_1'), list):
            candidates = record.get('attempt_1')
        # The coder's top-level usage is often an empty compatibility field;
        # the measured provider usage lives under stages[].model_result.usage.
        # Reuse the dashboard's nested-stage extractor so task details expose
        # the same accounting as the current-run table.
        usage = _crossmodel_usage(record)
        return {
            'schema_version': 'opencode-teacher-analysis-27b-task-detail-v1',
            'task_id': task_id, 'run': run, 'run_id': run_id,
            'arm': arm, 'task': tasks[task_id], 'candidates': candidates,
            'rlm_attempts': attempts,
            'provenance': (
                'Public EVALUATION task · 27B coder using frozen 27B teacher-analysis '
                f"context ({'recovery + early executable' if recovery_toolfirst else 'tool-first' if toolfirst else 'recovery' if recovery else 'standard'}); labels remain host-side"
            ),
            'gold': (read(ROOT / 'data/arc-agi-2_evaluation_solutions.json') or {}).get(task_id),
            'prompts': {'solver': record.get('prompt')} if record.get('prompt') else {},
            'reasoning': record.get('reasoning') or '\n\n'.join(
                stage.get('reasoning') or '' for stage in record.get('stages') or []
                if isinstance(stage, dict)
            ),
            'output': record.get('content'),
            'source': record.get('solver_source_final') or record.get('source'),
            'tool_trace': record.get('tool_trace'), 'error': record.get('error'),
            'training_ok': record.get('training_ok_final', record.get('training_ok')),
            'training_repl_journal': None, 'rlm': record.get('rlm'),
            'helper_stages': [stage for stage in (record.get('stages') or [])
                             if isinstance(stage, dict) and stage.get('depth') == 1],
            'tokens': usage,
            'seconds': record.get('seconds', record.get('elapsed_seconds')),
            'archive_root': str(archive), 'records_path': str(output_root / 'records.json'),
            'submission_path': str(output_root / 'submission.json'),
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
        'provenance': 'PUBLIC EVALUATION matched original-vs-RLM pairs; host-only output-weighted score receipts and separate task-macro diagnostics.',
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
        return _apply_queue_deferred(result, control, run_id)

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
    return _apply_queue_deferred({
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
    }, control, run_id)


def _teacher_analysis_9b_dispatch(control, plan_path, plan):
    """Find a matching explicit dispatch receipt for the teacher->9B run."""
    control = Path(control)
    expected_run_id = TEACHER_ANALYSIS_9B_RUN_ID
    try:
        plan_sha = hashlib.sha256(Path(plan_path).read_bytes()).hexdigest()
    except OSError:
        plan_sha = None
    expected_output = plan.get('remote_output') or plan.get('output')
    first = ({}, False, False, 'No matching dispatch receipt exists.')
    for filename in ('DISPATCH_RECEIPT.json', 'REMOTE_DISPATCH.json', 'REMOTE_DISPATCH_RECEIPT.json', 'QUEUE_RECEIPT.json'):
        path = control / filename
        receipt = read(path)
        if not isinstance(receipt, dict):
            continue
        if first[2] is False:
            first = (receipt, False, True, 'Dispatch receipt is present but does not bind the frozen run.')
        try:
            pid = int(receipt.get('controller_pid') or receipt.get('pid') or receipt.get('dispatcher_pid') or 0)
        except (TypeError, ValueError):
            pid = 0
        observed_output = (receipt.get('remote_run_root') or receipt.get('remote_output')
                           or receipt.get('output'))
        observed_plan = receipt.get('plan_sha256')
        observed_challenge = receipt.get('challenge_sha256')
        valid = bool(
            str(receipt.get('run_id') or '') == expected_run_id and pid > 0
            and (observed_plan is None or plan_sha is None or str(observed_plan) == plan_sha)
            and (observed_challenge is None or str(observed_challenge) == str(
                hashlib.sha256((Path(plan_path).parent / 'challenges.json').read_bytes()).hexdigest()
            ))
            and (observed_output is None or expected_output is None or str(observed_output) == str(expected_output))
        )
        if valid:
            return receipt, True, True, 'Matching dispatch receipt verified.'
    return first


def _teacher_analysis_9b_enrich_rows(result, observer, archive):
    """Add coder evidence omitted by older observer snapshots.

    The observer's score projection is authoritative for status and points,
    but its early snapshots predate the ``source_written`` column.  Recover
    that display-only field from the mirrored records and use the same nested
    ``stages[].model_result.usage`` extractor for tokens when necessary.
    """
    try:
        stage_root = Path(archive) / 'coder9'
        records = observer.base._record_map(observer.base._records_payload(stage_root))
    except Exception:
        records = {}

    def enrich(rows):
        if not isinstance(rows, list):
            return
        for row in rows:
            if not isinstance(row, dict):
                continue
            record = records.get(str(row.get('task_id') or ''))
            if not record:
                continue
            if row.get('source_written') is None:
                source_written = record.get('source_written')
                if source_written is None:
                    source_written = bool(record.get('solver_source_final') or record.get('source'))
                row['source_written'] = bool(source_written)
            usage = _crossmodel_usage(record)
            if usage.get('available') and not row.get('tokens_available'):
                row['tokens'] = {key: usage.get(key, 0) for key in ('prompt', 'completion', 'total')}
                row['tokens_available'] = True
                row['token_usage_incomplete'] = bool(usage.get('incomplete'))

    # A live arm's default rows are placeholders until the host observer has
    # published a task record.  Keep that distinction explicit: an absent
    # per-task record is unreturned evidence, not a queued task.
    def mark_unreturned(rows):
        if not isinstance(rows, list) or str(result.get('status') or '').lower() != 'running':
            return
        for row in rows:
            if not isinstance(row, dict):
                continue
            if str(row.get('status') or '').lower() in {'queued', 'pending', 'pending_result'}:
                row['status'] = 'unreturned'
                row['score_status'] = 'pending'
                row['unreturned_reason'] = (
                    'No per-task live evidence has been published; the task may still be running.'
                )

    enrich(result.get('rows'))
    mark_unreturned(result.get('rows'))
    stage = result.get('current_stage_progress')
    if isinstance(stage, dict):
        enrich(stage.get('rows'))
        mark_unreturned(stage.get('rows'))
        if not isinstance(result.get('tokens'), dict) or not result['tokens'].get('available'):
            tokens = stage.get('tokens')
            if isinstance(tokens, dict) and tokens.get('available'):
                result['tokens'] = dict(tokens)
                result['total_tokens'] = tokens.get('total')
    return result


def _teacher_analysis_protocol_projection(result):
    """Treat the frozen arm receipt as authoritative when root RESULT is absent."""
    if not isinstance(result, dict):
        return result
    root_result_status = str(result.get('root_result_status') or '').lower()
    if (root_result_status in {'', 'unknown', 'missing'}
            and result.get('final_score_allowed') is True
            and result.get('status') == 'complete'):
        result['protocol_status'] = 'arm_authoritative'
        result['protocol_warning'] = (
            'This frozen controller does not emit generic root RESULT.json; '
            'ARM_RECEIPT + COMPLETED + TERMINAL + the full host checkpoint are '
            'authoritative for this completed arm.'
        )
    return result


def teacher_analysis_to_9b_snapshot():
    """Project the current GH200 public 27B-analysis -> 9B coder arm.

    The local host observer owns task scoring.  This adapter intentionally
    refuses to infer coder progress from the prepared bundle or from a stale
    live file whose run/panel binding does not match the current hashfix1 run.
    """
    run_id = TEACHER_ANALYSIS_9B_RUN_ID
    control = Path(TEACHER_ANALYSIS_9B_CONTROL)
    preparation = Path(TEACHER_ANALYSIS_9B_PREPARATION)
    plan_path = preparation / 'bundle/PLAN.json'
    challenge_path = preparation / 'bundle/challenges.json'
    base = {
        'schema_version': 'opencode-teacher-analysis-9b-public-host-observer-v1',
        'run': 'teacheranalysis9b', 'run_id': run_id,
        'title': 'PUBLIC EVALUATION · 27B teacher analysis → 9B coder · random15',
        'scope': 'PUBLIC EVALUATION', 'training_only': False,
        'leaderboard_eligible': False, 'promotion_status': 'not_promoted',
        'query_labels_deployed': False, 'query_outputs_available': False,
        'final_score_allowed': False,
    }
    if not plan_path.is_file() or not challenge_path.is_file():
        return {**base, 'status': 'unavailable',
                'state': {'name': 'unavailable', 'active': False, 'final': False},
                'reason': 'Teacher-analysis 9B frozen bundle is unavailable.'}
    try:
        import observe_opencode_teacher_analysis_to_9b_random15_20260909 as observer
        plan, _challenges, task_ids, binding = observer.validate_public_binding(
            plan_path, challenge_path, preparation / 'bundle/teacher_analysis_handoff.json',
            run_id=run_id,
        )
    except Exception as exc:
        return {**base, 'status': 'unavailable',
                'state': {'name': 'unavailable', 'active': False, 'final': False},
                'reason': f'Frozen teacher-analysis binding is invalid: {type(exc).__name__}: {exc}'}
    receipt, receipt_valid, receipt_present, receipt_reason = _teacher_analysis_9b_dispatch(
        control, plan_path, plan,
    )
    live = read(control / 'LIVE_STATUS.json')
    live = live if isinstance(live, dict) else {}
    live_source = live.get('source') if isinstance(live.get('source'), dict) else {}
    live_valid = bool(
        receipt_valid and live.get('run_id') == run_id
        and live.get('schema_version') == getattr(observer, 'SCHEMA', None)
        and str(live_source.get('challenge_sha256') or '') == str(binding['challenge_sha256'])
    )
    if not live_valid:
        live = {}
    receipt_status = str(receipt.get('status') or '').lower() if isinstance(receipt, dict) else ''
    status = str(live.get('status') or (receipt_status if receipt_status in {'paused', 'queued'} else ('queued' if receipt_valid else 'prepared'))).lower()
    if status not in {'prepared', 'paused', 'queued', 'running', 'complete', 'terminal_incomplete', 'budget_censored', 'failed'}:
        status = 'queued' if receipt_valid else 'prepared'
    try:
        plan_digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    except OSError:
        plan_digest = None
    source = {
        'kind': 'arc2_public_evaluation', 'panel': plan.get('panel', 'random15'),
        'task_count': len(task_ids), 'query_count': binding['query_count'],
        'task_ids': task_ids, 'challenge_sha256': binding['challenge_sha256'],
        'teacher_analysis_handoff_sha256': binding['teacher_analysis_handoff_sha256'],
        'query_labels_used_only_host_side': True, 'query_outputs_on_remote': False,
        'solutions_in_generation_bundle': False, 'teacher_mode': 'analysis_context',
        'archive_root': str(TEACHER_ANALYSIS_9B_ARCHIVE),
        'remote_run_root': plan.get('remote_output') or plan.get('output'),
        'plan_path': str(plan_path), 'preparation_root': str(preparation),
        'observer_control_root': str(control),
    }
    if live:
        result = {**base, **live}
        for key, value in base.items():
            result[key] = value
        result.update({
            'status': status,
            'state': {'name': status, 'active': status in {'queued', 'running'},
                      'final': status in {'complete', 'terminal_incomplete', 'failed'}},
            'prepared': False, 'plan_valid': True, 'plan_sha256': plan_digest,
            'dispatch_receipt_present': receipt_present,
            'dispatch_receipt_valid': receipt_valid,
        'dispatch_receipt_reason': receipt_reason,
        'queue_status': receipt if receipt_present and str(receipt.get('status') or '').lower() == 'queued' else None,
            'source': {**source, **(live.get('source') if isinstance(live.get('source'), dict) else {})},
            'final_score_allowed': bool(live.get('final_score_allowed', False)),
        })
        result['source']['challenge_sha256'] = binding['challenge_sha256']
        return _teacher_analysis_protocol_projection(
            _teacher_analysis_9b_enrich_rows(result, observer, TEACHER_ANALYSIS_9B_ARCHIVE)
        )

    # Before the host observer has published its first snapshot, expose only
    # the explicit queue state and static cost context.  No coder row or score
    # is fabricated from teacher handoff metadata.
    context = observer._teacher_context(plan, binding)
    stage_status = status
    rows = [{
        'task_id': task_id, 'status': stage_status,
        'query_count': len((_challenges.get(task_id) or {}).get('test') or []),
        'completed_queries': 0, 'score_status': 'pending',
        'official_equivalent_top1_points': None, 'official_equivalent_top2_points': None,
        'tokens': {'prompt': 0, 'completion': 0, 'total': 0}, 'tokens_available': False,
        'token_usage_incomplete': True,
    } for task_id in task_ids]
    stage = {
        'name': 'coder9', 'label': '9B OpenCode coder · 27B teacher-analysis context',
        'status': stage_status, 'complete': 0, 'completed_tasks': 0,
        'observed_records_tasks': 0, 'task_count': len(task_ids), 'scoreable_tasks': 0,
        'official_equivalent_top1_points': None, 'official_equivalent_top2_points': None,
        'official_top1_points': None, 'official_top2_points': None, 'score_status': 'unavailable',
        'tokens': {'prompt': 0, 'completion': 0, 'total': 0, 'available': False, 'incomplete': True},
        'tokens_per_observed_task': None, 'rows': rows,
    }
    return {
        **base, 'status': status,
        'state': {'name': status, 'active': status in {'queued', 'running'}, 'final': False},
        'prepared': not receipt_valid, 'plan_valid': True, 'plan_sha256': plan_digest,
        'dispatch_receipt_present': receipt_present, 'dispatch_receipt_valid': receipt_valid,
        'dispatch_receipt_reason': receipt_reason, 'receipt': receipt if receipt_valid else None,
        'current_stage': 'coder9' if receipt_valid else None,
        'current_stage_progress': stage, 'expected_tasks': len(task_ids),
        'expected_queries': binding['query_count'], 'completed_tasks': 0,
        'completed_queries': 0, 'observed_records_tasks': 0,
        'stages': [stage], 'arms': [stage],
        'rows': [{**row, 'stage': 'coder9', 'stage_label': stage['label'],
                  'score_source': 'host_public_solutions'} for row in rows],
        'official_top1_points': None, 'official_top2_points': None,
        'completed_official_top1_points': None, 'completed_official_top2_points': None,
        'score_status': 'unavailable', 'final_score_allowed': False,
        'model': 'Qwen3.5-9B BF16', 'model_id': 'qwen35-9b',
        'concurrency': int(plan.get('concurrency') or 15),
        'teacher_context': context, 'teacher_charge': context, 'source': source,
        'provenance': (
            'PUBLIC EVALUATION fixed random15 (15 tasks / 23 queries). The 27B '
            'teacher-analysis entries are context only and have no solve score; '
            'coder scores begin only after the host observer publishes a coherent '
            'submission/records checkpoint.'
        ),
    }


def _teacher_analysis_27b_dispatch(control, plan_path, plan, *, expected_run_id=None):
    """Find a matching explicit dispatch receipt for the teacher->27B run."""
    control = Path(control)
    expected_run_id = expected_run_id or TEACHER_ANALYSIS_27B_RUN_ID
    try:
        plan_sha = hashlib.sha256(Path(plan_path).read_bytes()).hexdigest()
    except OSError:
        plan_sha = None
    expected_output = plan.get('remote_output') or plan.get('output')
    first = ({}, False, False, 'No matching dispatch receipt exists.')
    for filename in ('DISPATCH_RECEIPT.json', 'REMOTE_DISPATCH.json', 'REMOTE_DISPATCH_RECEIPT.json', 'QUEUE_RECEIPT.json'):
        path = control / filename
        receipt = read(path)
        if not isinstance(receipt, dict):
            continue
        if first[2] is False:
            first = (receipt, False, True, 'Dispatch receipt is present but does not bind the frozen run.')
        try:
            pid = int(receipt.get('controller_pid') or receipt.get('pid') or receipt.get('dispatcher_pid') or 0)
        except (TypeError, ValueError):
            pid = 0
        observed_output = (receipt.get('remote_run_root') or receipt.get('remote_output')
                           or receipt.get('output'))
        observed_plan = receipt.get('plan_sha256')
        observed_challenge = receipt.get('challenge_sha256')
        valid = bool(
            str(receipt.get('run_id') or '') == expected_run_id and pid > 0
            and (observed_plan is None or plan_sha is None or str(observed_plan) == plan_sha)
            and (observed_challenge is None or str(observed_challenge) == str(
                hashlib.sha256((Path(plan_path).parent / 'challenges.json').read_bytes()).hexdigest()
            ))
            and (observed_output is None or expected_output is None or str(observed_output) == str(expected_output))
        )
        if valid:
            return receipt, True, True, 'Matching dispatch receipt verified.'
    return first


def _teacher_analysis_27b_enrich_rows(result, observer, archive):
    """Add coder evidence omitted by older observer snapshots.

    The observer's score projection is authoritative for status and points,
    but its early snapshots predate the ``source_written`` column.  Recover
    that display-only field from the mirrored records and use the same nested
    ``stages[].model_result.usage`` extractor for tokens when necessary.
    """
    try:
        stage_root = Path(archive) / 'coder27'
        records = observer.base._record_map(observer.base._records_payload(stage_root))
    except Exception:
        records = {}

    def enrich(rows):
        if not isinstance(rows, list):
            return
        for row in rows:
            if not isinstance(row, dict):
                continue
            record = records.get(str(row.get('task_id') or ''))
            if not record:
                continue
            if row.get('source_written') is None:
                source_written = record.get('source_written')
                if source_written is None:
                    source_written = bool(record.get('solver_source_final') or record.get('source'))
                row['source_written'] = bool(source_written)
            usage = _crossmodel_usage(record)
            if usage.get('available') and not row.get('tokens_available'):
                row['tokens'] = {key: usage.get(key, 0) for key in ('prompt', 'completion', 'total')}
                row['tokens_available'] = True
                row['token_usage_incomplete'] = bool(usage.get('incomplete'))

    # The observer may expose all panel rows before any individual coder
    # record is available.  Mark those rows unreturned so the UI cannot call
    # them queued while the run is already admitted and executing.
    def mark_unreturned(rows):
        if not isinstance(rows, list) or str(result.get('status') or '').lower() != 'running':
            return
        for row in rows:
            if not isinstance(row, dict):
                continue
            if str(row.get('status') or '').lower() in {'queued', 'pending', 'pending_result'}:
                row['status'] = 'unreturned'
                row['score_status'] = 'pending'
                row['unreturned_reason'] = (
                    'No per-task live evidence has been published; the task may still be running.'
                )

    enrich(result.get('rows'))
    mark_unreturned(result.get('rows'))
    stage = result.get('current_stage_progress')
    if isinstance(stage, dict):
        enrich(stage.get('rows'))
        mark_unreturned(stage.get('rows'))
        if not isinstance(result.get('tokens'), dict) or not result['tokens'].get('available'):
            tokens = stage.get('tokens')
            if isinstance(tokens, dict) and tokens.get('available'):
                result['tokens'] = dict(tokens)
                result['total_tokens'] = tokens.get('total')
    return result


def teacher_analysis_to_27b_snapshot(*, run_id=None, control=None,
                                     preparation=None, archive=None,
                                     run_key='teacheranalysis27b',
                                     title=None, variant_label=None):
    """Project one GH200 public 27B-analysis -> 27B coder arm.

    The local host observer owns task scoring.  This adapter intentionally
    refuses to infer coder progress from the prepared bundle or from a stale
    live file whose run/panel binding does not match the selected run.

    The optional paths are used by the response-limit recovery arm.  Keeping
    the implementation shared prevents a future arm from accidentally
    loosening the receipt, panel, or host-score gates.
    """
    run_id = str(run_id or TEACHER_ANALYSIS_27B_RUN_ID)
    control = Path(control or TEACHER_ANALYSIS_27B_CONTROL)
    preparation = Path(preparation or TEACHER_ANALYSIS_27B_PREPARATION)
    archive = Path(archive or TEACHER_ANALYSIS_27B_ARCHIVE)
    variant_label = variant_label or 'current'
    title = title or 'PUBLIC EVALUATION · 27B teacher analysis → 27B coder · random15'
    plan_path = preparation / 'bundle/PLAN.json'
    challenge_path = preparation / 'bundle/challenges.json'
    base = {
        'schema_version': 'opencode-teacher-analysis-27b-public-host-observer-v1',
        'run': run_key, 'run_id': run_id, 'title': title,
        'scope': 'PUBLIC EVALUATION', 'training_only': False,
        'leaderboard_eligible': False, 'promotion_status': 'not_promoted',
        'query_labels_deployed': False, 'query_outputs_available': False,
        'final_score_allowed': False,
    }
    if not plan_path.is_file() or not challenge_path.is_file():
        return {**base, 'status': 'unavailable',
                'state': {'name': 'unavailable', 'active': False, 'final': False},
                'reason': f'Teacher-analysis 27B {variant_label} frozen bundle is unavailable.'}
    try:
        import observe_opencode_teacher_analysis_to_27b_random15_20260909 as observer
        plan, _challenges, task_ids, binding = observer.validate_public_binding(
            plan_path, challenge_path, preparation / 'bundle/teacher_analysis_handoff.json',
            run_id=run_id,
        )
    except Exception as exc:
        return {**base, 'status': 'unavailable',
                'state': {'name': 'unavailable', 'active': False, 'final': False},
                'reason': f'Frozen teacher-analysis binding is invalid: {type(exc).__name__}: {exc}'}
    receipt, receipt_valid, receipt_present, receipt_reason = _teacher_analysis_27b_dispatch(
        control, plan_path, plan, expected_run_id=run_id,
    )
    live = read(control / 'LIVE_STATUS.json')
    live = live if isinstance(live, dict) else {}
    live_source = live.get('source') if isinstance(live.get('source'), dict) else {}
    live_valid = bool(
        receipt_valid and live.get('run_id') == run_id
        and live.get('schema_version') == getattr(observer, 'SCHEMA', None)
        and str(live_source.get('challenge_sha256') or '') == str(binding['challenge_sha256'])
    )
    if not live_valid:
        live = {}
    status = str(live.get('status') or ('queued' if receipt_valid else 'prepared')).lower()
    if status not in {'prepared', 'paused', 'queued', 'running', 'complete', 'terminal_incomplete', 'budget_censored', 'failed'}:
        status = 'queued' if receipt_valid else 'prepared'
    try:
        plan_digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    except OSError:
        plan_digest = None
    source = {
        'kind': 'arc2_public_evaluation', 'panel': plan.get('panel', 'random15'),
        'task_count': len(task_ids), 'query_count': binding['query_count'],
        'task_ids': task_ids, 'challenge_sha256': binding['challenge_sha256'],
        'teacher_analysis_handoff_sha256': binding['teacher_analysis_handoff_sha256'],
        'query_labels_used_only_host_side': True, 'query_outputs_on_remote': False,
        'solutions_in_generation_bundle': False, 'teacher_mode': 'analysis_context',
        'archive_root': str(archive),
        'remote_run_root': plan.get('remote_output') or plan.get('output'),
        'plan_path': str(plan_path), 'preparation_root': str(preparation),
        'observer_control_root': str(control),
    }
    if live:
        result = {**base, **live}
        for key, value in base.items():
            result[key] = value
        result.update({
            'status': status,
            'state': {'name': status, 'active': status in {'queued', 'running'},
                      'final': status in {'complete', 'terminal_incomplete', 'failed'}},
            'prepared': False, 'plan_valid': True, 'plan_sha256': plan_digest,
            'dispatch_receipt_present': receipt_present,
            'dispatch_receipt_valid': receipt_valid,
            'dispatch_receipt_reason': receipt_reason,
            'queue_status': receipt if receipt_present and str(receipt.get('status') or '').lower() in {'queued', 'paused'} else None,
            'source': {**source, **(live.get('source') if isinstance(live.get('source'), dict) else {})},
            'final_score_allowed': bool(live.get('final_score_allowed', False)),
        })
        result['source']['challenge_sha256'] = binding['challenge_sha256']
        return _teacher_analysis_protocol_projection(
            _teacher_analysis_27b_enrich_rows(result, observer, archive)
        )

    # Before the host observer has published its first snapshot, expose only
    # the explicit queue state and static cost context.  No coder row or score
    # is fabricated from teacher handoff metadata.
    context = observer._teacher_context(plan, binding)
    stage_status = status
    rows = [{
        'task_id': task_id, 'status': stage_status,
        'query_count': len((_challenges.get(task_id) or {}).get('test') or []),
        'completed_queries': 0, 'score_status': 'pending',
        'official_equivalent_top1_points': None, 'official_equivalent_top2_points': None,
        'tokens': {'prompt': 0, 'completion': 0, 'total': 0}, 'tokens_available': False,
        'token_usage_incomplete': True,
    } for task_id in task_ids]
    stage = {
        'name': 'coder27', 'label': '27B OpenCode coder · 27B teacher-analysis context',
        'status': stage_status, 'complete': 0, 'completed_tasks': 0,
        'observed_records_tasks': 0, 'task_count': len(task_ids), 'scoreable_tasks': 0,
        'official_equivalent_top1_points': None, 'official_equivalent_top2_points': None,
        'official_top1_points': None, 'official_top2_points': None, 'score_status': 'unavailable',
        'tokens': {'prompt': 0, 'completion': 0, 'total': 0, 'available': False, 'incomplete': True},
        'tokens_per_observed_task': None, 'rows': rows,
    }
    return {
        **base, 'status': status,
        'state': {'name': status, 'active': status in {'queued', 'running'}, 'final': False},
        'prepared': not receipt_valid, 'plan_valid': True, 'plan_sha256': plan_digest,
        'dispatch_receipt_present': receipt_present, 'dispatch_receipt_valid': receipt_valid,
        'dispatch_receipt_reason': receipt_reason, 'receipt': receipt if receipt_valid else None,
        'queue_status': receipt if receipt_present and str(receipt.get('status') or '').lower() in {'queued', 'paused'} else None,
        'current_stage': 'coder27' if receipt_valid else None,
        'current_stage_progress': stage, 'expected_tasks': len(task_ids),
        'expected_queries': binding['query_count'], 'completed_tasks': 0,
        'completed_queries': 0, 'observed_records_tasks': 0,
        'stages': [stage], 'arms': [stage],
        'rows': [{**row, 'stage': 'coder27', 'stage_label': stage['label'],
                  'score_source': 'host_public_solutions'} for row in rows],
        'official_top1_points': None, 'official_top2_points': None,
        'completed_official_top1_points': None, 'completed_official_top2_points': None,
        'score_status': 'unavailable', 'final_score_allowed': False,
        'model': 'Qwen3.8-27B NVFP4', 'model_id': 'qwen38-nvfp4',
        'concurrency': int(plan.get('concurrency') or 15),
        'teacher_context': context, 'teacher_charge': context, 'source': source,
        'provenance': (
            f'PUBLIC EVALUATION fixed random15 (15 tasks / 23 queries). The 27B '
            'teacher-analysis entries are context only and have no solve score; '
            f'{variant_label} coder scores begin only after the host observer publishes a coherent '
            'submission/records checkpoint.'
        ),
    }


def teacher_analysis_to_27b_recovery_snapshot():
    """Project the response-limit recovery arm using the shared 27B gates."""
    result = teacher_analysis_to_27b_snapshot(
        run_id=TEACHER_ANALYSIS_27B_RECOVERY_RUN_ID,
        control=TEACHER_ANALYSIS_27B_RECOVERY_CONTROL,
        preparation=TEACHER_ANALYSIS_27B_RECOVERY_PREPARATION,
        archive=TEACHER_ANALYSIS_27B_RECOVERY_ARCHIVE,
        run_key='teacheranalysis27brecovery',
        title='PUBLIC EVALUATION · 27B teacher analysis → 27B coder · recovery random15',
        variant_label='recovery',
    )

    successor_id = TEACHER_ANALYSIS_27B_RECOVERY_TOOLFIRST_RUN_ID
    successor_preparation = TEACHER_ANALYSIS_27B_RECOVERY_TOOLFIRST_PREPARATION
    if (successor_preparation / 'bundle/PLAN.json').is_file():
        successor = teacher_analysis_to_27b_snapshot(
            run_id=successor_id, control=ROOT / 'eval_out' / successor_id,
            preparation=successor_preparation,
            archive=TEACHER_ANALYSIS_27B_RECOVERY_TOOLFIRST_ARCHIVE,
            run_key='teacheranalysis27brecoverytoolfirst',
            title='PUBLIC EVALUATION · 27B teacher analysis → 27B coder · recovery + early executable',
            variant_label='recovery + early executable',
        )
        result['next_experiments'] = [successor]
    return result


def teacher_analysis_to_27b_toolfirst_snapshot():
    """Project the receipt-bound successor tool-first 27B coder run.

    This stays separate from the current 27B arm so a prepared successor
    cannot replace the live table.  Once its host observer publishes
    ``LIVE_STATUS.json`` the same row/detail shape is used and the frontend
    can promote it to the current route.
    """
    run_id = TEACHER_ANALYSIS_27B_TOOLFIRST_RUN_ID
    control = Path(TEACHER_ANALYSIS_27B_TOOLFIRST_CONTROL)
    preparation = Path(TEACHER_ANALYSIS_27B_TOOLFIRST_PREPARATION)
    archive = Path(TEACHER_ANALYSIS_27B_TOOLFIRST_ARCHIVE)
    plan_path = preparation / 'bundle/PLAN.json'
    challenge_path = preparation / 'bundle/challenges.json'
    base = {
        'schema_version': 'opencode-teacher-analysis-27b-public-host-observer-v1',
        'run': 'teacheranalysis27btoolfirst', 'run_id': run_id,
        'title': 'PUBLIC EVALUATION · 27B teacher analysis → 27B coder · tool-first random15',
        'scope': 'PUBLIC EVALUATION', 'training_only': False,
        'leaderboard_eligible': False, 'promotion_status': 'not_promoted',
        'query_labels_deployed': False, 'query_outputs_available': False,
        'final_score_allowed': False,
    }
    if not plan_path.is_file() or not challenge_path.is_file():
        return {**base, 'status': 'unavailable',
                'state': {'name': 'unavailable', 'active': False, 'final': False},
                'reason': 'Tool-first teacher-analysis 27B frozen bundle is unavailable.'}
    try:
        import observe_opencode_teacher_analysis_to_27b_random15_20260909 as observer
        plan, challenges, task_ids, binding = observer.validate_public_binding(
            plan_path, challenge_path, preparation / 'bundle/teacher_analysis_handoff.json',
            run_id=run_id,
        )
    except Exception as exc:
        return {**base, 'status': 'unavailable',
                'state': {'name': 'unavailable', 'active': False, 'final': False},
                'reason': f'Tool-first teacher-analysis binding is invalid: {type(exc).__name__}: {exc}'}
    receipt, receipt_valid, receipt_present, receipt_reason = _teacher_analysis_27b_dispatch(
        control, plan_path, plan, expected_run_id=run_id,
    )
    live = read(control / 'LIVE_STATUS.json')
    live = live if isinstance(live, dict) else {}
    live_source = live.get('source') if isinstance(live.get('source'), dict) else {}
    live_valid = bool(
        receipt_valid and live.get('run_id') == run_id
        and live.get('schema_version') == getattr(observer, 'SCHEMA', None)
        and str(live_source.get('challenge_sha256') or '') == str(binding['challenge_sha256'])
    )
    if not live_valid:
        live = {}
    receipt_status = str(receipt.get('status') or '').lower() if isinstance(receipt, dict) else ''
    status = str(live.get('status') or (receipt_status if receipt_status in {'paused', 'queued'} else ('queued' if receipt_valid else 'prepared'))).lower()
    if status not in {'prepared', 'paused', 'queued', 'running', 'complete', 'terminal_incomplete', 'budget_censored', 'failed'}:
        status = 'queued' if receipt_valid else 'prepared'
    try:
        plan_digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    except OSError:
        plan_digest = None
    source = {
        'kind': 'arc2_public_evaluation', 'panel': plan.get('panel', 'random15'),
        'task_count': len(task_ids), 'query_count': binding['query_count'],
        'task_ids': task_ids, 'challenge_sha256': binding['challenge_sha256'],
        'teacher_analysis_handoff_sha256': binding['teacher_analysis_handoff_sha256'],
        'query_labels_used_only_host_side': True, 'query_outputs_on_remote': False,
        'solutions_in_generation_bundle': False, 'teacher_mode': 'analysis_context',
        'archive_root': str(archive),
        'remote_run_root': plan.get('remote_output') or plan.get('output'),
        'plan_path': str(plan_path), 'preparation_root': str(preparation),
        'observer_control_root': str(control),
    }
    if live:
        result = {**base, **live}
        for key, value in base.items():
            result[key] = value
        result.update({
            'status': status,
            'state': {'name': status, 'active': status in {'queued', 'running'},
                      'final': status in {'complete', 'terminal_incomplete', 'failed'}},
            'prepared': False, 'plan_valid': True, 'plan_sha256': plan_digest,
            'dispatch_receipt_present': receipt_present,
            'dispatch_receipt_valid': receipt_valid,
            'dispatch_receipt_reason': receipt_reason,
            'queue_status': receipt if receipt_present and str(receipt.get('status') or '').lower() == 'queued' else None,
            'source': {**source, **(live.get('source') if isinstance(live.get('source'), dict) else {})},
            'final_score_allowed': bool(live.get('final_score_allowed', False)),
        })
        result['source']['challenge_sha256'] = binding['challenge_sha256']
        return _teacher_analysis_protocol_projection(
            _teacher_analysis_27b_enrich_rows(result, observer, archive)
        )

    context = observer._teacher_context(plan, binding)
    rows = [{
        'task_id': task_id, 'status': status,
        'query_count': len((challenges.get(task_id) or {}).get('test') or []),
        'completed_queries': 0, 'score_status': 'pending',
        'official_equivalent_top1_points': None, 'official_equivalent_top2_points': None,
        'tokens': {'prompt': 0, 'completion': 0, 'total': 0}, 'tokens_available': False,
        'token_usage_incomplete': True,
    } for task_id in task_ids]
    stage = {
        'name': 'coder27', 'label': '27B OpenCode coder · tool-first teacher-analysis context',
        'status': status, 'complete': 0, 'completed_tasks': 0,
        'observed_records_tasks': 0, 'task_count': len(task_ids), 'scoreable_tasks': 0,
        'official_equivalent_top1_points': None, 'official_equivalent_top2_points': None,
        'official_top1_points': None, 'official_top2_points': None, 'score_status': 'unavailable',
        'tokens': {'prompt': 0, 'completion': 0, 'total': 0, 'available': False, 'incomplete': True},
        'tokens_per_observed_task': None, 'rows': rows,
    }
    return {
        **base, 'status': status,
        'state': {'name': status, 'active': status in {'queued', 'running'}, 'final': False},
        'prepared': not receipt_valid, 'plan_valid': True, 'plan_sha256': plan_digest,
        'dispatch_receipt_present': receipt_present, 'dispatch_receipt_valid': receipt_valid,
        'dispatch_receipt_reason': receipt_reason, 'receipt': receipt if receipt_valid else None,
        'queue_status': receipt if receipt_present and str(receipt.get('status') or '').lower() in {'queued', 'paused'} else None,
        'queue_state': status if receipt_valid and status in {'queued', 'paused'} else None,
        'current_stage': 'coder27' if receipt_valid else None,
        'current_stage_progress': stage, 'expected_tasks': len(task_ids),
        'expected_queries': binding['query_count'], 'completed_tasks': 0,
        'completed_queries': 0, 'observed_records_tasks': 0,
        'stages': [stage], 'arms': [stage],
        'rows': [{**row, 'stage': 'coder27', 'stage_label': stage['label'],
                  'score_source': 'host_public_solutions'} for row in rows],
        'official_top1_points': None, 'official_top2_points': None,
        'completed_official_top1_points': None, 'completed_official_top2_points': None,
        'score_status': 'unavailable', 'final_score_allowed': False,
        'model': 'Qwen3.8-27B NVFP4', 'model_id': 'qwen38-nvfp4',
        'concurrency': int(plan.get('concurrency') or 15),
        'teacher_context': context, 'teacher_charge': context, 'source': source,
        'provenance': (
            'PUBLIC EVALUATION fixed random15 (15 tasks / 23 queries). The 27B '
            'teacher-analysis entries are context only and have no solve score; '
            'tool-first coder scores begin only after its host observer publishes '
            'a coherent submission/records checkpoint.'
        ),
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


def _original_current_source_queue_receipt(root, plan, plan_digest,
                                           manifest_digest=None,
                                           *, expected_run_id=None,
                                           expected_unit=None):
    """Select the newest hash-bound queue receipt for the original run.

    The first schedule revision used a local gate receipt.  Later dispatches
    publish a remote receipt in the revision root, and the direct replacement
    uses ``SCHEDULING_REVISION_DISPATCH.json``.  Keep the selection explicit so
    a stale local receipt cannot hide a newer remote queue (or vice versa).
    """
    root = Path(root)
    expected_run_id = str(expected_run_id or ORIGINAL_CURRENT_SOURCE_RUN_ID)
    expected_unit = str(expected_unit or ORIGINAL_CURRENT_SOURCE_UNIT)
    candidates = (
        ('SCHEDULING_REVISION_DISPATCH.json', 'revision_dispatch'),
        ('REMOTE_DISPATCH.json', 'remote_dispatch'),
        ('REMOTE_DISPATCH_RECEIPT.json', 'remote_dispatch'),
        ('DISPATCH_RECEIPT.json', 'remote_dispatch'),
        ('LOCAL_QUEUE_RECEIPT.json', 'local_queue'),
    )
    first_present = None
    for filename, kind in candidates:
        path = root / filename
        try:
            if path.is_symlink() or not path.is_file():
                continue
        except OSError:
            continue
        receipt = read(path)
        if not isinstance(receipt, dict) or not receipt:
            continue
        item = (path, receipt, kind)
        if first_present is None:
            first_present = item
        if _original_current_source_queue_valid(
                receipt, kind=kind, plan=plan, plan_digest=plan_digest,
                manifest_digest=manifest_digest,
                expected_run_id=expected_run_id, expected_unit=expected_unit):
            return item
    if first_present is not None:
        return first_present
    return root / 'LOCAL_QUEUE_RECEIPT.json', {}, 'missing'


def _original_current_source_queue_valid(receipt, *, kind, plan,
                                         plan_digest, manifest_digest=None,
                                         expected_run_id=None,
                                         expected_unit=None):
    """Validate local or remote admission evidence against the frozen plan."""
    expected_run_id = str(expected_run_id or ORIGINAL_CURRENT_SOURCE_RUN_ID)
    expected_unit = str(expected_unit or ORIGINAL_CURRENT_SOURCE_UNIT)
    if not isinstance(receipt, dict) or not isinstance(plan, dict):
        return False
    if not plan_digest or receipt.get('plan_sha256') != plan_digest:
        return False
    receipt_run_id = receipt.get('run_id')
    if receipt_run_id is not None and receipt_run_id != expected_run_id:
        return False
    if manifest_digest is not None and receipt.get('manifest_sha256') is not None:
        if receipt.get('manifest_sha256') != manifest_digest:
            return False
    if kind == 'local_queue':
        return (
            receipt.get('unit') == expected_unit
            and receipt.get('state') in {
                'queued_local_gate', 'queued_schedule_revision', 'running',
                'complete', 'failed',
            }
        )
    if receipt.get('schema') != 'arc2-pre-inference-schedule-revision-dispatch-v1':
        return False
    try:
        if int(receipt.get('pid')) <= 0:
            return False
    except (TypeError, ValueError):
        return False
    expected_bundle = plan.get('remote_bundle') or plan.get('bundle')
    observed_bundle = receipt.get('bundle') or receipt.get('remote_bundle')
    if expected_bundle and observed_bundle != expected_bundle:
        return False
    expected_output = plan.get('remote_output') or plan.get('output')
    observed_output = receipt.get('output') or receipt.get('remote_output')
    if expected_output and observed_output != expected_output:
        return False
    return receipt.get('state') in {
        'runner_dispatched',
        'runner_dispatched_not_model_ready',
        'runner_dispatched_waiting_for_early_terminal',
        'runner_dispatched_waiting_for_early_predecessor',
        'remote_runner_dispatched',
        'remote_runner_dispatched_waiting_for_early_predecessor',
        'running', 'complete', 'failed',
    }


def _original_current_source_remote_process_evidence(receipt):
    """Represent a remote dispatch without a misleading local ``/proc`` check."""
    raw_pid = receipt.get('pid') if isinstance(receipt, dict) else None
    try:
        pid = int(raw_pid)
    except (TypeError, ValueError):
        pid = None
    return {
        'status': 'remote_dispatched',
        'pid': pid,
        'evidence': 'remote_dispatch_receipt',
        'stale': False,
        'remote_state': receipt.get('state') if isinstance(receipt, dict) else None,
        'host_process_check': 'not_applicable',
    }


def _original_current_source_live_score(
    control, archive, plan, lifecycle_status, *, challenge_path=None,
    expected_run_id=None,
):
    """Project the original arm's identity-bound host-side live score.

    A live score checkpoint can arrive before the remote lifecycle markers.
    Keep score progress separate from lifecycle state so a checkpoint never
    promotes a queued/running run to complete.
    """
    control = Path(control)
    archive = Path(archive)
    expected_run_id = str(expected_run_id or ORIGINAL_CURRENT_SOURCE_RUN_ID)
    expected_task_ids = [str(task_id) for task_id in (plan.get('task_ids') or [])]
    try:
        expected_tasks = int(plan.get('task_count') or len(expected_task_ids) or 15)
    except (TypeError, ValueError):
        expected_tasks = len(expected_task_ids) or 15

    # Query counts belong to the visible challenge panel, not to the score
    # writer.  The latter only emits rows after a task completes, which used
    # to leave every current-run row with a blank query count.  Prefer the
    # challenge file next to the identity-bound plan (the frozen prompt-only
    # bundle), then the explicitly bound control paths.  Never read a
    # solutions file here.
    challenge_candidates = []
    if challenge_path is not None:
        challenge_candidates.append(Path(challenge_path))
    challenge_candidates.extend((
        control / 'bundle/challenges.json',
        control / 'challenges.json',
    ))
    visible_challenges = {}
    for candidate in challenge_candidates:
        value = read(candidate)
        if isinstance(value, dict) and value:
            visible_challenges = value
            break

    def visible_query_count(task_id):
        task = visible_challenges.get(task_id)
        if not isinstance(task, dict) or not isinstance(task.get('test'), list):
            return None
        return len(task['test'])

    score_path = None
    score = None
    for candidate in (
        control / 'live_score' / 'LIVE_SCORE.json',
        archive / 'live_score' / 'LIVE_SCORE.json',
    ):
        value = read(candidate)
        if isinstance(value, dict):
            score_path = candidate
            score = value
            break

    def unavailable(reason=None):
        result = {
            'available': False,
            'binding_valid': False,
            'path': str(score_path) if score_path is not None else None,
            'score': None,
            'arm': None,
            'task_ids': expected_task_ids,
            'task_rows': [],
            'rows': [],
            'official_top1_points': None,
            'official_top2_points': None,
            'official_top1_rate': None,
            'official_top2_rate': None,
            'completed_tasks': None,
            'completed_queries': None,
            'score_status': 'unavailable',
            'clock': _matched_pair_arm_clock({}),
            'tokens': _matched_pair_arm_tokens({}),
            'server_metrics': _matched_pair_arm_vllm_metrics(
                {}, run_id=expected_run_id,
                arm_name='original', plan=plan,
            ),
            'server_metrics_last_observed': _matched_pair_arm_last_observed_vllm_metrics(
                {}, run_id=expected_run_id,
                arm_name='original', plan=plan,
            ),
        }
        if reason:
            result['binding_reason'] = reason
        return result

    if not isinstance(score, dict):
        return unavailable()
    schema_valid = score.get('schema') == 'opencode-eval15-live-host-score-v1'
    score_run_id = score.get('run_id')
    run_id_valid = score_run_id in (None, expected_run_id)
    remote_root = str(score.get('remote_run_root') or '').rstrip('/')
    remote_root_valid = (not remote_root
                         or remote_root.rsplit('/', 1)[-1] == expected_run_id)
    score_panel_ids = score.get('panel_ids')
    panel_valid = (
        isinstance(score_panel_ids, list)
        and [str(task_id) for task_id in score_panel_ids] == expected_task_ids
        and bool(expected_task_ids)
    )
    single_arm_valid = score.get('public_eval_single_arm') is True
    labels_safe = score.get('query_outputs_and_labels_absent_from_remote') is not False
    score_arms = score.get('arms') if isinstance(score.get('arms'), dict) else {}
    score_arm = score_arms.get('original')
    arm_valid = isinstance(score_arm, dict)
    if arm_valid and score_arm.get('arm') not in (None, 'original'):
        arm_valid = False
    try:
        score_task_count = (int(score_arm.get('panel_task_count') or expected_tasks)
                            if arm_valid else -1)
    except (TypeError, ValueError):
        score_task_count = -1
    binding_valid = bool(
        schema_valid and run_id_valid and remote_root_valid and panel_valid
        and single_arm_valid and labels_safe and arm_valid
        and score_task_count == expected_tasks
    )
    if not binding_valid:
        return unavailable('schema_or_run_panel_arm_binding_mismatch')

    raw_rows = score_arm.get('task_rows')
    raw_rows = raw_rows if isinstance(raw_rows, list) else []
    by_task = {
        str(row.get('task_id')): row for row in raw_rows
        if isinstance(row, dict) and row.get('task_id') is not None
    }
    rows = []
    for task_id in expected_task_ids:
        row = by_task.get(task_id, {})
        ready = row.get('ready') is True
        row_status = 'complete' if ready else (
            lifecycle_status if lifecycle_status != 'complete' else 'terminal_incomplete'
        )
        projected = {
            'task_id': task_id,
            'arm': 'original',
            'policy': 'original',
            'status': row_status,
            'ready': ready,
            # The score writer emits zero placeholders before a task is ready;
            # keep per-task score cells blank until the full query set exists.
            'top1_points': row.get('top1_points') if ready else None,
            'top2_points': row.get('top2_points') if ready else None,
            'query_count': visible_query_count(task_id),
        }
        if ready:
            for key in ('seconds', 'seconds_basis', 'tokens', 'tokens_available',
                        'token_usage_incomplete', 'training_ok', 'source_written'):
                if key in row:
                    projected[key] = row.get(key)
        rows.append(projected)

    completed_raw = score_arm.get('complete_tasks')
    if completed_raw is None:
        completed_raw = score_arm.get('completed_tasks')
    try:
        completed_tasks = int(completed_raw) if completed_raw is not None else sum(
            1 for row in raw_rows if isinstance(row, dict) and row.get('ready') is True
        )
    except (TypeError, ValueError):
        completed_tasks = sum(1 for row in raw_rows
                             if isinstance(row, dict) and row.get('ready') is True)
    available_queries = score_arm.get('available_query_rows')
    try:
        completed_queries = int(available_queries) if available_queries is not None else None
    except (TypeError, ValueError):
        completed_queries = None
    clock = _matched_pair_arm_clock(score_arm)
    if clock.get('startup_inclusive_elapsed_seconds') is None:
        checkpoint_elapsed = score_arm.get('checkpoint_startup_inclusive_seconds')
        if checkpoint_elapsed is not None:
            clock['startup_inclusive_elapsed_seconds'] = checkpoint_elapsed
    tokens = _matched_pair_arm_tokens(score_arm)
    top1 = _matched_pair_arm_score(score_arm, 'top1')
    top2 = _matched_pair_arm_score(score_arm, 'top2')
    all_frozen = bool(score.get('all_arms_frozen'))
    score_status = ('final' if all_frozen and top2 is not None else
                    'interim' if top2 is not None else 'unavailable')
    server_metrics = _matched_pair_arm_vllm_metrics(
        score_arm, run_id=expected_run_id,
        arm_name='original', plan=plan,
    )
    last_observed_metrics = _matched_pair_arm_last_observed_vllm_metrics(
        score_arm, run_id=expected_run_id,
        arm_name='original', plan=plan,
    )
    arm = {
        'name': 'original',
        'arm': 'original',
        'label': 'Original OpenCode',
        'policy': 'original',
        'status': lifecycle_status,
        'completed_tasks': completed_tasks,
        'task_count': expected_tasks,
        'available_query_rows': completed_queries,
        'official_top1_points': top1,
        'official_top2_points': top2,
        'official_top1_rate': score_arm.get('official_top1_rate'),
        'official_top2_rate': score_arm.get('official_top2_rate'),
        'score_status': score_status,
        'submission_snapshot': score_arm.get('submission_snapshot'),
        'checkpoint_unix': score_arm.get('checkpoint_unix'),
        'checkpoint_sequence': score_arm.get('checkpoint_sequence'),
        'submission_sha256': score_arm.get('submission_sha256'),
        'clock': clock,
        'tokens': tokens,
        'server_metrics': server_metrics,
        'server_metrics_last_observed': last_observed_metrics,
        'rows': rows,
    }
    return {
        'available': True,
        'binding_valid': True,
        'path': str(score_path),
        'score': score,
        'arm': arm,
        'task_ids': expected_task_ids,
        'task_rows': raw_rows,
        'rows': rows,
        'official_top1_points': top1,
        'official_top2_points': top2,
        'official_top1_rate': score_arm.get('official_top1_rate'),
        'official_top2_rate': score_arm.get('official_top2_rate'),
        'completed_tasks': completed_tasks,
        'completed_queries': completed_queries,
        'score_status': score_status,
        'clock': clock,
        'tokens': tokens,
        'server_metrics': server_metrics,
        'server_metrics_last_observed': last_observed_metrics,
        'generated_utc': score.get('generated_utc'),
        'checkpoint_unix': score_arm.get('checkpoint_unix'),
        'checkpoint_sequence': score_arm.get('checkpoint_sequence'),
        'all_arms_frozen': all_frozen,
        'run_terminal': bool(score.get('run_terminal')),
        'score_is_diagnostic_until_frozen': bool(
            score.get('score_is_diagnostic_until_frozen', not all_frozen)
        ),
    }


def _original_current_source_revision_binding():
    """Return the verified pre-inference revision, if one is prepared.

    Tests and historical callers monkeypatch the original preparation path;
    that must continue to select the old fixture directly.  In production,
    the revision receipt is an explicit opt-in and its plan/manifest identity
    is checked before it can replace the prepared card.
    """
    if Path(ORIGINAL_CURRENT_SOURCE_PREPARATION) != Path(
            ORIGINAL_CURRENT_SOURCE_DEFAULT_PREPARATION):
        return None
    root = Path(ORIGINAL_CURRENT_SOURCE_REVISION_ROOT)
    receipt_path = root / 'SCHEDULING_REVISION_RECEIPT.json'
    plan_path = root / 'bundle/PLAN.json'
    manifest_path = root / 'bundle/SHA256SUMS'
    receipt = read(receipt_path)
    if not isinstance(receipt, dict) or not plan_path.is_file() or not manifest_path.is_file():
        return None
    plan = read(plan_path)
    if not isinstance(plan, dict):
        return None
    try:
        plan_digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
        manifest_digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    except OSError:
        return None
    receipt_remote_bundle = (
        receipt.get('new_remote_bundle')
        or receipt.get('remote_bundle')
        or (plan.get('scheduling_revision') or {}).get('new_remote_bundle')
    )
    receipt_predecessor = receipt.get('new_predecessor') or receipt.get('predecessor')
    if (
        receipt.get('schema') != 'arc2-pre-inference-schedule-revision-v1'
        or receipt.get('run_id') != ORIGINAL_CURRENT_SOURCE_RUN_ID
        or receipt.get('revision_plan_sha256') != plan_digest
        or receipt.get('revision_manifest_sha256') != manifest_digest
        or plan.get('run_id') != ORIGINAL_CURRENT_SOURCE_RUN_ID
        or plan.get('scheduling_revision', {}).get('pre_inference_only') is not True
        or plan.get('predecessor') != receipt_predecessor
        or plan.get('remote_bundle') != receipt_remote_bundle
    ):
        return None
    return {
        'root': root,
        'receipt_path': receipt_path,
        'receipt': receipt,
        'plan_path': plan_path,
        'manifest_path': manifest_path,
        'plan': plan,
        'plan_sha256': plan_digest,
        'manifest_sha256': manifest_digest,
        'remote_bundle': receipt_remote_bundle,
        'predecessor': receipt_predecessor,
    }


def _original_variant_snapshot(run_id, control, archive, route, label, seed):
    """Expose only an explicitly dispatched, identity-bound variant."""
    control, archive = Path(control), Path(archive)
    bundle = control / 'bundle'
    plan = read(bundle / 'PLAN.json') or {}
    receipt = read(archive / 'REMOTE_DISPATCH.json') or {}
    try:
        bound = (
            plan.get('run_id') == receipt.get('run_id') == run_id
            and receipt.get('plan_sha256') == hashlib.sha256((bundle / 'PLAN.json').read_bytes()).hexdigest()
            and receipt.get('manifest_sha256') == hashlib.sha256((bundle / 'SHA256SUMS').read_bytes()).hexdigest()
            and plan.get('challenge_sha256') == hashlib.sha256((bundle / 'challenges.json').read_bytes()).hexdigest()
            and receipt.get('output') == plan.get('remote_output')
            and receipt.get('bundle') == plan.get('remote_bundle')
            and plan.get('seed') == seed
            and plan.get('query_solutions_deployed') is False
            and plan.get('query_outputs_on_remote') is False
        )
    except OSError:
        bound = False
    if not bound:
        return None
    live = _original_current_source_live_score(
        control, archive, plan,
        str((read(control / 'live_score/LIVE_SCORE.json') or {}).get('status') or 'queued'),
        challenge_path=bundle / 'challenges.json', expected_run_id=run_id,
    )
    if not live.get('binding_valid'):
        return {'run_id': run_id, 'run': route, 'label': label, 'status': 'queued',
                'expected_tasks': plan.get('task_count'), 'concurrency': plan.get('concurrency'),
                'model': plan.get('model'), 'predecessor': plan.get('predecessor'),
                'queue_receipt_valid': True, 'observed_unix': receipt.get('observed_unix')}

    score = live.get('score') or {}
    status = str(score.get('status') or 'unavailable')
    terminal = bool(live.get('run_terminal'))
    if terminal:
        status = 'complete' if live.get('completed_tasks') == plan.get('task_count') else 'terminal_incomplete'
    budget = read(archive / 'EXTERNAL_BUDGET_RESULT.json') or {}
    if budget.get('run_id') == run_id and budget.get('status') == 'budget_censored':
        status = 'budget_censored'
        terminal = True
        for row in live.get('rows') or []:
            if row.get('status') != 'complete':
                row['status'] = 'budget_censored'
    tokens = live.get('tokens') or {}
    return {
        'schema_version': 'opencode-original-current-source-dashboard-v1',
        'run': route, 'run_id': run_id,
        'label': label,
        'title': 'PUBLIC EVALUATION · '+label,
        'status': status, 'lifecycle': 'terminal' if terminal else status,
        'run_terminal': terminal, 'queue_receipt_valid': True,
        'score_available': live.get('available'), 'score_binding_valid': True,
        'model': plan.get('model'), 'concurrency': plan.get('concurrency'),
        'seed': plan.get('seed'), 'expected_tasks': plan.get('task_count'),
        'expected_queries': plan.get('query_count'),
        'panel_task_count': plan.get('task_count'), 'panel_ids': plan.get('task_ids'),
        'rows': live.get('rows') or [], 'arms': [live.get('arm')],
        'completed_tasks': live.get('completed_tasks'),
        'completed_queries': live.get('completed_queries'),
        'official_top1_points': live.get('official_top1_points'),
        'official_top2_points': live.get('official_top2_points'),
        'completed_official_top1_points': live.get('official_top1_points'),
        'completed_official_top2_points': live.get('official_top2_points'),
        'score_status': live.get('score_status'),
        'tokens': tokens, 'total_tokens': tokens.get('total'),
        'wall_seconds_startup_inclusive': live.get('clock', {}).get('startup_inclusive_elapsed_seconds'),
        'wall_time_basis': 'startup-inclusive arm checkpoint',
        'generated_utc': live.get('generated_utc'),
        'server_metrics': live.get('server_metrics'),
        'server_metrics_last_observed': live.get('server_metrics_last_observed'),
        'source': {'plan_path': str(bundle / 'PLAN.json'),
                   'score_path': live.get('path'), 'seed': plan.get('seed'),
                   'remote_output': plan.get('remote_output')},
    }

def original_seed09_snapshot():
    return _original_variant_snapshot(
        ORIGINAL_CURRENT_SOURCE_SEED09_RUN_ID, ORIGINAL_CURRENT_SOURCE_SEED09_CONTROL,
        ORIGINAL_CURRENT_SOURCE_SEED09_ARCHIVE, 'originalseed09',
        'Original OpenCode · random15 · seed09 repeat', 20260909)


def early_rescue2_snapshot():
    return _original_variant_snapshot(
        EARLY_RESCUE2_RUN_ID, EARLY_RESCUE2_CONTROL, EARLY_RESCUE2_ARCHIVE,
        'earlyrescue2', 'Original OpenCode · earlier rescue after 2 steps · random15', 20260910)


def original_full120_snapshot():
    """Project the live GH200 original full-120 run from explicit host paths."""
    run_id = ORIGINAL_FULL120_RUN_ID
    control = Path(ORIGINAL_FULL120_CONTROL)
    archive = Path(ORIGINAL_FULL120_ARCHIVE)
    plan_path = next(
        (path for path in (
            control / 'PLAN.json',
            archive / 'bundle/PLAN.json',
            ORIGINAL_FULL120_PREPARED / 'bundle/PLAN.json',
        ) if path.is_file()),
        control / 'PLAN.json',
    )
    plan = read(plan_path) or {}
    challenge_path = next(
        (path for path in (
            control / 'challenges.json',
            archive / 'bundle/challenges.json',
            ORIGINAL_FULL120_PREPARED / 'bundle/challenges.json',
        ) if path.is_file()),
        control / 'challenges.json',
    )
    try:
        challenge_digest = hashlib.sha256(challenge_path.read_bytes()).hexdigest()
    except OSError:
        challenge_digest = None
    bound = bool(
        plan.get('run_id') == run_id
        and plan.get('public_eval_comparison') is True
        and plan.get('public_eval_single_arm') is True
        and plan.get('query_solutions_deployed') is False
        and plan.get('query_outputs_on_remote') is False
        and plan.get('task_count') == 120
        and isinstance(plan.get('task_ids'), list)
        and len(plan.get('task_ids') or []) == 120
        and plan.get('challenge_sha256') == challenge_digest
        and ((plan.get('arms') or [{}])[0] or {}).get('policy') == 'original'
    )
    if not bound:
        return None
    terminal = (archive / 'TERMINAL').is_file() or (control / 'TERMINAL').is_file()
    lifecycle = 'complete' if terminal else 'running'
    live = _original_current_source_live_score(
        control, archive, plan, lifecycle,
        challenge_path=challenge_path, expected_run_id=run_id,
    )
    if not live.get('binding_valid'):
        return {
            'schema_version': 'opencode-original-current-source-dashboard-v1',
            'run': 'originalfull120',
            'run_id': run_id,
            'label': ORIGINAL_FULL120_LABEL,
            'title': 'PUBLIC EVALUATION · ' + ORIGINAL_FULL120_LABEL,
            'status': 'queued' if not terminal else 'unavailable',
            'lifecycle': 'queued' if not terminal else 'unavailable',
            'expected_tasks': plan.get('task_count'),
            'expected_queries': plan.get('query_count'),
            'concurrency': plan.get('concurrency'),
            'model': plan.get('model'),
            'queue_receipt_valid': True,
            'score_available': False,
            'score_binding_valid': False,
        }
    score = live.get('score') or {}
    status = str(score.get('status') or lifecycle)
    if terminal:
        status = (
            'complete'
            if live.get('completed_tasks') == plan.get('task_count')
            else 'terminal_incomplete'
        )
    tokens = live.get('tokens') or {}
    return {
        'schema_version': 'opencode-original-current-source-dashboard-v1',
        'run': 'originalfull120',
        'run_id': run_id,
        'label': ORIGINAL_FULL120_LABEL,
        'title': 'PUBLIC EVALUATION · ' + ORIGINAL_FULL120_LABEL,
        'status': status,
        'lifecycle': 'terminal' if terminal else status,
        'run_terminal': terminal,
        'queue_receipt_valid': True,
        'score_available': live.get('available'),
        'score_binding_valid': True,
        'model': plan.get('model'),
        'concurrency': plan.get('concurrency'),
        'seed': plan.get('seed'),
        'expected_tasks': plan.get('task_count'),
        'expected_queries': plan.get('query_count'),
        'panel_task_count': plan.get('task_count'),
        'panel_ids': plan.get('task_ids'),
        'rows': live.get('rows') or [],
        'arms': [live.get('arm')],
        'completed_tasks': live.get('completed_tasks'),
        'completed_queries': live.get('completed_queries'),
        'official_top1_points': live.get('official_top1_points'),
        'official_top2_points': live.get('official_top2_points'),
        'completed_official_top1_points': live.get('official_top1_points'),
        'completed_official_top2_points': live.get('official_top2_points'),
        'score_status': live.get('score_status'),
        'tokens': tokens,
        'total_tokens': tokens.get('total'),
        'wall_seconds_startup_inclusive': (
            (live.get('clock') or {}).get('startup_inclusive_elapsed_seconds')
        ),
        'wall_time_basis': 'startup-inclusive arm checkpoint',
        'generated_utc': live.get('generated_utc'),
        'server_metrics': live.get('server_metrics'),
        'server_metrics_last_observed': live.get('server_metrics_last_observed'),
        'source': {
            'plan_path': str(plan_path),
            'score_path': live.get('path'),
            'control_root': str(control),
            'archive_root': str(archive),
            'seed': plan.get('seed'),
            'remote_output': plan.get('remote_output'),
            'stage_timeout_seconds': plan.get('original_stage_timeout_seconds', 1200),
        },
        'provenance': (
            'PUBLIC EVALUATION full120. Original OpenCode policy, 1826-second '
            'stage timeout plus 261-second no-write rescue (L4 70+10 / 2.3), '
            'concurrency 15. Query labels remain host-side.'
        ),
    }


def original_active_snapshot():
    live_full120 = original_full120_snapshot()
    if live_full120 and live_full120.get('status') not in ('queued', 'unavailable'):
        return live_full120
    treatment = early_rescue2_snapshot()
    repeat = original_seed09_snapshot()
    if treatment and treatment.get('status') not in ('queued', 'unavailable'):
        return treatment
    result = dict(repeat or original_current_source_snapshot())
    result['queued_experiments'] = [treatment] if treatment and treatment.get('status') == 'queued' else []
    return result



def original_current_source_snapshot():
    """Project the fresh original current-source control lifecycle.

    This is a scoreless pre-inference queue card.  It is intentionally kept
    separate from the historical matched-public score adapters: the plan
    disclaims a historical match and the local gate has not started a remote
    model.  Once runtime markers appear, the same projection can expose
    running/terminal state without inventing intermediate task progress.
    """
    revision_binding = _original_current_source_revision_binding()
    preparation = (revision_binding['root'] if revision_binding is not None
                   else Path(ORIGINAL_CURRENT_SOURCE_PREPARATION))
    control = Path(ORIGINAL_CURRENT_SOURCE_CONTROL)
    archive = Path(ORIGINAL_CURRENT_SOURCE_ARCHIVE)
    plan_candidates = (
        preparation / 'bundle/PLAN.json',
        control / 'bundle/PLAN.json',
        control / 'PLAN.json',
    )
    plan_path = (revision_binding['plan_path'] if revision_binding is not None
                 else next((path for path in plan_candidates if path.is_file()), plan_candidates[0]))
    gate_path = preparation / 'GATE_STATUS.json'
    gate = read(gate_path)
    plan = read(plan_path)
    try:
        plan_digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    except OSError:
        plan_digest = None
    manifest_path = preparation / 'bundle/SHA256SUMS'
    try:
        manifest_digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    except OSError:
        manifest_digest = None
    queue_path, queue_receipt, queue_receipt_kind = _original_current_source_queue_receipt(
        preparation, plan if isinstance(plan, dict) else {}, plan_digest,
        manifest_digest,
    )
    local_queue = queue_receipt if queue_receipt_kind == 'local_queue' else {}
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
        'score_binding_valid': False,
        'score_receipt_path': None,
        'status': 'unavailable',
        'lifecycle': 'unavailable',
        'state': {'name': 'unavailable', 'active': False, 'final': False},
        'official_top1_points': None,
        'official_top2_points': None,
        'official_top1_rate': None,
        'official_top2_rate': None,
        'completed_tasks': None,
        'completed_queries': None,
        'score_status': 'unavailable',
        'panel_ids': [],
        'arms': [],
        'rows': [],
        'tokens': _matched_pair_arm_tokens({}),
        'total_tokens': None,
        'tokens_per_completed_task': None,
        'wall_seconds_startup_inclusive': None,
        'wall_time_basis': 'startup-inclusive arm clock; unavailable until a score checkpoint is observed',
        'predecessor': None,
        'process_evidence': {'status': 'unknown', 'pid': None, 'evidence': 'receipt_unavailable', 'stale': False},
        'source': {
            'control_root': str(control),
            'preparation_root': str(preparation),
            'archive_root': str(archive),
            'plan_path': str(plan_path),
            'queue_receipt_path': str(queue_path),
            'queue_receipt_kind': queue_receipt_kind,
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
    plan_arm = ((plan.get('arms') or [{}])[0]
                if isinstance(plan.get('arms'), list) and plan.get('arms') else {})
    source = {**base['source'],
              'plan_sha256': plan_digest,
              'manifest_sha256': manifest_digest,
              'challenge_sha256': plan.get('challenge_sha256'),
              'source_manifest_sha256': plan.get('source_manifest_sha256'),
              'panel_manifest_sha256': plan.get('panel_manifest_sha256'),
              'model': plan.get('model'), 'model_id': plan.get('model_id'),
              'panel': plan.get('panel'), 'seed': plan.get('seed'),
              'concurrency': plan.get('concurrency'),
              'stage_timeout_seconds': plan.get('original_stage_timeout_seconds', 1200),
              'run_deadline': plan.get('run_deadline'),
              'policy': plan_arm.get('policy'), 'vision': plan_arm.get('vision'),
              'revision_id': (revision_binding['receipt'].get('revision_id')
                              if revision_binding is not None else
                              (plan.get('scheduling_revision') or {}).get('revision_id')),
              'revision_root': str(preparation) if revision_binding is not None else None,
              'remote_bundle': plan.get('remote_bundle'),
              'remote_output': plan.get('remote_output') or plan.get('output'),
              'task_ids': [str(task_id) for task_id in (plan.get('task_ids') or [])],
              'predecessor_success_marker': plan.get('predecessor_success_marker'),
              'predecessor_failure_policy': plan.get('predecessor_failure_policy')}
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
        'queue_status': queue_receipt if isinstance(queue_receipt, dict) else None,
        'queue_receipt': queue_receipt if isinstance(queue_receipt, dict) else None,
        'queue_receipt_kind': queue_receipt_kind,
        'remote_bundle': plan.get('remote_bundle'),
        'remote_output': plan.get('remote_output') or plan.get('output'),
        'gate_status': gate if isinstance(gate, dict) else None,
        'scheduling_revision': (
            revision_binding['receipt'] if revision_binding is not None else None
        ),
        'scheduling_revision_dispatch': (
            queue_receipt if queue_receipt_kind in {'revision_dispatch', 'remote_dispatch'}
            else None
        ),
        'queue_receipt_present': isinstance(queue_receipt, dict),
        'process_evidence': (
            _original_current_source_remote_process_evidence(queue_receipt)
            if queue_receipt_kind != 'local_queue' and isinstance(queue_receipt, dict)
            else _receipt_process_evidence(
                local_queue or {}, 'dispatch_original_after_shadow_20260909.py',
            )
        ),
        'observed_unix': (queue_receipt.get('observed_unix') if isinstance(queue_receipt, dict)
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
    queue_valid = _original_current_source_queue_valid(
        queue_receipt, kind=queue_receipt_kind, plan=plan,
        plan_digest=plan_digest, manifest_digest=manifest_digest,
    )
    result['plan_valid'] = plan_valid
    result['queue_receipt_valid'] = queue_valid
    result['queue_receipt_reason'] = (
        'valid' if queue_valid else 'missing_or_binding_mismatch' if isinstance(queue_receipt, dict)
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
            'reason': 'no_matching_queue_receipt',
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
        'queue_state': (queue_receipt or {}).get('state'),
        'gate_state': gate_state or None,
        'remote_model_started': (queue_receipt or {}).get('remote_model_started'),
        'lifecycle_marker': ('FAILED' if failed else 'COMPLETED' if completed else
                             'TERMINAL' if terminal else 'STARTED' if started else None),
    })
    live_score = _original_current_source_live_score(
        control, archive, plan, status,
        challenge_path=plan_path.parent / 'challenges.json',
    )
    result.update({
        'score_available': bool(live_score.get('available')),
        'score_binding_valid': bool(live_score.get('binding_valid')),
        'score_receipt_path': live_score.get('path'),
        'panel_ids': live_score.get('task_ids') or [
            str(task_id) for task_id in (plan.get('task_ids') or [])
        ],
        'score_binding_reason': live_score.get('binding_reason'),
    })
    if live_score.get('available'):
        score_tokens = live_score['tokens']
        completed_score_tasks = live_score.get('completed_tasks')
        result.update({
            # These are host-side official-equivalent checkpoints.  A value
            # of zero is still a real observed score and must not be treated
            # as unavailable merely because no task has completed yet.
            'official_top1_points': live_score.get('official_top1_points'),
            'official_top2_points': live_score.get('official_top2_points'),
            'official_top1_rate': live_score.get('official_top1_rate'),
            'official_top2_rate': live_score.get('official_top2_rate'),
            'completed_official_top1_points': live_score.get('official_top1_points'),
            'completed_official_top2_points': live_score.get('official_top2_points'),
            'completed_tasks': completed_score_tasks,
            'complete': completed_score_tasks,
            'completed_queries': live_score.get('completed_queries'),
            'score_status': live_score.get('score_status'),
            'score_is_diagnostic_until_frozen': live_score.get(
                'score_is_diagnostic_until_frozen', True,
            ),
            'score_run_terminal_observed': bool(live_score.get('run_terminal')),
            'generated_utc': live_score.get('generated_utc'),
            'checkpoint_unix': live_score.get('checkpoint_unix'),
            'checkpoint_sequence': live_score.get('checkpoint_sequence'),
            'panel_task_count': len(live_score.get('task_ids') or []),
            'tokens': score_tokens,
            'total_tokens': score_tokens.get('total'),
            'tokens_per_completed_task': (
                score_tokens.get('total') / completed_score_tasks
                if score_tokens.get('available') is True
                and completed_score_tasks and score_tokens.get('total') is not None
                else None
            ),
            'wall_seconds_startup_inclusive': live_score['clock'].get(
                'startup_inclusive_elapsed_seconds',
            ),
            'wall_time_basis': (
                'startup-inclusive arm checkpoint; score is interim until frozen'
                if live_score.get('score_status') != 'final'
                else 'startup-inclusive arm checkpoint'
            ),
            'arms': [live_score['arm']],
            'rows': live_score.get('rows') or [],
            'server_metrics': live_score.get('server_metrics'),
            'server_metrics_last_observed': live_score.get('server_metrics_last_observed'),
        })
        result['source'].update({
            'score_path': live_score.get('path'),
            'score_schema': (live_score.get('score') or {}).get('schema'),
            'score_run_id': (live_score.get('score') or {}).get('run_id'),
            'score_panel_ids': live_score.get('task_ids'),
            'score_status': live_score.get('score_status'),
            'score_is_diagnostic_until_frozen': live_score.get(
                'score_is_diagnostic_until_frozen', True,
            ),
            'query_outputs_and_labels_absent_from_remote': (
                (live_score.get('score') or {}).get(
                    'query_outputs_and_labels_absent_from_remote',
                )
            ),
        })
    if (status == 'queued' and queue_receipt_kind == 'local_queue'
            and result['process_evidence'].get('stale')):
        result['warning'] = 'Local queue receipt is present but its recorded controller PID is stale or mismatched.'
    return result


SCORE_TIMELINES_SCHEMA = 'opencode-score-timelines-v1'
SCORE_TIMELINE_TASK_COUNT = 15
SCORE_TIMELINE_QUERY_COUNT = 23


def _score_timeline_number(value):
    """Return a finite numeric value, preserving zero as an observation."""
    if isinstance(value, bool) or value is None or value == '':
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _score_timeline_panel_binding():
    """Read the fixed random15 panel identity from explicit plan paths.

    Timeline data is label-safe: this reads task IDs and counts from frozen
    challenge plans only.  It never opens a solutions file or discovers runs
    by scanning an archive.
    """
    candidates = (
        ORIGINAL_CURRENT_SOURCE_CONTROL / 'bundle/PLAN.json',
        ORIGINAL_CURRENT_SOURCE_SEED09_CONTROL / 'bundle/PLAN.json',
        ORIGINAL_CURRENT_SOURCE_REVISION_ROOT / 'bundle/PLAN.json',
        RLM_EARLY_HYPOTHESIS_TREATMENT / 'bundle/PLAN.json',
        RLM_NATIVE_COMPACTION_TREATMENT / 'bundle/PLAN.json',
    )
    for path in candidates:
        plan = read(path)
        if not isinstance(plan, dict):
            continue
        raw_ids = plan.get('task_ids')
        if not isinstance(raw_ids, list):
            continue
        task_ids = [str(value) for value in raw_ids]
        if len(task_ids) != SCORE_TIMELINE_TASK_COUNT or len(set(task_ids)) != len(task_ids):
            continue
        query_count = plan.get('query_count')
        if not isinstance(query_count, int) or isinstance(query_count, bool):
            query_count = SCORE_TIMELINE_QUERY_COUNT
        return tuple(task_ids), query_count
    return (), SCORE_TIMELINE_QUERY_COUNT


def _score_timeline_panel_ids_valid(ids, expected_ids):
    """Check an observed panel list without requiring it to be present."""
    if not isinstance(ids, list):
        return True
    actual = [str(value) for value in ids]
    if len(actual) != SCORE_TIMELINE_TASK_COUNT or len(set(actual)) != len(actual):
        return False
    return not expected_ids or actual == list(expected_ids)


def _score_timeline_identity_valid(live, expected_run_id, expected_ids):
    """Accept only a public, label-safe host-score document."""
    if not isinstance(live, dict):
        return False
    if live.get('schema') != 'opencode-eval15-live-host-score-v1':
        return False
    observed_run_id = live.get('run_id')
    if observed_run_id not in (None, expected_run_id):
        return False
    if live.get('public_eval_single_arm') is not True:
        return False
    if live.get('query_outputs_and_labels_absent_from_remote') is not True:
        return False
    return _score_timeline_panel_ids_valid(live.get('panel_ids'), expected_ids)


def _score_timeline_value(mapping, keys, denominator):
    """Pick an explicit full-panel point from a host-score row."""
    if not isinstance(mapping, dict):
        return None
    for key in keys:
        value = _score_timeline_number(mapping.get(key))
        if value is None:
            continue
        # ``official_equivalent_topN`` is a rate in the early-capture curve;
        # all keys ending in ``_points`` already carry task-macro points.
        if key in {'official_equivalent_top1', 'official_equivalent_top2'}:
            if 0 <= value <= 1:
                value *= denominator
            else:
                continue
        if 0 <= value <= denominator:
            return value
    return None


def _score_timeline_point_seconds(mapping):
    if not isinstance(mapping, dict):
        return None
    clock = mapping.get('clock') if isinstance(mapping.get('clock'), dict) else {}
    for key in (
        'checkpoint_startup_inclusive_seconds',
        'arm_charged_elapsed_seconds',
        'startup_inclusive_stage_wall_seconds',
        'startup_inclusive_seconds',
        'startup_inclusive_elapsed_seconds',
        'elapsed_seconds',
        'seconds',
    ):
        value = _score_timeline_number(mapping.get(key))
        if value is not None and value >= 0:
            return value
    for key in ('startup_inclusive_elapsed_seconds', 'startup_inclusive_seconds'):
        value = _score_timeline_number(clock.get(key))
        if value is not None and value >= 0:
            return value
    return None


def _score_timeline_completed_tasks(mapping):
    if not isinstance(mapping, dict):
        return None
    for key in ('complete_tasks', 'completed_tasks', 'recorded_tasks',
                'observed_records_tasks'):
        value = _score_timeline_number(mapping.get(key))
        if value is not None and value >= 0 and value.is_integer():
            return int(value)
    return None


def _score_timeline_points(rows, *, denominator=SCORE_TIMELINE_TASK_COUNT):
    """Normalize score checkpoints and retain explicit zeros/missing counts.

    A point is admitted only when both top-1 and top-2 full-panel scores and a
    startup-inclusive clock are present.  Task counts remain ``None`` when a
    source did not publish them; they are never inferred from query counts.
    """
    points = []
    if not isinstance(rows, list):
        return points
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        seconds = _score_timeline_point_seconds(row)
        top1 = _score_timeline_value(
            row, ('top1_points', 'official_top1_points',
                  'full_denominator_top1_points', 'official_equivalent_top1_points',
                  'official_equivalent_top1'), denominator,
        )
        top2 = _score_timeline_value(
            row, ('top2_points', 'official_top2_points',
                  'full_denominator_top2_points', 'official_equivalent_top2_points',
                  'official_equivalent_top2'), denominator,
        )
        if seconds is None or top1 is None or top2 is None:
            continue
        sequence = _score_timeline_number(row.get('checkpoint_sequence'))
        points.append({
            'seconds': seconds,
            'top1_points': top1,
            'top2_points': top2,
            'completed_tasks': _score_timeline_completed_tasks(row),
            'checkpoint_sequence': int(sequence) if sequence is not None and sequence.is_integer() else None,
            'observed_unix': _score_timeline_number(
                row.get('checkpoint_unix', row.get('observed_unix', row.get('submission_durable_unix')))
            ),
            '_source_index': index,
        })
    points.sort(key=lambda row: (
        row['seconds'],
        row.get('checkpoint_sequence') if row.get('checkpoint_sequence') is not None else float('inf'),
        row['_source_index'],
    ))
    # A repeated observation at the same timestamp is not a new elapsed-time
    # point.  Keep the last one so a late score write cannot create a false
    # backwards segment while allowing genuine plateaus at different times.
    deduped = []
    for point in points:
        if deduped and point['seconds'] == deduped[-1]['seconds']:
            deduped[-1] = point
        else:
            deduped.append(point)
    for point in deduped:
        point.pop('_source_index', None)
    return deduped


def _score_timeline_series(*, series_id, label, hardware, run_id, status,
                           points, query_count, basis, source_path,
                           elapsed_seconds=None, history_available=None,
                           panel_task_count=SCORE_TIMELINE_TASK_COUNT,
                           score_status=None):
    points = list(points or [])
    if elapsed_seconds is None and points:
        elapsed_seconds = points[-1].get('seconds')
    if history_available is None:
        history_available = len(points) > 1
    return {
        'id': series_id,
        'label': label,
        'hardware': hardware,
        'run_id': run_id,
        'status': status,
        'basis': basis,
        'source_path': str(source_path) if source_path is not None else None,
        'panel_task_count': panel_task_count,
        'query_count': query_count,
        'points': points,
        'elapsed_seconds': elapsed_seconds,
        'history_available': bool(history_available),
        'score_status': score_status or ('available' if points else 'unavailable'),
    }


def _score_timeline_live_score(root):
    path = Path(root) / 'live_score/LIVE_SCORE.json'
    value = read(path)
    return path, value if isinstance(value, dict) else None


def _score_timeline_checkpoint_series(*, root, checkpoint_arm, series_id,
                                      label, hardware, run_id, expected_ids,
                                      query_count, notes):
    """Build a canonical live-score curve from one explicit checkpoint dir."""
    live_path, live = _score_timeline_live_score(root)
    if live is not None and not _score_timeline_identity_valid(live, run_id, expected_ids):
        notes.append(f'{label}: live score identity or panel binding was rejected.')
        return None
    checkpoint_root = Path(root) / 'live_score/checkpoints' / checkpoint_arm
    rows = []
    try:
        paths = sorted(checkpoint_root.glob('*.json')) if checkpoint_root.is_dir() else []
    except OSError:
        paths = []
    for path in paths:
        if path.name.endswith(('.receipt.json', '.observer.json')):
            continue
        value = read(path)
        if not isinstance(value, dict):
            continue
        if value.get('panel_task_count') != SCORE_TIMELINE_TASK_COUNT:
            continue
        if value.get('query_labels_used_only_host_side') is not True:
            continue
        if not _score_timeline_panel_ids_valid(value.get('panel_ids'), expected_ids):
            continue
        rows.append(value)
    points = _score_timeline_points(rows)
    if not points and live is not None:
        arms = live.get('arms') if isinstance(live.get('arms'), dict) else {}
        arm = arms.get(checkpoint_arm)
        if not isinstance(arm, dict) and len(arms) == 1:
            arm = next(iter(arms.values()))
        if isinstance(arm, dict):
            points = _score_timeline_points([arm])
    if live is None and not points:
        return None
    live_status = str((live or {}).get('status') or '').lower()
    arm_status = ''
    if isinstance(live, dict) and isinstance(live.get('arms'), dict):
        arm = live['arms'].get(checkpoint_arm)
        if isinstance(arm, dict):
            arm_status = str(arm.get('status') or '').lower()
    status = live_status or arm_status or ('complete' if points else 'unavailable')
    score_status = 'final' if any(
        isinstance(row, dict) and row.get('frozen') is True for row in rows
    ) else ('interim' if points else 'unavailable')
    # The last checkpoint can precede the run's final durable clock by a small
    # amount (or by the external budget-stop drain).  Keep that final clock in
    # the series metadata without inventing an additional score observation.
    elapsed_seconds = None
    if isinstance(live, dict):
        arms = live.get('arms') if isinstance(live.get('arms'), dict) else {}
        live_arm = arms.get(checkpoint_arm)
        if not isinstance(live_arm, dict) and len(arms) == 1:
            live_arm = next(iter(arms.values()))
        clock = live_arm.get('clock') if isinstance(live_arm, dict) else None
        if isinstance(clock, dict):
            for key in ('startup_inclusive_elapsed_seconds',
                        'terminal_receipt_elapsed_seconds',
                        'elapsed_seconds'):
                elapsed_seconds = _score_timeline_number(clock.get(key))
                if elapsed_seconds is not None and elapsed_seconds >= 0:
                    break
    return _score_timeline_series(
        series_id=series_id, label=label, hardware=hardware, run_id=run_id,
        status=status, points=points, query_count=query_count,
        basis='startup-inclusive host score checkpoints; full frozen random15 denominator',
        source_path=(checkpoint_root if checkpoint_root.is_dir() else live_path),
        elapsed_seconds=elapsed_seconds,
        score_status=score_status,
    )


def _score_timeline_early_curve(*, root, role, series_id, label, hardware,
                                run_id, expected_ids, query_count, notes):
    """Read the explicit label-safe early-capture host curve."""
    live_path, live = _score_timeline_live_score(root)
    if live is None:
        return None
    if not _score_timeline_identity_valid(live, run_id, expected_ids):
        notes.append(f'{label}: live score identity or panel binding was rejected.')
        return None
    capture_map = live.get('early_capture') if isinstance(live.get('early_capture'), dict) else {}
    capture = capture_map.get(role) if isinstance(capture_map.get(role), dict) else {}
    if capture.get('generation_query_labels_read') is not False:
        notes.append(f'{label}: capture was not explicitly label-safe; curve omitted.')
        return None
    if capture.get('selection_or_scheduling_feedback') is True:
        notes.append(f'{label}: capture selection feedback was present; curve omitted.')
        return None
    points = _score_timeline_points(capture.get('curve'))
    if not points:
        return None
    return _score_timeline_series(
        series_id=series_id, label=label, hardware=hardware, run_id=run_id,
        status=str(live.get('status') or 'unknown').lower(), points=points,
        query_count=capture.get('expected_queries', query_count),
        basis='label-safe early-hypothesis host curve; full-panel official-equivalent checkpoints',
        source_path=live_path, score_status='final' if live.get('run_terminal') else 'interim',
    )


def _score_timeline_coder_points(rows, stage, teacher_seconds):
    """Charge each coder to teacher startup plus its own stage only.

    The normal public observer records ``startup_inclusive_elapsed_seconds``
    from the pipeline root, which would charge coder9 for coder27's time.  Use
    an explicit charged value when published; otherwise reconstruct a prefix
    from the coder's own container clock and checkpoint observation.  A
    pipeline elapsed value alone is intentionally never used here.
    """
    teacher_seconds = _score_timeline_number(teacher_seconds)
    if teacher_seconds is None or teacher_seconds < 0:
        teacher_seconds = None
    clock = stage.get('clock') if isinstance(stage, dict) and isinstance(stage.get('clock'), dict) else {}
    raw = clock.get('raw') if isinstance(clock.get('raw'), dict) else {}
    stage_start = None
    for key in ('container_create_invoked_unix', 'container_start_invoked_unix',
                'started_unix', 'generation_started_unix'):
        stage_start = _score_timeline_number(raw.get(key))
        if stage_start is not None:
            break
    if stage_start is None:
        stage_start = _score_timeline_number(clock.get('container_start_invoked_unix'))
    prepared = []
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        value = None
        for key in ('arm_charged_elapsed_seconds', 'teacher_plus_coder_seconds'):
            value = _score_timeline_number(row.get(key))
            if value is not None and value >= 0:
                break
        if value is None:
            own = _score_timeline_number(row.get('startup_inclusive_stage_wall_seconds'))
            if own is None:
                own = _score_timeline_number(row.get('coder_startup_inclusive_seconds'))
            if own is not None and own >= 0 and teacher_seconds is not None:
                value = teacher_seconds + own
        if value is None and stage_start is not None and teacher_seconds is not None:
            observed = _score_timeline_number(
                row.get('observed_unix', row.get('checkpoint_unix'))
            )
            if observed is not None and observed >= stage_start:
                value = teacher_seconds + observed - stage_start
        if value is None:
            # The generic checkpoint receipt's pipeline elapsed field is not a
            # coder-arm charge and must not be plotted as one.
            continue
        copy = dict(row)
        copy['seconds'] = value
        prepared.append(copy)
    return _score_timeline_points(prepared)


def _score_timeline_singlecall(query_count, expected_ids, notes):
    try:
        snapshot = single_call_teacher_coders_public_snapshot()
    except Exception as exc:
        notes.append(f'Single-call coder timeline unavailable: {type(exc).__name__}.')
        return []
    stages = snapshot.get('stages') if isinstance(snapshot, dict) else []
    stages = stages if isinstance(stages, list) else []
    stage_by_name = {stage.get('name'): stage for stage in stages if isinstance(stage, dict)}
    teacher = stage_by_name.get('teacher27') or {}
    teacher_clock = teacher.get('clock') if isinstance(teacher.get('clock'), dict) else {}
    teacher_seconds = (
        teacher.get('teacher_startup_inclusive_seconds')
        or teacher_clock.get('startup_inclusive_stage_wall_seconds')
        or ((snapshot.get('timing') or {}).get('teacher_startup_inclusive_seconds')
            if isinstance(snapshot.get('timing'), dict) else None)
    )
    series = []
    for name, label in (
        ('coder27', 'Single-call · 27B pseudocode coder'),
        ('coder9', 'Single-call · 9B pseudocode coder'),
    ):
        stage = stage_by_name.get(name) or {}
        checkpoint = stage.get('checkpoint') if isinstance(stage.get('checkpoint'), dict) else {}
        curve_doc = checkpoint.get('curve') if isinstance(checkpoint.get('curve'), dict) else {}
        rows = curve_doc.get('curve') if isinstance(curve_doc.get('curve'), list) else []
        points = _score_timeline_coder_points(rows, stage, teacher_seconds)
        # A stage-level charged value is safe only for a single authoritative
        # score point.  It cannot stand in for an omitted multi-point history.
        if not points and len(rows) == 1:
            points = _score_timeline_coder_points(
                [dict(rows[0], arm_charged_elapsed_seconds=(
                    stage.get('arm_charged_elapsed_seconds')
                    or stage.get('teacher_plus_coder_seconds')
                ))], stage, teacher_seconds,
            )
        series.append(_score_timeline_series(
            series_id='singlecall-' + name,
            label=label,
            hardware='GH200',
            run_id=str(snapshot.get('run_id') or SINGLE_CALL_TEACHER_CODERS_RUN_ID),
            status=('not_run' if not points and snapshot.get('status') == 'failed'
                    else str(stage.get('status') or snapshot.get('status') or 'unavailable').lower()),
            points=points,
            query_count=query_count,
            basis=('teacher startup-inclusive charge + this coder own startup-inclusive '
                   'stage time; coder27/coder9 are charged independently'),
            source_path=(checkpoint.get('curve') or {}).get('directory')
            if isinstance(checkpoint.get('curve'), dict) else None,
            score_status=str(stage.get('score_status') or ('interim' if points else 'unavailable')),
        ))
    # Keep the teacher visible as an explicit non-score stage for the details
    # table, while never turning pseudocode output into a solve point.
    series.append(_score_timeline_series(
        series_id='singlecall-teacher27',
        label='Single-call · 27B pseudocode teacher (no ARC solve score)',
        hardware='GH200',
        run_id=str(snapshot.get('run_id') or SINGLE_CALL_TEACHER_CODERS_RUN_ID),
        status=str(teacher.get('status') or snapshot.get('status') or 'unavailable').lower(),
        points=[], query_count=query_count,
        basis='teacher output only; pseudocode generation has no ARC solve score',
        source_path=teacher.get('records_path'), history_available=False,
        score_status='not_applicable',
    ))
    if not any(item.get('points') for item in series):
        notes.append('Single-call teacher failed its handoff gate; coders were not run. No ARC solve score.'
                     if snapshot.get('status') == 'failed' else
                     'Single-call stages have no solve-score checkpoints; teacher output is not an ARC score.')
    return series


def _score_timeline_teacher_analysis_curve(*, control, run_id, series_id,
                                           label, coder_stage, expected_ids,
                                           query_count, notes, archive=None):
    """Build a score curve from one current teacher-analysis coder arm.

    These observers publish a different, but equally explicit, receipt shape
    from the older generic ``LIVE_SCORE`` observer: the immutable host score
    checkpoints live at ``arms[].checkpoint.curve.curve``.  The coder clock is
    relative to its own root STARTED marker, so the frozen teacher charge is
    added exactly once for the combined-arm timeline.
    """
    live_path = Path(control) / 'LIVE_STATUS.json'
    live = read(live_path)
    if not isinstance(live, dict) or live.get('run_id') != run_id:
        return None
    source = live.get('source') if isinstance(live.get('source'), dict) else {}
    if (source.get('query_labels_used_only_host_side') is not True
            or source.get('query_outputs_on_remote') is not False
            or source.get('solutions_in_generation_bundle') is not False):
        notes.append(f'{label}: label-safety source binding was not explicit; curve omitted.')
        return None
    observed_ids = source.get('task_ids')
    # These cross-model bundles preserve the same fixed random15 challenge
    # hash but may serialize task IDs in a different order.  The set and full
    # count are the panel identity here; the source challenge hash is retained
    # in the receipt for audit provenance.
    if (not isinstance(observed_ids, list)
            or len(observed_ids) != SCORE_TIMELINE_TASK_COUNT
            or set(map(str, observed_ids)) != set(map(str, expected_ids))):
        notes.append(f'{label}: panel identity mismatch; curve omitted.')
        return None
    arms = live.get('arms') if isinstance(live.get('arms'), list) else []
    arm = next((item for item in arms
                if isinstance(item, dict) and item.get('name') == coder_stage), None)
    if not isinstance(arm, dict):
        notes.append(f'{label}: coder arm checkpoint is unavailable.')
        return None
    checkpoint = arm.get('checkpoint') if isinstance(arm.get('checkpoint'), dict) else {}
    curve_doc = checkpoint.get('curve') if isinstance(checkpoint.get('curve'), dict) else {}
    raw_curve = curve_doc.get('curve') if isinstance(curve_doc.get('curve'), list) else []
    teacher = live.get('teacher_context') if isinstance(live.get('teacher_context'), dict) else {}
    teacher_seconds = _score_timeline_number(teacher.get('startup_inclusive_seconds'))
    if teacher_seconds is None or teacher_seconds < 0:
        notes.append(f'{label}: teacher charge is unavailable; combined curve omitted.')
        return None
    # Prefer the immutable observer sidecars when the explicit archive is
    # available.  LIVE_STATUS is still the binding/status receipt, while each
    # sidecar is a content-addressed checkpoint that cannot be rewritten by a
    # later poll.  The fallback below keeps the helper usable with lightweight
    # test fixtures that only provide LIVE_STATUS.json.
    immutable_root = None
    immutable_rows = []
    if archive is not None:
        candidate_root = Path(archive) / 'host_observer/live_score/checkpoints' / coder_stage
        try:
            candidate_ok = candidate_root.is_dir() and not candidate_root.is_symlink()
        except OSError:
            candidate_ok = False
        if candidate_ok:
            run_started = _score_timeline_number(
                (live.get('timing') if isinstance(live.get('timing'), dict) else {}).get(
                    'pipeline_start_unix'
                )
            )
            if run_started is None:
                try:
                    run_started = _score_timeline_number(
                        (candidate_root.parents[3] / 'STARTED').read_text().strip()
                    )
                except (OSError, ValueError):
                    run_started = None
            by_sequence = {
                int(row.get('checkpoint_sequence')): row
                for row in raw_curve
                if isinstance(row, dict)
                and _score_timeline_number(row.get('checkpoint_sequence')) is not None
            }
            try:
                sidecars = sorted(candidate_root.glob('*.observer.json'))
            except OSError:
                sidecars = []
            for sidecar_path in sidecars:
                if sidecar_path.is_symlink():
                    continue
                sidecar = read(sidecar_path)
                if not isinstance(sidecar, dict):
                    continue
                if (sidecar.get('run_id') != run_id
                        or sidecar.get('arm') != coder_stage
                        or _score_timeline_number(sidecar.get('observed_unix')) is None):
                    continue
                observed = _score_timeline_number(sidecar.get('observed_unix'))
                base_seconds = (observed - run_started
                                if observed is not None and run_started is not None else None)
                if base_seconds is None or base_seconds < 0:
                    continue
                sequence_value = _score_timeline_number(sidecar.get('checkpoint_sequence'))
                source_row = (by_sequence.get(int(sequence_value))
                              if sequence_value is not None and sequence_value.is_integer()
                              else None)
                row = {
                    'startup_inclusive_elapsed_seconds': base_seconds,
                    'full_denominator_top1_points': sidecar.get('full_denominator_top1_points'),
                    'full_denominator_top2_points': sidecar.get('full_denominator_top2_points'),
                    'completed_tasks': (source_row or {}).get('completed_tasks'),
                    'completed_queries': (source_row or {}).get('completed_queries'),
                    'checkpoint_sequence': int(sequence_value) if sequence_value is not None and sequence_value.is_integer() else None,
                    'observed_unix': observed,
                }
                immutable_rows.append(row)
            if immutable_rows:
                immutable_root = candidate_root
                raw_curve = immutable_rows

    prepared = []
    for index, raw in enumerate(raw_curve):
        if not isinstance(raw, dict):
            continue
        base_seconds = _score_timeline_number(raw.get('startup_inclusive_elapsed_seconds'))
        if base_seconds is None or base_seconds < 0:
            continue
        row = dict(raw)
        combined_seconds = teacher_seconds + base_seconds
        # The generic normalizer checks this key first.  Overwrite it rather
        # than allowing the coder-only timestamp to leak into the combined
        # teacher→coder series.
        row['checkpoint_startup_inclusive_seconds'] = combined_seconds
        row['startup_inclusive_seconds'] = combined_seconds
        row['top1_points'] = raw.get('full_denominator_top1_points')
        row['top2_points'] = raw.get('full_denominator_top2_points')
        row.setdefault('checkpoint_sequence', index)
        prepared.append(row)
    points = _score_timeline_points(prepared)
    if not points:
        return None
    status = str(live.get('status') or arm.get('status') or 'unknown').lower()
    final = status == 'complete' and live.get('final_score_allowed') is True
    timing = live.get('timing') if isinstance(live.get('timing'), dict) else {}
    coder_elapsed = _score_timeline_number(timing.get('pipeline_elapsed_seconds'))
    elapsed_seconds = teacher_seconds + coder_elapsed if coder_elapsed is not None and coder_elapsed >= 0 else None
    series = _score_timeline_series(
        series_id=series_id,
        label=label,
        hardware='GH200',
        run_id=run_id,
        status=status,
        points=points,
        query_count=query_count,
        basis=(
            'host-scored arm.checkpoint.curve.curve; observed checkpoint times '
            'are upper bounds; teacher startup charge + coder root-started '
            'clock, charged exactly once; full random15 denominator'
        ),
        source_path=immutable_root or live_path,
        elapsed_seconds=elapsed_seconds,
        history_available=len(points) > 1,
        score_status='final' if final else 'interim',
    )
    series.update({
        'checkpoint_artifacts_immutable': immutable_root is not None,
        'teacher_startup_inclusive_seconds': teacher_seconds,
        'coder_startup_inclusive_elapsed_seconds': (
            points[-1]['seconds'] - teacher_seconds if points else None
        ),
        'teacher_charge_count': 1,
    })
    return series


def _score_timeline_direct_rlm_curve(*, control, run_id, series_id, label,
                                     expected_ids, query_count, archive=None,
                                     notes=None):
    """Build a timeline for a direct-RLM text arm with no teacher stage.

    The direct observer uses ``opencode-rlm-public-run-observer-v1`` and
    publishes its score checkpoints under ``arms[].checkpoint.curve``.  A
    terminal ``HOST_FINAL_SCORE.json`` may add one whole-pipeline point after
    the last immutable checkpoint, especially for a budget-censored run.
    """
    notes = notes if notes is not None else []
    control = Path(control)

    def plan_treatment_metadata():
        """Return only treatment fields explicitly declared by PLAN.json."""
        plan_paths = [control / 'PLAN.json', control / 'bundle/PLAN.json']
        if archive is not None:
            archive_path = Path(archive)
            plan_paths.extend((archive_path / 'PLAN.json', archive_path / 'bundle/PLAN.json'))
        for plan_path in plan_paths:
            plan = read(plan_path)
            if not isinstance(plan, dict):
                continue
            single_factor = plan.get('single_factor_treatment')
            metadata = {'plan_path': str(plan_path)}
            for key in (
                'run_id', 'experiment', 'variant', 'variant_key',
                'compaction_policy', 'no_write_rescue_treatment_revision',
            ):
                value = plan.get(key)
                if isinstance(value, (str, int, float, bool)):
                    metadata[key] = value
            for key in ('terminal_artifact_recovery', 'solver_tool_first'):
                if isinstance(plan.get(key), bool):
                    metadata[key] = plan[key]
            if isinstance(single_factor, dict):
                for key in ('factor', 'flag', 'treatment_enabled',
                            'base_recovery_enabled', 'terminal_artifact_recovery'):
                    value = single_factor.get(key)
                    if isinstance(value, (str, int, float, bool)):
                        metadata[f'single_factor_{key}'] = value
            if len(metadata) > 1:
                return metadata
        return None

    live_path = control / 'LIVE_STATUS.json'
    live = read(live_path)
    if not isinstance(live, dict) or live.get('run_id') != run_id:
        return None
    source = live.get('source') if isinstance(live.get('source'), dict) else {}
    if (source.get('query_labels_used_only_host_side') is not True
            or source.get('query_outputs_on_remote') is not False
            or source.get('solutions_in_generation_bundle') is not False):
        notes.append(f'{label}: label-safety source binding was not explicit; curve omitted.')
        return None
    observed_ids = source.get('task_ids')
    if (not isinstance(observed_ids, list)
            or len(observed_ids) != SCORE_TIMELINE_TASK_COUNT
            or set(map(str, observed_ids)) != set(map(str, expected_ids))):
        notes.append(f'{label}: panel identity mismatch; curve omitted.')
        return None

    denominator = source.get('task_count')
    if denominator != SCORE_TIMELINE_TASK_COUNT:
        notes.append(f'{label}: task denominator mismatch; curve omitted.')
        return None
    curve_paths = [control / 'HOST_SCORE_CURVE.json']
    if archive is not None:
        curve_paths.append(Path(archive) / 'HOST_SCORE_CURVE.json')
    curve_path = None
    curve_doc = None
    for path in curve_paths:
        value = read(path)
        if isinstance(value, dict):
            curve_path, curve_doc = path, value
            break

    raw_rows = []
    if isinstance(curve_doc, dict) and isinstance(curve_doc.get('curve'), list):
        raw_rows = curve_doc['curve']
    if not raw_rows:
        arms = live.get('arms') if isinstance(live.get('arms'), list) else []
        arm = next((item for item in arms
                    if isinstance(item, dict) and item.get('name') == 'text'), None)
        if not isinstance(arm, dict):
            arm = next((item for item in arms if isinstance(item, dict)), None)
        checkpoint = arm.get('checkpoint') if isinstance(arm, dict) and isinstance(arm.get('checkpoint'), dict) else {}
        checkpoint_curve = checkpoint.get('curve') if isinstance(checkpoint.get('curve'), dict) else {}
        raw_rows = checkpoint_curve.get('curve') if isinstance(checkpoint_curve.get('curve'), list) else []

    points = _score_timeline_points(raw_rows, denominator=SCORE_TIMELINE_TASK_COUNT)

    final_paths = [control / 'HOST_FINAL_SCORE.json']
    if archive is not None:
        final_paths.append(Path(archive) / 'HOST_FINAL_SCORE.json')
    final_path = None
    final_doc = None
    for path in final_paths:
        value = read(path)
        if isinstance(value, dict):
            if value.get('run_id') not in (None, run_id):
                continue
            if value.get('task_count') not in (None, SCORE_TIMELINE_TASK_COUNT):
                continue
            final_path, final_doc = path, value
            break

    # Preserve a terminal budget/cutoff clock as an explicit plateau.  Do not
    # manufacture a point when either score or clock is unavailable.
    if isinstance(final_doc, dict):
        timing = final_doc.get('timing') if isinstance(final_doc.get('timing'), dict) else {}
        seconds = (_score_timeline_number(final_doc.get('pipeline_startup_inclusive_seconds'))
                   or _score_timeline_number(timing.get('pipeline_startup_inclusive_seconds'))
                   or _score_timeline_number(timing.get('startup_inclusive_elapsed_seconds')))
        top1 = _score_timeline_number(final_doc.get('official_top1_points'))
        top2 = _score_timeline_number(final_doc.get('official_top2_points'))
        if (seconds is not None and seconds >= 0 and top1 is not None and top2 is not None
                and 0 <= top1 <= SCORE_TIMELINE_TASK_COUNT
                and 0 <= top2 <= SCORE_TIMELINE_TASK_COUNT):
            terminal_point = {
                'seconds': seconds,
                'top1_points': top1,
                'top2_points': top2,
                'completed_tasks': final_doc.get('completed_tasks'),
                'checkpoint_sequence': 10**9,
            }
            points = _score_timeline_points(
                [*points, terminal_point], denominator=SCORE_TIMELINE_TASK_COUNT,
            )

    status = str(live.get('status') or 'unknown').lower()
    if final_doc is not None:
        status = str(final_doc.get('status') or status).lower()
    timing = live.get('timing') if isinstance(live.get('timing'), dict) else {}
    elapsed_seconds = None
    if isinstance(final_doc, dict):
        elapsed_seconds = _score_timeline_number(final_doc.get('pipeline_startup_inclusive_seconds'))
        if elapsed_seconds is None:
            final_timing = final_doc.get('timing') if isinstance(final_doc.get('timing'), dict) else {}
            elapsed_seconds = _score_timeline_number(final_timing.get('pipeline_startup_inclusive_seconds'))
    if elapsed_seconds is None:
        elapsed_seconds = _score_timeline_number(timing.get('pipeline_elapsed_seconds'))
    budget_censored = (status == 'budget_censored' or live.get('budget_censored') is True
                       or isinstance(final_doc, dict) and final_doc.get('budget_status') == 'budget_censored')
    source_variant = source.get('variant') if isinstance(source.get('variant'), str) else live.get('variant')
    source_variant_key = source.get('variant_key') if isinstance(source.get('variant_key'), str) else live.get('variant_key')
    plan_treatment = plan_treatment_metadata()
    if not points:
        notes.append(f'{label}: no host score checkpoints have been published yet.')
    basis = (
        (
            'host-scored direct text RLM checkpoints; no teacher charge; '
            'full random15 denominator; budget-censored terminal clock included'
            if budget_censored else
            'host-scored direct text RLM checkpoints; no teacher charge; '
            'full random15 denominator'
        )
        if points else
        'direct text RLM run admitted; no host score checkpoint published yet; '
        'full random15 denominator'
    )
    series = _score_timeline_series(
        series_id=series_id, label=label, hardware='GH200', run_id=run_id,
        status='budget_censored' if budget_censored else status,
        points=points, query_count=query_count,
        basis=basis,
        source_path=curve_path or live_path, elapsed_seconds=elapsed_seconds,
        history_available=len(points) > 1,
        score_status='host_scored' if final_doc is not None else ('interim' if points else 'unavailable'),
    )
    if source_variant is not None:
        series['declared_variant'] = source_variant
    if source_variant_key is not None:
        series['declared_variant_key'] = source_variant_key
    if plan_treatment is not None:
        series['plan_treatment'] = plan_treatment
    # A future recovery phase may use the same observer route with a distinct
    # PLAN-declared treatment.  Surface that exact declaration in the legend
    # only when the caller did not already name it; do not infer a policy from
    # a run ID or a missing plan.
    if (source_variant and source_variant.lower() not in label.lower()
            and source_variant_key != 'six_step_no_write_resume'):
        series['label'] = f'{label} · {source_variant}'
    if plan_treatment is not None and 'PLAN-labelled' in label:
        treatment_flag = plan_treatment.get('single_factor_flag')
        if isinstance(treatment_flag, str) and treatment_flag not in series['label']:
            series['label'] = f"{series['label']} · {treatment_flag}"
    return series


def _score_timeline_l4(expected_ids, query_count, notes):
    # Prefer the execution curve, which records the exact public-start,
    # latest-records, and terminal timestamps.  Individual task completion
    # times were not retained, so these are intentionally sparse observations
    # rather than a fabricated per-task staircase.
    curve_path = Path(SCORE_TIMELINE_L4_CURVE)
    curve = read(curve_path)
    if isinstance(curve, dict):
        if curve.get('schema') != 'opencode-kaggle-l4-v5-execution-and-score-curve-v1':
            notes.append('Kaggle L4 timeline skipped: execution-curve schema mismatch.')
        elif curve.get('run_id') != SCORE_TIMELINE_L4_RUN_ID:
            notes.append('Kaggle L4 timeline skipped: execution-curve run identity mismatch.')
        else:
            task_rows = curve.get('task_rows')
            observed_ids = [row.get('task_id') for row in task_rows
                            if isinstance(row, dict) and row.get('task_id') is not None]
            if (len(observed_ids) != SCORE_TIMELINE_TASK_COUNT
                    or len(set(map(str, observed_ids))) != SCORE_TIMELINE_TASK_COUNT
                    or (expected_ids and set(map(str, observed_ids)) != set(expected_ids))):
                notes.append('Kaggle L4 timeline skipped: execution-curve panel identity mismatch.')
            else:
                raw_curve = curve.get('score_curve')
                raw_curve = raw_curve if isinstance(raw_curve, list) else []
                rows = []
                for row in raw_curve:
                    if not isinstance(row, dict) or row.get('exact_timestamp') is not True:
                        continue
                    point = dict(row)
                    # This is an explicitly recorded returned-task count, not
                    # a query-derived completion inference.
                    if 'completed_tasks' not in point:
                        point['completed_tasks'] = point.get('returned_task_count')
                    rows.append(point)
                points = _score_timeline_points(rows)
                if points:
                    censored = any(
                        isinstance(row, dict) and row.get('budget_censored_task_count', 0) > 0
                        for row in raw_curve
                    )
                    return _score_timeline_series(
                        series_id='kaggle-l4-v5',
                        label='Kaggle L4 v5 diagnostic', hardware='L4',
                        run_id=curve.get('run_id'),
                        status='budget_censored' if censored else 'complete',
                        points=points, query_count=query_count,
                        basis=('host-scored execution curve; exact public-start, '
                               'latest-checkpoint, and terminal observations only; '
                               'startup/canary/public/archive time included; '
                               'individual task completion times unavailable'),
                        source_path=curve_path, history_available=False,
                        score_status='host_scored',
                    )
                notes.append('Kaggle L4 timeline skipped: execution curve has no usable exact points.')

    # Keep the terminal host-score fallback for older or partially synchronized
    # archives.  It supplies one point only and remains independently bound to
    # its own panel/timing receipt.
    path = Path(SCORE_TIMELINE_L4_HOST_SCORE)
    value = read(path)
    if not isinstance(value, dict):
        return None
    if value.get('schema') != 'opencode-kaggle-l4-host-score-v1':
        notes.append('Kaggle L4 timeline skipped: host-score schema mismatch.')
        return None
    panel = value.get('panel') if isinstance(value.get('panel'), dict) else {}
    if panel.get('task_count') != SCORE_TIMELINE_TASK_COUNT or panel.get('query_count') != query_count:
        notes.append('Kaggle L4 timeline skipped: panel denominator mismatch.')
        return None
    if not _score_timeline_panel_ids_valid(panel.get('task_ids'), expected_ids):
        notes.append('Kaggle L4 timeline skipped: panel identity mismatch.')
        return None
    outcome = value.get('run_outcome') if isinstance(value.get('run_outcome'), dict) else {}
    if outcome.get('infrastructure_failure') is True:
        notes.append('Kaggle L4 timeline skipped: diagnostic infrastructure failure.')
        return None
    scores = value.get('scores') if isinstance(value.get('scores'), dict) else {}
    timing = value.get('timing') if isinstance(value.get('timing'), dict) else {}
    point = {
        'seconds': timing.get('startup_inclusive_elapsed_seconds'),
        'top1_points': scores.get('official_top1_points'),
        'top2_points': scores.get('official_top2_points'),
        'completed_tasks': (
            (value.get('records') or {}).get('recorded_task_ids')
            if isinstance(value.get('records'), dict) else None
        ),
    }
    recorded = point.get('completed_tasks')
    if isinstance(recorded, list):
        point['completed_tasks'] = len({str(item) for item in recorded})
    else:
        point['completed_tasks'] = None
    points = _score_timeline_points([point])
    if not points:
        notes.append('Kaggle L4 timeline skipped: final score or timing is unavailable.')
        return None
    status = 'budget_censored' if outcome.get('budget_censored') is True else 'complete'
    return _score_timeline_series(
        series_id='kaggle-l4-v5', label='Kaggle L4 v5 diagnostic', hardware='L4',
        run_id=value.get('run_id'), status=status, points=points,
        query_count=query_count,
        basis=('host-scored final diagnostic point; startup/canary/public time included; '
               'budget-censored' if outcome.get('budget_censored') is True else
               'host-scored final diagnostic point; startup/canary/public time included'),
        source_path=path, history_available=False, score_status='host_scored',
    )


def _score_timeline_original_full120_series(
    notes, *, run_id=None, control=None, archive=None, series_id=None, label=None,
):
    """Host-score curve for an original full-120 GH200 run."""
    run_id = run_id or ORIGINAL_FULL120_RUN_ID
    control = Path(control or ORIGINAL_FULL120_CONTROL)
    archive = Path(archive or ORIGINAL_FULL120_ARCHIVE)
    series_id = series_id or 'original-full120-stage1826'
    label = label or 'Original OpenCode · full120 · 30.4 min stage'
    plan = (
        read(control / 'PLAN.json')
        or read(archive / 'bundle/PLAN.json')
        or {}
    )
    expected_ids = [str(task_id) for task_id in (plan.get('task_ids') or [])]
    query_count = plan.get('query_count')
    if len(expected_ids) != 120 or plan.get('run_id') != run_id:
        notes.append('Original full120: plan identity was not 120 public-eval tasks.')
        return None
    live_path, live = _score_timeline_live_score(control)
    if live is None:
        notes.append('Original full120: no host LIVE_SCORE.json yet.')
        return None
    if live.get('schema') != 'opencode-eval15-live-host-score-v1':
        notes.append('Original full120: live score schema was rejected.')
        return None
    if live.get('run_id') not in (None, run_id):
        notes.append('Original full120: live score run_id mismatch.')
        return None
    if live.get('public_eval_single_arm') is not True:
        notes.append('Original full120: not a single original arm.')
        return None
    if live.get('query_outputs_and_labels_absent_from_remote') is not True:
        notes.append('Original full120: label-safety binding was not explicit.')
        return None
    panel_ids = [str(task_id) for task_id in (live.get('panel_ids') or [])]
    if panel_ids != expected_ids:
        notes.append('Original full120: panel ids do not match the frozen plan.')
        return None
    checkpoint_root = control / 'live_score/checkpoints/original'
    rows = []
    try:
        paths = sorted(checkpoint_root.glob('*.json')) if checkpoint_root.is_dir() else []
    except OSError:
        paths = []
    for path in paths:
        if path.name.endswith(('.receipt.json', '.observer.json')):
            continue
        value = read(path)
        if not isinstance(value, dict):
            continue
        if value.get('panel_task_count') != 120:
            continue
        if value.get('query_labels_used_only_host_side') is not True:
            continue
        rows.append(value)
    points = _score_timeline_points(rows, denominator=120)
    if not points:
        arm = (live.get('arms') or {}).get('original')
        if isinstance(arm, dict):
            points = _score_timeline_points([arm], denominator=120)
    if not points:
        notes.append('Original full120: no timed official-score checkpoints yet.')
        return None
    arm = (live.get('arms') or {}).get('original') if isinstance(live.get('arms'), dict) else {}
    status = str((arm or {}).get('status') or live.get('status') or 'running').lower()
    elapsed_seconds = _score_timeline_point_seconds(arm) if isinstance(arm, dict) else None
    return _score_timeline_series(
        series_id=series_id,
        label=label,
        hardware='GH200',
        run_id=run_id,
        status=status,
        points=points,
        query_count=query_count if isinstance(query_count, int) else 172,
        basis='startup-inclusive host score checkpoints; full 120-task public evaluation denominator',
        source_path=checkpoint_root if checkpoint_root.is_dir() else live_path,
        elapsed_seconds=elapsed_seconds,
        history_available=len(points) > 1,
        panel_task_count=120,
        score_status='interim' if status == 'running' else 'final',
    )


def score_timelines_snapshot():
    """Return explicit host score-v-time curves for the dashboard chart."""
    expected_ids, query_count = _score_timeline_panel_binding()
    notes = []
    series = []
    full120 = _score_timeline_original_full120_series(notes)
    if full120 is not None:
        series.append(full120)
    stopped = _score_timeline_original_full120_series(
        notes,
        run_id=ORIGINAL_FULL120_STAGE1200_RUN_ID,
        control=ORIGINAL_FULL120_STAGE1200_CONTROL,
        archive=ORIGINAL_FULL120_STAGE1200_ARCHIVE,
        series_id='original-full120-stage1200-stopped',
        label='Original OpenCode · full120 · 20 min stage (stopped)',
    )
    if stopped is not None:
        series.append(stopped)
    original_specs = (
        (
            'original-current-source', 'Original OpenCode · current source',
            ORIGINAL_CURRENT_SOURCE_RUN_ID, ORIGINAL_CURRENT_SOURCE_CONTROL,
            ORIGINAL_CURRENT_SOURCE_ARCHIVE,
        ),
        (
            'original-seed09', 'Original OpenCode · repeat seed09',
            ORIGINAL_CURRENT_SOURCE_SEED09_RUN_ID,
            ORIGINAL_CURRENT_SOURCE_SEED09_CONTROL,
            ORIGINAL_CURRENT_SOURCE_SEED09_ARCHIVE,
        ),
    )
    original_specs += (('original-early-rescue2', 'Original OpenCode · earlier rescue2',
                        EARLY_RESCUE2_RUN_ID, EARLY_RESCUE2_CONTROL, EARLY_RESCUE2_ARCHIVE),)
    for series_id, label, run_id, control, archive in original_specs:
        root = control if (Path(control) / 'live_score').is_dir() else archive
        item = _score_timeline_checkpoint_series(
            root=root, checkpoint_arm='original', series_id=series_id,
            label=label, hardware='GH200', run_id=run_id,
            expected_ids=expected_ids, query_count=query_count, notes=notes,
        )
        if item is not None:
            series.append(item)

    # The early-capture curve is deliberately not used here: its host
    # publication timestamps can lag the actual run terminal clock.  The
    # ordinary text-arm checkpoints are the authoritative score timeline and
    # carry the final external-budget clock separately.
    early = _score_timeline_checkpoint_series(
        root=RLM_EARLY_HYPOTHESIS_TREATMENT, checkpoint_arm='text',
        series_id='early-hypothesis-treatment',
        label='Early hypothesis · 27B treatment', hardware='GH200',
        run_id=RLM_EARLY_HYPOTHESIS_TREATMENT_NAME,
        expected_ids=expected_ids, query_count=query_count, notes=notes,
    )
    if early is not None:
        series.append(early)
    else:
        notes.append('Early-hypothesis control/treatment has no usable host score curve.')

    for series_id, label, run_id, root in (
        (
            'native-control', 'Native compaction · control',
            RLM_NATIVE_COMPACTION_CONTROL_NAME, RLM_NATIVE_COMPACTION_CONTROL,
        ),
        (
            'native-treatment', 'Native compaction · treatment',
            RLM_NATIVE_COMPACTION_TREATMENT_NAME, RLM_NATIVE_COMPACTION_TREATMENT,
        ),
    ):
        item = _score_timeline_checkpoint_series(
            root=root, checkpoint_arm='text', series_id=series_id,
            label=label, hardware='GH200', run_id=run_id,
            expected_ids=expected_ids, query_count=query_count, notes=notes,
        )
        if item is not None:
            series.append(item)

    series.extend(_score_timeline_singlecall(query_count, expected_ids, notes))
    for series_id, label, run_id, control, archive, coder_stage in (
        (
            'teacher-analysis-9b-current',
            'Teacher analysis → 9B coder · current random15',
            TEACHER_ANALYSIS_9B_RUN_ID,
            TEACHER_ANALYSIS_9B_CONTROL,
            TEACHER_ANALYSIS_9B_ARCHIVE,
            'coder9',
        ),
        (
            'teacher-analysis-27b-current',
            'Teacher analysis → 27B coder · current random15',
            TEACHER_ANALYSIS_27B_RUN_ID,
            TEACHER_ANALYSIS_27B_CONTROL,
            TEACHER_ANALYSIS_27B_ARCHIVE,
            'coder27',
        ),
        (
            'teacher-analysis-27b-recovery',
            'Teacher analysis → 27B coder · recovery random15',
            TEACHER_ANALYSIS_27B_RECOVERY_RUN_ID,
            TEACHER_ANALYSIS_27B_RECOVERY_CONTROL,
            TEACHER_ANALYSIS_27B_RECOVERY_ARCHIVE,
            'coder27',
        ),
        (
            'teacher-analysis-27b-recovery-toolfirst',
            'Teacher analysis → 27B coder · recovery + early executable random15',
            TEACHER_ANALYSIS_27B_RECOVERY_TOOLFIRST_RUN_ID,
            TEACHER_ANALYSIS_27B_RECOVERY_TOOLFIRST_CONTROL,
            TEACHER_ANALYSIS_27B_RECOVERY_TOOLFIRST_ARCHIVE,
            'coder27',
        ),
    ):
        item = _score_timeline_teacher_analysis_curve(
            control=control, run_id=run_id, series_id=series_id,
            label=label, coder_stage=coder_stage,
            expected_ids=expected_ids, query_count=query_count, notes=notes,
            archive=archive,
        )
        if item is not None:
            series.append(item)
    # Direct-RLM half-budget pilots use the distinct public observer schema and
    # have no teacher stage. Keep the earlier terminal-recovery/importfix1
    # result separate from the current six-step no-write policy so score
    # variance and treatment identity remain visible.
    for series_id, label, run_id, control, archive in (
        (
            'rlm27-earlycode-recovery-seed10',
            'Direct RLM · 27B text · half-budget seed10',
            RLM27_EARLYCODE_RECOVERY_SEED10_RUN_ID,
            RLM27_EARLYCODE_RECOVERY_SEED10_CONTROL,
            RLM27_EARLYCODE_RECOVERY_SEED10_ARCHIVE,
        ),
        (
            'rlm27-nowrite6-seed09',
            'Direct RLM · 27B text · six-step no-write resume seed09 (current)',
            RLM27_NOWRITE6_SEED09_RUN_ID,
            RLM27_NOWRITE6_SEED09_CONTROL,
            RLM27_NOWRITE6_SEED09_ARCHIVE,
        ),
    ):
        item = _score_timeline_direct_rlm_curve(
            control=control, run_id=run_id, series_id=series_id,
            label=label, expected_ids=expected_ids, query_count=query_count,
            archive=archive, notes=notes,
        )
        if item is not None:
            series.append(item)
    # The nowrite6 seed10 predecessor is a separate frozen history point. A
    # later rescue-only nonthinking run is also admitted here when its own
    # observer appears; its declared PLAN/LIVE_STATUS treatment metadata is
    # retained by _score_timeline_direct_rlm_curve rather than inferred.
    for series_id, label, run_id, control, archive in (
        (
            'rlm27-nowrite6-seed10',
            'Direct RLM · 27B text · six-step no-write resume seed10',
            RLM27_NOWRITE6_SEED10_RUN_ID,
            RLM27_NOWRITE6_SEED10_CONTROL,
            RLM27_NOWRITE6_SEED10_ARCHIVE,
        ),
        (
            'rlm27-nowrite6-nonthinking',
            'Direct RLM · 27B text · rescue-only nonthinking phase (PLAN-labelled)',
            RLM27_NOWRITE6_NONTHINKING_RUN_ID,
            RLM27_NOWRITE6_NONTHINKING_CONTROL,
            RLM27_NOWRITE6_NONTHINKING_ARCHIVE,
        ),
    ):
        item = _score_timeline_direct_rlm_curve(
            control=control, run_id=run_id, series_id=series_id,
            label=label, expected_ids=expected_ids, query_count=query_count,
            archive=archive, notes=notes,
        )
        if item is not None:
            series.append(item)
    for series_id, label, run_id in (
        ('rlm27-current-direct',
         'Direct RLM · current executable hypothesis first · initial training repair',
         RLM27_EARLYCODE_RECOVERY_RUN_ID),
        ('rlm27-step12-first-candidate',
         'Direct RLM · first candidate after 12 unchanged steps · thinking repair',
         RLM27_EARLYCODE_RECOVERY_STEP12_RUN_ID),
        ('rlm27-commit-only-final',
         'Direct RLM · first candidate delivery · commit-only rescue · final',
         RLM27_EARLYCODE_RECOVERY_COMMIT_ONLY_RUN_ID),
        ('rlm27-text-only-v2-final',
         'Direct RLM · first candidate delivery · corrected text-only runtime v2 · final',
         RLM27_EARLYCODE_RECOVERY_TEXT_ONLY_V2_RUN_ID),
        ('rlm27-executable-first-final',
         'Direct RLM · first candidate delivery · executable hypothesis first · final',
         RLM27_EARLYCODE_RECOVERY_EXECUTABLE_FIRST_RUN_ID),
        ('rlm27-outer-airv-seed09-final',
         'Direct RLM · continuous AIRV max2 seed09',
         RLM27_EARLYCODE_RECOVERY_OUTER_SEED09_RUN_ID),
        ('rlm27-nonthinking-seed09-final', 'Direct RLM · nonthinking rescue seed09',
         'opencode_rlm27_nowrite6_nonthinking_resume_halfbudget_seed09_random15_20260910_validationfix2'),
        ('rlm27-first-candidate-seed10-final', 'Direct RLM · first candidate then thinking repair seed10',
         'opencode_rlm27_first_candidate_thinking_repair_halfbudget_random15_20260910'),
        ('rlm27-first-candidate-preload-seed10-final', 'Direct RLM · visible training preload seed10',
         'opencode_rlm27_first_candidate_preload_halfbudget_random15_20260910'),
        ('rlm27-watchdog-seed10-final', 'Direct RLM · two-step rescue watchdog seed10',
         'opencode_rlm27_rescue_mutation_watchdog_halfbudget_random15_20260910'),
        ('rlm27-watchdog-seed09-final', 'Direct RLM · two-step rescue watchdog seed09',
         'opencode_rlm27_rescue_mutation_watchdog_halfbudget_seed09_random15_20260910'),
        ('rlm27-medium-seed10-final', 'Direct RLM · medium reasoning with full output seed10',
         'opencode_rlm27_first_candidate_medium_halfbudget_random15_20260910'),
        ('rlm27-medium-seed09-final', 'Direct RLM · medium reasoning with full output seed09',
         'opencode_rlm27_first_candidate_medium_halfbudget_seed09_random15_20260910'),
        ('rlm27-outer-airv-seed10-final', 'Direct RLM · continuous AIRV max2 seed10',
         'opencode_rlm27_first_candidate_outer_airv_max2_halfbudget_random15_20260910'),
        ('rlm27-first-candidate-step3-seed09-final', 'Direct RLM · provisional code after three steps seed09',
         'opencode_rlm27_first_candidate_step3_halfbudget_seed09_random15_20260910'),
        ('rlm27-first-candidate-step3-seed10-final', 'Direct RLM · provisional code after three steps seed10',
         'opencode_rlm27_first_candidate_step3_halfbudget_random15_20260910'),
        ('rlm27-first-candidate-preload-seed09-final', 'Direct RLM · visible training preload seed09',
         'opencode_rlm27_first_candidate_preload_halfbudget_seed09_random15_20260910'),
        ('rlm27-partial-salvage-seed10-final', 'Direct RLM · partial candidate salvage · strict main seed10',
         'opencode_rlm27_partial_candidate_salvage_halfbudget_random15_20260910'),
        ('rlm27-first-candidate-seed09-final', 'Direct RLM · first candidate then thinking repair seed09',
         'opencode_rlm27_first_candidate_thinking_repair_halfbudget_seed09_random15_20260910'),
    ):
        control = ROOT / 'eval_out' / run_id
        archive = Path('/media/jcole75/8T/arc2026-runs') / run_id
        item = _score_timeline_direct_rlm_curve(
            control=control, run_id=run_id, series_id=series_id,
            label=label, expected_ids=expected_ids, query_count=query_count,
            archive=archive, notes=notes,
        )
        if item is not None:
            series.append(item)
    for full_control, expected_run_id, series_id, label, status in (
        (
            KAGGLE_FULL_EVAL_CONTROL,
            'opencode_public2h_c16_bounded_20260919',
            'kaggle-l4-public120-c16-bounded-20260919',
            'Kaggle L4 public120 · c16 bounded · Sep 19',
            'complete',
        ),
        (
            KAGGLE_LEGACY_FULL_EVAL_CONTROL,
            'opencode_kaggle_l4_full_eval_c16_20260909',
            'kaggle-l4-full120-c16',
            'Kaggle L4 public120 · c16 · Sep 9',
            'budget_censored',
        ),
    ):
        full_curve_path = full_control / 'HOST_SCORE_CURVE.json'
        full_curve = read(full_curve_path)
        full_score = read(full_control / 'HOST_FINAL_SCORE.json')
        if (not isinstance(full_curve, dict) or not isinstance(full_score, dict)
                or full_score.get('run_id') != expected_run_id
                or full_curve.get('task_count') != full_score.get('task_count')
                or full_score.get('task_count') != 120
                or full_curve.get('source_sha256', {}).get('panel')
                != full_score.get('hashes', {}).get('panel_sha256')):
            notes.append(f'{label}: score-curve identity check failed.')
            continue
        points = _score_timeline_points(full_curve.get('points'), denominator=120)
        if points:
            series.append(_score_timeline_series(
                series_id=series_id, label=label, hardware='L4',
                run_id=full_score['run_id'], status=status,
                points=points, query_count=172, panel_task_count=120,
                basis=(
                    'Visible-public, host-scored immutable checkpoints; full120 denominator; '
                    'no hidden competition rerun and no leaderboard score'
                ),
                source_path=full_curve_path,
                elapsed_seconds=full_score.get('timing', {}).get('startup_inclusive_elapsed_seconds'),
                score_status='host_scored', history_available=True))
    l4 = _score_timeline_l4(expected_ids, query_count, notes)
    if l4 is not None:
        series.append(l4)
    return {
        'schema_version': SCORE_TIMELINES_SCHEMA,
        'generated_utc': datetime.utcnow().isoformat() + 'Z',
        'panel_task_count': SCORE_TIMELINE_TASK_COUNT,
        'query_count': query_count,
        'panel_ids': list(expected_ids),
        'series': series,
        'notes': notes,
    }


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


def _triage_solver_budgeted_specs():
    """Return the receipt-bound budgeted ordinary-RLM arm paths.

    The queue is shared and sequential, but each arm has an independent
    prepared plan and archive.  Keep the run identity at the arm level so a
    stale result from either seed cannot be promoted into the other arm.
    """
    specs = []
    for item in TRIAGE_SOLVER_BUDGETED_ARMS:
        seed = int(item['seed'])
        run_id = str(item['run_id'])
        prepared_seed = Path(TRIAGE_SOLVER_BUDGETED_PREPARED) / f'seed{seed}'
        observer_control = (
            Path(TRIAGE_SOLVER_BUDGETED_OBSERVER_ROOT) / f'seed{seed}' / 'control'
        )
        specs.append({
            **item,
            'seed': seed,
            'run_id': run_id,
            'prepared_seed': prepared_seed,
            'control': Path(TRIAGE_SOLVER_BUDGETED_CONTROL_ROOT) / run_id,
            'archive': Path(TRIAGE_SOLVER_BUDGETED_ARCHIVE_ROOT) / run_id,
            'observer_control': observer_control,
            'budgeted': True,
            'queue_dispatch': TRIAGE_SOLVER_BUDGETED_QUEUE_DISPATCH,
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
    budget_result_candidates = (
        spec['archive'] / 'BUDGET_RESULT.json',
        spec['control'] / 'BUDGET_RESULT.json',
        spec['prepared_seed'] / 'BUDGET_RESULT.json',
    )
    budget_result_path = next(
        (p for p in budget_result_candidates if p.is_file()),
        budget_result_candidates[-1],
    )
    budget_terminal = _triage_shadow_marker(spec['archive'], 'TERMINAL') or _triage_shadow_marker(
        spec['archive'], 'TERMINAL.json'
    )
    raw_budget_results = [(path, read(path)) for path in budget_result_candidates if path.is_file()]
    budget_result = next(
        (
            value for path, value in raw_budget_results
            if isinstance(value, dict)
            and value.get('run_id') == spec['run_id']
            and value.get('plan_sha256') == plan_digest
            and str(value.get('status') or '').strip().lower() in {
                'natural_complete', 'budget_censored', 'infrastructure_failure',
            }
        ),
        raw_budget_results[0][1] if raw_budget_results else None,
    )
    # Prefer a matching archive/control result when several synchronized
    # copies exist.  A stale first copy must not hide a valid result.
    matching_budget_path = next(
        (
            path for path, value in raw_budget_results
            if isinstance(value, dict)
            and value.get('run_id') == spec['run_id']
            and value.get('plan_sha256') == plan_digest
            and str(value.get('status') or '').strip().lower() in {
                'natural_complete', 'budget_censored', 'infrastructure_failure',
            }
        ),
        None,
    )
    if matching_budget_path is not None:
        budget_result_path = matching_budget_path
    budget_result_status = (
        str(budget_result.get('status') or '').strip().lower()
        if isinstance(budget_result, dict) else ''
    )
    budget_result_valid = bool(
        spec.get('budgeted') is True
        and isinstance(budget_result, dict)
        and budget_result.get('run_id') == spec['run_id']
        and budget_result.get('plan_sha256') == plan_digest
        and isinstance(budget_terminal, dict)
        and budget_result_status in {
            'natural_complete', 'budget_censored', 'infrastructure_failure',
        }
    )
    queue_dispatch_path = spec.get('queue_dispatch')
    queue_dispatch = read(queue_dispatch_path) if queue_dispatch_path else None
    queue_dispatch_present = bool(queue_dispatch_path and Path(queue_dispatch_path).is_file())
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
        or queue_dispatch_present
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
        'queue_dispatch': queue_dispatch if isinstance(queue_dispatch, dict) else None,
        'queue_dispatch_path': str(queue_dispatch_path) if queue_dispatch_path else None,
        'queue_dispatch_present': queue_dispatch_present,
        'budget_result': budget_result if isinstance(budget_result, dict) else None,
        'budget_result_path': budget_result_path,
        'budget_result_status': budget_result_status if budget_result_valid else None,
        'budget_result_valid': budget_result_valid,
        'budget_terminal': budget_terminal,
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
    budget_status = data.get('budget_result_status') if spec.get('budgeted') else None
    if budget_status == 'budget_censored':
        # A supervisor budget cutoff is a valid terminal observation with
        # right-censored work.  It must not be collapsed into either a solver
        # failure or a natural completion.
        status, lifecycle = 'budget_censored', 'terminal'
    elif budget_status == 'natural_complete':
        status, lifecycle = 'complete', 'terminal'
    elif budget_status == 'infrastructure_failure':
        status, lifecycle = 'failed', 'terminal'
    elif failed:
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
    def budget_float_matches(key, expected):
        try:
            return math.isclose(float(plan.get(key)), expected, rel_tol=0.0, abs_tol=1e-9)
        except (TypeError, ValueError):
            return False

    budget_plan_valid = bool(
        not spec.get('budgeted')
        or (
            budget_float_matches('solver_budget_seconds', TRIAGE_SOLVER_BUDGET_SECONDS)
            and budget_float_matches('outer_budget_seconds', TRIAGE_SOLVER_BUDGET_SECONDS)
            and budget_float_matches('outer_budget_admission_drain_seconds', TRIAGE_SOLVER_BUDGET_DRAIN_SECONDS)
            and budget_float_matches('hard_startup_inclusive_guard_seconds', TRIAGE_SOLVER_BUDGET_GUARD_SECONDS)
            and plan.get('hard_guard_includes_model_startup') is True
            and plan.get('budget_scope') == 'per-task active solver seconds after admission; outer budget begins at latest task admission plus a 20-second drain; startup-inclusive guard is supervisor-owned'
        )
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
            'development_final' if score_available and status == 'complete' else
            'development_budget_censored' if status == 'budget_censored' and score_available else
            'budget_censored_no_score' if status == 'budget_censored' else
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
        'budgeted': bool(spec.get('budgeted')),
        'budget_result_status': data.get('budget_result_status'),
        'budget_result_valid': data.get('budget_result_valid') is True,
        'budget_result_path': str(data['budget_result_path']),
        'budget_seconds': plan.get('solver_budget_seconds') if spec.get('budgeted') else None,
        'outer_budget_seconds': plan.get('outer_budget_seconds') if spec.get('budgeted') else None,
        'drain_seconds': plan.get('outer_budget_admission_drain_seconds') if spec.get('budgeted') else None,
        'global_guard_seconds': plan.get('hard_startup_inclusive_guard_seconds') if spec.get('budgeted') else None,
        'remote_controller_pid': (data['receipt'] or {}).get('pid'),
        'remote_controller_pid_is_local_evidence': False,
        'queued_marker_present': bool(data['queued_marker']),
        'queue_dispatch_present': data.get('queue_dispatch_present') is True,
        'queue_dispatch_path': data.get('queue_dispatch_path'),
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
            and budget_plan_valid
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
            'budget_scope': plan.get('budget_scope') if spec.get('budgeted') else None,
            'solver_budget_seconds': plan.get('solver_budget_seconds') if spec.get('budgeted') else None,
            'outer_budget_seconds': plan.get('outer_budget_seconds') if spec.get('budgeted') else None,
            'outer_budget_admission_drain_seconds': (
                plan.get('outer_budget_admission_drain_seconds') if spec.get('budgeted') else None
            ),
            'hard_startup_inclusive_guard_seconds': (
                plan.get('hard_startup_inclusive_guard_seconds') if spec.get('budgeted') else None
            ),
        },
        'predecessor': plan.get('predecessor'),
        'observed_unix': (
            (status_doc or {}).get('observed_unix') if isinstance(status_doc, dict)
            else (data['receipt'] or {}).get('created_unix')
        ),
        'lifecycle_marker': (
            'BUDGET_CENSORED' if budget_status == 'budget_censored' else
            'BUDGET_COMPLETE' if budget_status == 'natural_complete' else
            'BUDGET_FAILED' if budget_status == 'infrastructure_failure' else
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
    elif (
        not data['receipt_valid']
        and not data['root_dispatch_valid']
        and not data['queued_marker']
        and not data.get('queue_dispatch_present')
    ):
        arm['dispatch_receipt_reason'] = 'missing_or_unbound'
    elif data.get('budget_result_valid'):
        arm['dispatch_receipt_reason'] = 'budget_result_valid'
    else:
        arm['dispatch_receipt_reason'] = 'valid' if data['receipt_valid'] else 'root_dispatch_or_queued_marker_bound'
    return arm


def triage_solver_development_snapshot(
    *, specs=None, run_id=None, title=None, label=None, source_roots=None,
):
    """Expose a receipt-bound ordinary-RLM pair as a scoreless current card.

    With no arguments this remains the historical CLOCKFIX2 projection used by
    the dashboard and its tests.  The optional arguments let the existing API
    project the separately dispatched budgeted pair without changing the
    schema or allowing a prepared bundle to replace the historical card.
    """
    selected_specs = (
        _triage_solver_clockfix2_specs() if specs is None else list(specs)
    )
    arms = [_triage_solver_clockfix2_arm_snapshot(spec) for spec in selected_specs]
    statuses = [str(arm.get('status')) for arm in arms]
    if any(status == 'running' for status in statuses):
        status, lifecycle = 'running', 'running'
    elif any(status == 'queued' for status in statuses):
        status, lifecycle = 'queued', 'queued'
    elif statuses and all(status in {'complete', 'budget_censored'} for status in statuses):
        status = 'budget_censored' if any(status == 'budget_censored' for status in statuses) else 'complete'
        lifecycle = 'terminal'
    elif any(status == 'failed' for status in statuses):
        status, lifecycle = 'failed', 'terminal'
    elif statuses and all(status == 'prepared' for status in statuses):
        status, lifecycle = 'prepared', 'prepared'
    else:
        status, lifecycle = 'unavailable', 'unavailable'
    plan_valid = bool(arms) and all(arm.get('plan_valid') is True for arm in arms)
    receipt_valid = bool(arms) and all(arm.get('dispatch_receipt_valid') is True for arm in arms)
    model_started = any(arm.get('models_started') is True for arm in arms)
    budgeted = any(spec.get('budgeted') is True for spec in selected_specs)
    budget_result_valid = bool(arms) and all(
        arm.get('budget_result_valid') is True for arm in arms
    ) if budgeted else False
    default_source_roots = {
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
    }
    roots = dict(default_source_roots)
    if isinstance(source_roots, dict):
        roots.update(source_roots)
    resolved_run_id = run_id or 'opencode_task_triage_solver_development15_20260909_clockfix2'
    resolved_title = title or 'DEVELOPMENT · ordinary RLM solver measurement · 2 seeds'
    resolved_label = label or roots.get('label') or TRIAGE_SOLVER_CLOCKFIX2_LABEL
    budget_contract = None
    if budgeted:
        budget_contract = {
            'scope': 'per-task active solver seconds after admission',
            'solver_budget_seconds': TRIAGE_SOLVER_BUDGET_SECONDS,
            'outer_budget_seconds': TRIAGE_SOLVER_BUDGET_SECONDS,
            'outer_budget_anchor': 'latest task admission plus 20-second drain',
            'drain_seconds': TRIAGE_SOLVER_BUDGET_DRAIN_SECONDS,
            'startup_inclusive_guard_seconds': TRIAGE_SOLVER_BUDGET_GUARD_SECONDS,
            'startup_inclusive_guard_owner': 'supervisor',
            'comparison_note': 'No half-time equivalence claim; this is a separately budgeted validation.',
        }
    return {
        'schema_version': 'arc2-triage-solver-development-dashboard-v1',
        'run': 'triagesolverdevelopment',
        'run_id': resolved_run_id,
        'title': resolved_title,
        'label': resolved_label,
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
        'budgeted': budgeted,
        'budget_result_valid': budget_result_valid,
        'budget_contract': budget_contract,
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
        'queue_dispatch_present': any(arm.get('queue_dispatch_present') is True for arm in arms),
        'predecessors': [arm.get('predecessor') for arm in arms],
        'provenance': (
            'Budgeted ordinary text RLM validation on public-evaluation-reassigned '
            'development15 (15 tasks / 20 queries, two seeds). The panel has prior '
            'full120 reference exposure and six known training/collection exposures; '
            'it is not unseen. Shadow-screen results are ignored by the solver. '
            'Each arm has an explicit 1050.2663223743439-second per-task active '
            'solver budget after admission, a 20-second latest-admission drain, and '
            'a 2400-second startup-inclusive supervisor guard. This is not a '
            'half-time equivalence claim. Scores and query labels are unavailable '
            'by contract.'
            if budgeted else
            'Development-only ordinary text RLM measurement on public-evaluation-'
            'reassigned development15 (15 tasks / 20 queries, two seeds). The panel '
            'has prior full120 reference exposure and six known training/collection '
            'exposures; it is not unseen. Shadow-screen results are ignored by the '
            'solver. Scores and query labels are unavailable by contract.'
        ),
        'source': roots,
        'observed_unix': time.time(),
    }


def _triage_solver_budgeted_queue_dispatched():
    """Return true only after the root queue writes its dispatch marker."""
    try:
        return Path(TRIAGE_SOLVER_BUDGETED_QUEUE_DISPATCH).is_file()
    except OSError:
        return False


def triage_solver_development_current_snapshot():
    """Select budgeted validation only after its actual queue dispatch."""
    if not _triage_solver_budgeted_queue_dispatched():
        return triage_solver_development_snapshot()
    return triage_solver_development_snapshot(
        specs=_triage_solver_budgeted_specs(),
        run_id='opencode_task_triage_budgeted15_20260909',
        title='Budgeted ordinary RLM validation · 2 seeds',
        label=TRIAGE_SOLVER_BUDGETED_LABEL,
        source_roots={
            'prepared_root': str(TRIAGE_SOLVER_BUDGETED_PREPARED),
            'control_root': str(TRIAGE_SOLVER_BUDGETED_CONTROL_ROOT),
            'archive_root': str(TRIAGE_SOLVER_BUDGETED_ARCHIVE_ROOT),
            'observer_root': str(TRIAGE_SOLVER_BUDGETED_OBSERVER_ROOT),
            'panel_root': str(TRIAGE_DEVELOPMENT_PANEL_ROOT),
            'label': TRIAGE_SOLVER_BUDGETED_LABEL,
            'dataset_split': 'public_evaluation_reassigned_development',
            'prior_full120_reference_exposure': True,
            'known_training_or_collection_exposure_count': 6,
            'unseen_claim': False,
            'queue_dispatch': str(TRIAGE_SOLVER_BUDGETED_QUEUE_DISPATCH),
        },
    )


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


def _early_hypothesis_external_budget_snapshot(*, control, archive,
                                               expected_run_id, plan_sha256,
                                               lifecycle_status):
    """Expose an explicit external budget without turning its plan into a result.

    ``EXTERNAL_BUDGET_POLICY.json`` records a planned supervisor cutoff.  It
    is deliberately not a lifecycle marker: only the identity-bound result
    written after the supervisor observes the stop may classify the arm as
    censored.  The control and archive roots are both checked because remote
    receipts are synchronized independently from the dashboard control tree.
    """
    roots = []
    for value in (control, archive):
        path = Path(value)
        if path not in roots:
            roots.append(path)

    def first_valid(name, validator):
        for root in roots:
            path = root / name
            try:
                if path.is_symlink() or not path.is_file():
                    continue
            except OSError:
                continue
            value = read(path)
            if isinstance(value, dict) and validator(value):
                return path, value
        return None, None

    def valid_identity(value, *, require_plan=False):
        if value.get('schema') != 'arc-midrun-external-budget-v1':
            return False
        if value.get('run_id') != expected_run_id:
            return False
        if require_plan and value.get('plan_sha256') != plan_sha256:
            return False
        if value.get('plan_sha256') is not None and value.get('plan_sha256') != plan_sha256:
            return False
        try:
            budget = float(value.get('budget_seconds'))
            deadline = float(value.get('deadline_unix'))
        except (TypeError, ValueError):
            return False
        return math.isfinite(budget) and budget > 0 and math.isfinite(deadline)

    policy_path, policy = first_valid(
        'EXTERNAL_BUDGET_POLICY.json',
        lambda value: valid_identity(value),
    )
    result_path, result = first_valid(
        'EXTERNAL_BUDGET_RESULT.json',
        lambda value: valid_identity(value, require_plan=True),
    )
    dispatch_path, dispatch = first_valid(
        'EXTERNAL_BUDGET_DISPATCH.json',
        lambda value: (
            value.get('pid') is not None
            and (value.get('budget_seconds') is None or
                 (policy or {}).get('budget_seconds') is None or
                 value.get('budget_seconds') == (policy or {}).get('budget_seconds'))
        ),
    )
    intent = result or policy
    if not isinstance(intent, dict):
        return {
            'enabled': False, 'planned': False, 'active': False,
            'status': 'unavailable', 'cutoff_status': 'unavailable',
            'terminal_observed': False, 'policy_path': None,
            'dispatch_path': None, 'result_path': None,
            'reason': 'no_valid_external_budget_receipt',
        }

    result_status = str((result or {}).get('status') or '').strip().lower()
    censored_statuses = {
        'externally_budget_censored', 'externally_budget_censored',
        'budget_censored',
    }
    terminal_statuses = censored_statuses | {
        'terminal_before_cutoff', 'natural_complete', 'complete', 'completed',
    }
    result_terminal = bool(result and result_status in terminal_statuses)
    if result_terminal:
        cutoff_status = 'budget_censored' if result_status in censored_statuses else result_status
        state = cutoff_status
    else:
        cutoff_status = 'scheduled'
        state = 'active' if lifecycle_status in {'queued', 'running', 'starting'} else 'scheduled'
    target = intent.get('target') if isinstance(intent.get('target'), dict) else {}
    dispatch_target = dispatch if isinstance(dispatch, dict) else {}
    return {
        'enabled': True,
        'planned': True,
        'active': state == 'active',
        'status': state,
        'cutoff_status': cutoff_status,
        'terminal_observed': result_terminal,
        'budget_seconds': intent.get('budget_seconds'),
        'started_unix': intent.get('started_unix'),
        'deadline_unix': intent.get('deadline_unix'),
        'decision_unix': intent.get('decision_unix'),
        'requested_unix': result.get('requested_unix') if result else None,
        'terminal_unix': result.get('terminal_unix') if result else None,
        'actual_elapsed_seconds': result.get('actual_elapsed_seconds') if result else None,
        'posthoc_policy': intent.get('posthoc_policy'),
        'full_completion_time_available': intent.get('full_completion_time_available'),
        'query_scores_used_for_stopping': intent.get('query_scores_used_for_stopping'),
        'natural_completion': result.get('natural_completion') if result else None,
        'unfinished_tasks_are_not_proven_unsolvable': (
            result.get('unfinished_tasks_are_not_proven_unsolvable') if result else None
        ),
        'reason': intent.get('reason'),
        'target_pid': target.get('pid') or dispatch_target.get('generation_pid'),
        'policy_path': str(policy_path) if policy_path else None,
        'dispatch_path': str(dispatch_path) if dispatch_path else None,
        'result_path': str(result_path) if result_path else None,
        'policy_valid': policy is not None,
        'dispatch_present': dispatch is not None,
        'result_valid': result is not None,
        'note': (
            'Explicit external budget result; the arm was censored before natural completion.'
            if cutoff_status == 'budget_censored' else
            'Planned supervisor cutoff; no completion or failure is claimed until an explicit result receipt.'
        ),
    }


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
    try:
        plan_sha256 = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    except OSError:
        plan_sha256 = snapshot.get('plan_sha256')
    external_budget = _early_hypothesis_external_budget_snapshot(
        control=control, archive=archive, expected_run_id=run_id,
        plan_sha256=plan_sha256, lifecycle_status=snapshot.get('status'),
    )
    snapshot['external_budget'] = external_budget
    snapshot['source']['external_budget'] = external_budget
    if external_budget.get('cutoff_status') == 'budget_censored':
        snapshot.update({
            'status': 'budget_censored', 'lifecycle': 'terminal',
            'state': {'name': 'budget_censored', 'active': False, 'final': True},
            'run_terminal': True, 'terminal_marker_present': True,
            'terminal_observed_unix': external_budget.get('terminal_unix'),
            'budget_status': 'budget_censored',
        })
        for arm in snapshot.get('arms') or []:
            arm.update({
                'status': 'budget_censored', 'run_terminal': True,
                'terminal_marker_present': True,
                'terminal_observed_unix': external_budget.get('terminal_unix'),
                'budget_status': 'budget_censored',
                'external_budget': external_budget,
            })
        for row in snapshot.get('rows') or []:
            if not row.get('ready'):
                row['status'] = 'budget_censored'
    else:
        for arm in snapshot.get('arms') or []:
            arm['external_budget'] = external_budget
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
            'external_budget': snap.get('external_budget'),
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
        elif any(value == 'budget_censored' for value in statuses):
            status = 'budget_censored'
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
    elif status == 'budget_censored':
        pair_warning = 'Treatment was externally budget-censored; its partial score is interim and unfinished tasks are not proven unsolvable.'
    else:
        pair_warning = None
    pair_active = status in {'queued', 'running'}
    pair_terminal = status in {'complete', 'failed', 'terminal_incomplete', 'budget_censored'}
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
        'external_tail_stop': {
            'control': control.get('external_tail_stop'),
            'treatment': treatment.get('external_tail_stop'),
        },
        'external_budget': {
            'control': control.get('external_budget'),
            'treatment': treatment.get('external_budget'),
        },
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
                         'final': treatment['status'] in {'complete', 'failed', 'terminal_incomplete', 'budget_censored'}}
    snapshot['run_terminal'] = snapshot['state']['final']
    snapshot['completed_tasks'] = treatment.get('completed_tasks', 0)
    snapshot['completed_queries'] = treatment.get('available_query_rows')
    snapshot['dispatch_receipt_valid'] = treatment.get('dispatch_receipt_valid', False)
    snapshot['provenance'] = 'Exploratory early-hypothesis treatment with reused native-control reference; not an independent matched replication.'
    snapshot['warning'] = ('Duplicate control skipped before inference. Reference results remain on the native-compaction control card. '
                           'Model-facing settings match, but source snapshots differ; final confirmation requires a fresh matched comparison.')
    if treatment.get('external_budget', {}).get('cutoff_status') == 'budget_censored':
        snapshot['warning'] += (' The treatment was externally budget-censored; its partial score is interim and '
                                'unfinished tasks are not proven unsolvable.')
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


def _native_compaction_external_tail_stop(archive, *, expected_run_id, task_ids):
    """Read the explicit receipt for a manually censored stagnant tail.

    ``COMPLETED`` remains a process-lifecycle marker in this case.  The
    external-stop receipt is the separate evidence that prevents the affected
    task (and its final elapsed time) from being presented as a natural solve
    completion.  Invalid or mismatched receipts are diagnostic only.
    """
    path = Path(archive) / 'EXTERNAL_TAIL_STOP.json'
    base = {
        'present': False,
        'valid': False,
        'path': str(path),
        'status': None,
        'task_id': None,
        'classification': None,
        'reason': None,
        'observed_unix': None,
        'natural_completion_time_claim_allowed': None,
        'final_duration_is_natural_completion': None,
    }
    try:
        if not path.is_file() or path.is_symlink():
            return base
        receipt = read(path)
    except OSError:
        return base
    base['present'] = True
    if not isinstance(receipt, dict):
        base['reason'] = 'receipt_not_object'
        return base
    base.update({
        'status': 'externally_stopped_censored',
        'task_id': receipt.get('task_id'),
        'classification': receipt.get('classification'),
        'reason': receipt.get('reason'),
        'observed_unix': receipt.get('observed_unix'),
        'natural_completion_time_claim_allowed': receipt.get(
            'natural_completion_time_claim_allowed'
        ),
        'final_duration_is_natural_completion': False,
        'signal': receipt.get('signal'),
    })
    expected_tasks = {str(task_id) for task_id in (task_ids or [])}
    valid = (
        receipt.get('schema') == 'opencode-external-tail-stop-v1'
        and receipt.get('run_id') == expected_run_id
        and str(receipt.get('task_id') or '') in expected_tasks
        and receipt.get('classification') == 'externally_censored_stagnant_tail'
        and receipt.get('query_labels_or_scores_used_for_stop') is False
        and receipt.get('natural_completion_time_claim_allowed') is False
    )
    if not valid:
        base['reason'] = 'receipt_binding_or_stop_rule_invalid'
        return base
    base['valid'] = True
    return base


def _native_compaction_execution_token_record(values, *, step_count,
                                               incomplete=True,
                                               cache_available=False,
                                               cache_accounting_incomplete=True,
                                               basis=None):
    """Project normalized raw step counters in the same shape as score usage.

    The treatment execution observer is deliberately lower-bound evidence.  A
    ``step_finish`` record can omit a final HTTP/helper or compaction charge,
    so this helper never marks its result exact even when every observed step
    had a complete token object.
    """
    values = values if isinstance(values, dict) else {}
    prompt = values.get('prompt_tokens')
    completion = values.get('completion_tokens')
    total = values.get('total_tokens')
    numeric = lambda value: (
        isinstance(value, (int, float)) and not isinstance(value, bool)
    )
    available = bool(step_count and any(
        numeric(values.get(key)) for key in (
            'prompt_tokens', 'completion_tokens', 'total_tokens',
        )
    ))
    result = {
        'available': available,
        'exact': False,
        'incomplete': bool(incomplete),
        'prompt': prompt if numeric(prompt) else None,
        'completion': completion if numeric(completion) else None,
        'total': total if numeric(total) else None,
        'values': dict(values) if available else {},
        'step_count': int(step_count or 0),
        'cache_available': bool(cache_available),
        'cache_accounting_incomplete': bool(cache_accounting_incomplete),
        'basis': basis or (
            'deduplicated native step_finish counters; completed-step lower bound'
        ),
    }
    return result


def _native_compaction_execution_observation(*, expected_run_id,
                                             expected_plan_sha256, task_ids):
    """Read the immutable treatment execution observation, label-free.

    The observer file is a bounded metadata mirror, rather than a score file:
    it contains per-task ``step_finish`` token counters and stable ``part_id``
    values but no solver output or test labels.  Bind every use to the exact
    treatment run, plan hash, and frozen task set.  Per-part deduplication is
    done here so the dashboard cannot add a raw stream and a summary of that
    stream twice.
    """
    path = Path(RLM_NATIVE_COMPACTION_TREATMENT_EXECUTION_OBSERVATION)
    empty = {
        'present': False,
        'valid': False,
        'path': str(path),
        'source_sha256': None,
        'schema': None,
        'run_id': expected_run_id,
        'plan_sha256': expected_plan_sha256,
        'observed_unix': None,
        'started_unix': None,
        'query_labels_read': None,
        'scope': None,
        'task_count': 0,
        'expected_task_count': len({str(task_id) for task_id in (task_ids or [])}),
        'deduplicated_step_count': 0,
        'duplicate_step_count': 0,
        'malformed_step_count': 0,
        'tasks': {},
        'aggregate': None,
        'incomplete': True,
        'reason': 'not_present',
    }
    if expected_run_id != RLM_NATIVE_COMPACTION_TREATMENT_NAME:
        empty['reason'] = 'run_not_treatment'
        return empty
    try:
        if not path.is_file() or path.is_symlink():
            return empty
        raw_bytes = path.read_bytes()
        payload = json.loads(raw_bytes.decode('utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        empty['present'] = path.exists()
        empty['reason'] = 'unreadable:' + type(exc).__name__
        return empty
    empty['present'] = True
    empty['source_sha256'] = hashlib.sha256(raw_bytes).hexdigest()
    if not isinstance(payload, dict):
        empty['reason'] = 'observation_not_object'
        return empty
    empty.update({
        'schema': payload.get('schema'),
        'run_id': payload.get('run_id'),
        'plan_sha256': payload.get('plan_sha256'),
        'observed_unix': payload.get('observed_unix'),
        'started_unix': payload.get('started_unix'),
        'query_labels_read': payload.get('query_labels_read'),
        'scope': payload.get('scope'),
    })
    expected_ids = {str(task_id) for task_id in (task_ids or [])}
    raw_tasks = payload.get('tasks')
    actual_ids = {
        str(item.get('task_id')) for item in raw_tasks
        if isinstance(item, dict) and item.get('task_id') is not None
    } if isinstance(raw_tasks, list) else set()
    bound = (
        payload.get('schema') == 'arc-native-treatment-execution-observation-v1'
        and payload.get('run_id') == expected_run_id
        and payload.get('plan_sha256') == expected_plan_sha256
        and payload.get('query_labels_read') is False
        and isinstance(raw_tasks, list)
        and len(raw_tasks) == len(expected_ids)
        and actual_ids == expected_ids
    )
    if not bound:
        empty['reason'] = 'observation_binding_invalid'
        return empty

    value_keys = (
        'prompt_tokens', 'prompt_tokens_uncached', 'cached_prompt_tokens',
        'cache_write_tokens', 'completion_tokens', 'uncached_total_tokens',
        'total_tokens', 'reasoning_tokens',
    )
    aggregate_values = {key: 0 for key in value_keys}
    seen_parts = set()
    task_usage = {}
    duplicate_steps = 0
    malformed_steps = 0
    deduplicated_steps = 0
    cache_observed = False
    cache_incomplete = False
    for task in raw_tasks:
        task_id = str(task.get('task_id'))
        task_values = {key: 0 for key in value_keys}
        task_steps = task.get('steps')
        if not isinstance(task_steps, list):
            task_steps = []
            malformed_steps += 1
        task_duplicates = 0
        task_malformed = 0
        task_count = 0
        task_cache_observed = False
        task_cache_incomplete = False
        for step in task_steps:
            if not isinstance(step, dict):
                malformed_steps += 1
                task_malformed += 1
                continue
            part_id = step.get('part_id')
            if not isinstance(part_id, str) or not part_id:
                malformed_steps += 1
                task_malformed += 1
                continue
            if part_id in seen_parts:
                duplicate_steps += 1
                task_duplicates += 1
                continue
            token_data = step.get('tokens')
            normalized = _native_repl_token_values(token_data)
            if normalized is None:
                malformed_steps += 1
                task_malformed += 1
                continue
            seen_parts.add(part_id)
            task_count += 1
            deduplicated_steps += 1
            task_cache_observed = task_cache_observed or normalized.get('cache_available', False)
            task_cache_incomplete = task_cache_incomplete or normalized.get(
                'cache_accounting_incomplete', True
            )
            cache_observed = cache_observed or normalized.get('cache_available', False)
            cache_incomplete = cache_incomplete or normalized.get(
                'cache_accounting_incomplete', True
            )
            normalized_values = normalized.get('values') or {}
            for key in value_keys:
                value = normalized_values.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    task_values[key] += value
                    aggregate_values[key] += value
        task_usage[task_id] = _native_compaction_execution_token_record(
            task_values,
            step_count=task_count,
            incomplete=True,
            cache_available=task_cache_observed,
            cache_accounting_incomplete=(task_cache_incomplete or bool(task_malformed or task_duplicates)),
            basis=(
                'deduplicated native step_finish counters for task; '
                'completed-step lower bound'
            ),
        )
        task_usage[task_id].update({
            'malformed_step_count': task_malformed,
            'duplicate_step_count': task_duplicates,
        })
    aggregate = _native_compaction_execution_token_record(
        aggregate_values,
        step_count=deduplicated_steps,
        incomplete=True,
        cache_available=cache_observed,
        cache_accounting_incomplete=(cache_incomplete or bool(malformed_steps or duplicate_steps)),
        basis=(
            'deduplicated native step_finish counters across the full frozen '
            'treatment panel; completed-step token lower bound including the '
            'externally censored task'
        ),
    )
    empty.update({
        'valid': True,
        'reason': 'verified',
        'task_count': len(task_usage),
        'deduplicated_step_count': deduplicated_steps,
        'duplicate_step_count': duplicate_steps,
        'malformed_step_count': malformed_steps,
        'tasks': task_usage,
        'aggregate': aggregate,
        'incomplete': True,
    })
    return empty


def _native_compaction_apply_execution_observation(snapshot, observation):
    """Merge missing task usage from a bound raw observation into one arm.

    The host score remains authoritative for all recorded task rows.  Raw
    counters are used only for tasks whose score record has no token usage; if
    the score aggregate already covers the raw observation, no addition is
    made.  This keeps repeated dashboard polls idempotent and prevents a later
    score update from being double-counted.
    """
    if not isinstance(snapshot, dict) or not isinstance(observation, dict):
        return snapshot
    if not observation.get('valid') or not isinstance(observation.get('tasks'), dict):
        return snapshot
    aggregate = observation.get('aggregate') if isinstance(observation.get('aggregate'), dict) else {}
    observed_total = aggregate.get('total')
    existing_tokens = snapshot.get('tokens') if isinstance(snapshot.get('tokens'), dict) else {}
    existing_total = existing_tokens.get('total')
    numeric = lambda value: (
        isinstance(value, (int, float)) and not isinstance(value, bool)
    )
    rows = snapshot.get('rows') if isinstance(snapshot.get('rows'), list) else []
    rows_by_id = {str(row.get('task_id')): row for row in rows if isinstance(row, dict)}
    missing_ids = []
    observed_usable_ids = []
    for task_id, usage in observation['tasks'].items():
        if not isinstance(usage, dict) or not usage.get('available'):
            continue
        observed_usable_ids.append(str(task_id))
        row = rows_by_id.get(str(task_id))
        if row is None:
            missing_ids.append(str(task_id))
            continue
        row_tokens = row.get('tokens') if isinstance(row.get('tokens'), dict) else {}
        row_has_usage = bool(
            row_tokens.get('available') and numeric(row_tokens.get('total'))
        )
        if not row_has_usage:
            row['tokens'] = dict(usage)
            row['tokens_available'] = True
            row['token_usage_incomplete'] = True
            row['observed_execution_usage'] = True
            row['token_usage_basis'] = usage.get('basis')
            missing_ids.append(str(task_id))
    # The full raw observation may already be represented by an aggregate
    # score file even while a row is still being copied.  Only add a missing
    # task when the aggregate has not explicitly covered the observed task set.
    # A larger unrelated aggregate is not proof that the censored task was
    # counted, so the task rows and measured-task declaration take precedence.
    aggregate_covered = (
        (bool(observed_usable_ids) and not missing_ids)
        or (
            numeric(existing_tokens.get('measured_completed_tasks'))
            and existing_tokens.get('measured_completed_tasks') >= len(observed_usable_ids)
        )
        or (
            numeric(existing_total) and numeric(observed_total)
            and existing_total == observed_total
        )
    )
    if aggregate_covered:
        missing_ids = []
    added_values = {key: 0 for key in (
        'prompt_tokens', 'prompt_tokens_uncached', 'cached_prompt_tokens',
        'cache_write_tokens', 'completion_tokens', 'uncached_total_tokens',
        'total_tokens', 'reasoning_tokens',
    )}
    if not aggregate_covered:
        for task_id in missing_ids:
            values = (observation['tasks'][task_id].get('values') or {})
            for key in added_values:
                value = values.get(key)
                if numeric(value):
                    added_values[key] += value
    if missing_ids and any(numeric(value) for value in added_values.values()):
        merged = dict(existing_tokens)
        number_or_zero = lambda value: value if numeric(value) else 0
        base_values = {
            'prompt_tokens': number_or_zero(existing_tokens.get('prompt')),
            'prompt_tokens_uncached': number_or_zero(existing_tokens.get('prompt')),
            'completion_tokens': number_or_zero(existing_tokens.get('completion')),
            'uncached_total_tokens': (
                number_or_zero(existing_tokens.get('prompt'))
                + number_or_zero(existing_tokens.get('completion'))
            ),
            'total_tokens': number_or_zero(existing_tokens.get('total')),
            'reasoning_tokens': 0,
        }
        for key in ('cached_prompt_tokens', 'cache_write_tokens'):
            if numeric(existing_tokens.get(key)):
                base_values[key] = existing_tokens[key]
        merged['prompt'] = base_values['prompt_tokens'] + added_values['prompt_tokens']
        merged['completion'] = base_values['completion_tokens'] + added_values['completion_tokens']
        merged['total'] = base_values['total_tokens'] + added_values['total_tokens']
        merged['available'] = True
        merged['exact'] = False
        merged['incomplete'] = True
        merged['observed_execution_usage'] = True
        merged['observed_task_count'] = len(observation['tasks'])
        merged['observed_tasks_with_usage'] = sum(
            1 for usage in observation['tasks'].values()
            if isinstance(usage, dict) and usage.get('available')
        )
        merged['added_task_ids'] = missing_ids
        merged['source_path'] = observation.get('path')
        merged['source_sha256'] = observation.get('source_sha256')
        merged['basis'] = (
            str(existing_tokens.get('basis') or 'host-side task token counters')
            + '; plus bound archived native step_finish counters for '
            + ', '.join(missing_ids)
            + '; deduplicated per part_id; completed-step lower bound'
        )
        merged['token_observation'] = {
            'path': observation.get('path'),
            'source_sha256': observation.get('source_sha256'),
            'deduplicated_step_count': observation.get('deduplicated_step_count'),
            'duplicate_step_count': observation.get('duplicate_step_count'),
            'malformed_step_count': observation.get('malformed_step_count'),
            'task_count': observation.get('task_count'),
        }
        snapshot['tokens'] = merged
        snapshot['total_tokens'] = merged.get('total')
        observed_count = merged.get('observed_task_count')
        snapshot['tokens_per_observed_task'] = (
            merged.get('total') / observed_count
            if numeric(merged.get('total')) and isinstance(observed_count, int) and observed_count > 0
            else None
        )
    elif aggregate_covered:
        # Still expose the row-level archive evidence when the score aggregate
        # has caught up, but make clear that it was not added a second time.
        tokens = dict(existing_tokens)
        tokens['observed_execution_usage'] = True
        tokens['observed_task_count'] = len(observation['tasks'])
        tokens['observed_tasks_with_usage'] = sum(
            1 for usage in observation['tasks'].values()
            if isinstance(usage, dict) and usage.get('available')
        )
        tokens['observation_already_included'] = True
        tokens['source_path'] = observation.get('path')
        tokens['source_sha256'] = observation.get('source_sha256')
        snapshot['tokens'] = tokens
        observed_count = tokens.get('observed_task_count')
        snapshot['tokens_per_observed_task'] = (
            tokens.get('total') / observed_count
            if numeric(tokens.get('total')) and isinstance(observed_count, int) and observed_count > 0
            else None
        )
    for arm in snapshot.get('arms') or []:
        if not isinstance(arm, dict):
            continue
        arm['execution_observation'] = observation
        arm['tokens'] = snapshot.get('tokens', arm.get('tokens'))
        arm['total_tokens'] = (arm.get('tokens') or {}).get('total')
        arm['tokens_per_observed_task'] = snapshot.get('tokens_per_observed_task')
        arm['observed_execution_usage'] = bool(missing_ids or aggregate_covered)
    snapshot['execution_observation'] = observation
    snapshot['observed_execution_usage'] = bool(missing_ids or aggregate_covered)
    snapshot['token_observation_added_task_ids'] = missing_ids
    return snapshot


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
    external_tail_stop = _native_compaction_external_tail_stop(
        archive,
        expected_run_id=run_id,
        task_ids=(snapshot.get('source') or {}).get('task_ids') or plan.get('task_ids'),
    )
    snapshot['external_tail_stop'] = external_tail_stop
    snapshot['source']['external_tail_stop'] = external_tail_stop
    if external_tail_stop.get('valid'):
        stop_task_id = str(external_tail_stop.get('task_id'))
        stop_row = next(
            (row for row in snapshot.get('rows') or []
             if str(row.get('task_id')) == stop_task_id),
            None,
        )
        recorded_stop_as_complete = bool(
            isinstance(stop_row, dict)
            and (stop_row.get('ready') is True or stop_row.get('status') == 'complete')
        )
        recorded_completed_tasks = int(snapshot.get('completed_tasks') or 0)
        snapshot['externally_censored_tasks'] = 1
        snapshot['naturally_completed_tasks'] = max(
            0, recorded_completed_tasks - (1 if recorded_stop_as_complete else 0)
        )
        snapshot['completed_tasks_basis'] = (
            'completed task records; externally censored task is broken out '
            'from natural completion count'
        )
        stop_warning = (
            f'Externally stopped / censored task {stop_task_id}; '
            'final duration is the external stop time, not natural completion.'
        )
        snapshot['externally_censored'] = True
        snapshot['natural_completion_time_claim_allowed'] = False
        snapshot['final_duration_is_natural_completion'] = False
        snapshot['duration_basis'] = 'external stop time; not natural completion'
        snapshot['warning'] = (str(snapshot.get('warning') or '') + ' ' + stop_warning).strip()
        if snapshot.get('status') in {
            'complete', 'failed', 'terminal_incomplete', 'provider_interrupted',
        }:
            snapshot['status'] = 'externally_stopped_censored'
            snapshot['state'] = {
                'name': 'externally_stopped_censored',
                'active': False,
                'final': True,
            }
        for row in snapshot.get('rows') or []:
            if str(row.get('task_id')) != stop_task_id:
                continue
            row.update({
                'status': 'externally_stopped_censored',
                'external_tail_stop': True,
                'externally_censored': True,
                'natural_completion_time_claim_allowed': False,
                'final_duration_is_natural_completion': False,
                'warning': stop_warning,
            })
        for arm in snapshot.get('arms') or []:
            arm['external_tail_stop'] = external_tail_stop
            arm['externally_censored'] = True
            arm['natural_completion_time_claim_allowed'] = False
            arm['final_duration_is_natural_completion'] = False
            arm['duration_basis'] = 'external stop time; not natural completion'
            if arm.get('status') in {
                'complete', 'failed', 'terminal_incomplete', 'provider_interrupted',
            }:
                arm['status'] = 'externally_stopped_censored'
            for row in arm.get('rows') or []:
                if str(row.get('task_id')) == stop_task_id:
                    row.update({
                        'status': 'externally_stopped_censored',
                        'external_tail_stop': True,
                        'externally_censored': True,
                        'natural_completion_time_claim_allowed': False,
                        'final_duration_is_natural_completion': False,
                        'warning': stop_warning,
                    })
    else:
        snapshot['externally_censored_tasks'] = 0
        snapshot['naturally_completed_tasks'] = int(snapshot.get('completed_tasks') or 0)
        snapshot['completed_tasks_basis'] = 'completed task records; no external censoring receipt'
    for arm in snapshot.get('arms') or []:
        if isinstance(arm, dict):
            arm['externally_censored_tasks'] = snapshot['externally_censored_tasks']
            arm['naturally_completed_tasks'] = snapshot['naturally_completed_tasks']
            arm['completed_tasks_basis'] = snapshot['completed_tasks_basis']
    execution_observation = _native_compaction_execution_observation(
        expected_run_id=run_id,
        expected_plan_sha256=snapshot.get('plan_sha256'),
        task_ids=(snapshot.get('source') or {}).get('task_ids') or plan.get('task_ids'),
    )
    snapshot['execution_observation'] = execution_observation
    snapshot['source']['execution_observation'] = {
        key: execution_observation.get(key)
        for key in (
            'present', 'valid', 'path', 'source_sha256', 'task_count',
            'deduplicated_step_count', 'duplicate_step_count',
            'malformed_step_count', 'incomplete', 'reason',
        )
    }
    if role == 'treatment':
        _native_compaction_apply_execution_observation(snapshot, execution_observation)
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
        elif any(value == 'externally_stopped_censored' for value in statuses):
            status = 'externally_stopped_censored'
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
    external_stops = [
        arm.get('external_tail_stop') for arm in (control, treatment)
        if isinstance(arm.get('external_tail_stop'), dict)
        and arm.get('external_tail_stop', {}).get('valid')
    ]
    if external_stops:
        stop = external_stops[0]
        pair_warning = (
            (pair_warning + ' ' if pair_warning else '')
            + 'Externally stopped / censored task '
            + str(stop.get('task_id'))
            + '; final duration is the external stop time, not natural completion.'
        )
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
    pair_terminal = status in {
        'complete', 'failed', 'terminal_incomplete', 'externally_stopped_censored',
    }
    per_arm_expected_tasks = task_count
    per_arm_expected_queries = query_count
    pair_expected_tasks = per_arm_expected_tasks * len(arm_snapshots)
    pair_expected_queries = per_arm_expected_queries * len(arm_snapshots)
    pair_completed_tasks = sum(
        int(arm.get('completed_tasks') or 0) for arm in (control, treatment)
    )
    pair_completed_queries = sum(
        int(arm.get('completed_queries') or 0) for arm in (control, treatment)
    )
    pair_naturally_completed_tasks = sum(
        int(arm.get('naturally_completed_tasks') or 0)
        for arm in (control, treatment)
    )
    pair_externally_censored_tasks = sum(
        int(arm.get('externally_censored_tasks') or 0)
        for arm in (control, treatment)
    )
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
        # Pair-level counters aggregate the two independent arms.  The
        # per-arm denominator remains explicit below so 29 completed records
        # cannot be mistaken for a 29/15 single-arm result.
        'expected_tasks': pair_expected_tasks,
        'completed_tasks': pair_completed_tasks,
        'expected_queries': pair_expected_queries,
        'completed_queries': pair_completed_queries,
        'pair_expected_tasks': pair_expected_tasks,
        'pair_completed_tasks': pair_completed_tasks,
        'pair_expected_queries': pair_expected_queries,
        'pair_completed_queries': pair_completed_queries,
        'per_arm_expected_tasks': per_arm_expected_tasks,
        'per_arm_expected_queries': per_arm_expected_queries,
        'per_arm_completed_tasks': {
            'control': control.get('completed_tasks'),
            'treatment': treatment.get('completed_tasks'),
        },
        'per_arm_naturally_completed_tasks': {
            'control': control.get('naturally_completed_tasks'),
            'treatment': treatment.get('naturally_completed_tasks'),
        },
        'per_arm_externally_censored_tasks': {
            'control': control.get('externally_censored_tasks'),
            'treatment': treatment.get('externally_censored_tasks'),
        },
        'naturally_completed_tasks': pair_naturally_completed_tasks,
        'externally_censored_tasks': pair_externally_censored_tasks,
        'completed_tasks_basis': (
            'pair completed task records; natural completion and external '
            'censoring are reported separately'
        ),
        'per_arm_completed_queries': {
            'control': control.get('completed_queries'),
            'treatment': treatment.get('completed_queries'),
        },
        'denominator_basis': 'pair aggregate = two independent arms; each arm is 15 tasks / 23 queries',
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
        # Token accounting is intentionally per arm.  Summing two matched
        # arms into a pair total would make the value easy to mistake for one
        # solver run, so expose the treatment's archived tail through this
        # explicit map instead.
        'tokens_by_arm': {
            'control': control.get('tokens'),
            'treatment': treatment.get('tokens'),
        },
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
        elif path == '/api/rlvr-summary':
            body = json.dumps(rlvr_public_snapshot()).encode()
            content_type = 'application/json'
        elif path == '/api/rlvr-public15-current':
            live_path = Path(__file__).resolve().parents[1] / 'eval_out/rlvr_public15_live.json'
            body = live_path.read_bytes() if live_path.exists() else b'{"arms":[]}'
            content_type = 'application/json'
        elif path == '/api/qwen38-gh200-current':
            body = qwen38_snapshot_body()
            content_type = 'application/json'
        elif path == '/api/qwen38-gh200-task':
            query = parse_qs(urlsplit(self.path).query)
            try:
                body = json.dumps(qwen38_gh200_detail(query.get('arm', [''])[0],
                                                       query.get('task', [''])[0])).encode()
            except ValueError:
                self.send_error(400, 'Invalid task selection')
                return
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
        elif path in ('/api/gh200-teacher-analysis-9b-current',
                      '/api/teacher-analysis-to-9b-current'):
            body = json.dumps(teacher_analysis_to_9b_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/gh200-teacher-analysis-27b-current',
                      '/api/teacher-analysis-to-27b-current'):
            body = json.dumps(teacher_analysis_to_27b_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/gh200-teacher-analysis-27b-toolfirst-current',
                      '/api/teacher-analysis-to-27b-toolfirst-current'):
            body = json.dumps(teacher_analysis_to_27b_toolfirst_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/gh200-teacher-analysis-27b-recovery-current',
                      '/api/teacher-analysis-to-27b-recovery-current'):
            body = json.dumps(teacher_analysis_to_27b_recovery_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/gh200-rlm27-earlycode-recovery-current',
                      '/api/rlm27-earlycode-recovery-current'):
            body = json.dumps(rlm27_earlycode_recovery_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/triage-shadow-screen-current',
                      '/api/opencode-task-triage-shadow-screen-current'):
            body = json.dumps(triage_shadow_screen_snapshot()).encode()
            content_type = 'application/json'
        elif path == '/api/opencode-original-active':
            body = json.dumps(original_active_snapshot()).encode()
            content_type = 'application/json'
        elif path == '/api/opencode-rlm30-current':
            body = json.dumps(rlm30_current_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/opencode-original-full120-current',
                      '/api/original-full120-stage1200'):
            body = json.dumps(original_full120_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/opencode-original-current-source-random15',
                      '/api/original-current-source-random15'):
            body = json.dumps(original_current_source_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/triage-solver-development-current',
                      '/api/opencode-task-triage-solver-development-current'):
            body = json.dumps(triage_solver_development_current_snapshot()).encode()
            content_type = 'application/json'
        elif path in ('/api/kaggle-l4-full-eval-current',
                      '/api/opencode-kaggle-l4-full-eval-current'):
            body = json.dumps(kaggle_full_eval_snapshot()).encode()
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
        elif path == '/api/score-timelines':
            body = score_timelines_body()
            content_type = 'application/json'
        elif path == '/opencode-score-timelines.js':
            body = (ROOT / 'dashboard/opencode-score-timelines.js').read_bytes()
            content_type = 'application/javascript; charset=utf-8'
        elif path == '/opencode-recent-score-chart.js':
            body = (ROOT / 'dashboard/opencode-recent-score-chart.js').read_bytes()
            content_type = 'application/javascript; charset=utf-8'
        elif path in ('/', '/grouped.html', '/grouped-encodings.html'):
            current = parse_qs(urlsplit(self.path).query).get('view') == ['current']
            body = (ROOT / ('dashboard/opencode-live.html' if current else 'dashboard/opencode-encodings.html')).read_bytes()
            if current:
                live_path = ROOT / 'eval_out/rlvr_public15_live.json'
                if live_path.exists():
                    payload = live_path.read_bytes().replace(b'<', b'\\u003c')
                    body = body.replace(b'/*LIVE_SNAPSHOT*/null', payload)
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
