#!/usr/bin/env bash
set -Eeuo pipefail

# One local ARC-2 holdout30 adaptation. The RTX 3090 cannot fit physical
# batch 32; construct the ARC batch at 32, then slice into four microbatches.
ROOT=/home/jcole75/arc2026/drm/DenoisingRecursionModels
PY=/home/jcole75/arc2026/.venv/bin/python
RUN=/home/jcole75/arc2026-local-runs/drm_w2048_step1800k_g15_s2000_logical32_m8a4_airv32_holdout30_20260924
PANEL=/home/jcole75/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test
SOURCE=/media/jcole75/8T/arc2026-models/drm/w2048_standard_continuation_step1800k_20260814/step_1800000
SOURCE_SHA=753e0d70c7f58b687fd7b92da6abdc1802cb952875c90b465ef622a9072b3825
CHALLENGES_SHA=5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c
SOLUTIONS_SHA=ca0548b3aee390a1d4b3f5e668f3da58692adce64d23bf730bec30be3ee83c58

mkdir -p "$RUN/suite"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "W2048 g15 run already active" >&2; exit 1; }
if [[ -f "$RUN/COMPLETE" ]]; then
  echo "W2048 g15 run already complete"
  exit 0
fi
exec > >(tee -a "$RUN/run.log") 2>&1
on_error() {
  local status=$?
  printf '%s status=%s\n' "$(date -Is)" "$status" > "$RUN/FAILED"
  echo "[$(date -Is)] W2048 g15 run failed: $status" >&2
  exit "$status"
}
trap on_error ERR

test -x "$PY" && test -s "$SOURCE"
test "$(sha256sum "$SOURCE" | cut -d ' ' -f 1)" = "$SOURCE_SHA"
test "$(sha256sum "$PANEL/arc-agi-2_evaluation_holdout30_challenges.json" | cut -d ' ' -f 1)" = "$CHALLENGES_SHA"
test "$(sha256sum "$PANEL/arc-agi-2_evaluation_holdout30_solutions.json" | cut -d ' ' -f 1)" = "$SOLUTIONS_SHA"
test "$(findmnt -n -o FSTYPE -T "$RUN")" = ext4
if [[ ! -f "$RUN/suite/challenges.json" ]]; then
  cp "$PANEL/arc-agi-2_evaluation_holdout30_challenges.json" "$RUN/suite/challenges.json"
fi
test "$(sha256sum "$RUN/suite/challenges.json" | cut -d ' ' -f 1)" = "$CHALLENGES_SHA"
test ! -e "$RUN/suite/solutions.json"

"$PY" - "$RUN/protocol.json" "$RUN/suite/challenges.json" "$PANEL/arc-agi-2_evaluation_holdout30_solutions.json" <<'PY_PREFLIGHT'
import json, pathlib, sys
protocol_path, challenge_path, solution_path = map(pathlib.Path, sys.argv[1:])
challenges = json.loads(challenge_path.read_text())
solutions = json.loads(solution_path.read_text())
assert len(challenges) == len(solutions) == 30 and set(challenges) == set(solutions)
assert sum(map(len, solutions.values())) == 50
assert all('output' not in row for task in challenges.values() for row in task['test'])
protocol = {
    'source_step': 1800000,
    'source_sha256': '753e0d70c7f58b687fd7b92da6abdc1802cb952875c90b465ef622a9072b3825',
    'challenge_sha256': '5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c',
    'solutions_sha256_host_only': 'ca0548b3aee390a1d4b3f5e668f3da58692adce64d23bf730bec30be3ee83c58',
    'task_count': 30, 'query_count': 50, 'group_size': 15,
    'cohort_count': 2, 'optimizer_steps_per_cohort': 2000,
    'microbatch_size': 8, 'gradient_accumulation_steps': 4,
    'logical_batch_size': 32, 'total_optimizer_steps': 4000,
    'approximate_examples_per_task': 2000 * 32 / 15,
    'optimizer': 'adam_atan2', 'lr': 6e-5, 'lr_min_ratio': 0.1,
    'weight_decay': 0.1, 'lr_schedule': 'cosine',
    'warmup_fraction': 1/7, 'expected_warmup_steps': 286,
    'ema': 0.999, 'airv_augmentations_per_test_item': 32,
    'seed': 20260817, 'deterministic_sdpa_backend': 'flash',
    'ttt_augmentation_pool_per_parent': 0,
    'test_outputs_available_to_solver': False,
    'native_batch32_probe': '/home/jcole75/arc2026-local-runs/drm_w2048_step1800k_g15_b32_matched_holdout30_20260924/native_batch32_probe/probe.log',
}
protocol_path.write_text(json.dumps(protocol, indent=2, sort_keys=True) + '\n')
print('[preflight] 30 tasks, 50 outputs; challenge-only solver input; logical batch 32', flush=True)
PY_PREFLIGHT

busy="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
[[ -z "$busy" ]] || { echo "GPU busy before start: $busy" >&2; exit 1; }
rm -f "$RUN/FAILED"
export PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=disabled USE_TF=0 TRANSFORMERS_NO_TF=1 DISABLE_COMPILE=1
export DRM_CHECKPOINT_PATH="$SOURCE" DRM_CHALLENGES_PATH="$RUN/suite/challenges.json"
export DRM_OUTPUT_DIR="$RUN/output" DRM_SUBMISSION_PATH="$RUN/submission.json"
export DRM_SCORE_REPORT_PATH="$RUN/runner_score_status.json"
export DRM_CONFIG_NAME=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
export DRM_NUM_GPUS=1 DRM_BALANCE_COHORT_COSTS=false DRM_PUBLIC_MAX_TASKS=0
export DRM_TASK_GROUP_SIZE=15 DRM_MAX_GROUP_SIZE=15
export DRM_TTT_TASK_EPOCHS_PER_PARENT=3500 DRM_TTT_ADAPT_EPOCHS=10000
export DRM_TTT_BUDGET_MODE=per-cohort DRM_TTT_MAX_STEPS=2000
export DRM_TTT_AUGMENTATION_POOL_PER_PARENT=0 DRM_TTT_SAMPLING_MODE=materialized_epochs
export DRM_TTT_BATCH_SIZE=8 DRM_TTT_GRADIENT_ACCUMULATION_STEPS=4
export DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM=32 DRM_EVAL_BATCH_SIZE=32
export DRM_TTT_SNAPSHOT_EVERY=0 DRM_SEED=20260817 DRM_EVAL_SEED=20260817
export DRM_TTT_EMA_RATE=0.999 DRM_LR_WARMUP_FRACTION=0.14285714285714285
export DRM_OOM_RETRIES=0 DRM_COMPILE=false DRM_RESUME=true
export DRM_DEADLINE_SECONDS=0 DRM_DEADLINE_BUFFER_SECONDS=0
export DRM_PROGRESS_INTERVAL_SECONDS=60 DRM_TTT_DETERMINISTIC=true
export DRM_TTT_DETERMINISTIC_SDPA_BACKEND=flash
export DRM_HYDRA_OVERRIDES='augment_train=true augment_dihedral=true augment_color=true augment_translate=true optimizer=adam_atan2 lr=6e-5 lr_min_ratio=0.1 weight_decay=0.1 +lr_schedule=cosine'
unset DRM_SOLUTIONS_PATH KAGGLE_IS_COMPETITION_RERUN

if [[ "${DRM_SCORE_ONLY:-false}" == true ]]; then
  test -s "$RUN/output/run_report.json" && test -s "$RUN/submission.json"
  echo "[$(date -Is)] validating and scoring saved W2048 GPU artifacts only"
else
  echo "[$(date -Is)] starting W2048 g15/2000 logical32 AIRV32"
  (cd "$ROOT" && "$PY" -u kaggle_drm_runner.py)
fi

"$PY" - "$RUN" "$PANEL/arc-agi-2_evaluation_holdout30_solutions.json" <<'PY_SCORE'
import json, pathlib, sys
run, solution_path = map(pathlib.Path, sys.argv[1:])
report = json.loads((run / 'output/run_report.json').read_text())
submission = json.loads((run / 'submission.json').read_text())
solutions = json.loads(solution_path.read_text())
assert report['status'] == 'complete' and report['completed_task_count'] == 30
assert report['query_count'] == 50 and not report['incomplete_cohorts']
assert report['checkpoint_sha256'] == '753e0d70c7f58b687fd7b92da6abdc1802cb952875c90b465ef622a9072b3825'
assert report['challenge_sha256'] == '5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c'
assert report['resolved_group_size'] == 15 and len(report['cohorts']) == 2
assert report['ttt_microbatch_size'] == 8 and report['ttt_gradient_accumulation_steps'] == 4
assert report['ttt_optimizer_batch_size'] == 32 and report['ttt_max_steps_per_cohort_cap'] == 2000
assert set(submission) == set(solutions)
repair_events = []
for label, row in report['cohorts'].items():
    checkpoint = pathlib.Path(row['adapted_checkpoint'])
    adaptation = json.loads((checkpoint.parent / 'finetune_report.json').read_text())['adaptation']
    observed = (row['effective_max_steps'], checkpoint.name, adaptation['optimizer_steps'],
                adaptation['microbatch_size'], adaptation['gradient_accumulation_steps'],
                adaptation['optimizer_batch_size'], adaptation['logical_dataloader_batch_size'],
                adaptation['logical_dataloader_batches_consumed'],
                adaptation['invocation_effective_examples'], adaptation['config']['lr_warmup_steps'])
    expected = (2000, 'step_2000', 2000, 8, 4, 32, 32, 2000, 64000, 286)
    assert checkpoint.is_file() and observed == expected, (label, observed, expected)
    repair = row['submission_repair']
    if label == 'cohort_0000':
        assert repair['status'] == 'clean' and repair['repaired_attempt_count'] == 0
    elif label == 'cohort_0001':
        assert repair == {
            'status': 'repaired', 'repaired_task_count': 1,
            'repaired_query_count': 1, 'repaired_attempt_count': 1,
            'copied_sibling_attempt_count': 1, 'fallback_attempt_count': 0,
            'missing_task_count': 0, 'extra_task_count': 0,
        }, repair
        raw_path = checkpoint.parent.parent / 'eval/step_2000/evaluators/ARC/submission.json'
        raw = json.loads(raw_path.read_text())
        assert raw['f560132c'][0]['attempt_1'] == []
        sibling = raw['f560132c'][0]['attempt_2']
        assert sibling == submission['f560132c'][0]['attempt_1'] == submission['f560132c'][0]['attempt_2']
        assert sibling != solutions['f560132c'][0]
        repair_events.append({'task_id': 'f560132c', 'query_index': 0,
                              'invalid_attempt': 'attempt_1',
                              'action': 'copied_valid_attempt_2',
                              'exact_hit_changed': False})
    else:
        raise AssertionError(f'unexpected cohort {label}')
    for split in ('ttt', 'airv'):
        manifest = row['dataset_manifest'][split]
        assert manifest['query_labels_available'] is False
        assert manifest['source_sha256'] == report['challenge_sha256']
    assert row['dataset_manifest']['ttt']['num_aug'] == 0
    assert row['dataset_manifest']['airv']['num_aug'] == 32
task_results = {}
first_hits = top2_hits = 0
pixel_scores = []
for task_id, expected_rows in solutions.items():
    predicted_rows = submission[task_id]
    assert len(predicted_rows) == len(expected_rows)
    task_first, task_top2 = [], []
    for predicted, expected in zip(predicted_rows, expected_rows):
        for attempt in ('attempt_1', 'attempt_2'):
            grid = predicted[attempt]
            assert isinstance(grid, list) and 1 <= len(grid) <= 30
            assert all(isinstance(row, list) and 1 <= len(row) <= 30 for row in grid)
            assert len(set(map(len, grid))) == 1
            assert all(isinstance(cell, int) and 0 <= cell <= 9 for row in grid for cell in row)
        one = predicted['attempt_1'] == expected
        two = one or predicted['attempt_2'] == expected
        task_first.append(one); task_top2.append(two)
        first_hits += one; top2_hits += two
        grid = predicted['attempt_1']
        shape_ok = len(grid) == len(expected) and all(len(a) == len(b) for a,b in zip(grid, expected))
        pixels = sum(a == b for x,y in zip(grid, expected) for a,b in zip(x,y)) if shape_ok else 0
        pixel_scores.append(pixels / sum(map(len, expected)))
    task_results[task_id] = {'attempt_1_query_hits': task_first,
                             'top_2_query_hits': task_top2,
                             'top_2_task_solved': all(task_top2)}
payload = {'status': 'complete', 'task_count': 30, 'query_count': 50,
           'attempt_1_query_hits': first_hits, 'top_2_query_hits': top2_hits,
           'fully_solved_task_count': sum(v['top_2_task_solved'] for v in task_results.values()),
           'mean_query_pixel_accuracy_attempt_1_shape_strict': sum(pixel_scores) / len(pixel_scores),
           'task_results': task_results, 'runtime_seconds': report['runtime_seconds'],
           'repair_events': repair_events}
(run / 'host_score.json').write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
(run / 'STEP_BUDGET_VALIDATED').write_text('cohorts=2\nsteps_per_cohort=2000\nmicrobatch=8\ngradient_accumulation=4\nlogical_batch=32\n')
print(f"[host score] exact top-2 {top2_hits}/50; top-1 {first_hits}/50", flush=True)
PY_SCORE

touch "$RUN/COMPLETE"
echo "[$(date -Is)] W2048 g15/2000 logical32 AIRV32 complete"
