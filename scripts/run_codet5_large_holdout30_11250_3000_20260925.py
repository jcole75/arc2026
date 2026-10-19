#!/usr/bin/env python3
"""Freeze and run the authorized native CodeT5-large holdout30 experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

REPO = Path('/home/jcole75/arc2026')
VOLUME = Path('/home/jcole75')
RUN = VOLUME / 'arc2026-local-runs/codet5_large_holdout30_ttt11250_inf3000_20260925'
SOURCE_MODEL = Path('/kaggle/input/codet5-large')
MODEL = SOURCE_MODEL  # Read the already-installed weights; user authorized SSD outputs.
CHALLENGE = REPO / 'dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json'
GOLD = REPO / 'dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json'
PYTHON = REPO / '.venv/bin/python'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')


def prepare():
    assert shutil.disk_usage(VOLUME).free > 30 * 1024**3
    assert not RUN.exists(), 'Use existing prepared run; do not overwrite artifacts'
    assert sha(CHALLENGE) == '5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c'
    data = json.loads(CHALLENGE.read_text())
    assert len(data) == 30 and sum(len(t['test']) for t in data.values()) == 50
    assert all(set(q) == {'input'} for t in data.values() for q in t['test'])
    hashes = {}
    for name in ('pytorch_model.bin', 'config.json', 'tokenizer.json', 'tokenizer_config.json', 'generation_config.json'):
        hashes[name] = sha(MODEL / name)
    assert json.loads((MODEL / 'config.json').read_text())['tie_word_embeddings'] is False
    RUN.mkdir()
    (RUN / 'suite').mkdir()
    shutil.copy2(CHALLENGE, RUN / 'suite/challenges.json')
    (RUN / 'work').mkdir()
    (RUN / 'tmp').mkdir()
    shutil.copytree(REPO / 'src', RUN / 'source/src', ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.pytest_cache', 'tests'))
    # No repo-level .env or datasets: solver sees only the staged challenge.
    source_hashes = {str(p.relative_to(RUN / 'source')): sha(p) for p in (RUN / 'source').rglob('*') if p.is_file()}
    write(RUN / 'source_hashes.json', source_hashes)
    shutil.copy2(Path(__file__), RUN / Path(__file__).name)
    scorer = REPO / 'scripts/score_codet5_large_holdout30_20260925.py'
    if scorer.exists():
        shutil.copy2(scorer, RUN / scorer.name)
    env = {
        'PYTHONPATH': str(RUN / 'source'), 'PYTHONUNBUFFERED': '1', 'CUDA_VISIBLE_DEVICES': '0',
        'MODEL_CONFIG_MODULES': 'codet5_large_grokking_grid', 'CODET5_LARGE_MODEL_PATH': str(MODEL),
        'ARC_DATA_PATH': str(RUN / 'suite/challenges.json'), 'DATA_PATH': str(RUN / 'suite/challenges.json'),
        'TEST_MODE': 'false', 'DETECT_TEST_MODE_ID': 'false', 'GLOBAL_TTT_ENABLED': 'true',
        'GROUP_SIZE': '30', 'SE': '1', 'CODET5_GROUP_ITEMIZED_TEST_ITEMS': 'true',
        'CODET5_DEDUPLICATE_TTT_KEYS': 'true', 'CODET5_GROKKING_TTT_ITEMS': '11250',
        'CODET5_GROKKING_EPOCHS': '1', 'CODET5_GROKKING_INFERENCE_ITEMS': '3000',
        'CODET5_GROKKING_ZIP_GRID': 'true', 'CODET5_GROKKING_MAX_TARGET_LENGTH': '1000',
        'CODET5_GROKKING_MAX_GENERATION_LENGTH': '1000', 'CODET5_LEARNING_RATE': '0.00002',
        'CODET5_EVAL_BATCH_SIZE': '8', 'CODET5_USE_BF16_TRAINING': 'true', 'CODET5_USE_FP16_TRAINING': 'false',
        'CODET5_USE_MIXED_PRECISION_INFERENCE': 'true', 'CODET5_PROMPT_FORMAT': 'legacy',
        'CODET5_GENERATION_MODE': 'standard', 'CODET5_USE_NOTEBOOK_RUNNER': 'false',
        'CODET5_SELF_TTT_ENABLED': 'false', 'CODET5_SYMBOLIC_FILTERS_ENABLED': 'false',
        'CODET5_SYMBOLIC_FILTERS_FALLBACK_ENABLED': 'false', 'CODET5_NVARC_NOTEBOOK_RERANK_ENABLED': 'false',
        'CODET5_CONSENSUS_SYNTHESIS_ENABLED': 'false', 'SIDECARRANK_AIRV_ENABLED': 'false',
        'CONFIDENCE_FILTER_USE_SOLUTIONS': 'false', 'ARC_DISABLE_SCORING_VISUALS': '1',
        'CODET5_PREVIEW_INTERVAL_BATCHES': '0', 'PRESERVE_FINETUNED_MODEL': 'true',
        'RELOAD_PATH': str(RUN / 'model_fine_tuned'), 'ARC_TTT_INTERMEDIATE_CHECKPOINTS': 'false',
        'SAVE_STEPS': '0', 'TOTAL_TIME_MINUTES': '720', 'BUFFER_TIME_MINUTES': '10',
        'ARC_DISABLE_UNSLOTH_IMPORT': '1', 'ARC_SKIP_GIT_CHANGES_ARCHIVE': '1',
        'WANDB_MODE': 'disabled', 'TOKENIZERS_PARALLELISM': 'false',
        'TMPDIR': str(RUN / 'tmp'), 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
    }
    for key, leaf in {'HF_HOME': 'hf', 'HF_HUB_CACHE': 'hf/hub', 'HF_DATASETS_CACHE': 'hf/datasets',
                      'TRANSFORMERS_CACHE': 'hf/hub', 'TORCH_HOME': 'torch', 'WANDB_DIR': 'wandb',
                      'KAGGLEHUB_CACHE': 'kagglehub', 'XDG_CACHE_HOME': 'xdg', 'TRITON_CACHE_DIR': 'triton'}.items():
        env[key] = str(VOLUME / 'arc2026-cache' / leaf)
    write(RUN / 'solver_env.json', env)
    write(RUN / 'protocol.json', {
        'model': str(MODEL), 'model_hashes': hashes, 'challenge_sha256': sha(CHALLENGE),
        'task_count': 30, 'query_count': 50, 'query_labels_available': False,
        'ttt_items': 11250, 'inference_items': 3000, 'epochs': 1,
        'parent_group_size': 30, 'microbatch': 1, 'gradient_accumulation': 16,
        'effective_batch': 16, 'learning_rate': 2e-5, 'warmup_ratio': 0,
        'selection': 'native AIRV voting; deterministic valid-sibling repair only',
        'source_snapshot_sha256': sha(RUN / 'source_hashes.json'),
        'comparison_limit': 'Repeatedly used ARC2 holdout panel; not untouched validation.',
        'storage_override': 'User requested local SSD after verifying 1.1 TB free on 2026-09-25.',
    })
    (RUN / 'PREPARED').touch()
    print(RUN, flush=True)


def run():
    assert (RUN / 'PREPARED').exists() and shutil.disk_usage(VOLUME).free > 30 * 1024**3
    assert not any((RUN / m).exists() for m in ('STARTED', 'COMPLETE', 'FAILED')), 'Run already attempted'
    pids = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True).strip()
    assert not pids, f'GPU already owned by {pids}'
    assert not (RUN / 'suite/solutions.json').exists()
    env = {k: v for k, v in os.environ.items() if k in ('PATH', 'HOME', 'USER', 'LANG', 'LD_LIBRARY_PATH')}
    env.update(json.loads((RUN / 'solver_env.json').read_text()))
    begun = time.time()
    write(RUN / 'timing.json', {'started_unix': begun})
    (RUN / 'STARTED').touch()
    stop = threading.Event()
    def monitor():
        with (RUN / 'gpu.csv').open('w') as f:
            f.write('timestamp, memory_used_MiB, gpu_utilization_pct\n')
            while not stop.is_set():
                subprocess.run(['nvidia-smi', '--query-gpu=timestamp,memory.used,utilization.gpu',
                                '--format=csv,noheader,nounits'], stdout=f, check=False)
                f.flush()
                stop.wait(15)
    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        cmd = [str(PYTHON), '-m', 'src.main_implicit_grid_search', '--max-combinations', '1',
               '--report-prefix', 'codet5_large_holdout30_11250_3000',
               '--title', 'CodeT5-large holdout30 11250 TTT 3000 AIRV',
               '--run-title', 'codet5_large_holdout30_11250_3000']
        subprocess.run(cmd, cwd=RUN / 'work', env=env, check=True)
        reports = list((RUN / 'work/test_reports').glob('codet5_large_holdout30_11250_3000*.json'))
        assert len(reports) == 1
        combos = json.loads(reports[0].read_text())['combinations']
        assert len(combos) == 1 and combos[0]['status'] == 'success', combos
        write(RUN / 'timing.json', {'started_unix': begun, 'solver_finished_unix': time.time(), 'solver_wall_seconds': time.time() - begun})
        (RUN / 'SOLVER_COMPLETE').touch()
        subprocess.run([str(PYTHON), str(RUN / 'score_codet5_large_holdout30_20260925.py'),
                        '--run-root', str(RUN), '--solutions', str(GOLD),
                        '--challenges', str(RUN / 'suite/challenges.json')], check=True)
        assert (RUN / 'SCORE_VERIFIED').exists()
        (RUN / 'COMPLETE').touch()
    except BaseException as exc:
        write(RUN / 'FAILED', {'error': repr(exc), 'time': time.time()})
        raise
    finally:
        stop.set()
        thread.join(3)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run'])
    args = parser.parse_args()
    (prepare if args.action == 'prepare' else run)()
