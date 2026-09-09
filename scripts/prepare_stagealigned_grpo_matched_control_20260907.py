#!/usr/bin/env python3
"""Freeze an unadapted inference control with the active adapter's server setup."""
from __future__ import annotations

import difflib
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
SOURCE_NAME = 'arc2_eval_support_fold_hard15_stagealigned_grpo27_v1_20260907'
NAME = 'arc2_eval_support_fold_hard15_stagealigned_matched_base27_v1_20260907'
SLUG = NAME.replace('_', '-')
UNIT = SLUG + '.service'
REMOTE_BUNDLE = '/home/ubuntu/arc2026-staged/' + SLUG
REMOTE_ROOT = '/lambda/nfs/east-3/arc2026-drm/runs/' + NAME
RUNTIME = '/home/ubuntu/arc2026-staged/opencode-pseudocode-joint-runtime-v50-disconnect-cancel-20260907'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'expected one source fragment: {old!r}')
    return text.replace(old, new, 1)


def build(destination: Path):
    source = ROOT / 'eval_out' / SOURCE_NAME
    destination.mkdir(exist_ok=False, parents=True)
    shutil.copytree(source / 'data', destination / 'data')
    shutil.copytree(source / 'local_scoring', destination / 'local_scoring')
    tasks = json.loads((destination / 'data/challenges.json').read_text())
    assert len(tasks) == 15
    assert all(set(q) == {'input'} for t in tasks.values() for q in t['test'])
    original = (source / 'run_one.sh').read_text()
    script = replace_once(original, 'server=qwen38-stagealigned-grpo27-hard-support15;',
                          'server=qwen38-stagealigned-matched-base27-hard-support15;')
    # Leave the adapter loaded in the server, with its original alias, but route
    # both inference stages to the unadapted base. Preserve all generation flags.
    script = replace_once(script, '--model-id "$served"', '--model-id qwen38-nvfp4-base')
    script = replace_once(script, '"model":"$served","checkpoint":"stage_aligned_grpo_qwen38_27b_rank8"',
                          '"model":"qwen38-nvfp4-base","checkpoint":"unadapted_base_adapter_loaded_not_selected","adapter_applied":false')
    script = replace_once(script, '--label arc.study=arc2-eval-support-fold-hard15-stagealigned-grpo27-v1-retry1',
                          '--label arc.study=arc2-eval-support-fold-hard15-stagealigned-matched-base27-v1')
    (destination / 'run_one.sh').write_text(script)
    (destination / 'RUNNER_DIFF.patch').write_text(''.join(difflib.unified_diff(
        original.splitlines(True), script.splitlines(True), fromfile='active-adapter/run_one.sh', tofile='base-control/run_one.sh')))

    run_all = f'''#!/usr/bin/env bash
set -Eeuo pipefail
bundle=${{1:?bundle}}; runtime=${{2:?runtime}}
base={REMOTE_ROOT}
[[ ! -e "$base" ]]
mkdir "$base"
"$bundle/run_one.sh" "$bundle" "$runtime" "$base/stagealignedmatchedbase27-r0" {UNIT} 0
date -Is > "$base/ALL_ARMS_FROZEN"
'''
    (destination / 'run_all.sh').write_text(run_all)
    (destination / 'wait_and_run.sh').write_text(f'''#!/usr/bin/env bash
set -Eeuo pipefail
bundle=${{1:?bundle}}; runtime=${{2:?runtime}}
previous=/lambda/nfs/east-3/arc2026-drm/runs/{SOURCE_NAME}
unit=arc2-eval-support-fold-hard15-stagealigned-grpo27-v1-20260907.service
for _ in $(seq 1 960); do
  state=$(systemctl show "$unit" -p ActiveState --value)
  if [[ "$state" == inactive ]]; then
    [[ -f "$previous/ALL_ARMS_FROZEN" && -f "$previous/stagealigned-grpo27-r0/GENERATION_FROZEN" ]]
    [[ -s "$previous/stagealigned-grpo27-r0/pilot/records.json" && -s "$previous/stagealigned-grpo27-r0/pilot/submission.json" ]]
    [[ ! -e "$previous/stagealigned-grpo27-r0/FAILED" ]]
    exec "$bundle/run_all.sh" "$bundle" "$runtime"
  fi
  if [[ "$state" == failed ]]; then
    echo 'Preceding adapter evaluation failed; preserve it for inspection.' >&2
    exit 1
  fi
  sleep 15
done
echo 'Observation limit reached; do not restart the preceding job.' >&2
exit 1
''')
    (destination / UNIT).write_text(f'''[Unit]
Description=Unadapted 27B control matched to the active GRPO serving setup

[Service]
Type=oneshot
TimeoutStartSec=16200
KillMode=control-group
ExecStart=/bin/bash {REMOTE_BUNDLE}/wait_and_run.sh {REMOTE_BUNDLE} {RUNTIME}
''')
    plan = json.loads((source / 'PLAN.json').read_text())
    plan.update(schema='arc2-stagealigned-serving-matched-base-control-v1',
                status='frozen_waiting_for_active_adapter_evaluation',
                objective='Compare unadapted inference with the stage-aligned adapter under the same cold LoRA-capable server configuration.',
                arms=['stagealignedmatchedbase27-r0'])
    plan.pop('promotion_gate', None)
    plan['comparison'] = {
        'adapter_arm': SOURCE_NAME + '/stagealigned-grpo27-r0',
        'old_base_2_of_15_is_matched_control': False,
        'adapter_loaded_but_not_applied': True,
        'same_model_weights_server_flags_runtime_panel_budget_and_seed': True,
        'replicates': 1,
        'interpretation': 'One pair diagnoses the serving confound; it cannot establish a statistically reliable GRPO gain.',
        'frozen_before_current_adapter_scored': True,
    }
    plan['source_run_one_sha256'] = digest(source / 'run_one.sh')
    (destination / 'PLAN.json').write_text(json.dumps(plan, indent=2) + '\n')
    finalizer = (source / 'finalize_local.py').read_text()
    finalizer = replace_once(finalizer, '    solutions = json.loads(solutions_path.read_text())\n', '')
    finalizer = replace_once(finalizer, '    arms = []\n',
        '    solutions = json.loads(solutions_path.read_text())\n\n    arms = []\n')
    finalizer = replace_once(finalizer, 'arc2-eval-support-fold-hard15-evalsupport-grpo27-result-v1',
        'arc2-stagealigned-serving-matched-base-result-v1')
    (destination / 'finalize_local.py').write_text(finalizer)
    for p in destination.glob('*.sh'):
        p.chmod(0o755)
    host_only = {'finalize_local.py', 'local_scoring/solutions.json'}
    files = sorted(p for p in destination.rglob('*') if p.is_file())
    for manifest, host in [('SHA256SUMS', False), ('HOST_ONLY_SHA256SUMS', True)]:
        entries = [f'{digest(p)}  {p.relative_to(destination)}\n' for p in files
                   if (str(p.relative_to(destination)) in host_only) == host]
        (destination / manifest).write_text(''.join(entries))
    return plan


if __name__ == '__main__':
    output = ROOT / 'eval_out' / NAME
    print(json.dumps({'bundle': str(output), 'plan': build(output)}, indent=2))
