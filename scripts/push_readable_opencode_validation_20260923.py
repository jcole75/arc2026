"""Launch bounded L4x4 validation with a reserve until 10 hours before reset."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from create_readable_opencode_l4_notebooks_20260922 import SPECS, DOCKER_IMAGE, MODEL_DATASET, WHEEL_DATASET, RUNTIME_DATASET
from push_kaggle_kernel import _fetch_gpu_quota_snapshot
from verify_readable_opencode_l4_notebook_20260922 import verify

ROOT = Path(__file__).resolve().parents[1]
GPU_RESERVE_HOURS = 10.0
RESET_RESERVE_WINDOW_HOURS = 10.0
TIMEOUT_SECONDS = 2700
GPU_COUNT = 4
REQUIRED_HOURS = GPU_RESERVE_HOURS + GPU_COUNT * TIMEOUT_SECONDS / 3600 + 0.25


def quota_reserve_policy(quota, now=None):
    """Expiring quota may fund useful tests in the last 10 wall-clock hours."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    hours_until_reset = None
    try:
        reset = datetime.datetime.fromisoformat(str(quota.get('refresh_at')).replace('Z', '+00:00'))
        if reset.tzinfo is not None:
            hours_until_reset = (reset - now).total_seconds() / 3600
    except (TypeError, ValueError):
        pass
    # Missing, malformed or stale reset data cannot justify waiving the reserve.
    waived = hours_until_reset is not None and 0 <= hours_until_reset <= RESET_RESERVE_WINDOW_HOURS
    return {'effective_reserve_gpu_hours': 0.0 if waived else GPU_RESERVE_HOURS,
            'reserve_waived_near_reset': waived,
            'hours_until_quota_reset': hours_until_reset}


def required_hours(active_other_runs=0, *, reserve_hours=GPU_RESERVE_HOURS,
                   timeout_seconds=TIMEOUT_SECONDS):
    # Kaggle's reserved_gpu_hours can remain zero for an active notebook. Reserve
    # the full cap for each of our concurrent tests rather than trusting it.
    return reserve_hours + (timeout_seconds + active_other_runs * TIMEOUT_SECONDS) * GPU_COUNT / 3600 + 0.25


def active_validations():
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    active = []
    for kind, spec in SPECS.items():
        # Only probe targets that this local launcher has already uploaded.
        receipt = ROOT/'work/opencode-inline-validation-20260923'/f'{kind}_prelaunch.json'
        if not receipt.exists():
            continue
        status = str(api.kernels_status('jcole75/'+spec['slug']).status)
        if status.rsplit('.',1)[-1].lower() not in {'complete','error','cancelled','canceled','cancel_acknowledged'}:
            active.append({'kind':kind,'status':status})
    return active


def quick_save(notebook, spec):
    """Upload a CPU-validated correction without starting another GPU session."""
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType

    package = ROOT/'dist/kaggle-kernels'/spec['slug']
    metadata = json.loads((package/'kernel-metadata.json').read_text())
    payload = json.loads(notebook.read_text())
    assert metadata['id'] == 'jcole75/'+spec['slug']
    assert metadata['machine_shape'] == 'NvidiaL4'
    assert payload['metadata']['kaggle']['accelerator'] == 'nvidiaL4'
    assert metadata['is_private'] is True and metadata['enable_internet'] is False
    for cell in payload['cells']:
        if cell['cell_type'] == 'code':
            cell['outputs'] = []
            cell['execution_count'] = None
        if isinstance(cell['source'], list):
            cell['source'] = ''.join(cell['source'])
    request = ApiSaveKernelRequest()
    request.slug = metadata['id']
    request.new_title = metadata['title']
    request.text = json.dumps(payload)
    request.language = 'python'
    request.kernel_type = 'notebook'
    request.is_private = True
    request.enable_gpu = True
    request.enable_tpu = False
    request.enable_internet = False
    request.machine_shape = 'NvidiaL4'
    request.dataset_data_sources = metadata['dataset_sources']
    request.kernel_data_sources = metadata['kernel_sources']
    request.competition_data_sources = metadata['competition_sources']
    request.model_data_sources = metadata['model_sources']
    request.docker_image = metadata['docker_image']
    request.docker_image_pinning_type = metadata['docker_image_pinning_type']
    # QUICK_SAVE uploads a version without creating a validation session. The
    # 45-minute provider cap belongs only to the explicit GPU launch below.
    request.kernel_execution_type = KernelExecutionType.QUICK_SAVE
    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as client:
        response = client.kernels.kernels_api_client.save_kernel(request)
    print(response, flush=True)
    return response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=sorted(SPECS))
    parser.add_argument('--source', type=Path,
                        help='Explicit validated notebook source; retains the selected exact Kaggle target')
    parser.add_argument('--quick-save', action='store_true',
                        help='Upload source without running; GPU acceptance is unchanged')
    parser.add_argument('--allow-paired-validation', action='store_true',
                        help='Allow the other bounded test when quota covers both full caps')
    parser.add_argument('--provider-timeout-seconds', type=int, default=TIMEOUT_SECONDS,
                        help='Explicit provider cap for this validation (default 2700; maximum 7200)')
    args = parser.parse_args()
    if not 1 <= args.provider_timeout_seconds <= 7200:
        parser.error('--provider-timeout-seconds must be between 1 and 7200')
    if args.allow_paired_validation and args.provider_timeout_seconds != TIMEOUT_SECONDS:
        parser.error('Custom-duration validations must run alone')
    spec = SPECS[args.kind]
    notebook = args.source.resolve() if args.source else ROOT / 'notebooks' / spec['output']
    check = verify(notebook)
    active = active_validations()
    same_target_active = any(row['kind'] == args.kind for row in active)
    if same_target_active or (active and not args.quick_save and not args.allow_paired_validation):
        raise SystemExit('GPU validations are serialized to protect quota; wait for the active test to finish')
    if args.quick_save:
        quick_save(notebook, spec)
        return
    quota = _fetch_gpu_quota_snapshot()
    reserve = quota_reserve_policy(quota)
    required = required_hours(len(active), reserve_hours=reserve['effective_reserve_gpu_hours'],
                              timeout_seconds=args.provider_timeout_seconds)
    receipt = {'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
               'kind':args.kind,'quota':quota,'required_unreserved_gpu_hours':required,
               'active_validation_runs':active,
               'notebook_sha256':hashlib.sha256(notebook.read_bytes()).hexdigest(),
               'user_reserve_gpu_hours':GPU_RESERVE_HOURS,**reserve,'hard_wall_timeout_seconds':args.provider_timeout_seconds,
               'maximum_run_gpu_hours':GPU_COUNT * args.provider_timeout_seconds / 3600,'source_check':check}
    directory = ROOT/'work/opencode-inline-validation-20260923'
    directory.mkdir(exist_ok=True)
    (directory/f'{args.kind}_prelaunch.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({key:value for key,value in receipt.items() if key!='source_check'},indent=2),flush=True)
    if quota['remaining_unreserved_gpu_hours'] < required:
        raise SystemExit(f'GPU validation stopped: requires {required:.2f} GPU-hours '
                         f'including {reserve["effective_reserve_gpu_hours"]:.2f} reserved')
    cmd = [sys.executable,str(ROOT/'scripts/push_kaggle_kernel.py'),
           '--source',str(notebook),'--kernel-id','jcole75/'+spec['slug'],'--title',spec['title'],
           '--competition-source','arc-prize-2026-arc-agi-2',
           '--docker-image',DOCKER_IMAGE,'--docker-image-pinning-type','original',
           '--machine-shape','NvidiaL4','--accelerator','NvidiaL4',
           '--no-default-datasets','--no-default-models','--offline',
           '--timeout',str(args.provider_timeout_seconds),'--min-remaining-gpu-hours',str(required)]
    for name in (MODEL_DATASET,WHEEL_DATASET,RUNTIME_DATASET):
        cmd += ['--dataset-source',name]
    if args.kind=='ensemble':
        cmd += ['--model-source','jcole75/nvarc-qwen3-4b-step93000/Transformers/bfloat16/1',
                '--kernel-source','sorokin/pip-install-unsloth-flash-patch']
    subprocess.run(cmd,cwd=ROOT,check=True)


if __name__=='__main__':
    main()
