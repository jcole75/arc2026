# SkyPilot Pretraining Job: T5 Gemma 2B on RE-ARC-2

This guide shows how to launch the 4×B200 SkyPilot job that pretrains the ARC solution (`src/main.py`) using 400k RE-ARC-2 examples with the `t5gemma_2b` model config.

## Prerequisites
- Cluster access and SSH tunnel per `projects/b200_dev_instance/README.md`:
  1. `ssh -N -L 8080:10.100.0.253:30050 cluster`
  2. In a new shell: `sky api login` → endpoint `http://tufa:tufa@localhost:8080`
- Repository synced locally with the updated config (`MODEL_CONFIG_MODULES` etc.).
- Base dependencies live in `requirements.txt`; the cluster task installs
  `requirements.cluster.txt`, which extends the base list with CUDA/NCCL pins.
- RE-ARC-2 submodule available at `external/re-arc-2` (already checked in).
- The shared wheels on the cluster NFS are reachable:
  - `/mnt/artifacts/kev_builds/flash_attn-2.7.4.post1-cp310-cp310-linux_x86_64.whl`
  - `/mnt/artifacts/kev_builds/flashinfer_python-0.2.5-py3-none-any.whl`
- Hugging Face gated model access token available to the launcher, either by
  exporting it before launch:
  ```bash
  export HF_TOKEN="hf_..."  # or set HUGGINGFACE_TOKEN/HUGGINGFACE_HUB_TOKEN
  ```
  or by logging in once on the cluster (`huggingface-cli login`)—the task will
  read `/home/sky/.cache/huggingface/token` automatically.

## Launching

### Option A: Managed job queue (recommended)
Runs in the SkyPilot job queue, releases nodes automatically when finished, and
avoids leaving an interactive cluster running.

```bash
cd ~/arc2025solution
HF_TOKEN="$HF_TOKEN" sky jobs launch -n arc-t5gemma-pretrain -y \
  skypilot/arc_t5gemma_pretrain.yaml
```

Monitor with:
- `sky jobs status` or `sky jobs queue`
- `sky jobs logs -n arc-t5gemma-pretrain`
- Cancel if needed: `sky jobs cancel -n arc-t5gemma-pretrain`

Quick eval of current model
```bash
cd ~/arc2025solution
HF_TOKEN="$HF_TOKEN" sky jobs launch -n codet5_large_ar_refine -y \
  skypilot/arc_codet5_refine_b200_8.yaml
```

### Option B: Interactive cluster (legacy / debugging)
Launches a named cluster so you can SSH in while it runs. Remember to stop it
when you are done (`sky stop arc-t5gemma-pretrain`).

```bash
cd ~/arc2025solution
HF_TOKEN="$HF_TOKEN" sky launch -c arc-t5gemma-pretrain \
  skypilot/arc_t5gemma_pretrain.yaml
```

```bash
cd ~/arc2025solution
HF_TOKEN="$HF_TOKEN" sky launch -c arc-t5gemma-pretrain-no-run \
  skypilot/arc_t5gemma_pretrain_no_run.yaml
```

Key settings baked into the task:
- 4× B200 GPUs, 96 vCPUs, 768 GB RAM.
- Python 3.10 venv at `/opt/arc_env` provisioned with `uv` for CUDA 12.8 PyTorch + flash-attn/flashinfer wheels.
- Hugging Face credentials are pulled from `HF_TOKEN`, `HUGGINGFACE_TOKEN`,
  `HUGGINGFACE_HUB_TOKEN`, or the persisted token file to access the gated
  `google/t5gemma-2b-2b-ul2-it` model.
- Model config: `t5gemma_2b` with RE-ARC-2 pretraining (400k record limit, generators+augmentation).
- Checkpoints: `/mnt/checkpoints/jack-arc-scaling/<task-id>/` (also bound to `ARC_PRETRAINED_DIR`).
- Logs: `/mnt/logs/<task-id>/` (SkyPilot default) with training CSVs under `training_logs/`.

## Monitor & interact

- Queue jobs: see above (`sky jobs ...`).
- Interactive cluster: `sky status arc-t5gemma-pretrain`,
  `sky logs -f arc-t5gemma-pretrain`, `sky ssh arc-t5gemma-pretrain`.

## Outputs
- Pretrained weights: `/mnt/checkpoints/jack-arc-scaling/<task-id>/`
  - These become the new base model path for subsequent runs (`ARC_PRETRAINED_DIR`).
- Run/session logs: `/mnt/logs/<task-id>/`
  - JSON run logs: `run_logs/run_*.json`
  - Session archive: `session_logs/`
  - Training CSVs: `training_logs/`

To copy artifacts back locally use `sky cp arc-t5gemma-pretrain:/mnt/checkpoints/jack-arc-scaling/<task-id> <local-path>`.

## Tweaks
- Change RE-ARC sample size: edit `record_limit` (and optionally `include/exclude`) in `src/modules/config/model_configs/t5gemma_2b.py` or override with
  `sky launch ... --env RE_ARC_RECORD_LIMIT=<value>`.
- Adjust hardware: edit `accelerators/cpus/memory` in `skypilot/arc_t5gemma_pretrain.yaml`.
- Alternate checkpoint root: update `ARC_PRETRAINED_DIR` export in the `run` block.

## Cleanup / reruns
- Download logs: `sky jobs logs 217 --sync-down --no-follow` (replace `217` with your job ID).
- Jobs: `sky jobs cancel -n arc-t5gemma-pretrain` (if queued/running).
- Interactive cluster: `sky stop arc-t5gemma-pretrain` or `sky down arc-t5gemma-pretrain`.
- Remove old checkpoints/logs manually if not needed
  (`rm -rf /mnt/checkpoints/jack-arc-scaling/<task-id>`).
- Re-launch with updated code: pull changes locally, rerun the job or launch
  command with `--retry-until-up` if desired.
