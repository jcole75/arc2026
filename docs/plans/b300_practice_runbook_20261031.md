# B300 practice runbook (10-31): measure, then size the 8-GPU lease

Goal (Jack): size BOTH answer generation and training from measurements on the real GPU, then run ONE adapter across all GPUs.
Kit: GH200 /home/ubuntu/gb300_kit_out/gb300_kit_step40.tar, sha256 c3e20d7c7e2ced749d2bfe72fdcb74cf30a3bfefffdfd50381f3d58720e619a0
(commit e7321d24). Check every 5 min: KV use, GPU busy, load average, phase, step times.

## 0. Transfer and setup (from the GH200, as ubuntu)
- `bash ~/b300_transfer.sh images USER@HOST` (x86_64 images), then scp the kit tar and run `sha256sum -c MANIFEST.sha256`.
- Then `DOCKER="sudo docker" NLINES=2 bash setup.sh`, which must end with SETUP PASS.
- Record: GPU model, memory, CPU threads, RAM, disk, and the setup time.

## 1. Answer-generation sweep (GPU 0), about 45 min
```
bash kit.sh serve sweep 0 LANES=320          # prints the KV-token figure: record it
python3 lane_sweep.py --server http://127.0.0.1:18100 --challenges staged/arc-agi-2_evaluation_challenges.json \
  --pool staged/pool.json --template staged/arcprize_system_prompt.txt --direct-arm staged/direct_arm.py \
  --levels 64 128 192 256 320 --window 480 --out sweep.json
docker rm -f arc2-fnrl-serve-sweep
```
Pick the lane count where gen tok/s stops rising (under about 10% gain per step up) while KV stays below about 90% with no
preemptions.

## 2. Baseline training step (GPU 1, in parallel with 1)
`SKIPCHECK=0 NLINES=2 nohup bash run.sh base1 1 SEED=8101 AUTOTUNE=0 &`. This uses the default TPS 8 / LANES 64 / CHUNK 8192 with
ckpt on. Record t_rollout, t_train, grad_tok_s, cuda_peak_gib and util_train.

## 3. Two-rank DP at the measured size (both GPUs), 1–2 steps
`R1_CHUNK=32768 R1_CKPT=0 NLINES=2 nohup bash run_dp.sh N=2 TPS=<lanes/8> LANES=<lanes> CHUNK=16384 &`
- Check that D0 and D1 hold identical adapters after each step (sha256 of adapter_stepK/adapter.safetensors).
- Check that rl_log "dp" shows weight_total = the sum of the locals, with members [0, 1].
- Compare each rank's t_train, grad_tok_s and cuda_peak_gib: chunk 16k with ckpt vs chunk 32k without ckpt. Watch D1 for OOM.
- Kill D1 mid-rollout and confirm that it rejoins from D0 (`--dp-sync-from`).

## 4. Sizing table, posted before the lease
Per GPU: lanes, answers per step (TPS × 8), rollout min, grad tokens per step, train min at the best config, step min.
Choose TPS so the update time is about the rollout time. 8-GPU lease: `run_dp.sh N=8 TPS=… LANES=… CHUNK=… [CKPT=0]`.
