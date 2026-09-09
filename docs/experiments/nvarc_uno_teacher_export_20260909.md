# NVARC 4B teacher-adapter export canary

Prepared, but deliberately not launched by this agent, on 2026-09-09.

The runnable bundle is:

`/media/jcole75/8T/arc2026-runs/nvarc_uno_teacher_export_aa4ec2a5_20260909`

Its `PLAN.json` binds the local Qwen3-4B BF16 checkpoint, the pinned py311
NVARC environment, and copied `arc_solver.py`, `arc_loader.py`, and
`settings.py` hashes.  The fixture contains task `aa4ec2a5` with two support
training pairs and one held-out input.  The held-out output is retained only in
the host-side source fixture for provenance; it is absent from the challenge
file passed to NVARC, and no query output is read.

The copied profile3 worker keeps the real `UnslothFixedTrainer`/optimizer path,
with the effective profile settings recorded in the eventual receipt.  The
fresh patch changes the adapter contract to rank 64, alpha 64, RS-LoRA, and all
seven attention/MLP projections.  Immediately after
`trainer.accelerator.unwrap_model(...)`, it validates the live PEFT config,
normalizes standard PEFT wrapper prefixes, requires the exact 36-layer ×
7-projection × A/B key set (504 tensors), and writes `adapter_config.json`,
`adapter_model.safetensors`, and `EXPORT_RECEIPT.json`.  It then returns before
`FastLanguageModel.for_inference` or the next adapter reset.  The receipt also
captures effective trainer arguments, global step, loss history, supervised
label-token count, and LoRA-B nonzero statistics.

CPU preparation and validation pass with:

```bash
CUDA_VISIBLE_DEVICES='' python3 scripts/prepare_nvarc_uno_teacher_export_20260909.py \
  --prepared-root /media/jcole75/8T/arc2026-runs/nvarc_uno_teacher_export_aa4ec2a5_20260909_v5 \
  --validate-only
```

Root owns the GPU launch.  The exact pinned-runtime command is in
`LAUNCH_COMMAND.txt`; no adapter or worker output exists in the registered
bundle yet.  The earlier rejected preparation is retained separately as
`nvarc_uno_teacher_export_aa4ec2a5_20260909_stale_pre_fix` and is not a launch
candidate.
This canary establishes an authentic BF16 NVARC export only after that command
finishes with a 504-tensor receipt.  It does not establish 4-bit deployment
parity, Uno inference parity, ARC score, or speed.
