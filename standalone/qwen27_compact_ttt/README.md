# Qwen3.8-27B compact-vocabulary TTT on the RTX 3090

This is a bounded systems experiment: four NF4 QLoRA updates on public training
puzzle `0520fde7`, then four rotated inference views. The same compact model is
decoded before adaptation as the control. It is not a benchmark or evidence of
held-out quality.

The runtime codec retains the pretrained tokenizer's exact token segmentation,
remaps retained token IDs to contiguous IDs, and physically selects the matching
rows from both untied input and output embeddings. It retains every token used
by visible prompts plus a label-free JSON grid alphabet. The initial exact
checkpoint preflight retains 77 of 248,320 embedding rows. This is a fixed-prompt
compact vocabulary; arbitrary chat prompts may need additional retained tokens.
The original checkpoint is never overwritten.

Four distinct leave-one-out training examples use identity, 90, 180, and 270
degree rotations. Each update has microbatch one and no accumulation. Rank-8,
alpha-16 LoRA adapts language attention/MLP projections; the small retained
embedding and head matrices also train with FP32 optimizer parameters and BF16 forward autocast. NF4 base weights stay frozen. Context
is capped at 1,024 tokens; each greedy completion is capped at 128. Learning
rate is `1e-5`. AIRV predictions are inverse-rotated before voting. Vote ties
prefer the declared view order, starting with identity.

The generator accepts only challenges and rejects test output keys. The scorer
runs separately after the generator is terminal. Test labels are never used to
select updates, adjust the vocabulary, or choose decoding settings.

Model source:
`unsloth/Qwen3.8-27B-unsloth-bnb-4bit` at
`8aa5f05d26b7205477066e1449e0af13f762a299`.
Its Transformers architecture is `Qwen3_5ForConditionalGeneration`.
The source NF4 checkpoint uses FP16 compute in its config; this runner preserves
its quantization exclusions while explicitly selecting BF16 compute.

Files:

- `protocol.py`: fixed challenge-only data construction.
- `compact_vocab.py`: ID mapping and embedding/head surgery.
- `run_smoke.py`: preflight, model load, base AIRV4, four updates, adapted AIRV4.
- `score.py`: offline scoring of completed predictions.
- `handoff.py`: authorized temporary Qwen service stop with restoration in
  `finally`, including recreation of the transient systemd unit if necessary.

All caches, models, adapters, encoded rows, and run receipts belong on the
mounted 8 TB drive. Every run directory is fresh. Receipts contain exact source
hashes, package versions, model revision metadata, vocabulary mapping, training
loss/gradient norms, token counts, timings, GPU peaks, and predictions.

Run the focused checks from the repository root:

```bash
.venv/bin/python -m pytest -q standalone/qwen27_compact_ttt
```

For a fresh preflight or GPU run, pass the local checkpoint and a new output
directory to `run_smoke.py`. Use `--prepare-only` for the CPU tokenizer preflight.
The GPU runner refuses to load when another compute process owns the GPU.
`handoff.py` is specific to the audited local Qwen service; it does not stop
arbitrary processes. The user explicitly authorized this GPU handoff.

The larger follow-up is `run_extended.py`: exactly 500 task-disjoint public
training updates, 128 updates on the smoke task, and matched AIRV32 before/after
TTT. It uses `extended_protocol.py` for distinct training sequences and eight
geometries times four color maps. `score_extended.py` checks completed budgets,
checkpoint hashes, and inverses before offline scoring. The pretrained adapter
and final adapter are separate; optimizer moments continue across the stage
boundary. See `docs/experiments/qwen38_27b_pt500_ttt128_airv32_20260928.md`.
