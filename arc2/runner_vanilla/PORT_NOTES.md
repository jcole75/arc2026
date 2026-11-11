# Vanilla-transformers port (Phase 2 unlock for DGX Sparks)

## Why this matters
DGX Spark (GB10, sm_121 / Blackwell) cannot run Unsloth's Triton kernels —
they fall back to slow PyTorch and we measured **12× slower than 4090** on
the NVARC pipeline. With the port done, 2× Sparks become useful = **~3-4×
effective parallel research compute** (4090 + H100 + 2× Spark).

## Surface to replace (14 unsloth refs in arc_solver.py)

| Unsloth API | Vanilla replacement |
|---|---|
| `from unsloth import FastLanguageModel` | `from transformers import AutoModelForCausalLM, AutoTokenizer` |
| `FastLanguageModel.from_pretrained(...)` | `AutoTokenizer.from_pretrained(...)` + `AutoModelForCausalLM.from_pretrained(..., torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0})` |
| `FastLanguageModel.get_peft_model(model, **peft_params)` | `from peft import LoraConfig, get_peft_model; get_peft_model(model, LoraConfig(**peft_params))` |
| `FastLanguageModel.for_training(model)` | `model.train()`; `model.config.use_cache = False`; if grad-ckpt: `model.gradient_checkpointing_enable()` |
| `FastLanguageModel.for_inference(model)` | `model.eval()`; `model.config.use_cache = True`; `model.gradient_checkpointing_disable()` |
| `UnslothTrainingArguments(**train_args)` | `from transformers import TrainingArguments; TrainingArguments(**train_args)` |
| `UnslothTrainer(...)` | `from transformers import Trainer; Trainer(...)` |
| `UnslothFixedTrainer` (custom subclass) | drop entirely — vanilla Trainer doesn't have the view-tensor bug |
| `use_gradient_checkpointing="unsloth"` (peft kwarg) | drop; instead use HF's standard `gradient_checkpointing=True` in TrainingArguments and `model.gradient_checkpointing_enable()` after PEFT |
| `embedding_learning_rate` (UnslothTrainingArguments) | not used in NVARC's config; safe to drop |

## Validation gate before deploying to Spark
1. Implement `arc_solver_vanilla.py` (this dir, file pending)
2. Run on 4090 via a `local_starter_vanilla.py` (clone of `local_starter.py`,
   imports from runner_vanilla)
3. Compare full 120-task eval: must score 32.48 ± 1pp (CI of n=157 inputs).
   Smaller drops are acceptable (Unsloth's chunked checkpointing has tiny numerical
   diffs); >1pp drop means we got a real reimplementation bug.
4. ETA on 4090: 8.5h, same as the existing run.

## After validation
- Push to H100: should be ~3× faster than 4090.
- Push to one Spark: should be ~equal to 4090 wall (Blackwell's FP8/BF16 throughput
  is comparable in vanilla path).
- Push to both Sparks in parallel: 2 different LoRA-rank or TTT-step configs running
  simultaneously → finally a real parallel auto-research swarm.

## Open questions to resolve during implementation
- Does HF's `gradient_checkpointing` produce the same loss curves as Unsloth's
  chunked variant? (Likely yes — they're algorithmically equivalent, just memory
  layout differs.)
- Is `attn_implementation="sdpa"` faster than "eager" on Blackwell sm_121? Bench
  on Spark before locking.
- bf16 nll precision: keep at fp32 (matches our existing-runner setting that scored
  32.48% — JC's bf16 nll cost us 3.37pp).

## Status: 2026-04-28
- [x] Memory: hardware roster updated with H100
- [x] Surface mapping documented (this file)
- [x] Draft `arc_solver_vanilla.py` — mechanically ported, syntax-clean
- [x] Smoke run started: model loads (✓), TTT errors out
- [ ] Fix: vanilla `Trainer` needs **pre-tokenized** dataset.
       Unsloth's SFT-trainer auto-tokenized via `dataset_text_field="text"`;
       HF `Trainer` instead expects `input_ids` in the dataset already.
       Either: (a) pre-tokenize via `train_ds.map(lambda x: tokenizer(x["text"]))`
       in `worker()` before `Trainer(...)`, or (b) switch to `trl.SFTTrainer`
       which has the same auto-tokenize convenience as Unsloth.
       Quick fix is (a); cleaner is (b).
- [ ] Smoke run (1 task) on 4090 — must complete + produce non-empty output
- [ ] 8-task subset validation — must score within noise of vanilla NVARC
- [ ] Full 120-task validation — gate to deploy on Sparks
- [ ] Bench on H100 — should be ~3× 4090 throughput
- [ ] Bench on 1× Spark — should be ~1× 4090 throughput on vanilla path
- [ ] Bench on 2× Spark in parallel — confirms swarm capability
