# C1: feedback-corrected SFT for Qwen3.8-27B

Current empirical status: **stopped before GPU checks**; see
[the dated report](../../docs/experiments/task_c1_20261010.md). Preparation is complete;
the twenty-target audit, ten-step overfit, NVFP4+MTP proof, corpus training, and new solves are unrun.

## C1b: verified teacher continuation

`teacher_dataset.py` consumes the hash-verified C5/C5b delivery, reconstructs the
original single-query `direct_arm.py` prompt, and puts the standalone explanation
inside the 27B's xhigh reasoning block followed by its JSON grid and EOS. Programs
are excluded. It freezes 132 training tasks / 151 rows and 15 held-out tasks / 19
rows, with no target truncation. Two complete training rows are saved for the
ten-step adapter proof. The panel is compatible with C1's proof worker.

Current C1b status: **gates 1--3 passed; gate 4 failed; NO-GO and stopped**.
Corpus held-out loss fell from 0.250652897 to 0.179276151, and both deployment
check rows improved their NVFP4/MTP target likelihoods. Eval120 produced
**0 vs 61 exact solves on 167 usable paired outputs**, using 262,330 vs
11,981,458 raw completion tokens. Both runs have the same five HTTP 400 errors.
See [the current C1b report](../../docs/experiments/task_c1b_20261011.md)
for artifact paths, hashes, commands and validation. The interrupted corpus run
saved five steps of logs and no checkpoint. The restart freezes its first loss
decision after all 151 training rows have been used (step 19), preserving the
original 200-step learning-rate schedule. The explicit gate-2, gate-3 and gate-4 H100
launchers in this directory are separate jobs; run each with `nohup setsid`
and poll its terminal receipt. C1b's requested order is overfit/application proof → disjoint loss →
deployment application check → eval120; do not substitute a C1 pilot receipt or
run the old RFT2 queue, which includes evaluation tasks in its training selection.

## Contracts and order

1. `prepare.py` pins the official training/evaluation challenge hashes, rejects ID and renamed-puzzle
   overlap, and freezes 300 training tasks. Select 150 small previously failed tasks and 150 small
   previously successful tasks. Split each stratum by a seeded task hash: 240 train, 30 validation,
   30 solve-pilot tasks. The bootstrap uses 64 failed training-role tasks. Evaluation challenge grids
   are used only for exclusions; evaluation solutions are never opened during preparation or SFT.
   RE-ARC ingestion is deliberately absent from this initial pilot. Any extension needs training-only
   parents, grouping by parent across splits, generator/seed provenance, and fresh leakage checks.
2. Run explicit bootstrap shards, at most 16 first attempts per serving job, then feedback replay
   on the stopped, parsed, wrong answers at 65,536 tokens. There is no automatic queue or expansion.
   `replay_second_guess.py --save-traces` preserves the entire correction and the original trace hash.
3. `dataset.py audit-packet` deterministically samples 20 corrected **training tasks**. Review each
   full reasoning/answer against its original prompt for feedback references, prior-trace dependence,
   missing premises, and truncation. Fill every boolean and concrete review note in `reviews_template`;
   `audit-review` fails on pending reviews or flagged targets. These are semantic checks, not permission
   to proceed based on a regex alone. If fewer than 20 corrections exist, stop and report that count.
4. Build two complete audited rows, train them for exactly ten optimizer steps, rename the **final**
   checkpoint, and run `check_adapter.py` through the serving worker. This check rejects null B tensors,
   wrong namespaces, unbound checkpoints, incomplete logprobs, and effects only on the prompt. Both
   supervised targets must improve their NVFP4 likelihood; mean absolute target-logprob change must
   exceed both 0.001 and five times repeated-base noise. This is the mandatory pre-corpus gate.
5. Corpus first-attempt and feedback phases require both early receipts. Pass all shard trace directories
   together to `dataset.py`; conflicting duplicates fail. SFT uses the original single user prompt,
   complete reasoning/answer, and EOS. Feedback/history never becomes input. Targets that do not fit
   are rejected whole, with attrition recorded. Correct-first rows are capped at the correction count
   separately for train/validation. Dataset receipts contain actual task lists, hashes and tokens by kind.
6. Train r32/alpha64 with exact `torch_segmented` kernels, explicit task-disjoint validation, evaluations
   every 25 steps, and at most 200 steps in the initial run. Stop if the best validation loss improves
   by less than 0.0001 from step zero. NaN/Inf stops immediately. Save loss curves as `train_log.jsonl`
   and the best/final adapters separately. No BF16 merge or re-quantization.
7. Rename the best corpus adapter and repeat the application check with `--purpose deployment` on the
   two audited rows. Run base/adapter attempt-1 solve pilots on the reserved 30 tasks at 102,400 tokens.
   Require complete coverage, positive paired new solves, and no worse capped tokens per solve before
   eval120. This small pilot screen is not a significance claim; report its task-bootstrap interval.
8. Eval120 uses the original arm (e) settings: vLLM 0.30.0, patched full attention, default backend and
   KV dtype, fp32 SSM, MTP-2, c16, original template, xhigh, one independent request per test input,
   seed-base 20260910, model-default sampling, max-tokens 245760, client deadline 30000. Compare with
   the fixed arm (e) run, including paired capped solves/tokens and completeness. `compare.py` counts
   only exact grids finished by the cap and uses min(observed tokens, cap) for token accounting.

## GPU and storage boundary

Use `gpu_guard.py` for **every** serving/training job. It takes the shared nonblocking flock, checks
the GPU is empty and that there is no real ARC-3 claim, appends START/FINISH, and checks claims every
five seconds. It terminates its own process group and only its labelled `opsd-c1-*` container. A
worker must match the parent's cleanup target. The standing daily reservation also stops daytime
work by 18:10 CT. Night borrowing is limited to one hour per job. Daytime jobs default to one hour;
a longer known-cost job needs explicit `--deadline-seconds` and a recorded `--cost-basis`. If its
cost is uncertain above roughly one GPU-hour, write the question in the report and stop.

Only use the existing GH200. Do not launch instances, use paid APIs, push/submit Kaggle work, copy
tokens, or manipulate other workloads. Run artifacts must be below the NFS/local runs roots.
The local 8T volume was read-only at preparation time; do not remount it for C1.

## Explicit continuation commands (NOT run on 2026-10-10)

These are individual stages, not a shell queue. Check the live schedule and the report's stop
question before each GPU command. Use a fresh output directory and receipt/container name each time.

```bash
C1_RUN=/lambda/nfs/east-3/arc2026-drm/runs/opsd_c1_20261010
C1_CODE=$C1_RUN/source_latest/scripts
C1_PANEL=$C1_RUN/phase_a
C1_PY=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv/bin/python
C1_BASE=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829
C1_TEMPLATE=/home/ubuntu/arc2026-staged/direct_gh200_20261002/arcprize_system_prompt.txt

python3 "$C1_CODE/opsd/targets.py" --panel "$C1_PANEL" --bootstrap \
  --out "$C1_RUN/bootstrap_targets_01.json"
python3 "$C1_CODE/opsd/gpu_guard.py" --job c1_bootstrap_first_01 \
  --receipt "$C1_RUN/b01_guard.json" --owned-container opsd-c1-b01 --deadline-seconds 3600 -- \
  "$C1_PY" "$C1_CODE/opsd/server_worker.py" --phase first --bootstrap --panel "$C1_PANEL" \
  --targets "$C1_RUN/bootstrap_targets_01.json" --template "$C1_TEMPLATE" \
  --container opsd-c1-b01 --out "$C1_RUN/b01"
python3 "$C1_CODE/opsd/gpu_guard.py" --job c1_bootstrap_feedback_01 \
  --receipt "$C1_RUN/c01_guard.json" --owned-container opsd-c1-c01 --deadline-seconds 3600 -- \
  "$C1_PY" "$C1_CODE/opsd/server_worker.py" --phase feedback --bootstrap --panel "$C1_PANEL" \
  --first-traces "$C1_RUN/b01/direct/traces" --template "$C1_TEMPLATE" \
  --container opsd-c1-c01 --out "$C1_RUN/c01"
```

Additional shards use `targets.py --first-traces ...` to skip existing C1 attempts. Explicitly
review the first shard's rates before allocating further GPU time. Do not use the historical
1076-trace run as fresh 0.30 first-attempt data; it was used only for difficulty selection.

```bash
python3 "$C1_CODE/opsd/dataset.py" audit-packet --panel "$C1_PANEL" \
  --first-traces "$C1_RUN/b01/direct/traces" "$C1_RUN/b02/direct/traces" \
  --feedback-traces "$C1_RUN/c01/replay/traces" "$C1_RUN/c02/replay/traces" \
  --template "$C1_TEMPLATE" --out "$C1_RUN/audit_packet.json"
# Add every actual bootstrap shard above. Fewer than twenty distinct corrections stops this command.
# Save completed semantic reviews separately; never replace the packet or pretend pending checks passed.
python3 "$C1_CODE/opsd/dataset.py" audit-review --packet "$C1_RUN/audit_packet.json" \
  --reviews "$C1_RUN/semantic_reviews.json" --out "$C1_RUN/audit_pass.json"
"$C1_PY" "$C1_CODE/opsd/dataset.py" build --mode smoke --panel "$C1_PANEL" \
  --first-traces "$C1_RUN/b01/direct/traces" "$C1_RUN/b02/direct/traces" \
  --feedback-traces "$C1_RUN/c01/replay/traces" "$C1_RUN/c02/replay/traces" \
  --template "$C1_TEMPLATE" --audit "$C1_RUN/audit_pass.json" --tokenizer "$C1_BASE" \
  --max-len 8192 --out "$C1_RUN/smoke_data"
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 python3 "$C1_CODE/opsd/gpu_guard.py" \
  --job c1_overfit_two --receipt "$C1_RUN/overfit_guard.json" --deadline-seconds 3600 -- \
  "$C1_PY" "$C1_CODE/rft/train_trace_lora.py" --model "$C1_BASE" \
  --rows "$C1_RUN/smoke_data/overfit_two.jsonl" --out "$C1_RUN/overfit" \
  --kernel-profile torch_segmented --offload-activations --ce-chunk 1024 --r 32 --alpha 64 \
  --lr 1e-4 --grad-accum 2 --max-len 8192 --reject-truncation --overfit-two --max-steps 10 --eval-every 1
"$C1_PY" "$C1_CODE/rft/rename_adapter_for_vllm.py" \
  --adapter "$C1_RUN/overfit/final" --out "$C1_RUN/overfit/final_vllm"
python3 "$C1_CODE/opsd/gpu_guard.py" --job c1_overfit_proof \
  --receipt "$C1_RUN/proof_guard.json" --owned-container opsd-c1-proof --deadline-seconds 3600 -- \
  "$C1_PY" "$C1_CODE/opsd/server_worker.py" --phase proof --purpose overfit --panel "$C1_PANEL" \
  --adapter "$C1_RUN/overfit/final_vllm" --rows "$C1_RUN/smoke_data/overfit_two.jsonl" \
  --training-dir "$C1_RUN/overfit" --template "$C1_TEMPLATE" --container opsd-c1-proof --out "$C1_RUN/proof"
```

For corpus first/feedback stages, omit `--bootstrap`, pass the audit/proof receipts, and preserve
every shard. Corpus dataset construction additionally needs `--mode corpus --proof ...`, with the
full trace-directory lists. Do not shorten targets to satisfy the length limit. After data exists:

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 python3 "$C1_CODE/opsd/gpu_guard.py" \
  --job c1_corpus_train --receipt "$C1_RUN/train_guard.json" --deadline-seconds 3600 -- \
  "$C1_PY" "$C1_CODE/rft/train_trace_lora.py" --model "$C1_BASE" --rows "$C1_RUN/corpus/train.jsonl" \
  --eval-data "$C1_RUN/corpus/validation.jsonl" --task-disjoint --reject-truncation \
  --out "$C1_RUN/lora" --kernel-profile torch_segmented --offload-activations --ce-chunk 1024 \
  --lr 1e-4 --r 32 --alpha 64 --grad-accum 8 --max-len 49152 --max-steps 200 \
  --eval-every 25 --save-every 25 --stop-if-no-eval-gain-by 200 --min-eval-improvement 0.0001
```

The one-hour default above may interrupt a long training run. Use measured overfit timing to decide
whether a larger daytime budget is justified **before** starting it; otherwise document a stop.
Use `server_worker.py --phase proof --purpose deployment --source-adapter "$C1_RUN/lora/best"`
with its renamed counterpart, then `--phase pilot-base` and `--phase pilot-adapter` on the same
adapter-enabled stack. `compare.py --scope pilot` binds the run to that checked adapter. Eval needs
that positive complete pilot receipt; its paired reference is:

`/lambda/nfs/east-3/arc2026-drm/runs/direct_xhigh_a1_eval120_vllm030_default_full_gh200_20261008`

`compare.py --scope eval120` opens evaluation solutions only for host scoring. Neither incomplete
coverage nor a loss-only gain promotes an adapter. There is no new experimental result until the
runtime receipts actually exist.
