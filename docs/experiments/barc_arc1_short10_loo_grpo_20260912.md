# BARC AIRV64 and support-only GRPO on ARC-1 evaluation short10

The ten tasks were selected before scoring by the BARC tokenizer's shortest total test-prompt length from the ARC-1 evaluation challenge file. The [frozen panel manifest](barc_arc1_eval_short10_panel_20260912.json) contains all 400 task lengths and the exact ten selected IDs. Each selected task has one test input and two or three visible training pairs.

The unadapted BARC model generated 64 deterministic geometric × color views per task. All 640 candidate programs, sandbox verdicts, and top-two selections are frozen under `/media/jcole75/8T/arc2026-runs/barc/arc1_eval_short10_airv64_base_20260912`. Its test labels were not opened until after both inference arms and training were complete.

The [GRPO protocol](barc_arc1_short10_loo_grpo_protocol_20260912.md) trains one shared rank-8 LoRA adapter on 27 leave-one-support-pair-out folds. Fold prompts contain the other support demonstrations and the withheld support input. The withheld support output is used only by the Bubblewrap reward verifier. The original evaluation test inputs are discarded from the trainer's data structure after panel validation; no original test output is loaded. Four programs are sampled per fold, group-relative rewards drive at most one policy update, and zero-variance folds are skipped. The 4-bit NF4/BF16 policy trains on the local RTX 3090. Training receipts, rollouts, checkpoints, and adapter are in `/media/jcole75/8T/arc2026-runs/barc/arc1_eval_short10_loo_grpo_v2_20260912`.

After training, the adapted model generated the same 64 AIRV views and used the same sandbox and partial-verification ranker. Its candidate records and selections are under `/media/jcole75/8T/arc2026-runs/barc/arc1_eval_short10_airv64_grpo_20260912`. The paired scorer refused to open test labels until the base generation, training, and adapted generation all had completion receipts with matching panel and inference settings. The comparison is a transductive support-only adaptation study on these ten tasks, not a task-disjoint generalization claim.

The reproducible command sequence is:

```bash
cd /home/jcole75/arc2026
BARC_GENERATE_ONLY=1 bash scripts/run_barc_arc1_short10_airv64.sh
bash scripts/run_barc_arc1_short10_loo_grpo.sh
BARC_GENERATE_ONLY=1 bash scripts/run_barc_arc1_short10_airv64.sh \
  --adapter-path /media/jcole75/8T/arc2026-runs/barc/arc1_eval_short10_loo_grpo_v2_20260912/adapter \
  --run-root /media/jcole75/8T/arc2026-runs/barc/arc1_eval_short10_airv64_grpo_20260912
PYTHONPATH=scripts:. .venv/bin/python scripts/score_barc_arc1_short10_grpo_pair.py
```

## Completed result

All 27 folds completed in 1,477.4 seconds, with 108 sampled programs, 25 policy updates, two zero-variance skips, and four exact withheld-support predictions. The final adapter and all per-fold rollouts/checkpoints are saved with SHA256 receipts. The paired scorer then opened test labels and wrote `/media/jcole75/8T/arc2026-runs/barc/arc1_eval_short10_loo_grpo_v2_20260912/test_comparison_score.json`.

| Model | Candidates/task | Exact top-1 | Exact in top-2 | Pooled test pixels | Mean task-pixel accuracy | Valid test grids |
|---|---:|---:|---:|---:|---:|---:|
| Base BARC | 64 | **4/10** | **4/10** | **250/315 = 79.37%** | **77.69%** | 525/640 |
| BARC + support-only GRPO | 64 | **4/10** | **4/10** | **244/315 = 77.46%** | **75.33%** | 516/640 |

The four exactly solved tasks were the same in both arms: `66e6c45b`, `60c09cac`, `2072aba6`, and `68b67ca3`. GRPO changed the selected top prediction on only three tasks (`4cd1b7b2`, `ca8de6ea`, `48131b3c`), losing one, one, and four test pixels respectively. On `48131b3c`, the adapted selection's visible-training rank improved from zero to one exact pair while its test-pixel match fell from 28/64 to 24/64. This illustrates why leave-one-out support rewards and visible-training rank must be evaluated on the untouched query rather than treated as a solved test.

Both arms had 640 parsable programs. The base generated 232,652 output tokens and the adapted model 231,243. Summed generation-and-sandbox batch times were 1,027.3 seconds for base and 2,534.0 seconds for the vLLM LoRA serving path, excluding model startup. Similar output token counts suggest serving-path overhead contributed to the slower adapted run; this is not an equal-time comparison. With the same 64-view inference protocol, this one shared GRPO pass **did not improve exact accuracy and reduced pixel accuracy** on the fixed short10 panel.
