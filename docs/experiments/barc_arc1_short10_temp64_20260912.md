# BARC temperature64 on the frozen ARC-1 evaluation short10

The frozen [short10 panel](barc_arc1_eval_short10_panel_20260912.json) contains the ten ARC-1 evaluation tasks with the shortest base-BARC prompts, selected from challenge inputs before scoring. The temperature arm uses the same base `barc0/Llama-3.1-ARC-Potpourri-Induction-8B` checkpoint, prompt, 1,536-token cap, 64 candidate programs per query, color-alias-compatible Bubblewrap executor, partial-training ranker, and top-two distinct-output selection as the [saved AIRV64 arm](barc_arc1_short10_loo_grpo_20260912.md). It changes only candidate generation: 64 independent outputs from the original prompt at temperature 0.8 and top-p 1.0, instead of 64 deterministic geometric × color-augmented prompts. Each task gets one generation call with `n=64` and seed `20260912 + panel_index`.

The generation command is:

```bash
cd /home/jcole75/arc2026
bash scripts/run_barc_arc1_short10_temp64.sh
```

The wrapper puts model/cache/run data on the mounted 8T volume. `generate` never opens the solution file; the wrapper invokes `score` only after all 640 samples and ten selections have a completion receipt. Raw responses, parsed programs, isolated execution results, top-two selections, protocol, and score are under `/media/jcole75/8T/arc2026-runs/barc/arc1_eval_short10_temp64_base_20260912`. The comparator's saved records are under `/media/jcole75/8T/arc2026-runs/barc/arc1_eval_short10_airv64_base_20260912`. Panel and solution SHA256 hashes match between arms.

| Base BARC candidate generation | Candidates/task | Exact top-1 | Exact in top-2 | Pooled test pixels | Mean task-pixel accuracy | Valid test grids |
|---|---:|---:|---:|---:|---:|---:|
| Temperature 0.8, top-p 1.0 | 64 | 4/10 | 4/10 | 267/315 = 84.76% | 77.48% | 266/640 |
| AIRV geometric × color, greedy | 64 | 4/10 | 4/10 | 250/315 = 79.37% | 77.69% | 525/640 |

Both arms solved the same four tasks: `66e6c45b`, `60c09cac`, `2072aba6`, and `68b67ca3`. Temperature sampling gained 20 pixels on the large `48131b3c` grid but lost three on `ca8de6ea`, explaining why pooled and mean-per-task accuracy point in different directions. The temperature arm yielded 323 parsable programs, 24 candidates with any exact visible-training pair, and 13 length-truncated samples; AIRV yielded 640 parsable programs and 83 candidates with any exact visible-training pair. Total generated tokens were 300,440 and 232,652 respectively. This is matched by candidate count and per-candidate token cap, not by total generated tokens or wall-clock compute. The ten-task panel is too small for a broad method ranking, and exact solve rate did not differ here.
