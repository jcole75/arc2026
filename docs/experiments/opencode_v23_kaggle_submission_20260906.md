# OpenCode v23 Kaggle submission, 2026-09-06

The user authorized a new ARC Prize 2026 submission of the strongest currently deployable OpenCode configuration after the frozen GH200 public-evaluation gate started.

The candidate is the existing standalone v23 L4x4 policy: four independent Qwen3.8 OpenCode workers, visible shortest-job-first ordering, a 1,200-second first-pass task ceiling, atomic submission checkpoints, and a reserved retry window for objectively unresolved slots. This is the practical L4x4 candidate; the newer 30-concurrency GH200 pseudocode scheduler is not yet deployable within the competition hardware and runtime limits.

The first pushed public run, version 2 of `jcole75/opencode-qwen3-8-l4x4-v23-coverage`, retained a 12-hour visible clock and was stopped after about six minutes when the user clarified that public runs should remain under 30 minutes. It was not submitted.

The corrected private kernel is `jcole75/opencode-qwen3-8-l4x4-v24-visible-cap`, version 3, built from `notebooks/arc2026-opencode-qwen38-l4x4-standalone-v24-visiblecap-kaggle.ipynb`. Visible execution has a 1,500-second hard clock and 120-second finalization buffer; competition reruns retain the 43,200-second clock and 600-second finalization buffer. The post-push remote pull verified `machine_shape=NvidiaL4`, notebook accelerator `nvidiaL4`, private visibility, and disabled internet. The concatenated notebook cell-source SHA-256 is `e458111b08a5a29511d1f2a01dbd0cb6cec7b16363bf3cd11494ff136162319b`.

`scripts/monitor_submit_opencode_v23_kaggle_20260906.py` watches the exact kernel. It fails closed unless version 3 finishes successfully, the remote source identity and L4x4/offline/private metadata remain exact, and `submission.json` contains all 120 public-evaluation task IDs with the required two valid grid attempts per query. Only then does it submit kernel version 3 to `arc-prize-2026-arc-agi-2`. Receipts are written under `eval_out/opencode_v23_kaggle_submission_20260906`.

Version 3 completed successfully in under 24 minutes of observed Kaggle wall time. The persisted visible clock was 1,500 seconds; four model servers consumed most of it, leaving a 61-second fallback deadline and zero completed OpenCode records. This visible run therefore validates packaging, model startup, bounded execution, and finalization, not solver accuracy. Its final `submission.json` nevertheless passed the structural gate for all 120 public-evaluation task IDs and both valid grid attempts per query, with SHA-256 `d9910f7d117475f2cab91003a605559ad699303667cee6aae44e0b649ea62a0d`.

Kaggle accepted competition submission reference `56062929` at `2026-09-06T20:50:26Z`; its currently observed status is `PENDING`, so no leaderboard score is claimed. The submitted kernel is version 3 of `jcole75/opencode-qwen3-8-l4x4-v24-visible-cap`. The competition rerun retains the 12-hour inference clock needed for the actual 120-task OpenCode pass.
