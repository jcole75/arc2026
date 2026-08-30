# Qwen3.8 doubled-Luna ARC-2 confirm15 evaluation

Status: **not achieved**. The audited hybrid scored **9.33333/15** (14/25 exact queries) against the preregistered 11.0/15 target.

## Frozen contract

- Luna-Max baseline: 5.5/15.
- Doubled target: 11/15.
- Frozen Qwen attempt-1 baseline: 7.33333/15.
- Final additive lift over frozen Qwen: +2 points.
- Final multiplier over Luna: 1.69697x.

The task panel was frozen before generation at 15 tasks and 25 queries. Qwen received training input/output pairs and test inputs only. Holdout solutions were first opened by the terminal independent scorer; no solution-feedback retries or label-based candidate selection were allowed.

## Paired task results

| task | frozen Qwen top-2 points | final hybrid points | lift | final query hits |
|---|---:|---:|---:|---:|
| `221dfab4` | 1 | 1 | 0 | 2/2 |
| `2d0172a1` | 0.5 | 0.5 | 0 | 1/2 |
| `332f06d7` | 0 | 1 | 1 | 1/1 |
| `446ef5d2` | 1 | 1 | 0 | 2/2 |
| `53fb4810` | 0 | 1 | 1 | 1/1 |
| `581f7754` | 0.5 | 0.5 | 0 | 1/2 |
| `7666fa5d` | 1 | 1 | 0 | 1/1 |
| `78332cb0` | 0 | 0 | 0 | 0/2 |
| `7b0280bc` | 1 | 1 | 0 | 1/1 |
| `88bcf3b4` | 0 | 0 | 0 | 0/2 |
| `8f215267` | 1 | 1 | 0 | 1/1 |
| `9bbf930d` | 0 | 0 | 0 | 0/1 |
| `b6f77b65` | 0.333333 | 0.333333 | 0 | 1/3 |
| `dd6b8c4b` | 1 | 1 | 0 | 2/2 |
| `e12f9a14` | 0 | 0 | 0 | 0/2 |

## Audit evidence

- All 15 tasks were protocol-clean.
- Bubblewrap network isolation and workspace/tool-trace audits passed.
- Static solver-source audit found no test-grid literals or test-index branching.
- Successful forbidden executions: 0.
- Every frozen `attempt_1` candidate was preserved byte-identically.
- The immutable archive passed its complete `SHA256SUMS` manifest.

Archive: `/media/jcole75/8T/arc2026-runs/qwen38_double_luna_confirm15_archive_gh200a_20260830`

Rendered at 2026-08-30T04:59:57.794632+00:00 from comparison SHA-256 `48e417aa4a86d74bdfa3e8fe08b6bfc9e5094138a3c91a6934262f0cc9a7c54b`.
