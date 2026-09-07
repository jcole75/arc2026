# Qwen3.8 stage-1200 max6 second-attempt production-union audit

## Result

The previously reported `+2.0/15` was real relative to its frozen matched
confirm15 control, but it does **not** add coverage to the strongest full30
production primary.

| Candidate bank on confirm15 | Official top-2 | Exact tasks | Query hits |
| --- | ---: | ---: | ---: |
| Production full30 pre32K primary | 7.8333 / 15 | 7 | 11 / 25 |
| Production primary + stage-1200 max6 attempt_2 | 7.8333 / 15 | 7 | 11 / 25 |

Delta: `0.0` official points, zero added exact tasks, and zero changed task
points.

The max6 run generated three non-placeholder second-attempt task outputs. Its
two exact second-attempt tasks, `332f06d7` and `53fb4810`, were already exact in
the production primary. The other apparent gains in the matched hybrid,
`221dfab4` and `446ef5d2`, came from the older frozen attempt_1 rather than the
new attempt_2.

## Consequence

Do not treat the max6 second-attempt lineage as additive Kaggle evidence. Any
follow-up must be reported in two lanes:

1. the matched frozen-control lane, which measures the single-variable system
   change; and
2. the production-union lane, which determines whether the generated
   attempt_2 is deployable.

The live max2 early-handoff experiment remains useful as a speed/mechanism
test, but promotion now requires positive production-union coverage, not only
retaining the older matched-control `+2.0`.

## Provenance

- Production primary:
  `/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260827T1047Z-gh200a-full30-pre32k-c8-complete/full30_pre32k`
- Max6 second-attempt archive:
  `/media/jcole75/8T/arc2026-runs/qwen38_primary_preserving_second_attempt_confirm15_stage1200_c8_gh200a_20260830`
- Machine-readable audit:
  `eval_out/qwen38_second_attempt_stage1200_max6_production_union_audit_20260831.json`
- Audit SHA-256:
  `47f516c0dab8c5479a8e100c97f51865b91e28213d03df2cb8bb53bf7b5a1563`
- Audit tool:
  `scripts/compare_primary_preserving_second_attempt_to_production.py`
- Audit-tool SHA-256:
  `54d9ebf907007487074b7dbc233e3d1396a7f9f708708a1d5eb914ab7c61d131`

Solutions were read only by the controller-side post-generation scorer. The
generation artifacts and both candidate sources predate this audit.
