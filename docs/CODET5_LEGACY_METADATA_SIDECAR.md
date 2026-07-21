# CodeT5 legacy output-metadata sidecar

Legacy CodeT5 targets emit four redundant fields before the board:

```text
serialized_size height width first_seen_colors row_1 ... row_h .
```

For a grid with height `H` and width `W`, `serialized_size` is
`W * H + H - 1`. `first_seen_colors` is the color order encountered while
scanning rows from top-left to bottom-right.

The ordinary grid parser discards these fields and may pad short rows. The
sidecar preserves their agreement with the raw emitted rows so malformed or
internally contradictory candidates can be evaluated after generation.

## Capture and online policy

Capture is enabled by default for `codet5_small`; it does not alter candidate
ordering. The relevant environment variables are:

```bash
CODET5_LEGACY_METADATA_ENABLED=true
CODET5_LEGACY_METADATA_RERANK_ENABLED=false
CODET5_LEGACY_METADATA_HARD_FILTER=false
CODET5_LEGACY_METADATA_WEIGHTS='{"height":2,"width":2,"size":1,"palette_order":1}'
```

Each candidate sample records its raw decoded text and a JSON sidecar with:

- emitted size, height, width, and palette order;
- observed body size, row count, row lengths, width, and palette order;
- individual match flags;
- strict-match, mismatch-count, and match-fraction summaries.

Hard filtering has a nonempty fallback: if no candidate strictly matches, the
soft-ranked candidate set is retained. It should remain disabled until
correct-candidate retention is validated.

## Post-hoc sweep

After a sidecar-enabled eval:

```bash
.venv/bin/python scripts/analyze_codet5_legacy_metadata.py \
  --report test_reports/REPORT.json \
  --solutions data/arc-agi-1-5_eval_set_100_hard_solutions.json \
  --output test_reports/REPORT_metadata_sweep.json
```

The script compares vote-only ranking with individual and combined metadata
weights and three hard policies. It reports top-1, top-2, top-max, mean
retained candidate count, and the fraction of generated correct candidates
that survive filtering. A same-split sweep is diagnostic; choose a policy on
held-out tasks before applying it to a final evaluation.

## Confidence follow-up

The sidecar retains raw decoded text, allowing metadata-prefix and grid-body
token likelihoods to be added later without regenerating candidates when the
checkpoint is available. Token-level confidence is not yet captured because
the current CodeT5 decode paths do not all expose per-token scores in the same
form. The sweep schema already reserves prefix, body, and prefix-minus-body
confidence fields for that extension.

