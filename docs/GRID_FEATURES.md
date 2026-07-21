# Grid-feature auxiliary targets

The six MVP feature families live in `src/modules/grid_features.py`. The
extractor is shared by training metadata, sidecar prediction, and candidate
scoring, so feature definitions cannot drift between those paths.

The feature head is opt-in for CodeT5-small:

```bash
CODET5_GRID_FEATURES_ENABLED=true \
CODET5_GRID_FEATURES_LOSS_WEIGHT=0.2 \
CODET5_GRID_FEATURE_RERANK_ENABLED=true \
.venv/bin/python -m src.main_implicit_grid_search --max-combinations 1
```

Training writes `grid_feature_head.pt` and its JSON architecture config next to
the model checkpoint. Inference uses two 30-class dimension distributions to
retain the smallest 99.5%-mass `(height, width)` support, then applies the
remaining feature families as soft ranking penalties. If dimension filtering
would remove every candidate, the original pool is retained.

Set `CODET5_GRID_FEATURE_HARD_DIMENSIONS=false` to make dimensions soft during
an ablation. The default feature-family priority is dimensions, change mask,
palette, transition matrix, topology, color mass/projections, then regularity.
