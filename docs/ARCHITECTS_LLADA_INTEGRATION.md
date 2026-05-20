# ARChitects LLaDA Integration

This integration wires the public ARChitects ARC 2025 masked-diffusion checkpoint into the local pipeline as a separate notebook-runner path:

- Model config: `src/modules/config/model_configs/architects_llada.py`
- Runner: `src/modules/architects_llada_runner.py`
- Downloader: `scripts/download_architects_llada_model.py`
- Default local model path: `/media/jcole75/8T/1aaa-2026-arc-data/work/hf_models/Fraser__LLaDA-8B-Recursive-ARC`
- Source repo mirror: `/media/jcole75/8T/1aaa-2026-arc-data/sources/repos/ARC2025_Solution_by_the_ARChitects`

The public checkpoint found is `Fraser/LLaDA-8B-Recursive-ARC`. I did not find a public separate shape-prediction checkpoint. The ARChitects report says the final submission used two models: one model to infer output shape and one LLaDA demasking model to fill the known output space. Because the shape model is missing, this runner is best treated as a known-shape or heuristic-shape candidate generator.

Run with:

```bash
MODEL_CONFIG_MODULES=architects_llada \
ARCHITECTS_LLADA_RECURSIONS=32 \
ARCHITECTS_LLADA_INFER_AUGS=1 \
make run
```

For controlled validation where solutions are present, use known solution shapes:

```bash
MODEL_CONFIG_MODULES=architects_llada \
ARCHITECTS_LLADA_SHAPE_SOURCE=solutions \
ARCHITECTS_LLADA_RECURSIONS=32 \
make run
```

For no-leakage runs, leave `ARCHITECTS_LLADA_SHAPE_SOURCE=symbolic`. The current symbolic shape policy uses safe shape-preserving rules and falls back to the test-input shape by default. You can disable that fallback with:

```bash
ARCHITECTS_LLADA_SHAPE_FALLBACK=none
```

The runner currently performs inference only. Per-task LLaDA TTT is not wired yet; if `ttt_enabled` is set, the runner prints a warning and uses the public recursive demasking checkpoint directly.

The original ARChitects LLaDA training code loads the model in bf16, so this config defaults to bf16 rather than 4-bit. If local VRAM is tight, an experimental 4-bit load path is available:

```bash
ARCHITECTS_LLADA_LOAD_IN_4BIT=true
```
