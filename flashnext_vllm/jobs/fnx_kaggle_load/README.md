# Flash-Next keep-384 fast load on Kaggle 4x L4 (lossless)

Measured 19-Oct 23:47-23:51 ET on `sonphamorg/arc2fnx-k384-fastload` (Kaggle L4x4, offline): **191.9 s from cell
start to a served smoke completion**. Jack's SGLang path took ~53 min; stock vLLM's loader alone took 39 min.
Without the compile-cache pack the same path takes 562 s.

The model is Jack's prune25 mask (`masks/keep384_jack.json`) on the INT4 "full" stack (`fnx_lanes.config_args`).

## Pieces

| File | What |
|---|---|
| `plugin/arc2_fnx_load` | vLLM plugin wheel. `--load-format fnx_overlay` (overlay loader); `ARC2_FNX_PARAM_HASHES` (load-path equality); `ARC2_FNX_PARALLEL_SPAWN` (workers start in parallel); `ARC2_FNX_STARTUP_TRACE` (stack sampler) |
| `build_overlay.py` | Pruned + requantized checkpoint -> sha256-checked byte ranges of the public hybrid + `overlay-*.safetensors` |
| `box_overlay.py` | Prune -> requant -> overlay -> stock-vs-overlay boots (hashes, greedy) -> compile-cache pack. Runs on a box, or on Kaggle via `kaggle_build_overlay.py` |
| `kaggle_venv_build.py` | CPU notebook: offline vLLM 0.30 venv as 32 tar parts |
| `kaggle_fast.py` | The fast-load driver (see its docstring), with a phase table at `fnx/phases.json` |
| `make_kaggle_load.py` | Builds the Kaggle dataset / notebook dirs (`probe`, `bundle`, `venv`, `build`, `cold`, `warm`) |
| `summarize_kaggle.py` / `startup_stacks.py` | Phase table / startup stack summary of a downloaded run |
| `io_probe.py` | gcsfuse read rates by stream count |

## Rebuild order

1. `python make_kaggle_load.py bundle`, then `kaggle datasets version -p <abs path>/_kaggle/bundle -m ...`. Wait for "ready".
2. `venv` notebook, only if packages change.
3. `build` notebook (overlay + hash proof), only if the mask or the requant change.
4. `cold` notebook (regenerates the compile caches).
5. `warm` notebook.

Push each notebook with `kaggle kernels push -p <abs path>`; Windows needs absolute paths.

Notes: `side-session-notes/local_39800009-.../fnx-05-kaggle-load.md` (phase table, levers, caveats).
