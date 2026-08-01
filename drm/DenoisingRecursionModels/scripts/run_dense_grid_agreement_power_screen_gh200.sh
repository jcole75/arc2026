#!/usr/bin/env bash
set -euo pipefail

# Clean strength screen for the parameter-free grid-agreement attention mask.
# Mix stays at its maximum-disagreement midpoint; the exponent changes only
# attenuation strength. Power zero is the exact ordinary 1-D RoPE control.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

export DRM_GRID_MIX_SPECS="${DRM_GRID_MIX_SPECS:-p000:0.5:amplitude_1d:0.0 p025:0.5:amplitude_1d:0.25 p050:0.5:amplitude_1d:0.5 p075:0.5:amplitude_1d:0.75 p100:0.5:amplitude_1d:1.0 p150:0.5:amplitude_1d:1.5 p200:0.5:amplitude_1d:2.0}"

exec "$ROOT_DIR/scripts/run_dense_grid_rope_mix_screen_gh200.sh"
