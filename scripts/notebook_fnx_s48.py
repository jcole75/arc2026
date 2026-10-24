#!/usr/bin/env python3
"""Build the C27 entry: NVARC 38.61 + Flash-Next stack48 (Son, 22-Oct), on Son's Kaggle account.

Jack's C26 builder (notebook_flashnext_vllm.build) runs unchanged for the NVARC cells, the controller, the client,
the follow-up gate and the merge; then:
  runtime   c27_fnx_s48_runtime.py (+ fnx_s48_speedcheck.py) inline, and the final cell imports C27: the serving
            launch and env come from s48_config.py in the bundle dataset (the eval120-measured stack48 arm)
  settings  48 lanes, 4096-token chunks, INT4 KV + BF16 indexer, bf16 state, Marlin, 65,536-token first-turn cap,
            follow-up gate on, visible_speed_minutes (default 10; Son, 22-Oct: every run under 45 min): on the visible run only, a full-lane speed check
            after the acceptance panel, inside the visible clock; no visible-skip
  inputs    <owner>/arc2fnx-s48-bundle (dataset), the public hybrid, kernel outputs <owner>/arc2fnx-venv-vllm030 (venv)
            <owner>/arc2fnx-s48-overlay-build (overlay) and <owner>/arc2fnx-s48-cache (compile caches), NVARC's model
            and patch kernel
Writes notebooks/<SLUG>.ipynb (+ .kernel-metadata.json) and a push dir (--push-dir) with kernel-metadata.json.
Runs on Windows: the C24 runtime imports fcntl, which the builder never calls, so it is stubbed at import.
Usage: python scripts/notebook_fnx_s48.py [--owner sonphamorg] [--speed-minutes 10] [--no-cache] [--push-dir DIR]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import types
from pathlib import Path

sys.modules.setdefault("fcntl", types.ModuleType("fcntl"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_notebook as api  # noqa: E402
import notebook_flashnext_sglang as c25b  # noqa: E402
import notebook_flashnext_vllm as nfv  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SLUG = "arc2026-nvarc38-fnx-s48-v030-20261022"
NVARC_MODEL = "sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1"
DESCRIPTION = """# NVARC 38.61 + Flash-Next stack48 / stock vLLM 0.30 (C27)

NVARC runs first with the unchanged 38.61 cells and time caps, then releases all
four GPUs to the isolated vLLM venv. Flash-Next serves our eval120-measured
stack48 config (774 tok/s steady, 16.7 solved/h on all 120 public eval tasks):
keep-340 (equal-tau mask) of the public W4A16 + FP8-PLE hybrid (through the
fnx_overlay loader when the overlay build's output is attached, else pruned and
requantized here from the mounted hybrid), INT8 dense / QSA / HC-up / lm_head / HC-down, skip-4
batch-aware expert refill (fused Triton), host embedding, Triton W8A16 for the
small layers, DP2 x TP2 + EP4, 48 lanes, INT4 KV + BF16 indexer, bf16 state,
Marlin MoE, host-offloaded PLE; compile caches from a stack48 boot on this machine
(arc2fnx-s48-cache) when attached.

Hidden: xhigh, ARC Prize prompt, 65536 first-turn cap, one attempt, chain-tests
and second guess gated by NVARC (skipped when NVARC top differs).
Slots: LLM first, NVARC top, LLM follow-up, NVARC second, distinct valid grids.
Public: unchanged four-task acceptance panel, reduced NVARC augmentations and
no-thinking direct requests, then a full-lane speed check on the public eval
tasks (written under the run directory only; never into the submission).

An early complete fallback precedes both models. One server restart is allowed
on death or decode-token stall; completed answers and pending second guesses
resume from an atomic checkpoint. Global clocks include all setup.
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", default="sonphamorg")
    ap.add_argument("--speed-minutes", type=int, default=10)
    ap.add_argument("--no-overlay", action="store_true",
                    help="leave the overlay build's output out of the inputs: the runtime builds the checkpoint itself")
    ap.add_argument("--no-cache", action="store_true",
                    help="leave the stack48 compile-cache kernel out of the inputs: kernels compile at boot (~4 min)")
    ap.add_argument("--kernel-owner", default=None,
                    help="Kaggle account that runs the notebook (default --owner); inputs stay under --owner")
    ap.add_argument("--timed-seconds", type=int, default=0,
                    help="TEST build: visible mode on all public eval tasks with this hidden-run clock (no submission)")
    ap.add_argument("--slug", default=None, help="kernel slug (default: the entry slug, or an evaltimed slug)")
    ap.add_argument("--tail-pass", action="store_true",
                    help="after the first pass, spend the clock left to the hard deadline on tiered tail attempts")
    ap.add_argument("--tail-branch", type=int, default=0,
                    help="with --tail-pass: answered outputs' first tail try branches from their reasoning minus N tokens")
    ap.add_argument("--tail-resume", action="store_true",
                    help="with --tail-pass: the first tail try of a capped output continues its own reasoning")
    ap.add_argument("--push-dir", type=Path, default=Path(r"D:\codex-work\arc2-vllm-fnx\jobs\fnx_s48_kaggle\_kaggle\entry"))
    a = ap.parse_args()
    owner = a.owner
    global SLUG
    if a.slug or a.timed_seconds:
        SLUG = a.slug or f"arc2026-fnx-s48-evaltimed{a.timed_seconds // 3600}h-20261023"
    kowner = a.kernel_owner or owner
    bundle, build_kernel, venv = (f"{owner}/arc2fnx-s48-bundle", f"{owner}/arc2fnx-s48-overlay-build",
                                  f"{owner}/arc2fnx-venv-vllm030")
    cache_kernel = f"{owner}/arc2fnx-s48-cache"  # kaggle_cache_s48.py: stack48 boot + compile-cache pack
    nfv.MODULES = nfv.MODULES + ("c27_fnx_s48_runtime.py", "fnx_s48_speedcheck.py")
    final = nfv.FINAL_CELL.replace("from c26_flashnext_vllm_runtime import run as run_flashnext",
                                   "from c27_fnx_s48_runtime import run as run_flashnext")
    assert final != nfv.FINAL_CELL
    nfv.FINAL_CELL = final

    def kernel_metadata(code_file=None):
        return dict(id=f"{kowner}/{SLUG}", title=SLUG, code_file=code_file or SLUG + ".ipynb", language="python",
                    kernel_type="notebook", is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False,
                    machine_shape="NvidiaL4", docker_image=c25b.DOCKER, dataset_sources=[bundle, nfv.HYBRID],
                    model_sources=[NVARC_MODEL],
                    kernel_sources=["sorokin/pip-install-unsloth-flash-patch", venv]
                    + ([] if a.no_overlay else [build_kernel]) + ([] if a.no_cache else [cache_kernel]),
                    competition_sources=["arc-prize-2026-arc-agi-2"])

    nfv.kernel_metadata = kernel_metadata
    options = api.Options(llm="flashnext-vllm", llm_streams=48, max_context=98304, sglang_batched_tokens=4096,
                          kv_dtype="bf16", fnx_kv_cache="int4_per_token_head", fnx_moe_backend="marlin",
                          fnx_dense_bits="INT8", fnx_ssm_state="bfloat16", followup_gate=True, visible_skip=False,
                          direct_max_tokens=65536, tail_pass=a.tail_pass, tail_resume=a.tail_resume, tail_branch=a.tail_branch,
                          **({"fnx_timed_visible_seconds": a.timed_seconds} if a.timed_seconds else {}))
    options.validate()
    nb, report = nfv.build(options, api)
    settings_at = nb["metadata"]["c25_reference_layout"]["7"]
    cfg = api.literal(nb, "SETTINGS")
    cfg.update(run_id=SLUG, bundle_dataset=bundle, overlay_dataset=build_kernel, overlay_dataset_name=build_kernel,
               venv_kernel=venv, fnx_config="stack48 (s48_config.py in the bundle dataset)",
               visible_speed_minutes=a.speed_minutes)
    api.set_source(nb["cells"][settings_at], nfv.settings_source(cfg))
    api.set_source(nb["cells"][0], DESCRIPTION)
    nfv.check_contract(nb, api)
    out = ROOT / "notebooks" / f"{SLUG}.ipynb"
    out.write_bytes(api.notebook_bytes(nb))
    meta = kernel_metadata(out.name)
    out.with_suffix(".kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    shutil.rmtree(a.push_dir, ignore_errors=True)
    a.push_dir.mkdir(parents=True)
    shutil.copy2(out, a.push_dir / out.name)
    (a.push_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({"notebook": str(out), "push_dir": str(a.push_dir), "cells": len(nb["cells"]),
                      "settings": {k: cfg[k] for k in ("llm_streams", "batched_tokens", "kv_cache_dtype",
                                                       "indexer_kv_dtype", "ssm_state_dtype", "moe_backend",
                                                       "direct_max_tokens", "direct_followup_gate",
                                                       "visible_speed_minutes", "visible_max_seconds")},
                      "kernel_metadata": meta}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
