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
       [--stack s56|s56k|s56h]
--stack s56 (Son, 23-Oct): the 56-lane stack (s56_config.py: e120-w56m's levers, 920 tok/s) from <owner>/arc2fnx-s56-bundle
and <owner>/arc2fnx-s56-cache (the keep340_tau overlay build is shared with s48), and the scheduler that keeps playing
each puzzle until it has an answer, then reruns answered ones shortest first (s56_config.SCHEDULER: adaptive cap,
long lanes, --tail-priority finish, forced answers on resumes).
--stack s56k: the same plus the KV block re-pack (s56k_config.py) from <owner>/arc2fnx-s56k-bundle and
<owner>/arc2fnx-s56k-cache, its own notebook slug, so the s56 v1 entry and its data stay untouched.
--stack s56h (24-Oct): s56k plus the hadacore row-padding fix (s56h_config.py, ARC2_FNX_HADA_PAD=128) from
<owner>/arc2fnx-s56h-bundle; same argv as s56k, so it restores s56k's compile caches (arc2fnx-s56k-cache).
"""
from __future__ import annotations

import argparse
import importlib.util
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
SLUG_S56 = "arc2026-nvarc38-fnx-s56-v030-20261023"
SLUG_S56K = "arc2026-nvarc38-fnx-s56k-v030-20261023"
SLUG_S56H = "arc2026-nvarc38-fnx-s56h-v030-20261024"
S56_CONFIG = Path(r"D:\codex-work\arc2-vllm-fnx\jobs\fnx_s48_kaggle\s56_config.py")
S56K_CONFIG = Path(r"D:\codex-work\arc2-vllm-fnx\jobs\fnx_s48_kaggle\s56k_config.py")
S56H_CONFIG = Path(r"D:\codex-work\arc2-vllm-fnx\jobs\fnx_s48_kaggle\s56h_config.py")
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

DESCRIPTION_S56 = """# NVARC 38.61 + Flash-Next stack56 / stock vLLM 0.30 (C27, 56 lanes)

NVARC runs first with the unchanged 38.61 cells and time caps, then releases all
four GPUs to the isolated vLLM venv. Flash-Next serves stack56: stack48 (keep-340
equal-tau mask, INT8 dense / lm_head / HC, skip-4 fused refill, host embedding,
Triton W8A16, DP2 x TP2 + EP4, INT4 KV, Marlin, host PLE) with 56 lanes, top-64
logits per TP rank, P2P collectives, 2048-token chunks and decode-only CUDA graphs
(eval120: 920 tok/s steady vs 776 for 48 lanes; KV pool 1.66M tokens per engine).

Scheduler: smallest tasks first; a first answer is cut at 65,536 tokens only while
fresh puzzles wait, otherwise it thinks on in place (up to 24 long lanes) with the
answer forced before the 98,304 context limit. When the queue is empty, puzzles
without an answer play on first (a cut one continues its own reasoning, and gets
its answer forced at the limit); then free lanes give answered puzzles a second
attempt, fewest first-pass thinking tokens first. Slots: attempt 1's answer, then
attempt 2's answer; when the two agree, a follow-up answer ("suppose it is wrong")
instead, the rerun asking its own follow-up only when none differs.

Hidden: xhigh, ARC Prize prompt, chain-tests and second guess gated by NVARC.
Slots: LLM first, NVARC top, LLM follow-up, NVARC second, distinct valid grids.
Public: unchanged four-task acceptance panel, then a full-lane speed check on the
public eval tasks (written under the run directory only; never into the submission).
"""

DESCRIPTION_S56K = DESCRIPTION_S56.replace(
    "# NVARC 38.61 + Flash-Next stack56 / stock vLLM 0.30 (C27, 56 lanes)",
    "# NVARC 38.61 + Flash-Next stack56k / stock vLLM 0.30 (C27, 56 lanes, KV block 1248)").replace(
    "(eval120: 920 tok/s steady vs 776 for 48 lanes; KV pool 1.66M tokens per engine).",
    "(eval120: 920 tok/s steady vs 776 for 48 lanes; KV pool 1.66M tokens per engine), plus\n"
    "1,248-token KV blocks with unpadded Mamba state pages (eval120 at 56 lanes: 936 tok/s,\n"
    "0 preemptions vs 4, KV pool 1.76M tokens per engine).")
assert DESCRIPTION_S56K != DESCRIPTION_S56
DESCRIPTION_S56H = DESCRIPTION_S56K.replace(
    "# NVARC 38.61 + Flash-Next stack56k / stock vLLM 0.30 (C27, 56 lanes, KV block 1248)",
    "# NVARC 38.61 + Flash-Next stack56h / stock vLLM 0.30 (C27, 56 lanes, KV block 1248, hadacore fix)").replace(
    "0 preemptions vs 4, KV pool 1.76M tokens per engine).",
    "0 preemptions vs 4, KV pool 1.76M tokens per engine). The INT4 KV write pads its Hadamard rows to\n"
    "a multiple of 128: stock vLLM 0.30 hadacore returns garbage on odd row counts and can fault on the\n"
    "first prefill (vllm-project/vllm#63514); padded it is exact for every row count.")
assert DESCRIPTION_S56H != DESCRIPTION_S56K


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
    ap.add_argument("--stack", choices=["s48", "s56", "s56k", "s56h"], default="s48")
    ap.add_argument("--push-dir", type=Path, default=None,
                    help="default jobs/fnx_s48_kaggle/_kaggle/entry in arc2-vllm-fnx (s56: entry56, s56k: entry56k, s56h: entry56h)")
    a = ap.parse_args()
    owner = a.owner
    s56 = a.stack in ("s56", "s56k", "s56h")
    slug = {"s48": SLUG, "s56": SLUG_S56, "s56k": SLUG_S56K, "s56h": SLUG_S56H}[a.stack]
    if a.slug or a.timed_seconds:
        slug = a.slug or f"arc2026-fnx-{a.stack}-evaltimed{a.timed_seconds // 3600}h-20261023"
    kowner = a.kernel_owner or owner
    push_dir = a.push_dir or Path(r"D:\codex-work\arc2-vllm-fnx\jobs\fnx_s48_kaggle\_kaggle") / {
        "s48": "entry", "s56": "entry56", "s56k": "entry56k", "s56h": "entry56h"}[a.stack]
    bundle, build_kernel, venv = (f"{owner}/arc2fnx-{a.stack}-bundle", f"{owner}/arc2fnx-s48-overlay-build",
                                  f"{owner}/arc2fnx-venv-vllm030")
    # kaggle_cache_s48.py: a boot of the stack + compile-cache pack; s56h launches s56k's argv, so it shares its cache
    cache_kernel = f"{owner}/arc2fnx-{'s56k' if a.stack == 's56h' else a.stack}-cache"
    stack = None
    if s56:
        spec = importlib.util.spec_from_file_location(f"{a.stack}_config", {"s56": S56_CONFIG, "s56k": S56K_CONFIG, "s56h": S56H_CONFIG}[a.stack])
        stack = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(stack)
    nfv.MODULES = nfv.MODULES + ("c27_fnx_s48_runtime.py", "fnx_s48_speedcheck.py")
    final = nfv.FINAL_CELL.replace("from c26_flashnext_vllm_runtime import run as run_flashnext",
                                   "from c27_fnx_s48_runtime import run as run_flashnext")
    assert final != nfv.FINAL_CELL
    nfv.FINAL_CELL = final

    def kernel_metadata(code_file=None):
        return dict(id=f"{kowner}/{slug}", title=slug, code_file=code_file or slug + ".ipynb", language="python",
                    kernel_type="notebook", is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False,
                    machine_shape="NvidiaL4", docker_image=c25b.DOCKER, dataset_sources=[bundle, nfv.HYBRID],
                    model_sources=[NVARC_MODEL],
                    kernel_sources=["sorokin/pip-install-unsloth-flash-patch", venv]
                    + ([] if a.no_overlay else [build_kernel]) + ([] if a.no_cache else [cache_kernel]),
                    competition_sources=["arc-prize-2026-arc-agi-2"])

    nfv.kernel_metadata = kernel_metadata
    options = api.Options(llm="flashnext-vllm", llm_streams=stack.LANES if s56 else 48,
                          max_context=stack.MAX_LEN if s56 else 98304,
                          sglang_batched_tokens=stack.BATCH if s56 else 4096,
                          kv_dtype="bf16", fnx_kv_cache="int4_per_token_head", fnx_moe_backend="marlin",
                          fnx_dense_bits="INT8", fnx_ssm_state="bfloat16", followup_gate=True, visible_skip=False,
                          direct_max_tokens=65536, tail_pass=a.tail_pass or s56, tail_resume=a.tail_resume or s56,
                          tail_branch=a.tail_branch,
                          **({"fnx_timed_visible_seconds": a.timed_seconds} if a.timed_seconds else {}))
    options.validate()
    nb, report = nfv.build(options, api)
    settings_at = nb["metadata"]["c25_reference_layout"]["7"]
    cfg = api.literal(nb, "SETTINGS")
    cfg.update(run_id=slug, bundle_dataset=bundle, overlay_dataset=build_kernel, overlay_dataset_name=build_kernel,
               venv_kernel=venv, fnx_config=f"stack{stack.LANES if s56 else 48} (s48_config.py in the bundle dataset)",
               visible_speed_minutes=a.speed_minutes)
    if s56:
        cfg.update(stack.SCHEDULER)
    api.set_source(nb["cells"][settings_at], nfv.settings_source(cfg))
    api.set_source(nb["cells"][0], {"s56": DESCRIPTION_S56, "s56k": DESCRIPTION_S56K, "s56h": DESCRIPTION_S56H}[a.stack] if s56 else DESCRIPTION)
    nfv.check_contract(nb, api)
    out = ROOT / "notebooks" / f"{slug}.ipynb"
    out.write_bytes(api.notebook_bytes(nb))
    meta = kernel_metadata(out.name)
    out.with_suffix(".kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    shutil.rmtree(push_dir, ignore_errors=True)
    push_dir.mkdir(parents=True)
    shutil.copy2(out, push_dir / out.name)
    (push_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({"notebook": str(out), "push_dir": str(push_dir), "cells": len(nb["cells"]),
                      "settings": {k: cfg[k] for k in ("llm_streams", "batched_tokens", "kv_cache_dtype",
                                                       "indexer_kv_dtype", "ssm_state_dtype", "moe_backend",
                                                       "direct_max_tokens", "direct_followup_gate",
                                                       "visible_speed_minutes", "visible_max_seconds")}
                      | {k: cfg.get(k) for k in (stack.SCHEDULER if s56 else ())},
                      "kernel_metadata": meta}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
