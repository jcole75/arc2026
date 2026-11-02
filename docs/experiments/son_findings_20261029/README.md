# Son's Flash-Next progress, 28 Oct – 1 Nov 2026 (last update 1 Nov, 7:45 PM ET)

This branch syncs the local Flash-Next tree (fnx, after 2052877) into `flashnext_vllm/`, adds the notebook builders and
entries, and records results. Everything in this note was measured on arc2-jobs boxes or offline from their outputs.

## Kaggle entries

| Date (UTC) | Entry | Score |
|---|---|---|
| 27 Oct | `arc2026-nvarc38-fnx-r64-v030-20261026`: NVARC38 + FN r64 (REAP-256 + MTP-1, 64 lanes) | 46.39 |
| 28 Oct | `arc2026-nvarc38-fnx-r64r-v030-20261028`: r64 + in-server roll + compact rejection | 39.03 |
| 29 Oct | 46.39 notebook + temperature 0.6 on every client request | 25.28 |
| 30 Oct | FN-only r64 notebook + temperature 0.6 + top_p 1.0 on every request | **47.08** |

25.28 is about what NVARC alone scores, so FN's half probably produced little on the hidden run. The cause has not
been looked into.

r64r shipped a roll bug: every roll raised before installing the position offset. Rolled requests went on at the
wrong positions. It was fixed the same night; see "Roll" below.

## Harness results (eval60 = 60 tasks / 87 outputs; noise about ±5 outputs per arm)

- **Temperature 0.6** beats the model default of 1.0. Lattice's eval measured 83 vs 60 and 82 vs 71 of 172 on 2 seeds.
  On RTX eval60 the T 0.6 control scored 52.50, against r64 at T 1.0 on L4 at 25.0. The RTX box contributes part of
  that gap (it has 3x the KV, so outputs aren't preempted).
- **Code-verify** (`--code-verify`, jobs/fnx_tail_ab/code_verify.py): it ties its control, 44 vs 44 outputs. FN
  writes a `transform(grid)`; verified programs were right 44 of 51 times, but the control solves the same outputs
  directly. It costs tokens: 18 vs 4 capped first passes. Not shipped.
- **A colour-permuted whole-puzzle view** (`--color-perm 7`) is the best second sample. The union of first-pass
  answers right with the control: cperm 48, rot90 45, code-verify 43, from a control alone of 35. An earlier pair of
  identical runs went 18+18 → 26.
- **Merge order** (offline, eval60, with NVARC aug-6 answers):

| Merge | Score |
|---|---|
| [FN, NVARC, FN 2nd, NVARC 2nd] (current) | 54.17 |
| [FN, FN cperm, NVARC, NVARC 2nd] | 56.67 |
| Agreement vote over all four | 57.50 |

  A cperm pass that differs from a wrong first answer is right 12/39 times; NVARC's top answer is right 5/39 on the
  same outputs. This agrees with Lattice's 22–33% for independent reruns vs 3–6% for the follow-up turn.
- **Timed 6 h eval120** (the Kaggle-scale clock):
  - NVARC + r64 + T 0.6 + code-verify scored 40.56, ran out of clock and had no crash. The 46.81 reference is the D3
    stack (GDN replay + compact rejection).
  - FN alone, untimed, two full passes on RTX scored 42.50 on eval120.

## KV and speed levers on 4x L4 (r64 arm, eval60 entry client, 125-min window)

Per-engine KV at max_model_len 98,304; the baseline is 1,856,272 tokens (18.86x).

| Lever | KV / engine | Effect | Status |
|---|---|---|---|
| FP8 indexer + KV block 1280 | 1,963,008 (19.97x, +5.8%) | Accuracy-neutral on 49 capped traces (same 9/49) | ready |
| Compact rejection, exact thinking budget (`compact_reject.py`) | — | 818 vs 769 tok/s; 43.33 vs 37.5 on eval60 | ready |
| FP8 indexer + 1280 + compact rejection ("base v1") | 1,963,008 | 854 tok/s (steady 798); 5 preemptions vs 21 | ready |
| `state_slots.py` (PLE short-conv + indexer ring in private slots) | 1,917,468 (19.51x, +3.3%) | Warm-up crash fixed (clamp to slot 0); slot blocks subclass KVCacheBlock | box-proven |
| `gdn_spec_private.py` (MTP column 1 of the GDN state in compact private buffers; needs GDN replay) | 1,939,269 (19.73x, +4.5%) | Bitwise check vs replay alone: 72 verify + 528 flush, 0 bad | box-proven |
| `host_tier.py` (preempted lanes' blocks swapped to pinned host RAM, restored with no recompute) | parked requests | arc2fnx-hosttier2-1029: 4 swap-outs, 3 swap-ins, all checksums ok (one with MTP acc 2, 73 states re-canonicalised). 57–81 ms out and 61–63 ms in per 0.36 GB (~5–6 GB/s per TP rank), vs ~35 s to recompute a 65–69k request on the stock engine | box-proven |
| `kv_roll.py` (keep the last 32k at 64k, 2k refresh, GDN state kept) | caps lanes at ~64k | +6.6% tok/s, preemptions 4 vs 21; eval60 41.67 vs 43.33 (noise) | fixed; needs another A/B |
| GPU memory utilization 0.97 | +1.9% | MTP drafter prefill OOM (80 MiB short) on the fly box | dropped |

Two bugs found on boxes are fixed in this sync:

- **Uniform spec groups.** The worker can see a GDN group as vLLM's `UniformTypeKVCacheSpecs` while the scheduler
  sees `MambaSpec`. kv_roll and host_tier now read each layer's own spec.
- **Slots dataclass.** vLLM 0.30's `KVCacheBlock` is a `slots=True` dataclass, so a plugin cannot tag a block with a
  new attribute. state_slots and gdn_spec_private now use a subclass or `pool=`.

Gotcha: Git Bash rewrites `--env X=/kaggle/...` into `C:/Program Files/Git/kaggle/...`. Submit with
`MSYS_NO_PATHCONV=1` or from a Python subprocess.

Speed arms, 29 Oct (L4 eval60, entry client, T 0.6, 125-min window, scored 30 Oct):

| Arm | Score | Outputs | tok/s (steady) | Preemptions | KV / engine |
|---|---|---|---|---|---|
| base v1 (FP8 indexer + 1280 + compact rejection) | 40.83 | 33 | 854 (798) | 5 | 1,963,008 |
| compact rejection only | 43.33 | 37 | 818 (752) | 21 | 1,856,272 |
| **v2** = v1 + GDN replay + gdn_spec_private + state slots (`arc2fnx-e60h-v2od-1029`) | **50.0** | **40** | 884.5 (823.1) | **0** | 2,168,470 (22.06x, +16.8%) |
| v1 + host tier 12 GiB (`arc2fnx-e60h-v1host-1029`) | 40.83 | 35 | 882 (830) | 12, swapped | 1,963,008 |
| v2 + my keep192_reap (`arc2fnx-e60h-v2k192-1029`) | 0.83 | 1 | crashed at 13 min | — | 2,624,138 (26.7x) |

- v2k192 died on a Triton "CUDA out of memory" loading a w8a16 kernel at util 0.96, with KV only 35% used. Its
  memory profile matched v2's, so keep192 arms since run at util 0.95. MTP-1 works with a keep192 mask (acceptance
  0.772 vs 0.768).
- Where v2's 5.70M prompt tokens came from:

| Source | Requests | Mean history | Tokens | Share |
|---|---|---|---|---|
| Follow-up second guesses | 69 | 53.5k | 3.69M | 65% |
| Chained test inputs | 14 | 50.8k | 0.71M | 12% |
| Tail resumes | 4 | 92.5k | 0.37M | 6% |
| Fresh prompts | | | 0.92M | 16% |

  The follow-ups found 2 new right outputs. In minutes 40–100, prefill ran at 800–1,500 tok/s and per-lane decode fell
  from 20.8 to 9–13. Chained inputs pay their way: 8 of 14 right on ~17k tokens each, against 28 of 60 on ~61k for
  first inputs.

## 1 Nov: lossless speed levers and Jack's step 24 (final results, 7:45 PM ET)

**Best measured config: Jack's step 24 at a 120k context with state reload: 60.00 on eval60, 49 right after 2
tries.** That is the best eval60 run so far. The main risk is a GPU out-of-memory crash in the GDN metadata build at
util 0.96 without skip-4. It killed 3 of the 7 step-24 arms ("Step-24 sweep" below).

**The P2P all-reduce gate is confirmed: +16.5% decode tok/s, bit-identical results.** Turn it on in an entry with
`ARC2_FNX_P2P_GATE=rs`; the code is in the plugin wheel since 7c8e2ddd, so no rebuild. Everything else below is
env-gated, off unless set, and passes its CPU stub or mock test; the box results are under "Step-24 sweep".

| Lever | Env / flag | State |
|---|---|---|
| P2P all-reduce gate | `ARC2_FNX_P2P_GATE=rs` (with `ARC2_FNX_P2P=ag,rs,ar`) | **confirmed** on a box (below); its full eval run went 82 min clean, then was preempted and OOM'd on restart |
| State reload on the v2 stack | `ARC2_FNX_HOST_TIER=16`, `ARC2_FNX_STATE_RELOAD=1`; client `--state-reload` | **box-proven**: exact, 0 restore errors; same tok/s, more work done (below) |
| No stop-token drafts | `ARC2_FNX_NO_STOP_DRAFT=248046,248044` | in every reload arm; 0 save skips (31 Oct: 56) |
| Saves at the soft cap, for tail resumes | client `--state-reload` with `--adaptive-cap` and `--tail-resume` | box-run; 10-21 loads miss per run (below) |
| Prebuilt RL checkpoint on the box harness | `FNX_ACC_FINAL_OVERLAY=<safetensors>`, `_TENSORS=<n>` | used by the step-24 sweep |

**P2P incast (the largest lossless lever found).** `arc2fnx-kprof2-1029` profiled r64 at 64 lanes x 39k: 92 ms per
step. The P2P `_sum_kernel` took 18.2 ms of that, against a 6.0 ms floor (149 calls x 40 us). A trace analysis (scripts
in `p2p_wait/`) found the waiting is a PCIe stall, not compute skew:
- When one DP pair ends its MoE reduce-scatter first, its post-MoE TP all-reduce pushes into the other pair's GPUs
  while that pair's reduce-scatter transfer is still in flight.
- That transfer then spins 150-650 us. This happens in 26% of reduce-scatters: 64% stall with such a push within 60 us
  of them, and 0 of 847 stall without one.
- The trace estimate was about 8.1 ms per step, minus about 1.3 ms of lost pre-staging: ~7% of the step. The box
  measurement below came out larger.
- `ARC2_FNX_P2P_GATE=rs` (p2p_comm.py): the all-reduce that directly follows a reduce-scatter on a rank first trades an
  arrival flag with its TP peer, then pushes. Same pushes and sums, so the results are bit-identical. Each IPC buffer
  now has data flags plus arrival flags. The boot self-test also runs a gated all-reduce. fnx_acc arm modifier: `-gate`.
- Real MoE skew is smaller: 2.1 ms per step (EP0/1 443 vs 411-426 us per layer).
- Ruled out: static expert placement for keep256 at 128 rows (~1%), and P2P CTA counts (8-16 CTAs ~40 us, 32 slower:
  a latency floor).

**Gate result** (`arc2fnx-kprof-p2pgate-1101`: both arms on one box, v2 keep256 without skip-4, stop bias -3, 64 lanes x
45k context, a 60 s decode-only window, then 16 profiled steps):

| | Gate off | Gate on |
|---|---|---|
| Decode tok/s (60 s window) | 1,158 | **1,349 (+16.5%)** |
| MTP tokens accepted per step | 1.768 | 1.759 |
| Step time (under the profiler) | 90.3 ms | 85.3 ms |
| P2P `_sum_kernel` per step (4 ranks) | 16.4-18.1 ms | 11.0-13.2 ms |

- Exact: the gated all-reduce matched the stock path bit for bit in all 20 eager checks (`p2p ar check ... same=True`),
  with 0 wait errors. The gate changes only when a push starts.
- The profiled step improved less than the window's tok/s (-5.5% vs +16.5%), likely because the profiler shifts the
  timing the stall depends on. The window is the unprofiled number.
- The P2P sums are still 5-7 ms above their ~6 ms floor with the gate on. `ARC2_FNX_P2P_GATE=all` (gate every
  all-reduce) might take part of that; untested.

**Entry-stack profile** (`arc2fnx-kprof-v2ns-1101`: v2 keep256, no skip-4, bias, gate off, 64 lanes x 30k): 88.8 ms
per step, 1,105 tok/s. MoE Marlin 26.2 ms (larger than r64's 22 without skip-4), P2P sums 17.4, GDN replay's
`spec_verify_kernel` 6.7, P2P all-gather 4.4, dense INT8 ~14, attention 5.1 (FP8 indexer), sampling 1.6 (compact
rejection; 4.4 on r64), GDN family 0.4 (replay; 9.3 on r64). The 64 x 60k point gave no window.

**State reload on v2.** host_tier.py "V2 layouts":
- With `ARC2_FNX_STATE_SLOTS` / `_GDN_SPEC_PRIVATE` / `_GDN_REPLAY` the tier serves reload saves only and needs
  `ARC2_FNX_STATE_RELOAD=1`; preemptions stay stock.
- A save is made canonical in place on the worker before its copy-out. Per GDN layer under replay, the counted buffer
  entries are flushed into column 0 (replay's flush, fresh=0) and the conv window is shifted by acc - 1. The PLE's
  private slots shift like pool columns.
- Only column 0 travels: its pool block, plus the private rows (PLE column 0, indexer ring) in one extra host slot.
- The load writes the rows into the new private slots and empties every new GDN buffer (flush, fresh=1).
- Test: `fnx/plugins/tests/test_stub_state_reload_v2.py` (fake replay flush, private PLE / ring / GDN buffers; in-flight
  and settled saves; preemption stays stock; length-capped saves; no stop-token drafts).

**No stop-token drafts.** `state_reload.install_no_stop_draft` wraps `DraftModelSpeculator.sample_draft`'s greedy
branch. This is exact: a greedy draft is verified as a one-hot proposal. It removes the 31-Oct refusals, where 56 saves
were lost because an accepted draft was the stop token and the step in flight fed the token after it.

**Saves at the soft cap.** With `--state-reload`, a soft first pass carries `arc2_save_cap` and the server stops it at
`--adaptive-cap` (finish length).
- The server keeps a length-capped turn only with `arc2_save_cap`, for one use. A stopped turn with `arc2_save_uses 0`
  is not kept, so a turn that may or may not reach the cap holds no unused save.
- Client `past_cap()`: if a long lane is free and no fresh job waits, the turn keeps thinking in place. That is a
  `/v1/completions` continuation over its exact ids that reloads the save. Otherwise it is cut, and the tail's resume
  reloads it on the engine that holds it (`resume_reload`).
- Use `ARC2_FNX_STATE_RELOAD_TTL=7200` so a save survives until the tail.
- Test: `jobs/fnx_tail_ab/test_state_reload_client.py` (plain; `CAPTEST=1` in place; `CAPTEST=1 CAPTEST_CUT=1` cut and
  resumed).

**For the entry client.** `jobs/fnx_tail_ab/direct_arm_ens_reload.py` is dev's `direct_arm_ens.py` (4cddbae6) with the
reload protocol; `direct_arm_ens_reload.patch` is the same change against dev.
- It covers chained test inputs, second guesses and the tail's follow-ups (including `--followup-on-agree`, where the
  main pass's second guess is skipped, so no save is asked for it).
- A turn that `repair_eos` rewrote is not reloaded.
- `jobs/fnx_tail_ab/test_ens_reload_client.py` passes with the base flags and with `ENS=1` (`--vote-slots
  --agree-then-passes --followup-on-agree`).
- The soft-cap saves are not in this port yet; they are in `direct_arm_reload.py` only.
- The server side for an entry: `ARC2_FNX_HOST_TIER=16`, `ARC2_FNX_STATE_RELOAD=1`, `ARC2_FNX_STATE_RELOAD_TTL=7200`,
  `ARC2_FNX_NO_STOP_DRAFT=248046,248044`.
- Host RAM: the tier is mmap + cudaHostRegister, which cgroups count as shmem (not reclaimable); clean page cache is
  reclaimable. Lattice's Kaggle visible run at 16 GiB peaked at 185.1 GB of 185.8: anon 16 + shmem 90 (tier 34.4 + one
  shared PLE 51.2 + ~4) + ~78 GB of clean page cache, so the hard floor is ~106 GB. On arc2-jobs boxes (188 GB, no
  swap, two private PLE copies ~102 GB pinned) 24 GiB per engine OOM-killed the workers at the tier allocation
  (`k256rl24-r150-1101`); 16 GiB is the setting.

**Jack's keep256 RL step 24 on the box.** It is Jack's best checkpoint by his ledger: holdout28 x3, two seeds, 27.5 vs
base 23.5. Son's accounts cannot read the adapter (gs://arc2026-fnx-cache returns 403 and impersonation is denied;
Kaggle forbids `jcole75/arc2fnx-k256-rl-overlay`). The overlay-build kernel's output is readable:
- Its `overlay-00001-of-00001.safetensors` holds the 1,335 final tensors (445 x qweight / qzeros / scales).
- It was built with the same `keep256_reap` mask (same sha256), the step-24 merge (receipt 156) and the same q8lmhcd
  requant (rel_err_median 0.00821 in both).
- `FNX_ACC_FINAL_OVERLAY` writes them over the harness's own requanted checkpoint with `apply_dense_overlay.py`. Every
  tensor must replace one of the same name, dtype and shape, and the receipt must say 1,335.

**Context, keep256 base, no second guess** (eval60, 125-min window; 98k = 98,304):

| Context | Run | Score | Right after 2 tries | First answers right | Whole / steady tok/s | Past 98k (right) |
|---|---|---|---|---|---|---|
| 98k | `v2nosg-1031` | 44.17 | 37 | 32 | 1,112 / 1,091 | 0 |
| 120k | `v2nosg120-1031` | 46.67 | 41 | 31 | 1,087 / 1,057 | |
| 98k | `v2nosg-r2-1101` (seed 20261101) | 48.33 | 42 | 36 | 1,109 / 1,087 | 4 (1) |
| 120k | `v2nosg120-r2-1101` (seed 20261101) | 50.00 | 41 | 38 | 1,107 / 1,087 | 18 (2) |
| 150k | `v2nosg150-1101` (seed 20261101) | 43.33 | 37 | 32 | 1,055 / 1,017 | 27 (4) |
| 261k | `v2nosg261-1101` | cancelled after 4 Spot preemptions | | | | |

**Step-24 sweep** (`arc2fnx-e60h-k256rl24-*-1101`; submit script and arm env in `submit_1101/`). Every arm: v2 stack,
no skip-4, server stop bias -3, util 0.96, 64 lanes, MTP-1, no follow-up second guess, eval60, 125-min window, seed
20261101. Reload arms: `ARC2_FNX_HOST_TIER=16`, `ARC2_FNX_STATE_RELOAD=1`, `ARC2_FNX_STATE_RELOAD_TTL=7200`,
`ARC2_FNX_NO_STOP_DRAFT=248046,248044`, client `--state-reload`.

| Arm | Score | Right after 2 tries | First answers right | Whole / steady tok/s | First passes done (of 87) | Past 98k (right) | Reload: loads / prefill skipped / misses |
|---|---|---|---|---|---|---|---|
| `c98`: 98k, reload off | 45.83 | 37 | 32 | 1,059 / 1,044 | 73 | 0 | — |
| `r98b`: 98k, reload | 51.67 | 43 | 38 | 1,046 / 1,027 | 80 | 0 | 33 / 2.07M / 21 |
| **`r120b`: 120k, reload** | **60.00** | **49** | **44** | 1,112 / 1,101 | 87 | 9 (2) | 46 / 3.03M / 10 |
| `r150b`: 150k, reload | CUDA OOM 5 min into the client | | | | | | |
| `r210b`: 210k, reload | CUDA OOM at client start, on every one of 4 Spot restarts | | | | | | |
| `r261b`: 261k, reload | 50.83 | 42 | 37 | 1,073 / 1,058 | 78 | 17 (3) | 38 / 2.65M / 11 |
| `r98g`: 98k, reload + P2P gate | 82 min at 1,128 tok/s, then preempted; CUDA OOM after the restart | | | | | | |

The finished arms had 0 vLLM preemptions. The sweep cost $63.22 (plus $3.26 for the cancelled 24 GiB arms).

- **Context: 120k is the best measured setting.** It beat or tied 98k in all three same-seed pairs (step 24: 49 vs
  43; keep256: 41 vs 42 and 41 vs 37). Its gain is not in outputs past 98k (2 right of 9). It comes from the larger
  adaptive and chained budgets, which grow with the context: 19 vs 13 right among first passes of 60k+ tokens, and
  chained budgets of 32-88k against 20-88k. 150k and 261k are worse or no better; outputs past 98k are rarely right
  (3 of 17 at 261k, 4 of 27 at 150k).
- **Reload is exact but does not raise tok/s.** Every reload arm had 0 restore errors (`in_errors` 0), and each reload
  smoke matched as many tokens as two fresh runs (98k 15/48 vs 15/48, 120k 48/48 vs 48/48, 261k 20/48 vs 20/48).
  Against `c98`, `r98b` has the same tok/s (-1%, inside the ~4% box noise) but finished more work in the window: 80 vs
  73 first passes and 7.32M vs 7.02M completion tokens. Part of the 43 vs 37 may be luck.
- **The soft-cap path loses part of the gain.** 10-21 loads per run miss with "prompt not longer than the save". A
  length-capped turn saved in flight already covers every token the client holds (c = n), so the in-place
  continuation's prompt is no longer than the save. The miss re-reads the whole ~65k history. A fix would need the
  save to stop one token short; GDN state cannot step back. Not built. `direct_arm_ens_reload.py` has no soft-cap path,
  so an entry built on it does not have this problem.
- **P2P gate in a full run:** `r98g`'s first attempt ran 82 min at 1,128 tok/s (twice the mean per-engine log rate),
  against 1,040 for `r98b` and 1,091 for `c98` over the same span (different boxes), with 8/8 all-reduce checks same.
  No eval run has finished with the gate.

**GPU OOM in the GDN metadata build (the open risk).** `r150b`, `r210b` and `r98g` died the same way:

```
gdn_replay.py:246 build -> vllm/v1/attention/backends/gdn_attn.py:322
    index = torch.argsort(spec_token_masks, stable=True)
CUDACachingAllocator: memory allocation failed with OOM ... trying to allocate 83886080 bytes (free: 74-85 MB)
```

- It hit at 98k (after a Spot restart, on the first batches), at 150k (5 min in) and at 210k (at client start), with and
  without the gate, so neither the context nor the gate causes it.
- Every crash was at util 0.96 without skip-4; the keep256 skip-4 arms never hit it. On Kaggle it would take down the FN
  server mid-run.
- Untested mitigation: util 0.95 leaves ~230 MB more per GPU, for about 4% less KV.

**Recommendation for an entry:** step 24 at 120k with reload at 16 GiB. The gate is +16.5% and bit-identical in its
A/B, with 82 clean minutes in a full run. Check util and skip-4 against the OOM above.

Contexts are multiples of the 1,280-token KV block; 261,120 is the largest under the model's 262,144
positions. In a 125-min window an output started at minute 0 reaches ~140k tokens at most (~19 tok/s per lane), so the
arms above 150k mostly test whether more room hurts.

## 30–31 Oct: keep192 RL, state reload, stop-token bias

**Jack's keep192 RL step 39** (`jcole75/arc2fnx-k192-rl-overlay`, mask keep192_reapsum_tau.json). The overlay is
built on the box after the prune, then requanted. The receipt says 156 tensors.

| eval120, 90-min window, entry settings (T 0.6, top_p 1.0) | r64 control | keep192 RL |
|---|---|---|
| Score / right after 2 tries | 23.75 / 38 of 172 | 22.22 / 33 of 172 |
| First answers reached / right | 61 / 37 | 90 / 29 |
| Right on the 58 both reached | **36** | **23** |
| Stopped with no grid / capped | 0 / 4 | 28 (31%) / 0 |
| Steady / whole tok/s | 888.3 / 963.3 | **980.6 / 1029.0** |
| KV / engine, preemptions | 1.86M, 6 | 2.19M, 0 |
| MTP acceptance | 0.747 | 0.796 |

- On the v2 stack (eval60): 41.67 vs 50.0. First answers were right on 22 of the 74 both runs reached, against 36. Steady
  tok/s was 846.7 vs 823.1 (+2.9%), and 21% of replies had no grid.
- Of the 20 eval120 outputs only r64 got right, 7 were no-grid stops and 13 were wrong grids. With a grid, RL was right
  29/62 vs 37/57. Verdict for step 39 with skip-4: faster, but it fails the solve gate. Step 44 without skip-4 ties
  keep256 (results below).
- Lane rule (total KV / 69k): RL 4.38M gives 63.5, so 64 lanes fit; r64 3.71M gives 54, so 64 lanes preempt.

**Stop-token bias** (Jack: -3 on `<|im_end|>` 248046 and `<|endoftext|>` 248044).
- `ARC2_FNX_LOGIT_BIAS=248046:-3;248044:-3` in `logits_topk.py` adds the bias on each rank's vocab shard before the
  top-64 gather. That makes it an exact logit bias on target and drafter rows alike.
- It keeps compact rejection on: a per-request `logit_bias` sends a batch to the stock rejection path, costing ~6%
  tok/s.
- Run: `arc2fnx-e60h-v2k192bias-1031`.

**State reload** (`state_reload.py` + `direct_arm_reload.py --state-reload`). A finished turn's KV and GDN state are
saved to the host tier's pinned slots and restored for the request that continues it: a second guess, a chained test
input, or a tail follow-up. The continuation then prefills only its new turn.
- Server, on host_tier's machinery with no new worker code:
  - Save: in `_free_request` of a FINISHED_STOPPED request carrying `vllm_xargs.arc2_save`. With the next step in
    flight (async) the computed point is num_tokens, MTP column 0; with none in flight it is num_tokens - 1, column
    (kept tokens - 1).
  - Load: `arc2_load` plus an exact prefix match sets `num_computed_tokens` on the waiting request (the KV-connector
    resume branch). After admission the state is copied in and canonicalised.
  - Saves hold at most 75% of the slots, with LRU eviction, a uses count and a 900 s TTL.
- Client: saves use `return_token_ids`; continuations go to `/v1/completions` as the exact saved ids + the new turn.
  Each lane item stays on one DP engine via `X-data-parallel-rank`.
- Tests:
  - `fnx/plugins/tests/test_stub_state_reload.py`: bit-exact restores (in-flight and settled, MTP canonicalisation),
    misses, two uses, eviction, TTL.
  - `jobs/fnx_tail_ab/test_state_reload_client.py`: a mock server checks every continuation's exact ids and engine.
- `fnx_acc.py` runs a reload smoke at server start: the same continuation reloaded vs fully prefilled at T 0, comparing
  the greedy token match and logprobs. It also writes `summary["state_reload"]`.
- First box arm `arc2fnx-e60h-v1reload-1031`: base v1 + host tier 16 GiB, second guesses on.
- Not yet with v2: host_tier refuses state slots, gdn_spec_private and GDN replay, so the port comes after this arm.

### Results, 31 Oct (L4 eval60, entry client, T 0.6, 125-min window)

**keep192 RL step 44 without skip-4, plus the stop bias, ties keep256 on v2:**

| Arm (v2 stack) | Score | Right after 2 tries | First answers right / reached | No-grid stops | Tokens per first answer | Steady / whole tok/s |
|---|---|---|---|---|---|---|
| keep256 + skip-4 (`v2od-1029`) | 50.00 | 40 | 36 / 74 | 2 | 52.6k | 823 / 885 |
| **keep192 step 44, no skip-4, bias -3, util 0.95** (`v2k192s44ns-1031`) | 47.50 | **40** | 34 / 80 | 4 | 40.9k | 844 / 891 |
| keep192 step 39 + skip-4, no bias (`v2k192rl-1031`) | 41.67 | 34 | 24 / 82 | 17 | 38.8k | 847 / 896 |
| keep192 step 39 + skip-4 + bias (`v2k192bias-1031`) | 33.33 | 28 | 24 / 80 | 7 | 42.1k | 842 / 894 |

- Skip-4 is what cost keep192 its solves (Jack's finding): first answers right went from 24 to 34 with it off. The
  checkpoint also moved from step 39 to 44, so not all of that is skip-4.
- The bias cuts no-grid stops: 17 → 7 at step 39, and 4 at step 44.
- Without skip-4, keep192's speed gain is gone: tok/s matches keep256.
- Step 44 adapter: merged after the prune and before the INT8 requant (receipt 156 tensors); KV 2.57M per engine, MTP
  acceptance 0.821.

**Speed: v2 without the follow-up second guess is the first run past 1,000 tok/s.**

| Arm (v2, keep256) | Score | Right after 2 tries | Steady / whole tok/s | Prompt tok/s | Preemptions |
|---|---|---|---|---|---|
| v2 (`v2od-1029`) | 50.00 | 40 | 823 / 885 | 753 | 0 |
| **no second guess** (`FNX_ACC_SECOND_GUESS=0`, `v2nosg-1031`) | 44.17 | 37 | **1,091 / 1,112** | 322 | 0 |
| same, 72 lanes (`v2nosg72-1031`) | 45.00 | 37 | 995 / 1,004 | 282 | 0 |
| same, 122,880 context (`v2nosg120-1031`, `-ctx122880`) | 46.67 | 41 | 1,057 / 1,087 | 362 | 0 |

- Prompt tokens fell from 5.70M to 2.47M; slot 2 comes from tail reruns instead.
- 72 lanes is slower than 64.

**120k vs 98k context.** The data is in `ctx120k_vs_98k.json`: the table below plus every record of both runs, trimmed
to its token counts, budget and whether it was right. It comes from `flashnext_vllm/jobs/fnx_tail_ab/ctx_breakdown.py`.

| v2, no second guess, 64 lanes | 98k | 120k |
|---|---|---|
| Right after 2 tries | 37 | **41** |
| First answers right | 32 | 31 |
| Median first-pass thinking budget | 84k | 108k |
| Chained test inputs right | 9 of 16 | 10 of 19 |
| Tail rerun tries right | 44 of 108 | 44 of 118 |
| Right only in slot 2 | 5 | 10 |
| First-pass outputs over 80k tokens, right | 2 of 23 | 4 of 29 |
| Outputs past 98k tokens, right | 1 of 3 (a tail resume) | 0 of 19 |
| Steady tok/s | **1,091** | 1,057 |

- The adaptive cap gives each output room up to the context limit, so 120k raises every thinking budget. Chained inputs
  get more room too (median ~24k vs ~16k thinking budget).
- Even so, first answers, chained inputs and right tail tries barely move. The +4 is all in slot 2: more of the right
  tail reruns landed on outputs whose slot 1 was wrong. That is within the ±5 noise of a single run.
- **Not settled: one run each.** A repeat of both arms (~2.5 h, $10–28 Spot) would decide it. 120k costs 3% steady
  tok/s and had 0 preemptions at 64 lanes.

**State reload** (`v1reload-1031`: base v1 + host tier 16 GiB, second guesses on):

| Arm | Score | Right after 2 tries | Steady / whole tok/s | Preemptions |
|---|---|---|---|---|
| base v1 | 40.83 | 33 | 798 / 854 | 5 |
| v1 + host tier | 40.83 | 35 | 830 / 882 | 12, swapped |
| **v1 + host tier + state reload** | 41.67 | 36 | **916 / 955** | 3 |

- +10% steady over the host tier alone. Chained test inputs were right 8 of 11 times. 34 continuations were reloaded,
  skipping 1.88M tokens of prefill, with 0 restore errors.
- 56 saves were refused: the stop token came as an accepted MTP draft, so the step already in flight fed the token
  after it and overwrote the state. The fix, not built yet: never draft a stop token. The output distribution stays
  exact, at one extra token per request.
- Reload check (`arc2fnx-reloadsmoke2-1031`, `FNX_ACC_SMOKE_ONLY=1`, $3.08). Greedy T 0 isn't reproducible on this
  stack even without skip-4, so the reload is compared against two fresh prefills of the same continuation:

| Arm | Reload vs fresh: first tokens that match | Fresh vs fresh | Restore errors |
|---|---|---|---|
| no skip-4 | 15 of 23 | 15 of 23 | 0 |
| skip-4 | 26 of 26 | 12 of 26 | 0 |

  A broken reload would split within a token or two. Only the CPU stub test shows the restore is bit-exact.

## Earlier results, 23–28 Oct (not pushed before)

**NVARC augmentation vs FN time** (6-h timed eval120 builds, `notebook_fnx_s48.py --stack r64d3 --timed-nvarc-seconds
21600 --nvarc-aug N`; notebooks `arc2026-fnx-r64d3-nvarc-a{4,6,8}-timed6h-20261027`). The 6-h / 120-task clock is the
per-puzzle analog of Kaggle's 12 h / 240.

| NVARC alone | Score | Outputs | NVARC time |
|---|---|---|---|
| aug 4 | 17.92 | 29/172 | 1.25 h |
| aug 6 | 20.42 / 21.25 | 33–34/172 | 1.77 h |
| aug 8 | 22.08 (22.92 on a rerun) | 35–36/172 | 2.07 h |

- **aug 6 + FN D3: 46.81** (76/172). FN alone in its 3.9 h window scored 41.25 (65/172) and overlapped NVARC on 23
  outputs. 0 restarts.
- aug 4 + FN and aug 8 + FN were never measured: Spot preempted them 10–17 times.
- The aug-8 Spot run's FN server died 35 min in with "CUDA error: unknown error" in the DP-EP MoE combine, the only such
  error in 151 saved server logs. Its client burned its retries and exited, so C25 never used its one server restart
  and 3 h of FN clock were lost. The same controller is in the r64 entry; `c25_flashnext_runtime.py` now has
  `--server-lost-seconds` (exit status 3) so the runtime restarts the server instead.

**Where FN's tok/s goes over a run** (the aug-6 box, 3.89 h FN window, 64 lanes): 10.51M generated = 750 tok/s
average, with 10.04M prompt tokens prefilled.

| Phase | tok/s | What happens |
|---|---|---|
| 0–45 min | 1,107 | KV fills 58% → 93%; 1,284 at KV < 70%, 841 at ≥ 95% |
| 45–65 min | 758 | KV ~97%, 11 preemptions |
| 65–100 min | 1,041 | first passes finish and free KV |
| 100–220 min | 517 | tail pass: 45 resumes re-read 5.13M tokens (median 74k) for 0.84M generated; 31 second guesses re-read 1.60M; 42 preemptions |

Each prefill token/s costs ~0.2–0.34 generated tok/s. Prefix caching is off on every FN server, so resumes, second
guesses and preemptions all re-prefill. Removing those re-reads is worth an estimated +15–26% tokens.

**Thinking past the cap.**
- Continuing the 75 outputs that capped at 65,536 in a 3-h eval120 head-to-head, up to 98,304 tokens: 17 of 75 right
  (23%). Outputs that stopped on their own were right 15/32 (47%); those forced at the limit 2/43 (5%). The
  head-to-head goes from 30 to 47 solved. Most of the cost is re-reading 5.35M tokens for 1.47M new.
- Rolling at the 98k overflow (keep prompt + first 8k + last 16k of the reasoning, keep thinking;
  `rolling_window_test.py --arms fullroll`) on 49 capped outputs: 12 right vs 10 for forcing, and all 25 rolled
  outputs finished on their own. Paired 3 gained / 1 lost, p ~0.3, so suggestive only. ~580k tokens per extra solve.
  An earlier one-shot roll at the 64k cap (first 2k + last 10k) lost, 4 vs 7 of 35.

**Lossy levers that lost solves** (eval120 gates on REAP-256 + MTP-1, 64 lanes, 90-min window; same-config boxes vary
about ±4% tok/s and ±5 solves):

| Lever | tok/s | Solved |
|---|---|---|
| control | 1,009.5 | 30 |
| RTN INT4 GDN / QSA (HC and lm_head INT8) | 1,065 | 2 (60 of 65 capped; MTP acceptance unchanged) |
| int8-row GDN recurrent state (`gdn_int8.py`) | 1,082 | 19 vs 31 (MTP acceptance 0.605 vs 0.634) |
| QSA sparse table (exact) | within noise | kept |

Token-level checks (kernel equality, greedy drift, MTP acceptance) can look fine while small per-step error compounds
over ~98k tokens into outputs that never answer. A lossy lever passes only on eval solves against a same-day control.

**Lanes and the KV pool.**
- Offline lane replay: max eviction-free lanes ≈ total KV tokens over both engines / ~69k (65,536 cap, 98k context).
- On eval60 at 48 lanes: first pass only, 12 preemptions; with the tail pass, 44; tail pass + adaptive cap, 62. The
  tail phase and long outputs are what fill KV.
- r64: 1,782 blocks of 1,248 tokens per engine. Each lane pins 15 state blocks (6 GDN groups × 2 MTP columns, PLE × 2,
  indexer ring × 1), 27% of the pool at 32 lanes per engine. With all 64 lanes resident, a lane gets ~50k tokens.
- KV block 1152 loses: an MTP GDN state is 827 KB, so only 5 states fit a block and state blocks per lane go up
  (18.77 lanes at 98k vs 18.96). 1,248 fits 6; 1,184 would gain ~2%, untested.

**r64 packaging** (`arc2026-fnx-only-r64-v030-20261025`, `arc2026-nvarc38-fnx-r64-v030-20261026`):
- Kaggle private rehearsals: FN-only 5/5, server ready 444 s, host peak 162.5 GB of the 185.8 GB limit, 1,238.9 tok/s
  at 64 lanes. NVARC + FN 8/8, host peak 174.4 GB, 1,259.6 tok/s, 0 restarts.
- Gotchas, all handled in the builders:
  - The MTP drafter dir carries its own `model.safetensors.index.json`. It now has a `fnx_mtp_draft.json` marker so
    `kaggle_fast.locate` skips it.
  - The overlay build's output also holds a cache pack. `FNX_CACHE_HINT` in the entry's first cell points `locate` at
    the r64 cache.
  - `locate` takes the first `model.safetensors.index.json` within 5 levels. NVARC's legacy model path (depth 4) gets
    picked; Kaggle's current path (depth 6) does not.
  - NVARC's guard cell checks `expected_runtime_hashes` and `expected_primary_settings`, aug counts included. Timed
    TEST builds and box rehearsals must update both.
- state_slots crashed Kaggle's V2 warm-up (r64k, 28-Oct): fake warm-up requests carried pool block ids into the private
  tensors. Fixed in this sync, see the table above.

## Where things are

- **Plugins:** `flashnext_vllm/fnx/plugins/arc2_fnx_plugins/`. Each plugin is env-gated and registered in
  `__init__.py`; the docstrings document the env flags. Stub tests are in `fnx/plugins/tests/test_stub_*.py` (CPU
  torch).
- **Eval harness:**
  - `jobs/fnx_acc_k340/fnx_acc.py`: arms, `FNX_ACC_GPUS=1` for RTX, roll/slots modifiers, the KPROF profiler branch.
    Added 30–31 Oct:
    - `FNX_ACC_RL_OVERLAY` (merge + apply a LoRA overlay after the prune, receipt checked);
    - `FNX_ACC_GEN_OVERRIDE` (`--override-generation-config`, e.g. `{"top_p": 1.0}`; the client only sends the
      temperature);
    - `FNX_ACC_SECOND_GUESS=0`;
    - the host-tier log and the reload smoke (`FNX_ACC_SMOKE_ONLY=1` runs only the smoke, then stops).
    - 1-Nov: the `-gate` arm modifier (ARC2_FNX_P2P_GATE=rs) and `FNX_ACC_FINAL_OVERLAY` (prebuilt final tensors
      over the requanted checkpoint).
  - `jobs/fnx_tail_ab/`:
    - `direct_arm_cv.py` (`--code-verify`) and `code_verify.py`;
    - `direct_arm_reload.py` (`--state-reload`);
    - `score_harness.py` (eval60 scores plus cross-arm unions) and `score_e120.py` (eval120, no-grid, and a
      first-pass comparison on common outputs);
    - `make_bundle.py`, and `rewheel_bundle.py` (copies a box bundle and rebuilds its plugin wheel from the tree);
    - `ctx_breakdown.py` (where two eval60 runs' right outputs come from: slots, chained inputs, tail tries,
      tokens).
    - `direct_arm_ens_reload.py` + `test_ens_reload_client.py` (the entry client with state reload, 1-Nov).
- **Kaggle stacks:** `jobs/fnx_s48_kaggle/` (r64 / r64d3 / r64r / r64k / r64fly configs, rehearse_r64.py).
- **Notebook builders:**
  - `scripts/notebook_fnx_s48.py --stack r64|r64d3|r64k|r64fly` (NVARC + FN) and `scripts/notebook_fnx_only.py --stack
    r64` (FN only) build the entries from the stack configs.
  - `scripts/build_r64cv.py`, `build_r64cv_timed.py` and `build_r64d3t.py` patch proven notebooks cell by cell instead
    of rebuilding them.
  - `c25_flashnext_runtime.py` / `direct_arm.py`: `--server-lost-seconds` makes the client exit with status 3 when the
    server stops answering, so the runtime can spend its one restart.
- **Research:** `research_reports/`, in this folder:
  - "ARC AGI 2 harness strategies": a literature scan plus a ranked experiment list;
  - "FN harness prompts and guardrails": the current harness verbatim, known defects and ranked changes.

RTX boxes (rtx6000x1, $1.20/h) serve the same r64 stack at TP1 with 64 lanes. They decode about 1.26x a 4x L4 box,
with 61 lanes of KV at 98k. They need `TORCH_CUDA_ARCH_LIST=12.0` and `VLLM_USE_FLASHINFER_SAMPLER=0`, because the
FlashInfer sampler's JIT rejects SM120. Use them for harness A/Bs, not for speed numbers.
