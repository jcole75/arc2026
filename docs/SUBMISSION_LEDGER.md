# ARC Prize 2026 submission ledger

One submission per day (user preference; each is data). Daily slot resets 7:00 pm Central (00:00 UTC).
Public LB is noisy: near-identical reruns of the NVARC pipeline range about 28–32. Judge configurations by
their mean over draws and by holdout30 mechanism evidence, not by one score.

| Date (UTC) | Public | Config | What it tested | Notes |
|---|---:|---|---|---|
| 2026-09-27 00:30 | 29.44 | v13 NVARC + ARCsmith (holes only) | ensemble baseline | best ensemble draw |
| 2026-09-28 02:02 | 28.89 | v16 KGMon lower-quartile routing | agent on low-confidence items | within noise |
| 2026-09-29 01:11 | 27.36 | v18 KGMon scored-hole admission | attempt-2 replacement | within noise, lowest |
| 2026-10-01 22:41 | 28.19 | Qwen93k + DRM W1280 ensemble (30.14 version, rerun) | rerun variance | ~12 h runtime |
| 2026-10-02 10:52 | 28.47 | NVARC v13 + direct-prompt fallback (v2) | direct fill of NVARC holes | finished < 10 h: fallback likely ended early; canary v3 pending |

| 2026-10-03 14:17 | 29.86 | NVARC original 4B (sorokin sft139, r=256 α=32, 128 TTT items, 1,200 s/task) + direct-prompt fallback (xhigh, 98k, holes first then smallest first, admit all) — `nvarc-original-4b-direct-kgmon-fallback` v3 | primary swap to the public 32–34 recipe; residual-only direct phase | canary v3 passed; runtime 11.6–11.75 h (NVARC used the clock, little direct residual); inside the 28–30 draw band, below the 32.36 draw of the same recipe |

| 2026-10-04 16:37 | error | NVARC-93k 32/16/8 (~8 h) + direct 27B xhigh 98k, 16 streams, all answered outputs admitted (attempt 2 replaced) + holes, smallest-first — `nvarc-direct-kgmon-fallback` v7 (public NVFP4 dataset) | the "fixed" 10-02 fallback entry: does ~3.5 h of direct time on real targets beat NVARC alone (28–30)? | **Notebook Threw Exception**: NVARC died in 44 s because Kaggle moved the `sorokin/pip-install-unsloth-flash-patch` mount to `/kaggle/usr/lib/pip-install-unsloth-flash-patch`; our runtime shim matched only the underscore path (fixed in builders 10-04 16:45) |

| 2026-10-05 12:06 | **33.61** (best) | `nvarc-orig4b-direct-v030` v3: orig4b NVARC 32 items/8 views/r256 (~5 h) → 27B NVFP4 uncapped xhigh ×2, 32 streams, vLLM 0.30 (own wheel copy), fp16 SSM state, no prefix caching, own NVFP4 copy; mount-path + settings-key fixes | first submission giving the 27B most of the clock (holdout30: NVARC 11 → +1 direct attempt ≈ 19/50) | canary v3 passed all checks; watcher from T+10 h |
| 2026-10-06 00:03 UTC (19:03 CT) | 33.19 (≈ rerun of 33.61: with ~1 27B attempt per output the slot set is unchanged) | `nvarc-orig4b-direct-first-v030` v1: today's notebook with the 27B's distinct answers first and NVARC filling the rest (`direct_slot_policy=direct_first`) | holdout30: 23.1 vs 18.8 (simulation over attempt pairs) and 23 vs 19 (fresh seed-5 replicate) for NVARC-first | canary 2026-10-05 16:40–17:00 CT: all 8 checks passed; 5 slots filled, 5 replaced, provenance guard passed |
| 2026-10-07 00:02:12 UTC (19:02 CT) | **36.94** (best; queued ~14 h before running) | `nvarc-orig4b-direct-first-fp32ssm-v030` v1: 10-06 direct-first notebook with the model's default fp32 SSM state (drop `--mamba-ssm-cache-dtype float16`) | holdout30: fp16 made paired attempts 9% longer (CI 3–15%) and solved 20 vs 24/21 | canary 2026-10-06 13:26 CT: all 8 checks passed; KV pool 1,284,960 tokens vs 1,314,752 with fp16 (−2.3%) |
| 2026-10-08 01:03 UTC (20:03 CT) | **38.61** (best; first shown as ERROR, then re-ran and completed; ledger corrected 10-09) | same `nvarc-orig4b-direct-first-fp32ssm-v030` v1 (hedge while the 10-07 entry sat in Kaggle's queue) | replicate of 36.94: measures rerun noise | submitted in the new daily slot after 19:00 CT |
| 2026-10-08 16:43 UTC (11:43 CT) | 36.94 (fp32-SSM notebook drew 36.94 and 38.61: chain within rerun noise) | `nvarc-orig4b-direct-chain-v030` v1: fp32-SSM notebook (36.94) + chained multi-input prompts (`--chain-tests`), prefix caching on, 100k completion cap | holdout30 chain: 20 vs 21 with 29% fewer tokens; eval120 chain: 64 vs 61 solves with 9.29M vs 11.86M tokens, +34% solves per token (95% CI 1.07–1.68) | canary 10-08 ~09:40–10:04 CT: all 8 checks passed; 2 chained follow-ups, 0 errors; prefix caching on; KV pool 1,263,057 (−1.7%) |
| 2026-10-09 08:57 UTC (03:58 CT) | **34.03** (vs 36.94/38.61 for the same notebook without the follow-up; scored 10-11 00:52 CT after ~40 h in the queue) | `nvarc-orig4b-direct-chain-sg-v030` v1: chain notebook (36.94) + `--second-guess`: after each answered output one same-conversation follow-up (16k cap) asks for a different interpretation and grid, which fills attempt 2 ahead of NVARC; direct_attempts 1 | eval120 replay of the chain conversations on the vLLM 0.30 build: 10 new solves of 97 wrong first answers, 1.30M follow-up tokens = 130k per new solve (95% CI 80-275k) vs 264k per solve for first attempts on the largest third of tasks | canary 10-09 03:16-03:56 CT: all 8 checks passed; 5 first answers + 5 follow-ups parsed, all distinct; final submission carries all 5 second answers; prefix cache hit 42.7% |
| 2026-10-10 11:56 UTC (06:56 CT) | pending | `nvarc-orig4b-direct-chain-sg-long27b-offload-v030` v1: the 10-09 chain + second-guess notebook with (1) NVARC cut to the 10-04 fast-pass settings (180 s per task, 1 augmentation permutation; was 1200 s, 4) so the 27B gets most of the 12 h, (2) vLLM's native host-RAM KV tier (`--kv-offloading-size 32 --kv-offloading-backend native`) | Kaggle L4x4 bench 10-10: at 32 in flight full attention hits 100% KV at ~20 min and thrashes (575 preemptions, 2.38M tokens in 150 min); with the tier 156 preemptions, 2.95M tokens (+24%). Every 55-68 LB team runs the 27B for the full clock | canaries 10-10: long-27B v2 and offload v1 both passed all 8 checks (5 + 5 second guesses, 0 errors; OffloadingConnector loaded). v1 of long-27B failed on the NVARC repair-specification dict (fixed) |

## Policy

- Candidate for a day's slot = the configuration with the best expected public score given current
  evidence, with ties broken toward the one that answers an open question.
- Visible L4x4 runs: at most 2 hours per day; canaries use trimmed visible phases.
- Record for every submission: notebook/version, settings diff vs previous, holdout30 evidence, runtime
  (watcher), public score, and what was learned.

