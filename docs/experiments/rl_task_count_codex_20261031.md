# RL task-count estimate — 2026-10-31

**Recommendation:** 481 outputs can support four hours with repeats; no mandatory addition for continuity. For twelve hours, add the existing **2,253-output big pool**, giving **2,734 nominal outputs**. The main concern is concentrated training on familiar rules, not immediately running out of drawable IDs. These estimates assume the proposed 20 updates/hour, not demonstrated throughput.

The supplied evidence changes two premises. `train_groups.json`, cross-checked against every `rl_log.jsonl` step, has **269/318 mixed groups at steps 1–40 (84.6%)**, then **48/56 (85.7%)**. Step 1 has six groups. The staged `pool_nvarc.json` contains **111 public-eval, 289 `syn_*`, and 81 `nv2_*` outputs**. Its 359 additions are 53/225/81 respectively; metadata describes screening at step 40, T=0.6. The chart's “nvarc” label denotes additions, not provenance.

Stationary baseline estimates from all 374 groups:

| Actual source | Groups | Mixed / all-right / all-wrong |
|---|---:|---:|
| Public eval | 146 | 85.6% / 2.1% / 12.3% |
| `syn_*` synthetics | 226 | 84.5% / 2.7% / 12.8% |
| NVARC `nv2_*` | 2 | 50% / 0% / 50% |

Repeated outputs, selection, learning and augmentation invalidate IID confidence claims. For NVARC, use **60/10/30% only as a working assumption**, varying mixed yield from 30–80%; two groups cannot establish its difficulty. The additions collectively yielded 41/7/1 in 49 groups, not an NVARC-specific estimate.

Twelve outputs have zero prior weight; 37 previously cooled outputs leave **432 eligible**, assuming cooldown restoration, including **335 never drawn**. At eight groups/update:

| Duration | Additional updates / draws | Distinct originals reached | New since step 47 |
|---|---:|---:|---:|
| 4 h | 80 / 640 | ~300–315 | ~215–230 |
| 12 h | 240 / 1,920 | ~410–432 | ~310–335 |

These are rounded CPU sensitivity estimates: 40 seeds, empirical accuracy resampling by old/new/source bucket, actual weights/rerating, two independent generators, global versus rank-0-only cooldown, and NVARC scenarios above. They exclude queue losses, latency and learning; they are not confidence bounds. Approximately 27%/62% of requests are augmented. Unaugmented requests can duplicate another generator's original. With global cooldown, approximately 100–120/295–345 outputs retire; repeats begin much earlier than exhaustion.

For fresh-task coverage, **+305/+1,585** unseen outputs are arithmetic minima for 640/1,920 unique draws; weighted sampling cannot guarantee one pass. Prefer measured **p≈0.2–0.6**, varied families/compositions and finishing wrong answers. The big pool has 1,958 Forge instances across 246 families plus 295 NVARC, with zero ID overlap against this pool. Family priors are not individual measurements. The local 540-task NVARC set has 459 outside today's pool; 295 are already in the big pool, leaving only **164 further**, not another 459.

No evidence establishes a safe repeat count at LR 5e-6/r32. Use **3–5 total mixed groups/original (24–40 answers)** as a review threshold, counting prior training; 14 originals already exceed five. At 250 further updates, average exposure is approximately four mixed groups/eligible original, or six with twelve-group batches, before history and concentration. Beyond roughly ten, require fresh-family validation before extending. Augmentation changes presentation, not the underlying rule. Holdout 22→23/47 does not establish improvement; settings also differed.

Code at **`2ded880043c6`** exposes material blind spots:

- `fn_rl.py:505,599,650,862`: both all-right **and all-wrong**, including augmented groups, cool the original; 1,000 steps exceeds either horizon. Only rank 0 publishes its local cooldown. Six ranks each claim `ceil(8/6)=2`: **12 groups/96 answers**, hence **960/2,880 draws** at 20 updates/hour.
- `fn_rl_gen.py:80–176`: ratings/draw history/reservations are process-local; generators never reload the pool. Fallback ignores cooldown when all eligible outputs are cooled **or merely in flight**; its sticky flag augments every later draw. Cap weights stay stale; new cap-zero items receive low weight, requiring balanced sampling mass. Holdout checks match IDs, not ancestry.
- `gb300_kit/kit.sh:352`: default PGMAX=12,288 and 85% mixed imply approximately **14 eight-group or 9 twelve-group updates/hour** at 6×430 gradient tok/s, assuming full selected-token budgets, before overhead. Generation permits 150–225 groups/hour at 30–45k tokens. At 320 lanes, estimated latency is 21–32 minutes versus a 12-minute four-version allowance at 20 updates/hour: stale discarded groups consume generation without training.

Evidence: [groups](/tmp/claude-1000/-home-jcole75-arc2026/4580f443-d735-47b2-a5e8-f63091c0bef7/scratchpad/k192charts/train_groups.json), [staged pool](/tmp/claude-1000/-home-jcole75-arc2026/4580f443-d735-47b2-a5e8-f63091c0bef7/scratchpad/k192charts/pool_nvarc.json), [log](/media/jcole75/8T/arc2026-runs/runs_20261031/k192rl47_full/rl_log.jsonl), [big-pool manifest](/media/jcole75/8T/arc2026-data/rl_bigpool_20261031/manifest.json). CPU calculation: `/tmp/rl_task_count_codex_20261031.py` (seeds 20261031–20261070).
