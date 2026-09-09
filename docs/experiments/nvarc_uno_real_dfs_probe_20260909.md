# Actual-model NVARC threshold-search probe

The local RTX 3090 v2 probe was launched at Unix time 1788941721.1265352. This is an algorithm compatibility experiment, not an ARC score or speed result. The preceding six-variant diffusion comparison preserved all 36 measured greedy outputs and reduced measured generation time from 27.660691 to 23.954272 seconds (1.154729x). That does not establish compatibility with NVARC's branching search.

The probe uses the frozen BF16 NVARC 4B model and the existing support-only aa4ec2a5 teacher adapter. The first frozen prompt contains both supplied support pairs and the query input, without its answer. There is no label-based prompt or candidate selection. It admits digits 0–9, newline 10, and EOS 15 under cumulative NLL strictly below -log(0.2), including the original BF16 cumulative-score roundtrip. Every admitted branch is retained. The baseline recomputes each immutable prefix to avoid assuming an unimplemented branch-cache API.

The 540-second search deadline and 1024-token bound are explicit. A deadline or length-cap hit makes the search inconclusive; available EOS candidates remain preserved. Separate width-1 and width-4 teacher-only greedy controls do not turn an incomplete search into a pass. Full-prefix prefill and incremental HF decoding can differ numerically, so this is not a proof of original HF candidate probabilities either.

CPU-only v1 was never launched: review found missing newline admission, insufficient control KV allocation, recursion-depth risk, and an unbound script hash. These were corrected before preparing fresh v2. Runtime sources and helpers are copied beside the launch receipt; the active files must remain unchanged.

- Run: `/media/jcole75/8T/arc2026-runs/nvarc_uno_real_dfs_probe_aa4ec2a5_20260909_v2`
- Plan SHA256: `ce507ab755008a66a78edf904a03556bdc36aa501d881ecbbcb4c9d886fc5210`
- Script SHA256: `61d9cd62945e9f7138ee3af4d4e771d930a3b6e9797989a67256d1e49f4ef8f5`
- Unit: `arc-nvarc-uno-real-dfs-probe-20260909-v2.service`

The dashboard reads the actual systemd process and terminal receipts, with prefix/depth progress from the journal. Launch is verified by a live process and advancing search-prefix counts. A separate CPU-only implementation task is preparing branch-isolated incremental KV support; it cannot dispatch GPU work or mutate this probe.

Completion evidence belongs in `RESULT.json` and an independent root review. No result is asserted by this launch note.

## v2 failure and corrected v3

v2 terminated with `ValueError('uniform diffusion noise requires a valid mask_token_id')` while constructing the post-search width control. Its search record was not yet persisted, so no candidate-set conclusion is available. Prefix progress alone is not successful-search evidence. The original run and error receipt are preserved.

Review also identified the original formatter's 931-token cap (v2 declared 1024), a missing final-forward deadline check, and a vacuous empty-list EOS flag. The separate `scripts/run_nvarc_uno_real_dfs_probe_v3_20260909.py` corrects these, sets mask token 13 as in the previously successful controls, and persists `DFS_RESULT.json` before either control runs. v3 was prepared and launched in `nvarc_uno_real_dfs_probe_aa4ec2a5_20260909_v3`; its plan SHA256 is `b4a7cb417093f009e80ed10be3bf43932c494fd6ea884c29d33befdd4f7e255a`. v2 files remain unchanged.

Five CPU checks passed on v2: newline admission, uniform-probability pruning, retention of both sibling EOS paths, length-cap reporting, and entry-deadline handling. These checks did not cover the missing control mask or a final forward crossing the deadline; they are limited algorithm evidence, not a successful GPU search result.

## Completed v3 result

v3 ended successfully. Its full-prefix threshold search exhausted the admitted tree in 333.034897 seconds: 598 evaluated prefixes, maximum depth 597, one 598-token EOS candidate, cumulative rounded NLL 0.0057067871, no deadline hit, and no length-cap hit. The candidate matches the complete prior Uno teacher, HF BF16-cast teacher, and HF FP32-teacher greedy outputs on the same frozen prompt. This highly confident single path does not exercise real-model sibling branching or establish HF probability equivalence.

Both subsequent teacher-only controls also completed exactly the same 598-token sequence through EOS. Width 1 took 36.778415 seconds and width 4 took 23.355560 seconds. These are one ordered eager control each, without a learned proposal adapter or balanced timing repeats; they are not a promoted speed comparison or an incremental-DFS result.

`RESULT.json` SHA256: `5beecbfe66037449024eeb11c1b4d8ff50604fc12e5d683bc99f78cdf765da30`. Independent `ROOT_DFS_REVIEW.json` binds the saved search and prior-reference hashes, validates full token arrays and uncensored completion, and keeps the previous strict prefill-logit failure disclosed.

The next incremental-cache prototype remains unlaunched pending fixes for retained ancestor pages, flattened GPU copy addressing, inference-mode child forwards, eager EOS banking, length-cap accounting, and reference binding. Passing the small CPU test alone did not cover these GPU/long-path requirements.
