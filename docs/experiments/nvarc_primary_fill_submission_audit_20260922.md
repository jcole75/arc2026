# NVARC primary/fill submission audit — 2026-09-22

The submitted policy preserves the two 5e-5 predictions and uses 2e-5 only for
missing primary rows. I found reproducible output-loss and coverage-accounting
bugs, plus a budget limitation that can prevent the fallback from running.
These findings do **not** establish the cause of the hidden score of 27.22.

## Audited submission and visible evidence

- Kaggle submission reference: **56447046**, version 2 of
  `jcole75/nvarc93k-5e5-primary-2e5-unattempted-fill-20260921`.
- Submitted 2026-09-22 00:34:24 UTC; COMPLETE; public leaderboard score **27.22**.
- All eight downloaded runtime Python files match their notebook cells exactly.
- The visible run was restricted to four tasks: `0934a4d8`, `36a08778`,
  `981571dc`, and `aa4ec2a5`. They contain five test outputs.
- Independently scoring the downloaded answers gives **4/5 top-1 and 4/5 top-2**.
  Both outputs of `36a08778` are correct; only `0934a4d8` is wrong.
- The receipt records five primary output rows and zero lower-LR output rows.
  The 2e-5 phase was correctly skipped because all five selected rows had answers.
- The visible submission has all 120 public-evaluation task IDs and 172 output
  rows. The other 167 rows are placeholders from the deliberately limited smoke
  test. This says nothing about coverage of the hidden scored rerun.
- Visible workers completed with finite training losses and no observed OOM or
  worker crash. The xFormers/FlashAttention binary incompatibility used an SDPA
  fallback. Successful visible execution does not establish identical throughput
  or numerical behavior relative to the historical runtime.

The hidden branch uses `arc-agi_test_challenges.json` and bypasses the four-task
visible filter. No hidden logs or per-task coverage receipt are available.
Consequently neither incomplete hidden coverage nor a harmful lower LR can be
deduced from the downloaded visible artifacts.

Evidence and hashes are in
`eval_out/nvarc_primary_fill_audit_20260922/audit_receipt.json`; the `submitted/`
subdirectory preserves the actual notebook, downloaded files, and comparison
diffs. The earlier memory note claiming 3/5 visible top-1 is superseded by this
artifact-level rescore.

## Confirmed bugs and local repairs

| Finding | Consequence | Local repair |
| --- | --- | --- |
| Newly decoded candidates are appended only after rescoring succeeds. | A rescore error discards valid grids already produced by decoding. An injected rescore OOM reproduces this in the original code. | Save all valid decoded candidates in the batch before rescoring; retain beam-score fallback if rescoring fails. |
| Scheduler treats any non-dot filename as coverage; decoder does not exclude the actual `.tmp.<pid>` writer suffix and creates keys for empty output lists. | Incomplete, corrupt, or empty files can suppress 2e-5 work. A temporary primary answer can override a valid lower-LR answer; an empty primary key can retain placeholders. | Use readable, committed, nonempty, valid candidate grids consistently in the scheduler and merger. Ignore temporary files and stale task IDs outside the active challenges. |
| Merge failure handler overwrites `submission.json` with placeholders. | A transient late failure can erase already published answers. | Preserve the previous submission on merge failure; atomically initialize a fallback only when no submission exists, and surface the exception. |
| The 1,320-second task limit is checked only around large work blocks. TTT callbacks and DFS use the global deadline; rescoring has no deadline. | Tasks can overrun their intended allocation and reduce coverage. | Pass the earlier task/global deadline into TTT, DFS, and rescoring; check rescoring between batches. This is cooperative and cannot interrupt an individual GPU operation. |
| Final acceptance checks require primary coverage alone. | A valid lower-LR recovery can still cause the notebook to report failure. | Validate combined real candidate coverage separately from structural submission completeness. |
| The diagnostic probe retains its GPU tensors until task completion. | Avoidable memory remains occupied during decoding/rescoring. No causal OOM is established here. | Delete probe tensors after collecting scalar diagnostics. |

The rescore-before-save order, loose task-deadline propagation, and parts of the
file-reading and failure behavior also exist in the older NVARC code. The new
primary/fill policy makes false coverage especially consequential; it did not
introduce every finding. These should not be presented as an explanation of a
new score regression without a matched run.

## Budget and policy differences

**The fallback has no reserved time.** All four GPUs process the 5e-5 queue first.
Only after that process returns does the scheduler start missing tasks at 2e-5,
using the same global deadline. If primary consumes the budget, 2e-5 is skipped.
A simulated clock verifies this. It is therefore an opportunistic recovery
phase, not a guarantee that tasks missed through budget exhaustion get attempted.
The repair deliberately retains this policy rather than silently taking time
away from the primary.

The comparison with the 28.89 reference notebook is not a controlled LR test:

| Setting | Reference notebook's NVARC phase | Audited 27.22 notebook |
| --- | --- | --- |
| Primary LR | 5e-5 | 5e-5 |
| Training augmentations | 32 (4 permutation passes × 8 geometries) | 32 |
| Inference augmentations per test row | 16 | 16 |
| Rescoring augmentations per candidate | **16** | **8** |
| Ranking | `score_kgmon`, combined inference and rescore | Same |
| Task ordering | Lexicographic task ID | Visible-cell-count shortest-first |
| Nominal task limit | 1,320 seconds | 1,320 seconds |
| Residual phase | Optional holes-only OpenCode | Optional missing-row 2e-5 NVARC |
| Runtime | Historical notebook stack | Hybrid Python 3.12 compatibility path and SDPA fallback |

The reference notebook contains an OpenCode residual phase; its hidden
contribution is unknown. Settings contain duplicate assignments, so this table
uses effective values, not the first textual occurrence. In particular, the
actual task limit is 22 minutes, not the earlier stale 20-minute assignment.

### Follow-up: 29.86 did use eight rescoring augmentations

The user correctly pointed out that the 28.89 comparison was too narrow. The
preserved source for submission **55756564**, version 2 of
`jcole75/qwen93k-drm-w1280-safe-ensemble-grp3`, scored **29.86** and has effective
`RESCORE_AUG_PERMUTE_N=1`, geometry multiplier 8, and no exact-count override:
**eight rescoring augmentations**. Training is 32 and inference is 16, with
`KGMON_RESCORING_MODE="both"`. Its notebook SHA-256 matches the historical
provenance record exactly:
`831fcc6e5e91622791fc31493f43c2a4df811c08dea413b770efe9b32b9842db`.

Source:
`dist/kaggle-kernels/qwen93k-drm-w1280-safe-ensemble-grp3/arc2026-qwen93k-drm-w1280-ensemble-kaggle.ipynb`.
Score provenance:
`docs/experiments/nvarc_opencode_progressive_budget_20260826.md`.
The configured DRM contribution to that hidden score is unknown. Nevertheless,
eight rescoring augmentations are part of an actual high-scoring submission;
there is no basis here for blaming eight augmentations for 27.22 or prioritizing
a change to 16 before checking runtime correctness.

### Follow-up: the separate attention-mask audit is real

`docs/experiments/opencode_nvarc_l4_audit_20260922.md` identified a defect in the
FlashAttention compatibility fallback. For non-square cached attention with
`causal=True`, PyTorch SDPA's upper-left mask does not match FlashAttention's
lower-right mask. In a one-query/four-key equal-weight example with values
`[0,2,4,6]`, the faulty path returns **0** instead of **3**. The corrected local
window of the two most recent keys returns **5**. Official references:
[PyTorch 2.10 SDPA](https://docs.pytorch.org/docs/2.10/generated/torch.nn.functional.scaled_dot_product_attention.html)
and [FlashAttention causal alignment](https://github.com/Dao-AILab/flash-attention#21-change-behavior-of-causal-flag).

The other audit's saved physical-L4 canary is at
`work/opencode-l4-audit-20260922/ensemble-l4-output-v6/nvarc_flash_attention_fallback_canary.json`.
It records CUDA and zero error for its fallback, copied-shim, and all-masked-row
tests; native FlashAttention was unavailable, so it is not a native-FA comparison.

**Applicability to this submission needs the call path, not just the helper.**
The submitted dual-LR helper also fails the synthetic explicit-`causal=True`
cached-query test and ignores sliding windows. However, the reconstructed
Sorokin/Unsloth Qwen3 single-token inference function calls
`flash_attn_func(Qnn, Knn, Vnn)` without that flag. The submitted helper's default
is false, and this normal single-token call correctly returns 3 in the same
test. Its square self-attention convention is causal. The downloaded log records
`FA2=False`, `Xformers=None`, and installation of the SDPA helper. The inspected
training/prefill branch uses SDPA directly when those optional kernels are absent.
This is evidence against assuming that the reproduced explicit-flag defect
caused 27.22; the hidden call sequence remains unavailable.

The local corrected notebook now reuses the ensemble's repaired cached/chunked
and window mask implementation, retaining the dual-LR runner's existing square
Qwen convention. New CPU tests reproduce the old explicit-flag failure, verify
unchanged default single-token behavior, and verify that modifying future values
cannot affect earlier square-prefill outputs. This is not a claim that the whole
model or a scored rerun has passed a new GPU acceptance test.

## Validation and deliverables

The local candidate is
`notebooks/nvarc93k-primary-fill-audit-fixes-20260922.ipynb`, generated by
`scripts/create_nvarc93k_primary_fill_hardened_20260922.py`. The original notebook
is preserved. All generated code cells compile.

`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_nvarc_primary_fill_audit_20260922.py`
initially completed with **10 passed**. With the two additional numerical attention
tests and `CUDA_VISIBLE_DEVICES=''`, the follow-up completed with **12 passed**.
Tests execute the notebook's embedded functions
with synthetic artifacts and mocked model calls. They cover original-code
failure reproductions, preservation of both primary answers, real lower-LR
recovery, receipt counts, temporary/corrupt/invalid files, merge failure,
deadline propagation, and hidden/visible challenge selection.

Uploaded the corrected notebook as **version 3** of the same Kaggle target on
2026-09-22. The pulled source matches the exported notebook exactly after JSON
source normalization. Both `machine_shape=NvidiaL4` and notebook accelerator
`nvidiaL4` are verified, with the prior offline Docker image and data sources
preserved. The public run is **RUNNING**; GPU acceptance and an improved score
are not established, and no competition submission was made.

The additional public-budget regression check brings local validation to
**13 passed in 60.60 seconds**. The public run keeps four tasks/five test outputs
and has a 30-minute session limit. Its solver deadline includes setup time and
reserves two minutes for finalization. The hidden branch retains the full task
set, 12-hour configured budget, and existing ten-minute finalization reserve.
The public-only time limit is not applied by the hidden branch.

Upload evidence: `eval_out/nvarc_primary_fill_audit_20260922/upload_v3_receipt.json`
and the `uploaded_v3/` source/metadata snapshot. CPU checks establish repaired
control flow and artifact handling; they do not establish GPU compatibility,
speed, or a better competition score.

## Recommended next experiment

1. Run a bounded L4 acceptance test of the repaired candidate with the same four
   visible tasks and current settings. Retain per-task elapsed times, candidate
   counts, augmentation counts, and both LR coverage receipts.
2. Keep eight rescoring augmentations for the first matched acceptance comparison.
   Instrument the attention calls and compare corrected versus prior logits and
   timing before treating the mask fix as a score explanation. An 8-versus-16
   rescore test is optional later; the 29.86 evidence does not establish it as the
   next improvement to prioritize.
3. If budget exhaustion leaves tasks without answers, compare an explicit
   primary/fallback time allocation against primary-only coverage. Judge correct
   test outputs per hour, including all startup and fallback cost. Do not infer
   this tradeoff from the small difference between unmatched leaderboard scores.
