# Superseded: additional evaluation-only dev32 reservation

The user immediately corrected this choice: use the existing holdout30 instead
of withholding another evaluation panel. R47 was stopped during server startup
with **zero model requests**. Its v2 dataset is superseded and must not be used
for future training or evaluation. R48 uses `dataset_holdout30_v3`: the original
30 evaluation tasks (50 outputs); all other 1,090 official tasks are eligible
for RL. See [the current holdout30 policy](arc2_rlvr_holdout30_policy_20260923.md).

The earlier preparation below is retained as historical evidence only.

---

# Evaluation-only development replaces the mixed sanity panel

The user requested that official-training tasks be limited to sanity checks:
public evaluation is the relevant development target for competition research.
At the first source audit of R46, the base had 21/24 official-training outputs
correct but only 2/9 official-evaluation outputs correct (some pending). The
high combined score was real host-scored correctness on an unrepresentative
mixture. The dashboard also puts completed tasks first, exaggerating the early
visual impression. Training-pair verification is a separate field.

## Frozen replacement

- 32 official ARC2 public-evaluation tasks, 40 query outputs, no training tasks.
- Retain the previous eight evaluation tasks; add six from each visible-cell
  size quartile using a seeded SHA256 order. No selection by solve history,
  query outputs, pixel accuracy or rewards.
- Audit 160 distinct historical RL rollout/task identities including native
  bootstrap, smoke, failed, skipped and quarantined groups. Sixteen are public
  evaluation tasks. After excluding them and protected holdout30, 74 candidates
  remain. Also reject exact visible duplicates, independent of task ID/pair order.
- The panel has zero recorded RL exposure and is excluded from future RL.
  Earlier inference/tuning exposure and unknown base-model pretraining exposure
  are not ruled out. This is a development panel, not hidden-test evidence.
- Versioned RL pool: 1,034 tasks (976 official training, 58 public evaluation),
  with no size cutoff. Prior 24 training-source sanity tasks remain excluded.

The source checksums match the previous dataset manifest. Panel IDs, input-only
selection details, exact source mapping, artifact hashes and the complete
receipt inventory are saved in `arc2_rlvr_evalonly_dev32_20260923/` beside this
file. The original dataset is immutable. The new GH200 dataset is
`/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_setup_20260917_r1/dataset_evaldev32_v2`.

## Execution and interpretation

R47 runs a fresh NVFP4 27B base versus exact R29 checkpoint74 comparison on this
panel with the corrected parser/rescue policy, c15, multi-test first, and one
hour maximum per arm. Its frozen bundle inherits R46's solver/server settings;
only dataset handling and provenance were changed. R46 is superseded and any
interrupted arm remains partial evidence; no results are loaded into R47.

Mixed dev32 results are sanity diagnostics only and cannot establish competition
progress or select the next RL model. Future promotion requires evaluation-only
exact-output score and correct outputs per charged hour, with full-denominator
coverage, errors and paired gains/losses. Keep actor query labels absent and
score host-side. Training tasks remain eligible for the RL curriculum; the
change concerns evaluation and reserving the new independent development set.

Validation: 18 focused tests passed for deterministic input-only selection,
content duplicates, source purity, exposure exclusion, manifest/cardinality,
label isolation, full-denominator scoring and dashboard behavior. Remote
preflight rechecks dataset/bundle hashes, the preserved adapter receipt and the
corrected frozen scheduler before reserving the GPU.
