# Qwen3.8 ARC-2 executable-induction skill A/B

Date: 2026-08-30

## Outcome

The corrected matched Qwen/OpenCode A/B completed and passed independent
scoring, Bubblewrap audit, static-code audit, task-panel provenance, and
archive-hash verification. Under the preregistered rule, the structured
executable-induction treatment **improved** performance.

| Arm | Official top-2 points | Task macro | Fully solved tasks | Exact queries | Training-pass tasks | Wall seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 0.5/8 | 0.0625 | 0/8 | 1/13 | 4/8 | 2819.67 |
| Skill treatment | **2.5/8** | **0.3125** | **2/8** | **5/13** | **7/8** | **2102.14** |
| Skill minus control | **+2.0** | **+0.2500** | **+2** | **+4** | **+3** | **-717.53** |

The paired task outcome was two skill wins, zero control wins, and six ties.
The skill arm added exact task solves on `16de56c4` and `4a21e3da`. Both arms
received 0.5 task points on `247ef758`.

## Per-task comparison

| Task | Control points | Skill points | Delta |
| --- | ---: | ---: | ---: |
| `16b78196` | 0.0 | 0.0 | 0.0 |
| `16de56c4` | 0.0 | **1.0** | **+1.0** |
| `247ef758` | 0.5 | 0.5 | 0.0 |
| `36a08778` | 0.0 | 0.0 | 0.0 |
| `3dc255db` | 0.0 | 0.0 | 0.0 |
| `409aa875` | 0.0 | 0.0 | 0.0 |
| `446ef5d2` | 0.0 | 0.0 | 0.0 |
| `4a21e3da` | 0.0 | **1.0** | **+1.0** |

## What “v2” means

This run tests the same versioned skill-v1 structured prompt, but uses the
corrected v2 evaluator contract. The original v1 launcher stopped immediately
on a training pass, preventing the skill's required ambiguity audit and
metamorphic checks. V2 keeps both arms alive through that audit, uses the
existing six-step untouched-stub bound, and applies the correction identically
to control and treatment. The obsolete v1 queue was not launched.

## Integrity

- The frozen eight-task, 13-query panel was selected label-free before scoring.
- Both arms used the same Qwen3.8-27B NVFP4 server, xhigh OpenCode variant,
  65,536-token context, 32,768-token output limit, and four-way concurrency.
- Agents received challenge data and visible test inputs but no solution labels.
- Test execution was reserved for the independent scorer.
- Both Bubblewrap audits and both static test-grid/index audits passed.
- Both arms had zero successful forbidden executions and eight protocol-clean
  tasks.
- The remote finalizer produced one immutable archive and verified its internal
  `SHA256SUMS` before publication.
- The archive was copied atomically to the external drive and its hashes were
  independently verified again. Because the destination is NTFS/FUSE and
  ignores POSIX mode changes, every copied entry was assigned the native NTFS
  read-only attribute; hashes still passed afterward.

## Cross-model interpretation

The matched Luna-Max A/B on this same panel moved in the opposite direction:
baseline 5.5/8 versus skill 4.5/8. Therefore the general tactic package is not
universally beneficial as written. It materially helps this Qwen/OpenCode
solver, while its extra inference pressure can make Luna overgeneralize. Treat
the Qwen gain as model-and-harness-specific evidence and revise future skill
versions with stricter partial-object activation criteria.

## Artifacts

- Preregistered plan:
  `docs/experiments/qwen38_arc2_skill_v2_disjoint8_ab_plan_20260829.json`,
  SHA-256 `0147575792e30fc4ebc95c7362fc35fcd9148986ccb93092e2f782e71c5b010d`
- Frozen panel:
  `docs/experiments/arc2_skill_v2_disjoint8_panel_20260829.json`,
  SHA-256 `51b812e08e870c3ce4d956063d09981e539a4a6f6c2c09d02d1cb8f0c57390a6`
- Verified local archive:
  `/media/jcole75/8T/arc2026-runs/qwen38_arc2_skill_v2_disjoint8_ab_archive_gh200a_20260829`
- Paired comparison:
  `/media/jcole75/8T/arc2026-runs/qwen38_arc2_skill_v2_disjoint8_ab_archive_gh200a_20260829/qwen38_arc2_skill_v2_disjoint8_ab.comparison.json`,
  SHA-256 `1c9840895a766e03bf927319017050d1c2a81650b9d337ca34c6ceb5c75cfd14`
- Archive checksum manifest SHA-256:
  `4df44ec6306a944e03a1390cfd6e47221e0c75fd174838c965794304e9856d05`
