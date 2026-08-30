# Luna-Max ARC-2 executable-induction skill experiment

Date: 2026-08-29

## Outcome

Eight independent `gpt-5.6-luna` agents at max reasoning solved the frozen OpenCode diagnostic panel in training-only workspaces. Test inputs were supplied only in the initial agent message, and final programs were executed against test inputs host-side after each agent stopped.

The development panel scored **4.0/8 official task points**, with **4/8 fully solved tasks**, **5/14 exact queries**, and **6/8 training-verified programs**.

| Task | Training | Query hits | Official points | Exact task |
| --- | ---: | ---: | ---: | ---: |
| `2d0172a1` | pass | 0/2 | 0.0 | no |
| `332f06d7` | pass | 1/1 | 1.0 | yes |
| `53fb4810` | pass | 1/1 | 1.0 | yes |
| `88bcf3b4` | pass | 0/2 | 0.0 | no |
| `8f215267` | pass | 1/1 | 1.0 | yes |
| `b6f77b65` | fail | 0/3 | 0.0 | no |
| `dd6b8c4b` | pass | 2/2 | 1.0 | yes |
| `e12f9a14` | fail | 0/2 | 0.0 | no |

Matched archived Qwen OpenCode controls scored `2.0/8` with two exact tasks at 32K/3,000 seconds, `3.5/8` with three exact tasks at 30K/3,000 seconds, and `3.0/8` with three exact tasks at 32K/1,800 seconds. The Luna result is therefore numerically higher than all three controls, but it is not a skill-only comparison because the model changed.

## Direct skill A/B

The final skill was forward-tested on the first untouched task in the frozen first-15 manifest, `221dfab4`. Two independent Luna-Max agents received identical training workspaces and test-input context; only one received the final skill.

Both arms passed training and solved both held-out queries exactly: baseline `1.0/1`, skill v1 `1.0/1`, delta `0.0`. This is one-task non-regression evidence. It does not demonstrate an accuracy improvement.

## General tactics retained in v1

- Classify the output constructor before pixel-level repair: same-canvas edit, crop, canonical redraw, recomposition, encoding/counting, or path completion.
- Represent objects by masks, holes and containment, exact rigid footprints, repeated cross-sections, frames, anchors, and relation graphs rather than by raw coordinates.
- Compare at least two coherent rule families and reject them with demonstration evidence; penalize unsupported tie-breakers and example-specific branches.
- Move into executable induction by tool call six. A no-write cutoff must trigger an immediate commit-and-test rescue.
- Interpret mismatch feedback structurally: shape errors imply a constructor/layout error; widespread errors imply a wrong rule family; localized errors point to selection, connectivity, ordering, termination, overlap, or phase.
- After a training pass, perform an ambiguity audit against visible test topology and remove code branches not tied to an observed invariant.
- Preserve a genuinely distinct train-fitting fallback when top-2 is available instead of perturbing cells.

The successful task programs contributed concrete reusable operators: rigid-footprint placement graphs and BFS; periodic directional cross-sections; component-count encodings inside frames; obstacle-aware shortest-path counting from an anchor; and topology/containment reasoning. The two training-perfect test failures showed why exact demonstration fit must not end the reasoning loop.

## Integration

The installed Codex skill is `/home/jcole75/.codex/skills/arc2-executable-induction`. The OpenCode evaluator and NVARC fallback now expose `--arc2-agent-skill` as an alias for the structured synthesis path and record:

- skill version: `arc2-executable-induction-v1`
- injected-prompt SHA-256: `054184b670312a7b924c2ae670f559f8a4834eebba2cbc2cf3e321e6ad8d42ee`

The prompt is embedded in the evaluator for offline Kaggle portability. The focused evaluator, fallback, and runner suite passes `117` tests with `1` skip. The installed skill passes `quick_validate.py`.

## Integrity and interpretation boundary

The eight agent workspaces contained training labels only; all protected workspace hashes match, no hidden-solution or prior-artifact marker appears in the final solver/report files, and hidden test execution occurred host-side after completion. However, collaboration agents share the host filesystem and their tool traces are not available for audit. This experiment is instruction-scoped, not Bubblewrap-enforced, so it is not strictly protocol-comparable to the audited OpenCode controls.

Treat the eight-task result as development evidence and the one-task A/B as underpowered non-regression evidence. A matched Qwen/OpenCode rerun on a frozen disjoint panel is still required before attributing a performance gain to v1.

### Later matched Luna disjoint8 result

A subsequent legitimate eight-task Luna-Max A/B used 16 fresh agents on the
same frozen disjoint8 panel as the queued Qwen test. Baseline scored **5.5/8**
and skill v1 scored **4.5/8**, with zero skill wins, one baseline win, and seven
ties. Under the preregistered rule, skill v1 regressed on this panel. See
`docs/experiments/luna_max_arc2_skill_v1_disjoint8_ab_20260829.md`; this later
matched result supersedes the one-task A/B as the primary Luna evidence.

## Artifacts

- Development score: `/media/jcole75/8T/arc2026-runs/luna_max_arc2_skill_holdout8_20260829_01/score.json`, SHA-256 `192be53126eaeac3e3ec786935c99e491e32996f11a8493bb9eb96eb02ceecdb`
- Forward A/B score: `/media/jcole75/8T/arc2026-runs/luna_max_arc2_skill_holdout8_20260829_01/forward_ab/score.json`, SHA-256 `27f27ef260ba522781952a88da2252b201056cf170ddf39e737b74cc1aef2882`
- Skill entrypoint: `/home/jcole75/.codex/skills/arc2-executable-induction/SKILL.md`, SHA-256 `89ec5776278e10185b36a8dc9950f379c0b82a0889575fdb84cf4fcba40c03e8`
- Operator reference: `/home/jcole75/.codex/skills/arc2-executable-induction/references/operator-library.md`, SHA-256 `a3ddda63228c459d4082821f66c5951a9d10684a7e419c6b371c744eec0c45f1`
