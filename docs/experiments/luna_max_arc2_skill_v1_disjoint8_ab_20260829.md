# Luna-Max ARC-2 skill-v1 disjoint8 A/B

Date: 2026-08-29

## Outcome

The matched eight-task Luna-Max A/B is complete. Under the preregistered
interpretation rule, **skill v1 regressed**:

| Arm | Official task points | Fully solved tasks | Exact queries | Training-pass tasks |
| --- | ---: | ---: | ---: | ---: |
| Baseline | **5.5/8** | **5/8** | **10/13** | 8/8 |
| Skill v1 | 4.5/8 | 4/8 | 9/13 | 8/8 |
| Skill minus baseline | **-1.0** | **-1** | **-1** | 0 |

The paired outcome was zero skill wins, one baseline win, and seven ties. The
sole discordant task was `409aa875`: baseline solved its held-out query and the
skill arm did not. With only one discordant pair, this is strong evidence about
the observed panel but still underpowered evidence about the population-wide
effect of the skill.

## Per-task comparison

| Task | Baseline points | Skill-v1 points | Paired outcome |
| --- | ---: | ---: | --- |
| `16b78196` | 0.0 | 0.0 | tie |
| `16de56c4` | 1.0 | 1.0 | tie |
| `247ef758` | 1.0 | 1.0 | tie |
| `36a08778` | 1.0 | 1.0 | tie |
| `3dc255db` | 0.0 | 0.0 | tie |
| `409aa875` | **1.0** | 0.0 | baseline win |
| `446ef5d2` | 0.5 | 0.5 | tie |
| `4a21e3da` | 1.0 | 1.0 | tie |

Both `446ef5d2` solvers solved query 2 and exceeded the 30-second sandbox cap
on query 1, so the runtime failure did not create a paired difference.

## Failure diagnosis

On `409aa875`, the baseline output was exactly correct. The skill solver added
eleven unsupported color-9 cells. Its report documents an extra branch that
infers a missing arrow tip from a visible wing pair. The branch was motivated
by a training case but was too permissive on the mixed-orientation held-out
grid, where incidental foreground pairs were treated as incomplete operators.

This is a concrete skill-v1 weakness: the prompt encouraged explicit
generalization and ambiguity handling, but it did not sufficiently distinguish
whole-object completion from scanning arbitrary overlapping local motifs. A
future skill version should require inferred incomplete operators to satisfy
the same segmentation, isolation, and non-overlap evidence as demonstrated
operators, and should prefer leaving an ambiguous partial motif inactive.

## Protocol and integrity

- The panel was frozen before dispatch and reuses the exact Qwen disjoint8
  panel. None of the eight tasks contributed to skill-v1 development.
- Sixteen fresh `gpt-5.6-luna` agents ran at max reasoning: one baseline and one
  skill agent for each task.
- Each pair received identical protected training files and identical visible
  test-input context. Test inputs were absent from executable workspace files.
- All 16 programs passed the immutable training-only verifier.
- Held-out execution occurred only after all agents stopped, inside Bubblewrap
  with a read-only workspace and isolated network.
- All protected hashes match and no forbidden task-ID, solution-path, prior-run,
  or repository-path markers appear in solver or report files.
- Generation-time filesystem isolation remains instruction-scoped because
  Codex collaboration agents share the host filesystem and their tool traces
  are unavailable. The runtime scoring sandbox is technically enforced.

## Interpretation boundary

Do not use the earlier 4/8 Luna development panel as the control for this
experiment. The authoritative Luna skill-v1 A/B is this matched disjoint8 run:
baseline 5.5/8 versus skill 4.5/8. The queued Qwen/OpenCode disjoint8 A/B is a
separate model-specific experiment and remains necessary; this Luna result
does not predict its outcome.

## Artifacts

- Preregistered plan:
  `docs/experiments/luna_max_arc2_skill_v1_disjoint8_ab_plan_20260829.json`,
  SHA-256 `395f48daacad79364efd4dc7cb18602f68cbee290245ebc5633fea255d14e72c`
- Experiment manifest:
  `/media/jcole75/8T/arc2026-runs/luna_max_arc2_skill_v1_disjoint8_ab_20260829/manifest.json`,
  SHA-256 `7e36084c2877097ca4cd49998aaff243dd731988c3d2e47838e40697ea6dddc1`
- Independent score:
  `/media/jcole75/8T/arc2026-runs/luna_max_arc2_skill_v1_disjoint8_ab_20260829/score.json`,
  SHA-256 `5457cf3ee356ecdffbe92fd61d4d770307d3b23de78835d7ee9a7f5e0fbf2533`
- Frozen challenge SHA-256:
  `5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c`
- Host-only solutions SHA-256:
  `ca0548b3aee390a1d4b3f5e668f3da58692adce64d23bf730bec30be3ee83c58`
