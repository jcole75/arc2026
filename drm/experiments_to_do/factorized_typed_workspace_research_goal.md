# Proposed ongoing research goal: factorized typed workspace

**Status:** authorized and completed on 2026-08-10  
**Execution trigger:** satisfied by the user's `Go`  
**Compute envelope:** local RTX 4070 Laptop GPU first; Colab replay second  

## Goal

Determine whether the failed content generalization of the active-token
workspace can be repaired by explicitly separating *where* a token points from
*what value* it carries, while retaining the already successful typed opcode,
pointer, halt, and selective-write mechanics. Promote the design toward the
support-conditioned ARC DRM only after it generalizes value identity and
equality compositionally across seeds.

## Research program

1. Preserve the completed coupled-latent curriculum as a locked baseline.
2. Add a factorized workspace with disjoint control, position, and value
   channels. Reads must pass through a small value bottleneck shared by read,
   compare, and write; comparison operates on bottleneck identity rather than
   an unrestricted token delta.
3. Construct a new, preregistered family-wise split that withholds complete
   source/target/value relation families, rather than retuning the modular
   split already observed.
4. Run unit tests, a mechanics smoke, and three frozen seeds locally. Report
   both in-family and held-out metrics, confusion matrices, and value-code
   geometry so a low vector loss cannot conceal a decoding failure.
5. Require at least two of three seeds to pass the complete held-out gate for
   opcode program, pointer, read value, equality comparison, selective write,
   collateral preservation, and halt behavior.
6. Only after that gate passes, register a representation-alignment experiment
   using ARC-AGI-1 training tasks disjoint from the original 20-task diagnostic
   cohort. Freeze the synthetic workspace during initial alignment and compare
   against the original active-token checkpoint and an all-halt control.
7. Update the manuscript for either outcome and publish immutable manifests,
   checkpoints, ledgers, and a Colab replay bundle.

## Falsification rule

If the factorized model again learns routing and writes but fails held-out value
identity or equality in at least two seeds, stop the active-token transfer line.
That outcome would reject representation coupling as the primary explanation
and would not justify ARC reinforcement learning on this interface.

## Authorization text

Authorization was received. The factorized synthetic gate passed 3/3 seeds,
but the conditional disjoint ARC adapter gate passed only 1/3. In accordance
with the registered rule, execution stopped before reinforcement learning or
post-hoc retuning. The complete ledgers are in
`factorized_typed_workspace_20260810_v1` and
`factorized_arc_alignment_20260810_v1`.
