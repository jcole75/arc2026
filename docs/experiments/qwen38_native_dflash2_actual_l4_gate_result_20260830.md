# Qwen3.8 native DFlash2 actual-L4 gate result (2026-08-30)

Status: **complete, rejected**

The paid Vast.ai NVIDIA L4 gate completed all preregistered MTP2, DFlash2 K=4,
and DFlash2 K=7 arms.  The controller copied the full result tree to the local
immutable archive, verified every entry in `SHA256SUMS`, and destroyed instance
`49302286` early.  No rental is still accruing cost.

Authoritative archive:

`/media/jcole75/8T/arc2026-runs/vast-native-dflash2-actual-l4-49302286-20260830`

## Matched synthetic serving result

| Arm | Median completion tok/s | Median wall seconds | Throughput vs MTP2 | Wall speedup vs MTP2 | Matched response/accounting | Decision |
|---|---:|---:|---:|---:|---|---|
| Native MTP2 | 23.623 | 213.6502 | 1.000x | 1.000x | Control | Keep |
| DFlash2 K=4 | 25.025 | 343.0122 | 1.0593x | 0.6229x | No | Reject |
| DFlash2 K=7 | 36.266 | 177.2205 | 1.5352x | 1.2056x | No | Reject |

K=4 generated 8,584 completion tokens per repetition versus 5,047 for MTP2,
hit a 4,096-token length cap in the middle round, and changed the semantic
response hashes and tool-call trajectory.  Its modest token-rate improvement
therefore produced substantially worse end-to-end wall time.

K=7 was materially faster in both raw throughput and wall time, but it still
generated a different response trajectory: 6,427 completion tokens versus
5,047, 2 parsed tool calls versus 3, different prompt accounting, different
finish/token profiles, and different semantic response hashes.  It therefore
failed the preregistered equality/quality gate.  The speed number cannot be
used to project ARC solve throughput because the computation being performed
was no longer matched.

## Decision

Retain native MTP2 as the admissible one-L4 speculative-decoding setting.
Do not integrate this DFlash2 build into the Kaggle notebook and do not spend
another ARC quality run on these same K=4/K=7 configurations.  Reopen DFlash2
only after a pinned runtime/model combination can preserve deterministic
response, token, finish-reason, and tool-call accounting on the synthetic gate.

This experiment contained no ARC answer labels and establishes serving behavior
only; it does not establish ARC task quality.
