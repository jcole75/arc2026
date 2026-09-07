# W512 capped-24K grouped-source gate

Status: **complete; do not promote**.

The label-safe seed-43 W512 verifier ranked a frozen 107-candidate full30 bank.
The 32K production candidate was preserved as attempt 1, and attempt 2 was
restricted in advance to the two matched 1,800-second, 24K capped generation
arms. Holdout solutions were opened only after the formula rankings and source
group were frozen.

| Panel | 32K primary | Primary + capped 24K | Delta | Exact-task delta | Query-hit delta |
|---|---:|---:|---:|---:|---:|
| dev15 | 7.3333/15 | 8.3333/15 | +1.0 | +1 | +2 |
| confirm15 | 7.8333/15 | 7.8333/15 | 0.0 | 0 | 0 |
| full30 | 15.1667/30 | 16.1667/30 | +1.0 | +1 | +2 |

The source group produced 11 candidates distinct from the primary. The frozen
input-mask-accuracy ranking selected all available added coverage, but that
coverage occurred only on dev15. The preregistered promotion requirements were
at least +1 confirm15 point, +2 full30 points, and +2 full30 exact tasks. None
passed. The capped source is therefore evidence of modest complementarity, not
a production replacement for the longer second source.

Audit evidence:

- Candidate bank SHA-256:
  `837d0d6d698b10eb2ca9c7463c82ee544a7c5a839dd27fe2cff825152de56685`.
- Gate plan SHA-256:
  `88e6637ea699e03a9b6022d4a0926b789d5f9b67a21a4dc2aa4fe5952cc242d6`.
- Frozen formula-ranking receipt SHA-256:
  `3cd4c961a440506e54da16e4077d075a48498d3d72d082e6bbf5a8d505c2548b`.
- Grouped-source score SHA-256:
  `9b464f0013e9d63d127269b257e41618f340e5a53f742a4ec0a28461bb379322`.
- Promotion receipt SHA-256:
  `4ef515090a9ec8e091b79589e40de5ae7c1f5ad6ecd4a342fee47dd350f133cf`.
- Immutable archive manifest SHA-256:
  `02a544a8962b1948bd259ab98f784579b801884fd50b21e9009d9ed95532a6a6`.

Archive:
`/media/jcole75/8T/arc2026-runs/w512_candidate_verifier_cap24_group_gate_gh200a_20260830`.
