# P2P wait analysis (1 Nov)

Scripts behind the README's "P2P incast" finding. They read the torch profiler traces of `arc2fnx-kprof2-1029`
(r64 + skip-4, 64 lanes x 39k, 16 decode steps on all 4 ranks): `acc_*/kprof_64x39k/traces/*.pt.trace.json.gz`, at the
local path in `common.py` / `load.py`. Run each with `python -I` (Python 3.12, no torch needed).

- `load.py`, `calls.py`: load the traces and align calls across ranks by graph node id (identical on all ranks);
  per-call durations and arrival times.
- `incast.py`, `rs_flows.py`, `rs_feat*.py`: reduce-scatter stalls against pushes landing on the same GPUs.
- `ar2.py`, `prestage.py`: the post-MoE all-reduce's waits and the pre-staging a gate gives up.
- `moe_imb.py`: per-rank MoE time vs reduce-scatter skew.
- `saving.py`: the recoverable time per step.
