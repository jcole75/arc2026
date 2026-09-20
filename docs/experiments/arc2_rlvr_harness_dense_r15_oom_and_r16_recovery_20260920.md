# RLVR r15 campaign OOM and r16 bounded-gradient recovery — 2026-09-20

## Terminal r15 evidence

The corrected r15 smoke passed, but the fresh campaign did not complete its
first optimizer update.  Campaign group 0 (`aabf363d`) was correctly skipped
because its dense-reward contrast was only 0.002524.  Group 1 (`bf45cf4b`)
contained four valid, policy-bound native OpenCode trajectories with rewards
`[3.7449066, 3.7447784, -0.0672211, -0.0645325]`.  Two siblings solved the
query exactly and two failed, giving useful contrast of 3.812128.

The full 79,321-token backend audit passed: mean absolute rollout/current
logprob drift was 0.0084763, p99 was 0.1183368, maximum was 0.5946259, and no
tokens exceeded absolute drift 1 or required the importance-ratio cap.  The
update then failed during gradient-checkpoint recomputation with a CUDA OOM.
It attempted to allocate 2.27 GiB with 690.62 MiB free; PyTorch held 91.02 GiB
allocated.  This was not a host-memory, disk, server-release, or evidence-gate
failure.

The immediate cause was individual sequence length.  Group 1 included
prompt-plus-generation requests of 28,271, 29,782, and 34,936 tokens, while
the passing r15 smoke's maximum was 21,402.  r15 wrote no update result,
adapter, or optimizer checkpoint.  Its final adapter remained the original
zero-effect base.  The failed run is immutable and must not be restarted or
overwritten.

## r16 correction

r16 adds a 20,000-token causally exact generated-prefix gradient bound.  It
still recomputes and audits the frozen rollout/current/reference identity over
every rollout token.  For backpropagation, each request contributes the
largest generated prefix whose complete original prompt and response prefix
fit within 20,000 tokens.  Requests whose prompt alone fills the bound are
skipped.  Loss normalization uses the selected token count within each
sibling, preserving equal sibling weighting.  No prompt truncation, fabricated
context, query-label feedback, or reward change is introduced.

On the immutable r15 group 1, the bound retains 42,098/79,321 tokens (53.1%).
Every sibling remains represented: selected fractions are 54.2%, 66.9%,
32.2%, and 62.1%.  Selection statistics are written into
`BACKEND_AUDIT.json` and the smoke must still produce a finite nonzero
gradient, changed adapter tensors, preserved optimizer state, and a verified
result before the fresh 12-update campaign may start.

The frozen r16 bundle manifest is
`163ae7f51e49f2086ae97b5631c4ee0f6c66150e7619baaa21fc93950e1aebc4`.
The smoke reuses r15 campaign group 1 only because it is bound to the unchanged
initial policy and already passed source, reward, and backend audits.  The
fresh campaign, if admitted, starts again from the original zero-effect
adapter.

No accuracy improvement is claimed from this recovery.

## Verified r16 smoke milestone

The r16 smoke wrote its backend receipt after auditing all 79,321 rollout
tokens.  Its drift statistics exactly reproduced r15 group 1: mean absolute
0.0084763, p99 0.1183368, maximum 0.5946259, with zero tokens above absolute
drift 1 and zero capped importance ratios.  The recorded gradient selection is
42,098 tokens from 26 of 36 requests; ten requests whose prompt alone exceeded
the bound were skipped.  All four siblings contribute selected tokens.  The
smoke then entered gradient replay at approximately 83.8 GiB GPU memory.  This
proves the bounded path reached the phase that failed in r15, but the smoke is
not a pass until `RESULT.json`, adapter, and optimizer receipts are complete.
