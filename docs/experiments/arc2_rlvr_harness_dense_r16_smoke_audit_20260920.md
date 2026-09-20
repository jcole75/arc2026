# RLVR r16 bounded-gradient smoke audit — 2026-09-20

The r16 one-update smoke passed on the immutable policy-bound r15 campaign
group 1.  It audited all 79,321 rollout tokens, selected 42,098 causally exact
prefix tokens for gradients, retained every sibling, changed all 496 trainable
LoRA tensors, and saved both adapter and optimizer state.

The gradient norm was 0.122947 and the loss was -0.000378197.  Peak CUDA memory
was 80.871 GB allocated and 85.264 GB reserved, below the failed r15 update.
The update completed in 2,063.06 seconds.  The adapter SHA-256 is
`85fc19cbb4b9c33afdd4444081c641a26474503c53b2fa973095260d0a48a212`;
the 934,721,477-byte optimizer receipt SHA-256 is
`20ccd05003af611f14bae05da0f360b8891fb82199b43fd4c033c4ad9b8bccc1`.

The orchestrator admitted the fresh 12-update campaign only after this result.
The campaign plan independently records initial adapter SHA-256
`5f40b85194af16becc2913b7751b0ef8d62cf6ce0eacaf7dfbf4ae946452a033`,
the original zero-effect base.  It therefore does not initialize from this
smoke adapter or the rejected earlier two-update checkpoint.

This passes the mechanism and memory gate.  It does not establish an accuracy
gain; checkpoints 4, 8, and 12 still require matched task-disjoint evaluation.
