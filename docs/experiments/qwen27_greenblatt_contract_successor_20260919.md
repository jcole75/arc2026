# Prepared successor: explicit execution contract

Status: prepared, not dispatched. Wait for active full-training repair completion.

Same 16-task / 17-query development panel, model, four samples, seed 20260925, temperature 0.8, c15 and generation caps as v1. Only generation-prompt change: explicit NumPy int8 input and accepted output representations. Existing verifier and scores unchanged. Query labels remain host-side.

Primary endpoints: original training-perfect task count, valid program rate, training-only selected top-2 correct query outputs divided by all 17 outputs, total charged runtime. Any-candidate coverage is diagnostic only. Compare against v1 before increasing k. Audit training-perfect source for lookup tricks; AST checks alone do not prove generalization.

Launch scripts: scripts/run_qwen27_greenblatt_fulltrain_multiseq_dev16_20260919_contract_v2.sh and scripts/serve_gh200_qwen27_greenblatt_fulltrain_multiseq_dev16_20260919_contract_v2.sh. Continuation: scripts/continue_qwen27_greenblatt_fulltrain_augmented_repair_dev16_20260919_contract_v2.sh. Diagnostic exact fit is distinguished from accepted output types; only contract-exact training fits can skip repair. Repair uses original pairs only. FINISHED_UNIX and COMPLETE are emitted after confirmed remote cleanup.

## Amendment before repair generation
All ten v1 reasoning calls ended at length without executable code. In v2, reasoning length termination triggers one no-thinking 4096-token code-finalization call using the original prompt and generated analysis. Both responses, prompts and token costs are retained. This changes the repair arm; only the initial k4 search remains a matched input-contract comparison.
