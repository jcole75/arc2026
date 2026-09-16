# Arcgentica Qwen3.8 pilot v3 infrastructure failure

The v3 unit stopped before sending any model request. It is not score evidence. The agent server and runner both failed in `symbolica-agentica==0.4.0` because the unconstrained image installed `xxhash==4.0.1`; that release rejects the string passed by Agentica's hashing helper (`TypeError: Strings must be encoded before hashing`). Upstream's lock uses `xxhash==3.6.0`, and an import smoke confirmed that version accepts the call.

The v3 lifecycle file remained at `building`, exposing a separate terminal-accounting defect. The compatibility-fixed v4 retry pins `xxhash==3.6.0` and writes terminal state after container/network release. Its task panel, Qwen3.8-27B NVFP4 model, prompts, concurrency 6, one attempt, two-agent ceiling, token/round limits, one-hour external clock, and label boundary are unchanged.

Evidence:

- `server.log` SHA-256: `4915bc964acb9a2635bf1aa4d7a3c9952a18c0bf6952294c428525a9e58e9384`
- `runner.log` SHA-256: `1e08bd14d3898dbf8c295a75106384d5231b8e0987ac1809acdf5fecb4f140d1`
- Observer terminal classification: `infrastructure_failure`
- Model requests completed: `0`
