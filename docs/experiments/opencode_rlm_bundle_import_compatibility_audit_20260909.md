# RLM frozen-bundle import compatibility audit

This offline audit was performed on 2026-09-09 after the native-control
generation failure. It reads bundle source, plans, command metadata, and
hash manifests only. It does not edit frozen bundles, contact remote
controllers, start a model, or run inference.

The failure is a real source compatibility error. The native v3 control and
treatment bundles ship `scripts/arc_rlm_support.py` at SHA256
`fc5bf8cf56bd5ebf73dc5e3a1a649c9ca9f6c04e54c3c8c9fe14b9923f607c27`, which
does not export `RLM_STATE_PROMPT`. Their evaluator imports that name
unconditionally inside the RLM setup block, even though both plans have no
`rlm_state_ledger` flag (effective value false). The import therefore fails
before scratch setup.

The same latent mismatch exists in both early-hypothesis bundles: their
support hash is the same and their evaluator imports the missing name at line
4027. The single-call teacher/coder metadata-v2 bundle is internally
compatible because its support module includes `RLM_STATE_PROMPT`.

The minimal coherent repair for ledger-off plans is to preserve the old
support module and move only the state-prompt import into the existing
`if rlm_state_ledger:` branch. The prepared native importfix1 pair does
exactly that. Its evaluator SHA256 is
`b73dcf116b82430bd82594789295767af1bdc2ead30eeaaeaaf45dcdfcff57bc` for
both control and treatment. The old support module remains byte-identical;
the effective prompt and all ledger-off behavior remain unchanged. A future
ledger-on bundle must instead include the matching support constant and pass
the same validator with the plan flag true.

The new offline validator is
[`scripts/validate_rlm_bundle_imports.py`](/home/jcole75/arc2026/scripts/validate_rlm_bundle_imports.py).
It statically parses every bundle Python file, checks imports from
`arc_rlm_support` against its top-level exports, understands the guarded
ledger import, and records plan flags without executing a generation stage.
Its focused tests pass **4/4**. The old native and early bundles fail only
on the unguarded missing state prompt; the single-call bundle passes.

The prepared native importfix1 control and treatment both pass the validator,
all 31 `SHA256SUMS` entries, isolated dynamic imports of
`arc_rlm_support` and the evaluator, the actual fallback parser with the
frozen command argv, and a temporary scratch setup that writes a minimal
`rlm_config.json`, builds the external-context README, and constructs the
helper closure. These are model-free CPU checks; they do not establish GPU
admission or generation readiness.

## Bundle evidence

| bundle | support SHA256 | evaluator SHA256 | plan ledger | result |
|---|---|---|---:|---|
| native v3 control | `fc5bf8cf…607c27` | `ed48e80a…42591b` | false | fails unguarded `RLM_STATE_PROMPT` import at line 3996 |
| native v3 treatment | `fc5bf8cf…607c27` | `ed48e80a…42591b` | false | same failure |
| early-hypothesis control | `fc5bf8cf…607c27` | `bed4be18…ffa956` | false | fails unguarded import at line 4027 |
| early-hypothesis treatment | `fc5bf8cf…607c27` | `bed4be18…ffa956` | false | same failure |
| single-call teacher/coder v2 | `8a539efc…a9b9d9` | `1afc9ad0…00847` | false | passes static import check |
| native importfix1 control | `fc5bf8cf…607c27` | `b73dcf11…f57bc` | false | passes all offline checks |
| native importfix1 treatment | `fc5bf8cf…607c27` | `b73dcf11…f57bc` | false | passes all offline checks |

The complete receipt is in
[`opencode_rlm_bundle_import_compatibility_audit_20260909.json`](/home/jcole75/arc2026/docs/experiments/opencode_rlm_bundle_import_compatibility_audit_20260909.json).
