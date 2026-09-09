# Finalized local 9B autonomous-contract smoke audit

As of `2026-09-08T21:24:40.764472+00:00`, the training-only smoke at `/media/jcole75/8T/arc2026-runs/opencode_local9b_autonomous_smoke_20260908_fixed` is terminal and complete. `TERMINAL.json` reports `exit_code=0`, `status=complete`, and `accuracy_claim=false`; no query labels, host scores, test outputs, or candidate predictions were read. Targeted post-terminal inspection found no owned controller, fallback, model-server, or d4 OpenCode process.

| task | elapsed | final training/source state | stage stop |
|---|---:|---|---|
| `332efdb3` | 250.60 s | source written; training verified; final verifier rc 0; source 525 bytes, SHA `0308c24ca40d2ff819f89e0e0e14a89d52beb29226ec44893268932126ed66fa` | `validated_watch`, artifact stop, no timeout |
| `d4c90558` | 1361.68 s | source written; training verified; final verifier rc 0; source 1515 bytes, SHA `ed7434262a5eb1a7c770a6aa08663bd1fbae00733f1066524fd63007734fef5a` | `validated_watch`, artifact stop, no timeout |

The source-publication interpretation is corrected. The d4 workspace began with a 212-byte stub (`aac52ca3…7749c`) and later contained a 1515-byte source. The file-size change by itself does not prove publication; the final verifier snapshot, read-only verified escrow, `source_written=true`, `training_ok_final=true`, d4 record, and checkpoint sequence 4 do. There is no `solver_done.json`; validated-watch plus durable record/checkpoint is the completion path. No RLM helper calls or helper journal were observed (`helper_calls=0` for both records).

The autonomous artifact contract was configured before d4 started. The config SHA is `e5dd57730713d40537d5ac4e30c70166e766624140f22ae529d163ffaf6b4682`; the contract hashes to `2f8e5b2a08ff56b294ef44d083ecd1616e7c85aabd73f9c3c92a58f612ba50c6` without its terminal newline and `79abfe28c198f22c266331fe35928dea97d28ed32515f07c2efd9c9c77f29f0b` with it. The retained d4 session has 3 automatic native compactions and 3 synthetic continuation records, and continued in the same session after them. Request-body/system-message captures were not retained, so payload-level proof that the contract bytes appeared in every post-compaction request remains unavailable.

Receipt hashes:

- `TERMINAL.json`: `7af0ec22b1c31c617ac50bf2a19b5bdef571902270a09a9b5b75d7aa00e45a77`
- `pilot/records.json`: `65317502726f6b457efbe6d71169110972b5c8b622bee41ef3e7a3615923a0b7`
- `pilot/submission.json`: `d4241250321b987f5d497563a68a53317e1f697ef425e744238f9f0f2b31376d`
- retained output: `4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945`

The machine-readable receipt is [`AUTONOMOUS_SMOKE_AUDIT_20260908.json`](/media/jcole75/8T/arc2026-runs/opencode_local9b_autonomous_smoke_20260908_fixed/AUTONOMOUS_SMOKE_AUDIT_20260908.json); the repository copy is [`opencode_local9b_autonomous_smoke_audit_20260908.json`](/home/jcole75/arc2026/docs/experiments/opencode_local9b_autonomous_smoke_audit_20260908.json).
