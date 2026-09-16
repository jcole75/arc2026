# Visible-training audit: six-step no-write rescue pilot

The archived run `opencode_rlm27_nowrite6_resume_halfbudget_random15_20260910` was audited read-only from the fixed random15 panel. The audit used solver sizes and hashes, solver/rescue event metadata, training REPL journal metadata, and HTTP request/response usage metadata. It did not read or emit query labels, query solutions, HOST_SCORE, scored candidate feedback, or model prompt/completion text.

The run had 15 scratch tasks. Thirteen ended with the exact 212-byte stub solver (`aac52ca38db076604a72d90660804ab4fdb833d711e67bf48ede27b93bd7749c`). Only `scratch_58490d8a` and `scratch_db695cfb` produced nonstub solvers. Their ordinary solver stages wrote 2,587 and 2,073 bytes after 449.24 and 400.37 seconds respectively; both records report `source_written=true`, `training_verified=true`, `training_ok_final=true`, and `submission_candidate_available=true`. Neither ran no-write rescue.

Rescue progressed to completed steps on five tasks. The first completed rescue calls were:

| scratch | first call | input/output/total tokens | rescue span | completed steps | tools | final solver |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `2d0172a1` | 120.545 s | 19,055 / 8,413 / 27,468 | 445.743 s | 3 | 3 bash | 212 B |
| `4c7dc4dd` | 38.101 s | 28,100 / 2,906 / 31,006 | 89.043 s | 3 | 3 bash | 212 B |
| `6e4f6532` | 210.554 s | 21,511 / 14,446 / 35,957 | 258.536 s | 2 | 2 bash | 212 B |
| `981571dc` | 188.854 s | 26,668 / 11,870 / 38,538 | 302.481 s | 3 | 3 bash | 212 B |
| `aa4ec2a5` | 152.795 s | 49,106 / 8,900 / 58,006 | 194.501 s | 3 | 2 bash + 1 read | 212 B |

Across those completed rescue continuations, the event accounting totals 576,934 tokens: 508,115 input and 68,819 output. The event `reasoning` field is zero, so the safe claim is lengthy continuation/model output and tool activity rather than a hidden reasoning-token total. Every completed rescue tool call had successful completion metadata; there was no nonzero exit, malformed-call, or rejected-tool evidence. There were zero rescue write calls. The five tasks therefore spent substantial continuation time inspecting or checking state without transitioning to solver construction. Four other tasks have only a rescue step-start with no finish, and six have no rescue event.

The stored HTTP capture contains 115 requests and 97 responses. The literal uppercase `NO_WRITE_RESCUE_PROMPT` is absent; the normalized lowercase marker `no_write_rescue` occurs in 24 request bodies, with 14 corresponding stored responses. Attribution therefore relies on the event files and marker metadata, without exposing prompt text. The run was budget-censored at 993.583 seconds against the 990-second budget with generation exit 143.

The matched terminal-only audit at [opencode_rlm27_halfbudget_importfix1_visible_training_audit_20260910.json](/home/jcole75/arc2026/docs/experiments/opencode_rlm27_halfbudget_importfix1_visible_training_audit_20260910.json) found the same late-artifact pattern: 11 tasks reached six completed model steps before root terminal, one had step six in flight, three terminated after five, and only two native solver writes were observed. Its exact native write timestamps are retained as root-relative values 838.9239545 and 844.7919545; they are not combined with current-run timings.

The evidence points to a continuation behavior/prompt-contract failure rather than a broken tool call: completed rescue calls successfully ran bash/read inspection commands, but no rescue continuation issued a write-capable solver-construction action. Admission timing also limited rescue coverage. The next useful ablation is the planned rescue-only nonthinking variant, measured with the same event-level first-write, write-call, training-verification, and final-byte receipts.

Machine-readable details, source paths, hashes, and per-task timing are in [opencode_rlm27_nowrite6_seed10_visible_training_audit_20260910.json](/home/jcole75/arc2026/docs/experiments/opencode_rlm27_nowrite6_seed10_visible_training_audit_20260910.json).
