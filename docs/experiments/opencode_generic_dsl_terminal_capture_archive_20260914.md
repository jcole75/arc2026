# Generic DSL run: terminal prompt and trace archive

Run `opencode_rlm27_ctx65k_n30_c15_generic_dsl_20260914_v1` is terminal.
The frozen prompt-only 30-task panel remains the scoring denominator; four
tasks were not admitted before cutoff and have no scratch or SQLite directory:
`c4d067a0`, `7b0280bc`, `f931b4a8`, `6ffbe589`. Absence is censoring,
not evidence those tasks were unsolvable.

The 8T archive at
`/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_generic_dsl_20260914_v1_capture_archive/`
now has independently sealed manifests for all three relevant layers:

| Layer | Captured evidence | Known gaps |
| --- | --- | --- |
| Forwarded HTTP | 1,827 requests, 1,819 result receipts, 1,777 complete responses, 42 partial responses, 7,301 files, 317,709,815 bytes; zero integrity issues | Eight requests lack result receipts; incomplete response tails are unknown |
| Scratch | 1,120 hashed files, 27,004,443 bytes, 26 task directories | Four unadmitted tasks; `.local` excluded by this manifest |
| OpenCode SQLite | 78 DB/WAL/SHM files, 156,785,120 bytes, 26 task databases; integrity check `ok` on disposable copies | Four unadmitted tasks; unrelated cache/home content excluded |

The first actual forwarded model request has nine tools and a 9,876-character
system prompt. Its user message contains the optional
`arc_dsl_quickstart.md` hint; the raw request SHA-256 is
`094eb89b0bc95404e153afc712ac5cfa986b00e9006396f34be88aac03a23c8f`.
This establishes delivery of the hint for that request, not use of a DSL
primitive or a score effect. The existing split [A](opencode_generic_dsl_events_a_20260914.md)
and [B](opencode_generic_dsl_events_b_20260914.md) event audits found no
primitive invocation in their 26 assigned task traces. Those reports
explicitly lacked HTTP and persisted reasoning when written. The newly
sealed capture makes a complete prompt/reasoning audit possible; until it is
read, the audit remains incomplete. Query gold labels were never provided to
the model or used in this archive review.

The SQLite tree is filesystem-read-only and must never be queried directly:
copy each DB/WAL/SHM triple to a disposable writable directory first. The
disposable check path passed its WAL source-preservation regression test.
