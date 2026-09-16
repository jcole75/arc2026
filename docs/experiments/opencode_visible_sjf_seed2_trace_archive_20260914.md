# Seed-2 admission-order trace preservation — September 14, 2026

The two seed-20260911 c15 public30 arms are terminal and pass `sealed_run`'s
3,600-second cutoff, stable submission/records, host-score and 43-output checks.
This receipt preserves their available root/helper capture and task state for
full-content audit; it is **not** a new score comparison or completed semantic
trace review. The terminal results remain 10/43 top-2 outputs in each arm,
with 15 challenge-order versus 12 visible-size tasks returned.

| Arm | HTTP capture | Scratch excluding runtime home/cache | SQLite DB/WAL/SHM |
| --- | --- | --- | --- |
| Challenge | 4,956 files, 287,247,331 bytes; manifest SHA-256 `c7c61a956587af16d8628918e09200ad66f91e7496a7fcda4c6c0ae76d59081b` | 942 files, 24,192,789 bytes; `d3e89b039ecde982eb68e72a5c7f7dd2db99fc238d4a931d06f29155faa5e48b` | 30 DB sets, 90 files, 166,247,168 bytes; `56d0771bad54f080c5c193764df90eacc11f6ba1c7f3429c75d5e874dbd27c13` |
| Visible size | 5,948 files, 291,441,269 bytes; `24ab92e801e369c75cedfd99fecd0e34fc9f604d7a664e1c3d564b2f33764a7c` | 887 files, 22,605,604 bytes; `a912615e8e1697aa32e272d3e568cd53450218d11c9e156f864926371bafc434` | 27 DB sets, 81 files, 156,766,272 bytes; `1b55b5c692740960f05f468959c6f998abafdb23b0eca1e7f3e9fc818eacbeb5` |

Each manifest is under `/media/jcole75/8T/arc2026-runs/<run_id>_capture_archive/`.
The terminal-only archive scripts copied from the exact GH200 run, stored each
file's SHA-256, and checked every copied SQLite database with
`PRAGMA integrity_check`; all present DBs returned `ok`. The separate SQLite
archive closes a reasoning-content gap in the ordinary scratch policy, which
excludes `.local`. Other excluded home/cache content and any missing or partial
HTTP responses still require explicit audit classification.
The integrity checks changed local shared-memory sidecars after the original
manifest hashes were recorded. Both archives were restored from the unchanged
terminal source and reverified against every original hash, then made
read-only; see the [recovery receipt](opencode_sqlite_archive_recovery_20260914.md).

The visible-size archive lacks scratch and SQLite for `8b7bacbf`, `c4d067a0`
and `62593bfd`. Those are precisely positions 28–30 in the frozen visible-size
order. The exact remote scratch directories are absent and no completed record
exists for those IDs, supporting classification as **never admitted before the
budget cutoff**, not a failed transfer or demonstrated unsolvable tasks. They
remain in the 43-output score denominator. All 30 challenge-order task scratch
directories and DB sets are present.
