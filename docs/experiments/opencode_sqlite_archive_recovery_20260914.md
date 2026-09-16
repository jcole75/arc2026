# SQLite trace archive recovery — September 14, 2026

The terminal OpenCode scratch archive intentionally excludes `.local`; a
separate targeted archive preserves each task's `opencode.db`, `-wal` and
`-shm` files. SQLite connections can alter those copied sidecars even when the
SQL issued is read-only. The first archive script hashed files **before**
running `PRAGMA integrity_check` in `mode=ro`, which updated local `-shm`
content. During the seed-20260912 challenge trace audit, a reviewer opened
15 copied databases with SQLite's default read-write connection and ran only
SELECT/integrity queries; SQLite checkpointed their WAL and removed their
sidecars. Another review opened its 15 databases in `mode=ro`, which could
still update `-shm`. These were mutations of the **local copies**, not the
terminal remote runs, host score or model-facing experiments.

The original `SQLITE_SHA256_MANIFEST.json` for each archive predates those
local mutations and records every file's byte hash. The exact terminal GH200
sources retained the original DB/WAL/SHM sets. We checksum-resynced the local
trees from those pinned sources and verified every restored file against its
preexisting manifest, with no missing or extra files:

| Run | Restored and verified files |
| --- | ---: |
| Seed-20260912 challenge order | 90/90 |
| Seed-20260911 challenge order | 90/90 |
| Seed-20260911 visible-size order | 81/81 |

The three archive trees are now filesystem-read-only. The corrected
[`archive_opencode_prompt_sqlite_20260914.py`](../../scripts/archive_opencode_prompt_sqlite_20260914.py)
checks database integrity on a disposable copied set, hashes the untouched
archive afterward and makes it read-only at seal time. The reproducible
[`restore_opencode_sqlite_manifest_20260914.py`](../../scripts/restore_opencode_sqlite_manifest_20260914.py)
fails if any restored file differs from the original manifest. Future semantic
audits must query a *separate writable copy* of each DB/WAL/SHM set and keep
the sealed archive untouched. The trace reviewers will disclose the transient
local mutation and which transcript/metric extracts predate restoration.

The disposable integrity-check path now has a focused WAL regression test:
`python3 -m pytest -q tests/test_archive_opencode_prompt_sqlite_20260914.py`
passed on September 14. It keeps a source connection open with live DB, WAL,
and SHM files, runs the check, and verifies all three source hashes remain
unchanged. This checks the corrected implementation mechanism; the manifest
hash audit above establishes the already sealed evidence state.

This recovery proves current archived bytes match the recorded terminal
source; it does not by itself complete the required semantic review of every
unique model request, reasoning part and tool result.
