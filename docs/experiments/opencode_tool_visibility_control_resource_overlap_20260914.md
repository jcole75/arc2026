# Tool-visibility control: concurrent archive I/O caveat

The frozen tool-visibility control began its own charged clock at
2026-09-14 08:35:41 America/Chicago (`started_unix=1789392941.1901646`).
During its startup/loading phase, a separate terminal generic-DSL trace
archive copied prior-run HTTP files from the same GH200/NFS source to the
local 8T disk. The local HTTP archive directory was created at 08:33:23 and
its completed manifest was written at 08:37:42; that operation therefore
overlapped approximately the first two minutes of the control's run.
Subsequent SQLite and scratch archive manifests were sealed at 08:39:03 and
08:39:26. Those later copies also overlapped the control's loading phase.
The old DSL run was terminal and the copying did not modify its source or
any active model configuration, but the I/O could have competed for NFS,
network, CPU or cache and increased the control's startup time.

This overlap was recorded before either tool-visibility arm returned a task.
It is a **timing confound** in the single prospective pair, not proof of a
measured slowdown. Preserve the run, its score, and the actual forwarded
payloads, but do not promote a tool-pruning speed effect from this pair
alone. A promising result would need a clean paired replication under
equivalent background load. No further bulk archiving should run while
the pair's charged inference is active.
