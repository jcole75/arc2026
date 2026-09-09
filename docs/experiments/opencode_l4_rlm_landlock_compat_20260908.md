# L4 RLM isolation portability audit (2026-09-08)

This is a read-only compatibility audit for the existing four-L4 Vast host
`50192591` (`257950b97f96`). It does not change the frozen original baseline
or the GH200 RLM bundle.

The host reports Landlock ABI 4. The bundled
`src/modules/opencode_arc_runner.py` implementation uses syscall 444 and
already supports filesystem rules plus `LANDLOCK_ACCESS_NET_CONNECT_TCP` port
rules. A model-free smoke using the copied RLM runtime passed all of these
checks:

- a file was writable inside the scratch directory;
- `/etc/hosts` was readable through the explicit read allowlist;
- a file outside the scratch and allowlist was denied with `PermissionError`;
- TCP to an allowed loopback port succeeded;
- TCP to a non-allowlisted loopback port was denied with `PermissionError`.

The host cannot run the existing bubblewrap isolated mode. Although
`kernel.unprivileged_userns_clone` is `1`, the container capability bounding
set omits `CAP_SYS_ADMIN`; `unshare --user --map-root-user` fails with
`EPERM`, and bubblewrap v0.6.1 fails its required user namespace creation.
There is no Docker or Podman executable available as an alternate namespace
runtime. This is why the original L4 baseline uses the independently hardened
PRoot path.

Landlock cannot be promoted to RLM by changing the mode check alone. The
current Landlock path runs OpenCode directly against the loopback model port;
it does not expose the `LocalModelRelay` Unix socket. RLM requires that relay
to rewrite helper requests, enforce the host-owned two-call budget and
deadline, and keep compaction and sampling policy outside the agent workspace.
The safe next implementation would add an explicitly allowlisted relay socket
or a loopback proxy to the Landlock command, then rerun file, network,
helper-budget, and query-label separation smokes before any ARC task.

Evidence collected remotely:

- Landlock ABI: `4` from syscall 444 and the bundled `landlock_abi_version()`;
- host isolation: `Seccomp: 2`, `CapBnd`/`CapEff` without `CAP_SYS_ADMIN`;
- static bwrap: `/workspace/arc-runtime/bwrap` v0.6.1;
- isolated RLM smoke result: bubblewrap rejected namespace creation before
  OpenCode or the fake model ran;
- no query labels or answer files were used in either smoke.

The current conclusion is: Landlock is a viable filesystem/network primitive
on this host, but RLM-Landlock is an unimplemented, policy-sensitive runtime
variant. Keep it separate from the original baseline until the relay contract
is implemented and audited.
