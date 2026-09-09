# Opt-in Landlock backend for early answer publication

The early-answer worker now has an opt-in `WorkerConfig(sandbox_backend="landlock")`
backend for hosts where bubblewrap namespaces are unavailable, such as the
L4 deployment. The default remains `sandbox_backend="bubblewrap"`; the backend
name, network policy, and minimum Landlock ABI are included in the execution
policy record and therefore in every candidate's policy hash.

The implementation reuses `src/modules/opencode_arc_runner.py`'s
`build_landlock_sandbox_command` and `landlock_abi_version` helpers. It fails
closed unless the numeric ABI is at least 4, because that is the first ABI with
TCP rules. It passes no connect-port allowlist, gives the child a fresh
writable runtime directory, and grants read-only access only to the per-query
fixture and the configured Python site-packages tree. The solver driver reads
its input relative to its own absolute file path, so this works without a
mount namespace. The existing timeout, address-space, file-size, descriptor,
input-mutation, output-shape, and bounded-stream checks remain in force.

The focused worker suite includes actual host checks for:

* synthetic Landlock execution and policy binding;
* NumPy/SciPy execution with the numerical thread limits;
* denial of a host-only file;
* denial of a live unlisted loopback TCP port; and
* rejection when the ABI probe is below 4, plus rejection of unknown backend
  names.

Validation on this host: `pytest -q tests/test_opencode_early_answer_worker.py`
passed **33 tests in 4.68 seconds**. The numeric smoke rotated
`[[1,2],[3,4]]` to `[[4,3],[2,1]]`; the synthetic smoke passed the increment
transform. These are sandbox/runtime checks only and contain no ARC query
labels or scoring.

The L4 consumer/controller still needs to pass the opt-in backend through its
worker configuration before a remote run can use it. No default or frozen run
was changed by this implementation.
