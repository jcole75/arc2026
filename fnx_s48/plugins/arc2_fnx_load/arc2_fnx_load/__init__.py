"""Fast, lossless Flash-Next load for stock vLLM 0.30 (fresh code; inert unless its env var or load format is used).

vLLM loads `register` in every process (engine and workers) through the `vllm.general_plugins` entry point.
  --load-format fnx_overlay        read a pruned + requantized checkpoint as byte ranges of the attached public
                                   hybrid shards plus a small overlay (fnx_overlay.json in the model dir): no
                                   pruned copy on disk, each rank reads only its own experts and PLE rows, many
                                   parallel streams (gcsfuse delivers ~70 MB/s per stream)
  ARC2_FNX_PARALLEL_SPAWN=1        vLLM's spawned workers start in parallel, not ~10 s apart (startup only)
  ARC2_FNX_STARTUP_TRACE=<dir>     every thread's stack every 2 s for the first 2 min of each vLLM process
  ARC2_FNX_PARAM_HASHES=<dir>      after load + post-processing, sha256 of every parameter and buffer per rank
                                   (to prove two load paths give identical weights)
  ARC2_FNX_PLE_REGISTER=1          page-lock the host PLE table at its exact size (cudaHostRegister), not torch's
                                   power-of-two-rounded pinned allocation (ple_pin.py)
See overlay_loader.py for the loader's own env knobs.
"""
import logging
import os

log = logging.getLogger("vllm.arc2_fnx_load")


_TRACE = {"armed": False}


def startup_trace(out_dir: str, every: float = 2.0, seconds: float = 120.0) -> None:
    """Every thread's stack every `every` s for the first `seconds` of this process and of every process forked from
    it (vLLM forks its workers; a forked child has no watchdog thread, so it is re-armed after fork)."""
    import faulthandler
    import threading
    import time

    os.makedirs(out_dir, exist_ok=True)
    fh = open(os.path.join(out_dir, f"stacks_{os.getpid()}.txt"), "a")
    fh.write(f"pid {os.getpid()} ppid {os.getppid()} start {time.time():.3f}\n")
    fh.flush()
    _TRACE["fh"] = fh  # keep the file open for the watchdog
    faulthandler.dump_traceback_later(every, repeat=True, file=fh)
    t = threading.Timer(seconds, faulthandler.cancel_dump_traceback_later)
    t.daemon = True
    t.start()
    if not _TRACE["armed"]:
        _TRACE["armed"] = True
        os.register_at_fork(after_in_child=lambda: startup_trace(out_dir, every, seconds))


def parallel_spawn() -> None:
    """multiprocessing spawn writes the pickled process object (vLLM's config: > the 64 KB pipe buffer) to the child
    and blocks until the child has re-imported vLLM and starts reading (~10 s): vLLM's 4 workers then start one
    after another. Do that final write on a thread, so the workers import in parallel. Startup only."""
    import io
    import threading
    from multiprocessing import popen_spawn_posix, reduction, spawn, util
    from multiprocessing.context import set_spawning_popen

    cls = popen_spawn_posix.Popen
    if getattr(cls._launch, "_fnx", False):
        return

    def _launch(self, process_obj):
        from multiprocessing import resource_tracker

        tracker_fd = resource_tracker.getfd()
        self._fds.append(tracker_fd)
        prep_data = spawn.get_preparation_data(process_obj._name)
        fp = io.BytesIO()
        set_spawning_popen(self)
        try:
            reduction.dump(prep_data, fp)
            reduction.dump(process_obj, fp)
        finally:
            set_spawning_popen(None)
        parent_r = child_w = child_r = parent_w = None
        try:
            parent_r, child_w = os.pipe()
            child_r, parent_w = os.pipe()
            cmd = spawn.get_command_line(tracker_fd=tracker_fd, pipe_handle=child_r)
            self._fds.extend([child_r, child_w])
            self.pid = util.spawnv_passfds(spawn.get_executable(), cmd, self._fds)
            self.sentinel = parent_r
            data, wfd = fp.getvalue(), parent_w
            parent_w = None  # the writer thread owns (and closes) it

            def write():
                with open(wfd, "wb", closefd=True) as f:
                    f.write(data)

            threading.Thread(target=write, daemon=True, name="fnx-spawn-write").start()
        finally:
            self.finalizer = util.Finalize(self, util.close_fds, [fd for fd in (parent_r, parent_w) if fd is not None])
            for fd in (child_r, child_w):
                if fd is not None:
                    os.close(fd)

    _launch._fnx = True
    cls._launch = _launch


def register() -> None:
    if os.environ.get("ARC2_FNX_PARALLEL_SPAWN") == "1":
        parallel_spawn()
    if os.environ.get("ARC2_FNX_STARTUP_TRACE") and not _TRACE["armed"]:
        startup_trace(os.environ["ARC2_FNX_STARTUP_TRACE"])
    from .overlay_loader import install

    install()
    if os.environ.get("ARC2_FNX_PLE_REGISTER") == "1":
        try:
            from .ple_pin import install as install_ple_pin

            install_ple_pin()
        except ImportError as exc:  # e.g. a process without the Qwen4Exp model code
            log.warning("arc2_fnx_load: PLE exact-size pinning not installed here (%r)", exc)
    if os.environ.get("ARC2_FNX_PARAM_HASHES"):
        from .param_hashes import install as install_hashes

        install_hashes(os.environ["ARC2_FNX_PARAM_HASHES"])
        log.warning("arc2_fnx_load: parameter hashes to %s (pid %d)", os.environ["ARC2_FNX_PARAM_HASHES"], os.getpid())
