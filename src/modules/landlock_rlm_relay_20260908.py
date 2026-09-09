"""Raw loopback bridge for an opt-in Landlock RLM runtime.

Landlock restricts filesystem access and TCP destination ports, but it does
not provide a mount or network namespace.  The existing
``LocalModelRelay`` already owns the model routing, helper budget/deadline,
sampling seed, context compaction, and optional image injection.  This module
adds only a loopback TCP listener that bridges an allowed Landlock connection
to that relay's host-owned Unix socket.  It deliberately does not parse or
rewrite HTTP, so streaming responses retain their original timing and all
existing policy remains in ``LocalModelRelay``.

The future runner contract is:

1. Start ``LocalModelRelay`` with the normal host-owned policy and keep its
   Unix socket outside the child workspace.
2. Enter ``LandlockRLMRelayBridge(relay.socket_path)``.
3. Give the child ``bridge.relay_url`` as both the OpenAI base URL and RLM
   helper base URL, and allow only ``bridge.port`` in Landlock.

This module does not create a sandbox, expose labels, weaken the isolated
guard, or decide which prompt the child sees.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
import select
import socket
import threading


class LandlockRLMRelayBridge:
    """Bridge loopback TCP streams to an existing ``LocalModelRelay`` socket."""

    def __init__(
        self,
        model_socket_path: Path,
        *,
        bind_host: str = "127.0.0.1",
        bind_port: int = 0,
        buffer_bytes: int = 1024 * 1024,
    ) -> None:
        path = Path(model_socket_path)
        if not path.is_absolute():
            raise ValueError("model_socket_path must be absolute")
        if bind_host not in {"127.0.0.1", "localhost"}:
            raise ValueError("bridge must bind to loopback")
        if bind_port < 0 or bind_port > 65535:
            raise ValueError("bind_port must be between 0 and 65535")
        if buffer_bytes <= 0:
            raise ValueError("buffer_bytes must be positive")
        self.model_socket_path = path
        self.bind_host = bind_host
        self.bind_port = int(bind_port)
        self.buffer_bytes = int(buffer_bytes)
        self._listener: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._active_lock = threading.Lock()
        self._active: set[socket.socket] = set()

    @property
    def port(self) -> int:
        if self._listener is None:
            raise RuntimeError("bridge is not running")
        return int(self._listener.getsockname()[1])

    @property
    def relay_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _track(self, connection: socket.socket) -> None:
        with self._active_lock:
            self._active.add(connection)

    def _untrack(self, connection: socket.socket) -> None:
        with self._active_lock:
            self._active.discard(connection)
        with contextlib.suppress(OSError):
            connection.close()

    def _bridge_pair(self, client: socket.socket) -> None:
        upstream: socket.socket | None = None
        self._track(client)
        try:
            upstream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self._track(upstream)
            upstream.connect(str(self.model_socket_path))
            sockets = (client, upstream)
            while not self._stop.is_set():
                readable, _, _ = select.select(sockets, [], [])
                for source in readable:
                    data = source.recv(self.buffer_bytes)
                    if not data:
                        return
                    destination = upstream if source is client else client
                    destination.sendall(data)
        except (OSError, ValueError):
            # The child sees a closed model connection.  Do not write request
            # bytes or filesystem paths into a shared log.
            return
        finally:
            if upstream is not None:
                self._untrack(upstream)
            self._untrack(client)

    def _accept_loop(self) -> None:
        listener = self._listener
        assert listener is not None
        while not self._stop.is_set():
            try:
                client, _ = listener.accept()
            except OSError:
                return
            thread = threading.Thread(target=self._bridge_pair, args=(client,), daemon=True)
            thread.start()

    def __enter__(self) -> LandlockRLMRelayBridge:
        if self._listener is not None:
            raise RuntimeError("bridge cannot be entered twice")
        if not self.model_socket_path.exists():
            raise FileNotFoundError(f"LocalModelRelay socket is missing: {self.model_socket_path}")
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((self.bind_host, self.bind_port))
        listener.listen(128)
        self._listener = listener
        self._accept_thread = threading.Thread(target=self._accept_loop, name="landlock-rlm-bridge", daemon=True)
        self._accept_thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        listener, accept_thread = self._listener, self._accept_thread
        self._listener = None
        self._accept_thread = None
        if listener is not None:
            with contextlib.suppress(OSError):
                listener.close()
        with self._active_lock:
            active = tuple(self._active)
        for connection in active:
            with contextlib.suppress(OSError):
                connection.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                connection.close()
        if accept_thread is not None:
            accept_thread.join(timeout=5.0)


__all__ = ["LandlockRLMRelayBridge"]
