"""Byte-range read engine for the fnx_overlay loader (no torch / vLLM imports, so it is testable anywhere).

A *fill* is one destination buffer plus the byte ranges that fill it; a tensor list says how to carve the buffer.
Many worker threads pull read jobs (<= JOB bytes each, one open + sequential 16 MB readinto per job) from a
priority queue: gcsfuse gives ~70 MB/s per stream and scales with streams, so throughput comes from parallel
sequential streams, never from the page cache (gcsfuse may drop it on re-open).
"""
from __future__ import annotations

import heapq
import itertools
import os
import threading
import time
from dataclasses import dataclass, field

READ = 16 << 20  # one readinto
JOB = 64 << 20  # one sequential stream
RUN = 64 << 20  # adjacent small tensors share one fill up to this size
GAP = int(os.environ.get("ARC2_FNX_LOAD_GAP_MB", "16")) << 20  # ...when the bytes between them are at most this
# (read and discarded): kept experts sit between pruned ones and other ranks' experts, and on gcsfuse every new
# read range is a new latency-bound request, so reading ~2.5 MB holes is far cheaper than ~2,000 small reads


@dataclass
class Item:
    """One tensor: where its bytes are (pieces of (path, offset, length)) and what it is."""

    name: str
    dtype: str
    shape: list
    pieces: list  # [(path, offset, length)]

    @property
    def nbytes(self) -> int:
        return sum(p[2] for p in self.pieces)


@dataclass
class Fill:
    """A buffer to fill from (path, file_offset, length, buffer_offset) reads, then carve into tensors."""

    size: int
    reads: list
    tensors: list  # [(Item, buffer_offset)]
    prio: int = 0
    buf: object = None  # writable memoryview, set by the allocator (or a fixed destination)
    drop_cache: bool = False  # posix_fadvise(DONTNEED) the source range once read (the bytes now live elsewhere)
    owned: bool = False  # buf came from stream()'s allocator: dropped once the consumer has moved past this fill
    left: int = 0
    done: threading.Event = field(default_factory=threading.Event)


def plan_fills(items: list[Item], run=RUN, gap=GAP) -> list[Fill]:
    """Group tensors into fills: adjacent single-piece tensors of one file share a fill (gaps <= gap are read and
    discarded) up to `run` bytes; multi-piece tensors (row selections) and big tensors get their own fill."""
    fills = []
    single = sorted((it for it in items if len(it.pieces) == 1), key=lambda it: (it.pieces[0][0], it.pieces[0][1]))
    cur = None  # [path, start, end, [(item, offset_in_file)]]

    def close():
        if cur:
            path, start, end, members = cur
            fills.append(Fill(end - start, [(path, start, end - start, 0)], [(it, off - start) for it, off in members]))

    for it in single:
        path, off, n = it.pieces[0]
        if cur and cur[0] == path and off >= cur[2] and off - cur[2] <= gap and off + n - cur[1] <= run:
            cur[2] = off + n
            cur[3].append((it, off))
            continue
        close()
        cur = [path, off, off + n, [(it, off)]]
    close()
    for it in items:
        if len(it.pieces) != 1:
            reads, pos = [], 0
            for path, off, n in it.pieces:
                reads.append((path, off, n, pos))
                pos += n
            fills.append(Fill(pos, reads, [(it, 0)]))
    return fills


def split_jobs(fill: Fill, job=JOB):
    """Cut a fill's reads into <= job-byte sequential reads: (path, file_offset, length, buffer_offset)."""
    for path, off, n, boff in fill.reads:
        pos = 0
        while pos < n:
            k = min(job, n - pos)
            yield path, off + pos, k, boff + pos
            pos += k


class Reader:
    """Worker pool over a priority queue of read jobs (lower prio first, then submission order)."""

    def __init__(self, threads: int):
        self._heap, self._seq = [], itertools.count()
        self._cv = threading.Condition()
        self._closed = False
        self.errors = []
        self.bytes = 0
        self.first_byte_t = None
        self._threads = [threading.Thread(target=self._work, daemon=True, name=f"fnx-read-{i}") for i in range(threads)]
        for t in self._threads:
            t.start()

    def submit(self, fill: Fill, job=JOB):
        jobs = list(split_jobs(fill, job))
        with self._cv:
            fill.left = len(jobs)
            if not jobs:
                fill.done.set()
            for j in jobs:
                heapq.heappush(self._heap, (fill.prio, next(self._seq), j, fill))
            self._cv.notify_all()

    def _work(self):
        while True:
            with self._cv:
                while not self._heap and not self._closed:
                    self._cv.wait()
                if not self._heap:
                    return
                _, _, (path, off, n, boff), fill = heapq.heappop(self._heap)
            try:
                got = read_into(path, off, fill.buf[boff:boff + n])
                if got != n:
                    raise IOError(f"short read {path} @{off}: {got} of {n} bytes")
                if fill.drop_cache:
                    drop_cache(path, off, n)
            except BaseException as exc:  # noqa: BLE001 - surfaced by the consumer
                self.errors.append(f"{path} @{off}: {exc!r}")
                got = 0
            with self._cv:
                self.bytes += got
                if self.first_byte_t is None and got:
                    self.first_byte_t = time.time()
                fill.left -= 1
                if fill.left == 0:
                    fill.done.set()
                    self._cv.notify_all()

    def wait_any(self, fills, timeout=None):
        """Block until one of `fills` is done (or an error); returns the done ones."""
        with self._cv:
            end = None if timeout is None else time.time() + timeout
            while True:
                ready = [f for f in fills if f.done.is_set()]
                if ready or self.errors:
                    return ready
                rest = None if end is None else end - time.time()
                if rest is not None and rest <= 0:
                    return []
                self._cv.wait(rest if rest is not None else 1.0)

    def close(self):
        with self._cv:
            self._closed = True
            self._cv.notify_all()


def drop_cache(path: str, off: int, n: int) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, off, n, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except (OSError, AttributeError):
        pass


def read_into(path: str, off: int, mv: memoryview, tries: int = 4) -> int:
    """Fill mv from path at off; a failed read (gcsfuse can return a transient EIO) resumes where it stopped."""
    got, n = 0, len(mv)
    for attempt in range(tries):
        try:
            with open(path, "rb", buffering=0) as fh:
                fh.seek(off + got)
                while got < n:
                    k = fh.readinto(mv[got:got + min(READ, n - got)])
                    if not k:
                        return got
                    got += k
            return got
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(0.5 * (attempt + 1))
    return got


def stream(reader: Reader, fills: list[Fill], alloc, inflight_bytes: int):
    """Submit fills in order while at most `inflight_bytes` are buffered; yield each fill as it completes.
    `alloc(size)` returns a writable memoryview (or the fill already has its destination in .buf)."""
    pending = list(fills)
    active, held = [], 0
    while pending or active:
        while pending and (not active or held + pending[0].size <= inflight_bytes):
            f = pending.pop(0)
            if f.buf is None:
                f.buf = alloc(f.size)
                f.owned = True
            reader.submit(f)
            active.append(f)
            held += f.size
        done = reader.wait_any(active)
        if reader.errors:
            raise IOError("fnx_overlay read failed: " + "; ".join(reader.errors[:3]))
        for f in done:
            active.remove(f)
            held -= f.size
            yield f
            if f.owned:
                # the consumer has carved this fill into tensors and asked for the next one: drop the buffer, or the
                # caller's fill list keeps every byte read alive until the load ends (22-Oct v3/v4: ~23-67 GB per
                # rank on top of the pinned PLE, past Kaggle's 185.8 GB container limit)
                f.buf = None


def env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default
