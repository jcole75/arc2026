"""Coordinated page-cache warm-up for the checkpoint shards the server ranks read.

Every SGLang rank opens every shard in sorted order and copies every tensor.
A slow per-rank read of a cold shard therefore sits on the critical path four
times, and the pinned loader's drop-cache option evicts a shard while slower
ranks still need it. This warmer reads the shards in loader order with many
parallel sequential streams (network mounts serve ~70 MB/s per stream) and
keeps a bounded window ahead of the slowest rank, so the page cache never has
to evict a shard that a rank has not read yet. Shards every rank has finished
are released when memory is short. It never changes file contents and reads
only files that the server itself would read.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time


def loader_files(model_dir):
    """Shard order of SGLang's default loader: index-listed files, sorted by name."""
    model_dir = Path(model_dir)
    index = model_dir/'model.safetensors.index.json'
    if index.is_file():
        names = sorted(set(json.loads(index.read_text())['weight_map'].values()))
        files = [model_dir/n for n in names if (model_dir/n).is_file()]
    else:
        files = sorted(model_dir.glob('*.safetensors'))
    return [f.resolve() for f in files]


def is_host_table(path):
    return 'model-ple-' in Path(path).name


def retain(files, work, streams=16, reserve_bytes=16 << 30):
    """After a launch, re-read the device-weight shards so a crash reload finds them cached.

    The pinned PLE allocation evicts the earliest-read shards during loading;
    the host has room for the non-PLE shards (~76 GB) once loading finishes.
    """
    files = [Path(f) for f in files if not is_host_table(f)]
    total = sum(f.stat().st_size for f in files)
    # Page cache is reclaimable: the kernel drops it again if the solver needs
    # memory. Skip only when most of it could not be held at all.
    if meminfo().get('MemAvailable', 0) < 0.6 * total + reserve_bytes:
        return None
    warmer = Prefetcher([files], work, streams=streams, log_name='retain.json')
    warmer.start()
    return warmer


def meminfo():
    out = {}
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            key, value = line.split(':', 1)
            out[key] = int(value.split()[0])*1024
    except OSError:
        pass
    return out


def mapped_files(pids):
    """Real paths of safetensors files currently mapped by each process."""
    result = {}
    for pid in pids:
        names = set()
        try:
            with open(f'/proc/{pid}/maps') as handle:
                for line in handle:
                    if '.safetensors' in line:
                        names.add(line.rsplit(None, 1)[-1])
        except OSError:
            continue
        result[pid] = names
    return result


class Prefetcher(threading.Thread):
    def __init__(self, groups, work, streams=64, block=64 << 20, window_bytes=None,
                 reserve_bytes=16 << 30, rank_pids=None, log_name='prefetch.json', expected_ranks=4):
        """groups: lists of files in load order; later groups load after earlier ones."""
        super().__init__(daemon=True)
        self.files = [Path(f) for group in groups for f in group]
        self.sizes = [f.stat().st_size for f in self.files]
        self.offsets = [sum(self.sizes[:i]) for i in range(len(self.files))]
        self.total = sum(self.sizes)
        self.position = {str(f): i for i, f in enumerate(self.files)}
        self.work = Path(work)
        self.streams = streams
        self.block = block
        self.reserve = reserve_bytes
        self.window = window_bytes
        self.rank_pids = rank_pids or (lambda: [])
        self.log_name = log_name
        self.lock = threading.Lock()
        self.next_job = 0
        self.jobs = [(i, off, min(block, size-off)) for i, size in enumerate(self.sizes)
                     for off in range(0, size, block)]
        self.read_bytes = 0
        self.consumed_file = 0  # every rank has started this file index or a later one
        self.released = set()
        self.last_seen = {}
        self.expected_ranks = expected_ranks
        self.stop_event = threading.Event()
        self.started = None
        self.finished = None
        self.samples = []

    # Window: how far ahead of the slowest rank the warmer may read.
    def allowed_offset(self):
        if self.window is None:
            return float('inf')
        return self.offsets[min(self.consumed_file, len(self.files)-1)] + self.window

    def update_consumption(self):
        """Advance the window to the slowest rank's current shard.

        A rank is identified by mapping a shard at least once. Ranks keep
        their last observed position after they finish (they unmap); until
        every expected rank has been seen, the window stays at the start.
        """
        pids = list(self.rank_pids())
        if not pids:
            return
        for pid, names in mapped_files(pids).items():
            ours = [self.position[n] for n in names if n in self.position]
            if ours:
                self.last_seen[pid] = max(self.last_seen.get(pid, 0), min(ours))
        if len(self.last_seen) >= self.expected_ranks:
            self.consumed_file = max(self.consumed_file, min(self.last_seen.values()))
        self.release_behind()

    def release_behind(self):
        info = meminfo()
        short = info.get('MemAvailable', 0) < self.reserve + (self.window or 0)
        posix_fadvise = getattr(os, 'posix_fadvise', None)
        if not short or posix_fadvise is None:
            return
        for i in range(self.consumed_file):
            if i in self.released or not is_host_table(self.files[i]):
                # Device-weight shards stay cached for a fast crash reload;
                # only host-table (PLE) shards, which the ranks copy into
                # pinned memory, are dropped under memory pressure.
                continue
            try:
                fd = os.open(self.files[i], os.O_RDONLY)
                try:
                    posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
                self.released.add(i)
            except OSError:
                pass

    def worker(self):
        buffer = bytearray(16 << 20)
        view = memoryview(buffer)
        while not self.stop_event.is_set():
            with self.lock:
                if self.next_job >= len(self.jobs):
                    return
                index, offset, length = self.jobs[self.next_job]
                if self.offsets[index]+offset > self.allowed_offset():
                    job = None
                else:
                    job = self.jobs[self.next_job]
                    self.next_job += 1
            if job is None:
                time.sleep(0.25)
                continue
            got = 0
            try:
                with open(self.files[index], 'rb', buffering=0) as handle:
                    handle.seek(offset)
                    while got < length and not self.stop_event.is_set():
                        amount = handle.readinto(view[:min(len(buffer), length-got)])
                        if not amount:
                            break
                        got += amount
            except OSError:
                pass
            with self.lock:
                self.read_bytes += got

    def run(self):
        self.started = time.time()
        threads = [threading.Thread(target=self.worker, daemon=True) for _ in range(self.streams)]
        for thread in threads:
            thread.start()
        last = 0
        while any(t.is_alive() for t in threads):
            try:
                self.update_consumption()
            except Exception:
                pass
            if time.time()-last >= 10:
                last = time.time()
                info = meminfo()
                self.samples.append({'t': round(time.time()-self.started, 1), 'read_gb': round(self.read_bytes/1e9, 2),
                                     'consumed_file': self.consumed_file,
                                     'mem_available_gb': round(info.get('MemAvailable', 0)/1e9, 1),
                                     'cached_gb': round(info.get('Cached', 0)/1e9, 1)})
                self.save()
            time.sleep(0.5)
        self.finished = time.time()
        self.save()

    def save(self):
        report = {'files': len(self.files), 'total_gb': round(self.total/1e9, 2), 'read_gb': round(self.read_bytes/1e9, 2),
                  'streams': self.streams, 'window_gb': None if self.window is None else round(self.window/1e9, 1),
                  'seconds': None if self.finished is None else round(self.finished-self.started, 1),
                  'released_files': len(self.released), 'samples': self.samples[-200:]}
        try:
            (self.work/self.log_name).write_text(json.dumps(report, indent=1))
        except OSError:
            pass

    def stop(self):
        self.stop_event.set()


def default_window(expected_pinned_bytes, reserve=16 << 30):
    """Bytes of page cache the warm-up may fill ahead of the ranks."""
    info = meminfo()
    available = info.get('MemAvailable', 0)
    return max(8 << 30, available-expected_pinned_bytes-reserve)


def server_rank_pids(group):
    """PIDs of every process below this notebook's server launchers."""
    try:
        import psutil
    except ImportError:
        return []
    pids = []
    for proc, _, _ in list(group):
        try:
            pids += [c.pid for c in psutil.Process(proc.pid).children(recursive=True)]
        except Exception:
            pass
    return pids
