"""Parallel ranged download of a public Kaggle model version, file by file (replaces Astra's single gzip stream).

Kaggle serves /api/v1/models/<owner>/<model>/<framework>/<instance>/<version>/download/<path> with byte ranges, so
each file is split into chunks fetched by a thread pool and written in place. Sizes come from the pinned manifests.
"""
import concurrent.futures
import os
from pathlib import Path
import time
import urllib.request

BASE = "https://www.kaggle.com/api/v1/models/"
CHUNK = 256 << 20


def _range(url, path, start, end):
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=300) as r:
                if r.status != 206 and not (start == 0 and r.status == 200):
                    raise IOError(f"HTTP {r.status} for a ranged read")
                fd = os.open(path, os.O_WRONLY)
                try:
                    pos = start
                    while data := r.read(8 << 20):
                        os.pwrite(fd, data, pos)
                        pos += len(data)
                finally:
                    os.close(fd)
                if pos != end + 1:
                    raise IOError(f"short read {pos - start} of {end - start + 1}")
                return end - start + 1
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


def _resolve(url):
    """Kaggle redirects each file to a signed Cloud Storage URL; resolve once, then range-read storage directly."""
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.geturl()
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


def fetch_model(model_id, files, dest, workers=48):
    """model_id like dfranzen/<model>/transformers/default/1; files = [{'name', 'size'}, ...]."""
    dest = Path(dest)
    jobs = []
    for item in files:
        path = dest / item["name"]
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            fh.truncate(item["size"])
        url = _resolve(BASE + model_id + "/download/" + item["name"])
        for start in range(0, max(item["size"], 1), CHUNK):
            jobs.append((url, path, start, min(start + CHUNK, item["size"]) - 1))
    t0 = time.time()
    done = 0
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for n in pool.map(lambda j: _range(*j) if j[3] >= j[2] else 0, jobs):
            done += n
    for item in files:
        if (dest / item["name"]).stat().st_size != item["size"]:
            raise ValueError("size mismatch: " + item["name"])
    gb = done / 1e9
    print(f"fast_fetch {model_id}: {gb:.1f} GB in {time.time() - t0:.0f} s ({gb / max(1, time.time() - t0) * 1000:.0f} MB/s)",
          flush=True)
    return dest
