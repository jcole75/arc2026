"""arc2-jobs box agent: moves files between the box and the jobs bucket. Python standard library only (it runs with
the image's /usr/bin/python3 before anything is installed). The box's account can read only its user's uploads and
write only its user's job folders, so every call names an exact object; nothing here lists the bucket.

  agent.py get OBJECT FILE              agent.py put FILE OBJECT
  agent.py spec SPEC KEY                print one field of spec.json (booleans as true/false)
  agent.py envfile SPEC OUT             the job's env as a docker --env-file
  agent.py inputs SPEC ROOT             each upload file -> ROOT/<mount>/<path>, parts joined, sha256 checked
  agent.py restore SPEC DIR             the previous attempt's outputs -> DIR
  agent.py sync DIR ATTEMPT_ROOT        new or changed files -> ATTEMPT_ROOT/working/..., plus manifest.json
  agent.py progress DIR OUT             file count and GPU use, for the job page
  agent.py done ATTEMPT_ROOT WHY OK [EXIT_CODE] [RUN_ID]
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PART = 24 * 2**20
CHUNK = 64 * 2**20                     # resumable upload chunk, a multiple of 256 KiB
SIMPLE_MAX = 16 * 2**20
STATE = Path(os.environ.get("ARC2_SYNC_STATE", "/opt/arc2/sync-state.json"))
MD = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"
GCS = "https://storage.googleapis.com"


class Gcs:
    """The few GCS JSON-API calls the box needs, with the box account's token from the metadata server."""

    def __init__(self, bucket):
        self.bucket = bucket
        self._tok, self._exp = None, 0.0
        self._lock = threading.Lock()

    def token(self):
        with self._lock:
            if time.time() > self._exp - 120:
                req = urllib.request.Request(MD, headers={"Metadata-Flavor": "Google"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    d = json.load(r)
                self._tok, self._exp = d["access_token"], time.time() + d.get("expires_in", 600)
            return self._tok

    def call(self, method, url, data=None, headers=None, ok=(200, 201), tries=6):
        for i in range(tries):
            req = urllib.request.Request(url, data=data, method=method,
                                         headers={"Authorization": f"Bearer {self.token()}", **(headers or {})})
            try:
                return urllib.request.urlopen(req, timeout=300)
            except urllib.error.HTTPError as exc:
                if exc.code in ok:
                    return exc
                if exc.code == 404 or (400 <= exc.code < 500 and exc.code not in (408, 429)) or i == tries - 1:
                    raise
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if i == tries - 1:
                    raise
            time.sleep(min(60, 2 ** i))

    def obj_url(self, name):
        return f"{GCS}/storage/v1/b/{self.bucket}/o/{urllib.parse.quote(name, safe='')}"

    def download(self, name, dest, offset=None):
        """The object into dest (a path), or at `offset` of an open-for-write file descriptor."""
        r = self.call("GET", self.obj_url(name) + "?alt=media")
        if offset is None:
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as fh:
                while block := r.read(8 * 2**20):
                    fh.write(block)
        else:
            pos = offset
            while block := r.read(8 * 2**20):
                os.pwrite(dest, block, pos)
                pos += len(block)

    def put_bytes(self, name, data):
        url = f"{GCS}/upload/storage/v1/b/{self.bucket}/o?uploadType=media&name={urllib.parse.quote(name, safe='')}"
        self.call("POST", url, data=data, headers={"Content-Type": "application/octet-stream"})

    def upload(self, src, name):
        size = os.path.getsize(src)
        if size <= SIMPLE_MAX:
            self.put_bytes(name, Path(src).read_bytes())
            return
        url = f"{GCS}/upload/storage/v1/b/{self.bucket}/o?uploadType=resumable&name={urllib.parse.quote(name, safe='')}"
        r = self.call("POST", url, data=b"", headers={"X-Upload-Content-Type": "application/octet-stream",
                                                      "X-Upload-Content-Length": str(size)})
        session = r.headers["Location"]
        with open(src, "rb") as fh:
            pos = 0
            while pos < size:
                fh.seek(pos)
                block = fh.read(CHUNK)
                end = pos + len(block) - 1
                r = self.call("PUT", session, data=block, ok=(200, 201, 308),
                              headers={"Content-Range": f"bytes {pos}-{end}/{size}"})
                pos = end + 1
                if r.status == 308 and r.headers.get("Range"):
                    pos = int(r.headers["Range"].rsplit("-", 1)[1]) + 1


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(8 * 2**20):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def cmd_spec(spec, key):
    v = load(spec).get(key)
    print("" if v is None else (str(v).lower() if isinstance(v, bool) else v))


def cmd_envfile(spec, out):
    env = load(spec).get("env") or {}
    Path(out).write_text("".join(f"{k}={str(v).replace(chr(10), ' ').replace(chr(13), ' ')}\n" for k, v in env.items()))


def cmd_inputs(g, spec, root):
    """Every part of every file downloads in parallel straight to its offset; then each file's sha256 is checked."""
    items = load(spec).get("inputs") or []
    fds, work = {}, []
    for it in items:
        dst = Path(root) / it["dst"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0), 0o644)
        os.ftruncate(fd, it["bytes"])
        fds[it["dst"]] = fd
        work += [(it["dst"], p, i * PART) for i, p in enumerate(it["parts"])]
    try:
        with ThreadPoolExecutor(16) as pool:
            list(pool.map(lambda w: g.download(w[1], fds[w[0]], offset=w[2]), work))
    finally:
        for fd in fds.values():
            os.close(fd)
    bad = [it["dst"] for it in items if sha256(Path(root) / it["dst"]) != it["sha256"]]
    if bad:
        raise SystemExit(f"sha256 mismatch: {bad[:5]}")
    for it in items:
        os.chmod(Path(root) / it["dst"], 0o444)
    print(f"inputs: {len(items)} files, {sum(it['bytes'] for it in items) / 1e9:.2f} GB")


def cmd_restore(g, spec, d):
    items = load(spec).get("restore") or []
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda it: g.download(it["src"], Path(d) / it["rel"]), items))
    print(f"restored: {len(items)} files")


def walk(d):
    for dirpath, _, names in os.walk(d):
        for n in names:
            p = Path(dirpath) / n
            if p.is_file() and not p.is_symlink():
                yield p


def cmd_sync(g, d, attempt_root):
    """Uploads files that are new or changed since the last sync (by size and mtime), then the manifest
    (path -> bytes, sha256) the API uses to let downloads check every file."""
    state = load(STATE) if STATE.is_file() else {}
    todo, present = [], {}
    for p in walk(d):
        rel = p.relative_to(d).as_posix()
        st = p.stat()
        sig = [st.st_size, st.st_mtime_ns]
        present[rel] = sig
        if state.get(rel, {}).get("sig") != sig:
            todo.append((p, rel, sig))

    def one(item):
        p, rel, sig = item
        digest = sha256(p)
        g.upload(p, f"{attempt_root}/working/{rel}")
        return rel, {"sig": sig, "sha256": digest}

    with ThreadPoolExecutor(8) as pool:
        for rel, rec in pool.map(one, todo):
            state[rel] = rec
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state))
    man = {"files": {rel: {"bytes": state[rel]["sig"][0], "sha256": state[rel]["sha256"]}
                     for rel in present if rel in state},
           "at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    g.put_bytes(f"{attempt_root}/manifest.json", json.dumps(man).encode())
    print(f"sync: {len(todo)} uploaded, {len(present)} present")


def cmd_progress(d, out):
    files = list(walk(d))
    gpu = []
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30).stdout
        gpu = [[int(x) for x in line.split(",")] for line in q.strip().splitlines() if line.strip()]
    except Exception:  # noqa: BLE001
        pass
    Path(out).write_text(json.dumps({"files": len(files), "bytes": sum(p.stat().st_size for p in files),
                                     "gpu_util_mem_mib": gpu,
                                     "at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}))


def cmd_done(g, attempt_root, why, ok, exit_code="", run_id=""):
    rec = {"ok": ok == "true", "why": why, "exit_code": int(exit_code) if exit_code.lstrip("-").isdigit() else None,
           "at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "run_id": run_id}
    for i in range(5):
        try:
            g.put_bytes(f"{attempt_root}/DONE.json", json.dumps(rec).encode())
            return
        except Exception:  # noqa: BLE001
            time.sleep(10 * (i + 1))
    raise SystemExit("could not write DONE.json")


def main(argv, g=None):
    cmd, args = argv[0], argv[1:]
    if cmd == "spec":
        return cmd_spec(*args)
    if cmd == "envfile":
        return cmd_envfile(*args)
    if cmd == "progress":
        return cmd_progress(*args)
    g = g or Gcs(os.environ["ARC2_BUCKET"])
    if cmd == "get":
        return g.download(args[0], args[1])
    if cmd == "put":
        return g.upload(args[0], args[1])
    if cmd == "inputs":
        return cmd_inputs(g, *args)
    if cmd == "restore":
        return cmd_restore(g, *args)
    if cmd == "sync":
        return cmd_sync(g, *args)
    if cmd == "done":
        return cmd_done(g, *args)
    raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main(sys.argv[1:])
