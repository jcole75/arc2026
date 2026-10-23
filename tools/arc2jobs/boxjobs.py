"""Client for arc2-jobs, the ARC-2 team's box-job API: send a folder and run its notebook / .py / .sh on one GPU box
in Kaggle's GPU image: 4x L4 (the Kaggle setup, default) or, with --machine, 1x / 4x RTX PRO 6000 96 GB
(rtx6000x1 / rtx6000x4; Blackwell SM120, so install a CUDA 12.8+ torch if the image's is older). Needs only `requests`.

Key: $ARC2JOBS_KEY, or the file ~/.arc2jobs/key (one line). URL: $ARC2JOBS_URL or --url.

Your folder is at /kaggle/input/job/ (read-only); write outputs to /kaggle/working, they come back; stdout is
/kaggle/working/run.log.
  python boxjobs.py me
  python boxjobs.py submit-box --client-key exp042 --dir ./exp042/ --entry train.py --hours 6 [--network]
         [--env LR=3e-5 --env SEED=1] [--no-resume] [--mount model=<upload id>] [--machine rtx6000x1]
         [--prefer-us] [--on-demand]
  python boxjobs.py upload-dir ./weights/            upload once, then: submit-box ... --mount model=<upload id>
  python boxjobs.py list [--prefix exp04]
  python boxjobs.py status exp042                    (a job id or your client_key)
  python boxjobs.py logs exp042                      the end of run.log (refreshed every 5 minutes while it runs)
  python boxjobs.py wait exp042
  python boxjobs.py download exp042 ./out/           /kaggle/working of the finished run (--partial: earlier attempts)
  python boxjobs.py cancel exp042

Boxes are Spot unless --on-demand: an on-demand box is never preempted but costs more (about 1.7x Spot for l4x4, 4x
for the RTX boxes; `me` lists prices), and only one runs at a time for the whole team; another on-demand job waits in
the queue until it ends (`status` says so). --prefer-us places the box in a US zone whenever one has capacity, at launch and after each
restart; Canada, then Europe/Asia, only once every US zone has said no. Without it, US zones are still tried first on
the first launch, but a restart can land in Canada before the remaining US zones.

The same client_key always means the same job: submitting it again returns the existing job (no second run, no second
upload). Use a new client_key for each experiment, including a rerun after a fix. Downloads are resumable and checked
against each file's sha256.

In Python:  from boxjobs import Client; c = Client(); j = c.submit_box("exp1", "./exp1", "run.py", hours=2); c.wait(j)
"""
import argparse
import gzip
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import requests

PART = 24 * 2**20
CHUNK = 16 * 2**20


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(8 * 2**20), b""):
            h.update(block)
    return h.hexdigest()


class ApiError(RuntimeError):
    pass


class Client:
    def __init__(self, url=None, key=None):
        self.url = (url or os.environ.get("ARC2JOBS_URL") or "").rstrip("/")
        if not self.url:
            raise SystemExit("set ARC2JOBS_URL (or --url)")
        key = key or os.environ.get("ARC2JOBS_KEY")
        if not key:
            f = Path.home() / ".arc2jobs" / "key"
            key = f.read_text().strip() if f.is_file() else None
        if not key:
            raise SystemExit("no API key: put it in ~/.arc2jobs/key or $ARC2JOBS_KEY")
        self.s = requests.Session()
        self.s.headers["Authorization"] = f"Bearer {key}"
        self.s.headers["User-Agent"] = "arc2jobs-client/1"

    def _call(self, method, path, retries=5, **kw):
        for i in range(retries):
            try:
                r = self.s.request(method, self.url + path, timeout=kw.pop("timeout", 300), **kw)
            except requests.RequestException as exc:
                if i == retries - 1:
                    raise
                time.sleep(2 ** i)
                continue
            if r.status_code in (429, 500, 502, 503, 504) and i < retries - 1:
                time.sleep(2 ** i)
                continue
            if r.status_code >= 400:
                try:
                    msg = r.json().get("error", r.text)
                except ValueError:
                    msg = r.text
                raise ApiError(f"{method} {path}: HTTP {r.status_code}: {msg}")
            return r
        raise ApiError(f"{method} {path}: gave up")

    def get(self, path, **kw):
        return self._call("GET", path, **kw).json()

    # -------------------------------------------------------------- uploads and jobs
    def upload_dir(self, folder, workers=8):
        """A box upload: every file under `folder` (relative paths kept), big files in 24 MiB parts, each part's
        sha256 checked against what the server got; the VM checks each whole file's sha256 before the run."""
        from concurrent.futures import ThreadPoolExecutor
        root = Path(folder)
        files = sorted(p for p in root.rglob("*") if p.is_file())
        if not files:
            raise SystemExit(f"{root}: no files")
        uid = self._call("POST", "/v1/uploads", json={"kind": "box"}).json()["upload_id"]
        jobs, meta = [], {}
        for p in files:
            rel = p.relative_to(root).as_posix()
            size = p.stat().st_size
            n = max(1, -(-size // PART))
            meta[rel] = {"parts": n, "bytes": size, "sha256": _sha(p), "single": n == 1}
            jobs += [(p, rel, i, n == 1) for i in range(n)]

        def send(item):
            p, rel, i, single = item
            with open(p, "rb") as fh:
                fh.seek(i * PART)
                data = fh.read(PART)
            r = self._call("PUT", f"/v1/uploads/{uid}/files/{rel}", params={"part": i, **({"single": 1} if single else {})},
                           data=data).json()
            if r["sha256"] != hashlib.sha256(data).hexdigest():
                raise ApiError(f"{rel} part {i}: the server got different bytes; run again")
        done = 0
        with ThreadPoolExecutor(workers) as pool:
            for _ in pool.map(send, jobs):
                done += 1
                if done % 50 == 0 or done == len(jobs):
                    print(f"  uploaded {done}/{len(jobs)} parts", flush=True)
        return self._call("POST", f"/v1/uploads/{uid}/finish", json={"files": meta}, timeout=900).json()

    def submit_box(self, client_key, folder, entry, hours=12, network=False, resume=True, env=None, note="",
                   mounts=None, machine="l4x4", prefer_us=False, on_demand=False):
        """mounts: {name: upload id} of earlier upload_dir() uploads, each at /kaggle/input/<name>/ (e.g. a model
        uploaded once and used by many experiments). machine: a profile from `me` (l4x4, rtx6000x1, rtx6000x4).
        prefer_us: US zones before any other, at launch and after each restart. on_demand: a box Spot can't take
        back, at the on-demand price, one at a time for the whole team (a second one waits in the queue)."""
        known = self.find(client_key)
        if known:   # a known key is the same job: no second upload, no second run
            return known
        asked = [name for name, on in (("prefer_us", prefer_us), ("on_demand", on_demand)) if on]
        missing = set(asked) - set(self.get("/v1/me").get("options", [])) if asked else set()
        if missing:   # an older service would ignore them and run a plain Spot job
            raise ApiError(f"this arc2-jobs service does not know {sorted(missing)} yet; ask Son to deploy it")
        up = self.upload_dir(folder)
        body = {"kind": "box", "client_key": client_key, "upload_id": up["id"], "entry": entry, "hours": hours,
                "network": network, "resume": resume, "env": env or {}, "note": note, "machine": machine,
                "prefer_us": bool(prefer_us), "on_demand": bool(on_demand)}
        if mounts:
            body["mounts"] = dict(mounts)
        return self._call("POST", "/v1/jobs", json=body).json()["job"]["id"]

    def logs(self, key_or_id, tail_bytes=20000):
        """The end of the newest attempt's run.log (synced from the box every 5 minutes)."""
        jid = self.find(key_or_id)
        logs = [f for f in self.get(f"/v1/jobs/{jid}/files")["files"] if f["path"].endswith("/working/run.log")]
        if not logs:
            return ""
        f = max(logs, key=lambda x: int(x["path"].split("/")[1][1:]))
        start = max(0, (f.get("bytes") or 0) - tail_bytes)
        r = self._call("GET", f"/v1/jobs/{jid}/files/{f['path']}", headers={"Range": f"bytes={start}-"})
        return r.content.decode("utf-8", "replace")

    def find(self, key_or_id):
        """A job id for a job id or one of your client_keys (None if neither)."""
        if len(key_or_id) == 16 and all(c in "0123456789abcdef" for c in key_or_id):
            return key_or_id
        for row in self.get("/v1/jobs", params={"prefix": key_or_id}).get("jobs", []):
            if row["client_key"] == key_or_id:
                return row["id"]
        return None

    def job(self, key_or_id):
        jid = self.find(key_or_id)
        if not jid:
            raise ApiError(f"no job {key_or_id!r}")
        return self.get(f"/v1/jobs/{jid}")

    def wait(self, key_or_id, every=60, quiet=False):
        while True:
            v = self.job(key_or_id)
            st = v["state"]
            if not quiet:
                print(time.strftime("%H:%M:%S"), summary(v), flush=True)
            if st["status"] in ("done", "failed", "cancelled"):
                return v
            time.sleep(every)

    def download(self, key_or_id, out_dir, partial=False, gunzip=False):
        """The run's /kaggle/working into out_dir/, plus each attempt's logs under out_dir/s0/attempts/.
        partial=True also fetches what earlier (preempted) attempts had synced."""
        jid = self.find(key_or_id)
        listing = self.get(f"/v1/jobs/{jid}/files")
        out = Path(out_dir)
        got = []
        for f in listing["files"]:
            kind = f["kind"]
            if kind not in ("result", "log") and not (partial and kind == "partial"):
                continue
            shard, attempt, rest = f["path"].split("/", 2)
            if kind == "result" and rest.startswith("working/"):     # a box job's /kaggle/working
                dst = out / rest[len("working/"):]
            elif kind == "result":
                dst = out / shard / rest.split("results/", 1)[1]
            else:
                dst = out / shard / f"attempts/{attempt}" / rest
            self._fetch(jid, f["path"], dst, f.get("bytes"), f.get("sha256"))
            if gunzip and kind == "result" and dst.suffix == ".gz" and f.get("raw_path"):
                raw = out / shard / f["raw_path"]
                if not (raw.is_file() and _sha(raw) == f.get("raw_sha256")):
                    raw.parent.mkdir(parents=True, exist_ok=True)
                    with gzip.open(dst, "rb") as fi, open(raw, "wb") as fo:
                        shutil.copyfileobj(fi, fo, 8 * 2**20)
                    if f.get("raw_sha256") and _sha(raw) != f["raw_sha256"]:
                        raise ApiError(f"{raw}: sha256 mismatch after gunzip")
            got.append(dst)
        return got

    def _fetch(self, jid, path, dst, size=None, sha=None):
        dst = Path(dst)
        if dst.is_file() and sha and _sha(dst) == sha:
            return dst
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".part")
        pos = tmp.stat().st_size if tmp.is_file() else 0
        with open(tmp, "ab") as fh:
            while size is None or pos < size:
                r = self._call("GET", f"/v1/jobs/{jid}/files/{path}", headers={"Range": f"bytes={pos}-{pos + CHUNK - 1}"})
                if r.status_code == 200:   # small file sent whole
                    fh.seek(0)
                    fh.truncate()
                    fh.write(r.content)
                    pos = len(r.content)
                    break
                total = int(r.headers["Content-Range"].rsplit("/", 1)[1])
                size = total if size is None else size
                fh.write(r.content)
                pos += len(r.content)
                if not r.content:
                    break
        if sha and _sha(tmp) != sha:
            tmp.unlink()
            raise ApiError(f"{path}: sha256 mismatch; deleted the partial file, run download again")
        os.replace(tmp, dst)
        return dst

    def cancel(self, key_or_id):
        return self._call("DELETE", f"/v1/jobs/{self.find(key_or_id)}").json()


def summary(v):
    j, st = v["job"], v["state"]
    parts = []
    for sh in st["shards"]:
        a = (sh["attempts"] or [{}])[-1]
        p = a.get("progress") or {}
        bit = f"s{sh['k']}:{sh['status']}"
        if sh["status"] == "running":
            bit += f"(a{a.get('n')} {a.get('zone')} outputs {p.get('files', '-')} files, gpu {p.get('gpu_util_mem_mib', '-')})"
        if a.get("outcome") and sh["status"] in ("done", "failed"):
            bit += f" [{a['outcome']}]"
        if sh["status"] == "pending" and sh.get("waiting"):
            bit += f" (waiting: {sh['waiting']})"
        if sh["preemptions"]:
            bit += f" pre={sh['preemptions']}"
        parts.append(bit)
    mode = " on-demand" if j.get("on_demand") else ""
    return f"{j['client_key']} [{j['id']}] {st['status']}{mode} ${st.get('cost_usd', 0):.2f} | " + " ".join(parts)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("me")
    p = sub.add_parser("submit-box", help="run your own notebook / .py / .sh on a GPU box (4x L4 unless --machine)")
    p.add_argument("--client-key", required=True)
    p.add_argument("--dir", required=True, help="folder to upload; it appears at /kaggle/input/job/")
    p.add_argument("--entry", required=True, help="the .ipynb, .py or .sh inside --dir to run")
    p.add_argument("--hours", type=float, default=12, help="wall-clock limit (max 24); outputs are kept")
    p.add_argument("--network", action="store_true", help="allow internet from the run (pip, downloads)")
    p.add_argument("--no-resume", action="store_true", help="after a preemption, start with an empty /kaggle/working")
    p.add_argument("--env", action="append", default=[], help="NAME=value for the run (repeatable)")
    p.add_argument("--mount", action="append", default=[],
                   help="NAME=UPLOAD_ID: an earlier upload-dir at /kaggle/input/NAME/ (repeatable)")
    p.add_argument("--note", default="")
    p.add_argument("--machine", default="l4x4",
                   help="box type: l4x4 (4x L4, the Kaggle setup), rtx6000x1 or rtx6000x4 (RTX PRO 6000 96 GB); `me` lists them")
    p.add_argument("--prefer-us", action="store_true",
                   help="US zones before Canada/Europe/Asia, at launch and after every restart")
    p.add_argument("--on-demand", action="store_true",
                   help="an on-demand box instead of Spot: never preempted, costs more (`me`), one at a time for the team")
    p = sub.add_parser("upload-dir", help="upload a folder once (e.g. model weights); prints its upload id")
    p.add_argument("dir")
    p = sub.add_parser("list")
    p.add_argument("--prefix", default="")
    for name in ("status", "wait", "cancel", "files", "logs"):
        sub.add_parser(name).add_argument("job")
    p = sub.add_parser("download")
    p.add_argument("job")
    p.add_argument("out")
    p.add_argument("--partial", action="store_true")
    p.add_argument("--gunzip", action="store_true")
    a = ap.parse_args(argv)
    c = Client(a.url)
    if a.cmd == "me":
        print(json.dumps(c.get("/v1/me"), indent=1))
    elif a.cmd == "submit-box":
        env = dict(x.split("=", 1) for x in a.env)
        mounts = dict(x.split("=", 1) for x in a.mount)
        jid = c.submit_box(a.client_key, a.dir, a.entry, hours=a.hours, network=a.network, resume=not a.no_resume,
                           env=env, note=a.note, mounts=mounts, machine=a.machine, prefer_us=a.prefer_us,
                           on_demand=a.on_demand)
        print(summary(c.job(jid)))
    elif a.cmd == "upload-dir":
        up = c.upload_dir(a.dir)
        print(f"upload id {up['id']}: {up['summary']['files']} files, {up['summary']['bytes'] / 1e9:.2f} GB "
              f"(use: submit-box ... --mount NAME={up['id']})")
    elif a.cmd == "logs":
        print(c.logs(a.job), end="")
    elif a.cmd == "list":
        for r in c.get("/v1/jobs", params={"prefix": a.prefix})["jobs"]:
            print(f"{r['created_at']}  {r['id']}  {r['status']:<9} ${r.get('cost_usd') or 0:6.2f}  {r['client_key']}  {r['shards']}")
    elif a.cmd == "status":
        v = c.job(a.job)
        print(summary(v))
        print(json.dumps(v, indent=1))
    elif a.cmd == "wait":
        print(summary(c.wait(a.job)))
    elif a.cmd == "files":
        print(json.dumps(c.get(f"/v1/jobs/{c.find(a.job)}/files"), indent=1))
    elif a.cmd == "download":
        got = c.download(a.job, a.out, partial=a.partial, gunzip=a.gunzip)
        print(f"{len(got)} files in {a.out}")
    elif a.cmd == "cancel":
        print(json.dumps(c.cancel(a.job)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
