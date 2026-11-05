"""Subprocess isolation, wall timeouts, and candidate verification."""
import json
import os
import select
import subprocess
import sys
import tempfile
from pathlib import Path

from .grids import feedback, valid_grid


class Sandbox:
    def __init__(self, task, workdir, timeout=12):
        self.task, self.timeout = task, timeout
        self.tmp = tempfile.TemporaryDirectory(prefix="candidate-", dir=workdir)
        self.proc = None
        self.start()

    def start(self):
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "OPENBLAS_NUM_THREADS": "1",
               "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}
        self.proc = subprocess.Popen([os.environ.get("ARCSOLVER_PY") or sys.executable, "-u", str(Path(__file__).with_name("sandbox_worker.py"))],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True, cwd=self.tmp.name, env=env, start_new_session=True)
        self.proc.stdin.write(json.dumps(self.task) + "\n"); self.proc.stdin.flush()
        self.read(30)

    def read(self, timeout):
        if not select.select([self.proc.stdout], [], [], timeout)[0]:
            raise TimeoutError("Python execution exceeded wall time limit")
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Python worker exited unexpectedly")
        return json.loads(line)

    def run(self, kind, code):
        try:
            if self.proc is None or self.proc.poll() is not None:
                self.start()
            self.proc.stdin.write(json.dumps({"kind": kind, "code": code}) + "\n")
            self.proc.stdin.flush()
            return self.read(self.timeout)
        except Exception as e:
            self.kill()
            return {"error": str(e) + "; exploration state has been reset."}

    def kill(self):
        if self.proc and self.proc.poll() is None:
            import signal
            os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait(timeout=5)
        if self.proc:
            for stream in (self.proc.stdin,self.proc.stdout,self.proc.stderr):
                if stream: stream.close()
        self.proc = None

    def close(self):
        self.kill()
        self.tmp.cleanup()

    def verify(self, code):
        answer = self.run("submit", code)
        n = len(self.task["train"])
        cand = dict(code=code, n_ok=0, cell_score=0.0, test=[None]*len(self.task["test"]))
        if "results" not in answer:
            return cand, answer.get("error", "Execution failed")
        results = answer["results"]
        lines = []
        for i, p in enumerate(self.task["train"]):
            r = results[i]; g = r.get("output"); expected = p["output"]
            if g == expected:
                cand["n_ok"] += 1; cand["cell_score"] += 1; lines.append(f"Example {i}: exact match.")
            else:
                if valid_grid(g) and len(g) == len(expected) and len(g[0]) == len(expected[0]):
                    cand["cell_score"] += sum(x==y for a,b in zip(g,expected) for x,y in zip(a,b)) / (len(g)*len(g[0]))
                lines.append(f"Example {i}: " + (r["error"] if "error" in r else feedback(expected, g)))
        cand["cell_score"] /= n
        cand["test"] = [r.get("output") for r in results[n:]]
        if cand["n_ok"] == n and all(valid_grid(g) for g in cand["test"]):
            return cand, f"Accepted: all {n} examples match exactly and all test outputs are valid."
        lines += [f"Test {i} error: {r['error']}" for i,r in enumerate(results[n:]) if "error" in r]
        return cand, f"Matched {cand['n_ok']}/{n} examples.\n" + "\n".join(lines)[:12000]
