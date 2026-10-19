#!/usr/bin/env python3
"""Add KV-aware adaptive admission to direct_arm.py (2026-10-18, user idea: over-provision streams, hold new requests
when the server's KV pool is under pressure, release them as requests finish).

Every request (first turns, chain steps, follow-ups) passes one gate. Below --admission-floor in-flight requests it is
always admitted; above it only while vllm:kv_cache_usage_perc < --admission-kv-high, no request is waiting, and no
preemption happened in the last --admission-cooldown seconds; at most one admission above the floor per poll. If
/metrics cannot be read the gate admits (old static behavior). Without --admission-kv-high the patched script behaves
exactly like the original. Usage: patch_direct_admission.py IN.py OUT.py
"""
import sys

GATE = '''

class AdmissionGate:
    """Client-side admission control from the vLLM /metrics endpoint (see patch_direct_admission.py)."""

    def __init__(self, base_url, kv_high, floor, cooldown, poll=2.0):
        self.url, self.kv_high, self.floor, self.cooldown, self.poll = base_url + "/metrics", kv_high, floor, cooldown, poll
        self.cond = threading.Condition(); self.active = 0; self.kv = 0.0; self.waiting = 0; self.preempt = None
        self.last_preempt = 0.0; self.last_admit = 0.0; self.ok = None; self.fails = 0; self.log = []
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self):
        while True:
            try:
                with urllib.request.urlopen(self.url, timeout=5) as r:
                    text = r.read().decode()
                vals = {}
                for line in text.splitlines():
                    for key in ("vllm:kv_cache_usage_perc", "vllm:num_preemptions_total", "vllm:num_requests_waiting"):
                        if line.startswith(key + "{"):
                            vals[key] = vals.get(key, 0.0) + float(line.rsplit(" ", 1)[1])
                with self.cond:
                    self.kv = vals.get("vllm:kv_cache_usage_perc", 0.0)
                    self.waiting = vals.get("vllm:num_requests_waiting", 0.0)
                    p = vals.get("vllm:num_preemptions_total")
                    if p is not None and self.preempt is not None and p > self.preempt:
                        self.last_preempt = time.time()
                    self.preempt = p if p is not None else self.preempt
                    self.ok = True; self.fails = 0
                    self.log.append((round(time.time()), self.active, round(self.kv, 3), int(self.waiting), self.preempt))
                    self.cond.notify_all()
            except Exception:  # noqa: BLE001 - fail open
                with self.cond:
                    self.fails += 1
                    if self.fails >= 15:  # ~30 s of unreadable metrics: fail open to static behavior
                        self.ok = False
                    self.cond.notify_all()
            time.sleep(self.poll)

    def _may_admit(self):
        now = time.time()
        if self.active < self.floor or self.ok is False:
            return True
        if self.ok is None:  # no reading yet: hold above the floor
            return False
        return (self.kv < self.kv_high and self.waiting == 0 and now - self.last_preempt > self.cooldown
                and now - self.last_admit > self.poll)

    def urlopen(self, req, timeout):
        gate = self

        class _Ctx:
            def __enter__(self):
                with gate.cond:
                    while not gate._may_admit():
                        gate.cond.wait(gate.poll)
                    gate.active += 1; gate.last_admit = time.time()
                try:
                    self.r = urllib.request.urlopen(req, timeout=timeout)
                except BaseException:
                    gate.release(); raise
                return self.r.__enter__()

            def __exit__(self, *exc):
                try:
                    return self.r.__exit__(*exc)
                finally:
                    gate.release()
        return _Ctx()

    def release(self):
        with self.cond:
            self.active -= 1; self.cond.notify_all()


class _StaticGate:
    @staticmethod
    def urlopen(req, timeout):
        return urllib.request.urlopen(req, timeout=timeout)


def main():'''

ARGS = '''    ap.add_argument("--deadline-seconds",'''
NEW_ARGS = '''    ap.add_argument("--admission-kv-high", type=float, default=0.0, help="adaptive admission: KV usage high-water (0 = off)")
    ap.add_argument("--admission-floor", type=int, default=16, help="adaptive admission: always admit below this many in flight")
    ap.add_argument("--admission-cooldown", type=float, default=90.0, help="adaptive admission: seconds without preemption before admitting above the floor")
    ap.add_argument("--deadline-seconds",'''
T0 = "    t0 = time.time()\n"
NEW_T0 = ("    t0 = time.time()\n"
          "    GATE = (AdmissionGate(args.base_url, args.admission_kv_high, args.admission_floor, args.admission_cooldown)\n"
          "            if args.admission_kv_high > 0 else _StaticGate())\n")
DONE = '    print("done in", round(time.time() - t0), "s")'
NEW_DONE = ('    if isinstance(GATE, AdmissionGate):\n'
            '        (out / "admission_log.json").write_text(json.dumps(GATE.log))\n' + DONE)


def patch(text: str) -> str:
    def once(t, old, new):
        if t.count(old) != 1:
            raise SystemExit(f"anchor must occur once: {old[:60]!r} ({t.count(old)})")
        return t.replace(old, new)
    text = once(text, "\n\ndef main():", GATE)
    text = once(text, ARGS, NEW_ARGS)
    text = once(text, T0, NEW_T0)
    text = once(text, DONE, NEW_DONE)
    n = text.count("urllib.request.urlopen(req, timeout=86400)")
    if n < 2:
        raise SystemExit(f"expected >=2 request call sites, found {n}")
    return text.replace("with urllib.request.urlopen(req, timeout=86400) as r:", "with GATE.urlopen(req, timeout=86400) as r:")


if __name__ == "__main__":
    src, dst = sys.argv[1:3]
    open(dst, "w").write(patch(open(src).read()))
