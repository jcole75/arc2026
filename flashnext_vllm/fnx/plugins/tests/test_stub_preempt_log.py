"""Stub-module test of arc2_fnx_plugins.preempt_log (stdlib only). Run: python fnx/plugins/tests/test_stub_preempt_log.py
[PLUGINS_DIR] (needs the ARC2_FNX_PREEMPT_LOG lines in register(); jobs/fnx_hostkv/make_bundle.py builds such a copy)."""
import json
import os
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1]))


def mod(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


class Scheduler:
    def __init__(self):
        self.running, self.waiting = ["a", "b"], ["c"]
        self.kv_cache_manager = types.SimpleNamespace(usage=0.9731)
        self.calls = []

    def _preempt_request(self, request, timestamp, drop_stale_output=False):
        self.calls.append((request.request_id, timestamp, drop_stale_output))
        request.num_computed_tokens = 0  # as vLLM: recompute from scratch
        request.num_preemptions += 1


for n in ("vllm", "vllm.v1", "vllm.v1.core", "vllm.v1.core.sched"):
    mod(n)
mod("vllm.v1.core.sched.scheduler", Scheduler=Scheduler)

import arc2_fnx_plugins  # noqa: E402

path = Path(tempfile.mkdtemp()) / "preempt.jsonl"
os.environ["ARC2_FNX_PREEMPT_LOG"] = str(path)
arc2_fnx_plugins.register()  # the shared register() must wire it (see make_bundle for the job copy)
s = Scheduler()
req = types.SimpleNamespace(request_id="r1", num_computed_tokens=41234, num_prompt_tokens=5000, num_output_tokens=36234,
                            num_preemptions=0)
s._preempt_request(req, 12.5)
s._preempt_request(req, 13.0, drop_stale_output=True)
assert s.calls == [("r1", 12.5, False), ("r1", 13.0, True)], s.calls
recs = [json.loads(x) for x in path.read_text().splitlines()]
assert [r["computed"] for r in recs] == [41234, 0], recs  # tokens thrown away, read before the stock reset
assert [r["n"] for r in recs] == [1, 2] and recs[0]["prompt"] == 5000 and recs[0]["output"] == 36234
assert recs[0]["running"] == 2 and recs[0]["waiting"] == 1 and recs[0]["kv_usage"] == 0.9731
assert recs[1]["stale_drop"] is True
print("STUB PREEMPT LOG TEST OK")
