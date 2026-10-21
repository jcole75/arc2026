"""Stub-module test of arc2_fnx_plugins.preempt_policy (stdlib only). Run: python fnx/plugins/tests/test_stub_preempt_policy.py
[PLUGINS_DIR] (needs the ARC2_FNX_PREEMPT_POLICY lines in register(); jobs/fnx_preempt/make_bundle.py builds such a copy).
Also checks the anchors against the real vLLM 0.30 scheduler.py when the sdist is found (VLLM_SDIST, default
D:/codex-work/_tmp/vllm030-sdist/vllm-0.30.0). jobs/fnx_preempt/check_preempt_policy.py runs the real scheduler."""
import enum
import json
import math
import os
import sys
import tempfile
import textwrap
import types
from pathlib import Path

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1]))


def mod(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


class RequestStatus(enum.Enum):
    WAITING = 1
    RUNNING = 2
    PREEMPTED = 3


class SchedulingPolicy(enum.Enum):
    FCFS = 1
    PRIORITY = 2


class Req:
    def __init__(self, rid, computed, status=RequestStatus.RUNNING, tokens=None, preemptions=0):
        self.request_id, self.num_computed_tokens, self.status = rid, computed, status
        self.num_tokens = computed if tokens is None else tokens
        self.num_preemptions, self.priority, self.arrival_time = preemptions, 0, 0.0


class BlockPool:
    def __init__(self, free):
        self.free = free

    def get_num_free_blocks(self):
        return self.free


class KVCacheManager:
    """allocate_slots as vLLM 0.30 gates it: the full sequence (+ watermark for waiting / preempted) must fit."""

    def __init__(self, free, block_size):
        self.block_pool, self.block_size, self.watermark_blocks, self.calls = BlockPool(free), block_size, 0, []

    def allocate_slots(self, request, num_new_tokens, num_new_computed_tokens=0, new_computed_blocks=None,
                       num_lookahead_tokens=0, num_external_computed_tokens=0, delay_cache_blocks=False,
                       num_encoder_tokens=0, full_sequence_must_fit=False, reserved_blocks=0, has_scheduled_reqs=True):
        wm = self.watermark_blocks if has_scheduled_reqs and request.status in (RequestStatus.WAITING,
                                                                                RequestStatus.PREEMPTED) else 0
        self.calls.append((request.request_id, full_sequence_must_fit, wm))
        need = math.ceil((request.num_tokens if full_sequence_must_fit else num_new_tokens) / self.block_size)
        return None if need + wm > self.block_pool.free else ["blocks"]


class Scheduler:
    def __init__(self, num_blocks=1000, block_size=16, free=1000):
        self.running, self.policy, self.preempted, self.unfreeable = [], SchedulingPolicy.FCFS, [], set()
        self.block_size, self.scheduler_reserve_full_isl = block_size, True
        self.kv_cache_config = types.SimpleNamespace(num_blocks=num_blocks)
        self.vllm_config = types.SimpleNamespace(cache_config=types.SimpleNamespace(kv_cache_size_tokens=0))
        self.kv_cache_manager = KVCacheManager(free, block_size)

    def _request_blocks_can_be_freed(self, request):
        return request.request_id not in self.unfreeable

    def _preempt_request(self, request, timestamp, drop_stale_output=False):
        self.preempted.append((request.request_id, request.num_computed_tokens))
        request.num_computed_tokens = 0

    def schedule(self, request, scheduled):
        # one failed allocation for `request` (index req_index in running), with vLLM 0.30's victim choice and
        # bookkeeping verbatim; returns (victim id, req_index after it)
        req_index = self.running.index(request)
        for _attempt in range(1):
            while True:
                if True:
                    if self.policy == SchedulingPolicy.PRIORITY:
                        preempted_req = max(
                            self.running,
                            key=lambda r: (r.priority, r.arrival_time),
                        )
                    else:
                        preempted_req = self.running[-1]

                    # A deferred free will not help with immediate allocation.
                    if not self._request_blocks_can_be_freed(preempted_req):
                        break

                    if self.policy == SchedulingPolicy.PRIORITY:
                        victim_index = self.running.index(preempted_req)
                        del self.running[victim_index]
                        if victim_index < req_index:
                            req_index -= 1

                        if preempted_req in scheduled:
                            scheduled.remove(preempted_req)
                    else:
                        preempted_req = self.running.pop()

                    self._preempt_request(preempted_req, 0.0)
                    return preempted_req.request_id, req_index
        return None, req_index


POOL_TOKENS = 1000 * 1552 // 2  # 2 blocks per pool token-block: as a hybrid group layout would give
for n in ("vllm", "vllm.v1", "vllm.v1.core", "vllm.v1.core.sched"):
    mod(n)
sched_mod = mod("vllm.v1.core.sched.scheduler", Scheduler=Scheduler, SchedulingPolicy=SchedulingPolicy)
mod("vllm.v1.core.kv_cache_manager", KVCacheManager=KVCacheManager)
mod("vllm.v1.request", RequestStatus=RequestStatus)
mod("vllm.v1.core.kv_cache_utils", get_kv_cache_capacity=lambda vc, kc: (POOL_TOKENS, 9.5))

import arc2_fnx_plugins  # noqa: E402
from arc2_fnx_plugins import preempt_policy as pp  # noqa: E402

# the anchors are vLLM 0.30's own lines: exactly once each in the real Scheduler.schedule
sdist = Path(os.environ.get("VLLM_SDIST", "D:/codex-work/_tmp/vllm030-sdist/vllm-0.30.0"))
real = sdist / "vllm/v1/core/sched/scheduler.py"
if real.exists():
    text = real.read_text()
    body = text[text.index("    def schedule(self"):]
    body = textwrap.dedent(body[:body.index("\n    def ", 10)])
    assert body.count(pp.VICTIM_ANCHOR) == 1 and body.count(pp.BOOKKEEP_ANCHOR) == 1, "anchors moved in vLLM"
    compile(body.replace(pp.VICTIM_ANCHOR, pp.VICTIM_PATCH).replace(pp.BOOKKEEP_ANCHOR, pp.BOOKKEEP_PATCH), "s", "exec")
    print("real vLLM 0.30 schedule(): anchors found once each, patched source compiles")
else:
    print("vLLM sdist not found, real-anchor check skipped:", real)

for bad in ("", "fastest", "fewest,lifo"):
    try:
        pp.parse_modes(bad)
        raise AssertionError(bad)
    except ValueError:
        pass
assert pp.parse_modes("headroom+fewest") == ("fewest", "headroom")


def scenario(s):
    """running r0..r4 (computed 9000, 300, 7000, 300, 5000), r2 being scheduled, r0 and r1 already scheduled."""
    reqs = [Req(f"r{i}", c) for i, c in enumerate((9000, 300, 7000, 300, 5000))]
    s.running = list(reqs)
    return reqs, [reqs[0], reqs[1]]


# stock: the victim is running[-1]
s = Scheduler()
reqs, scheduled = scenario(s)
assert s.schedule(reqs[2], scheduled) == ("r4", 2) and [r.request_id for r in s.running] == ["r0", "r1", "r2", "r3"]

tmp = Path(tempfile.mkdtemp())
plog = tmp / "policy.jsonl"
os.environ["ARC2_FNX_PREEMPT_POLICY_LOG"] = str(plog)
os.environ["ARC2_FNX_PREEMPT_MARGIN"] = "65536"
os.environ["ARC2_FNX_PREEMPT_POLICY"] = "fewest,headroom"
stock_alloc = KVCacheManager.allocate_slots
arc2_fnx_plugins.register()  # the shared register() must wire it (see make_bundle for the job copy)
assert pp._STATE["modes"] == ("fewest", "headroom") and pp._STATE["fewest"] == "on", pp._STATE
assert Scheduler.schedule.__wrapped_original__ is not None and KVCacheManager.allocate_slots is not stock_alloc

# fewest: the tie at 300 goes to the later one (r3, not yet scheduled): nothing to give back
s = Scheduler()
reqs, scheduled = scenario(s)
assert s.schedule(reqs[2], scheduled) == ("r3", 2), s.preempted
assert [r.request_id for r in s.running] == ["r0", "r1", "r2", "r4"] and s.preempted == [("r3", 300)]
# an already-scheduled victim (r1) leaves the scheduled list and the index moves back
s = Scheduler()
reqs, scheduled = scenario(s)
reqs[3].num_computed_tokens = 301
assert s.schedule(reqs[2], scheduled) == ("r1", 1)
assert [r.request_id for r in scheduled] == ["r0"] and [r.request_id for r in s.running] == ["r0", "r2", "r3", "r4"]
# a victim whose blocks cannot be freed now is skipped; the request itself can be the victim
s = Scheduler()
reqs, scheduled = scenario(s)
s.unfreeable = {"r1", "r3"}
assert s.schedule(reqs[2], scheduled)[0] == "r4"
s = Scheduler()
reqs, scheduled = scenario(s)
reqs[2].num_computed_tokens = 10
assert s.schedule(reqs[2], scheduled) == ("r2", 2)

# headroom: margin 65536 tokens at 1000 blocks / 776,000 pool tokens = 85 blocks
s = Scheduler(num_blocks=1000, block_size=1552, free=120)
kvm = s.kv_cache_manager
assert kvm._arc2_fnx_margin_blocks == math.ceil(65536 * 1000 / POOL_TOKENS) == 85
s.running = [Req("deep", 50000)]
pre = Req("back", 0, RequestStatus.PREEMPTED, tokens=55000, preemptions=1)  # 36 blocks: fits stock, not +85
assert kvm.allocate_slots(pre, 8192, has_scheduled_reqs=True) is None
assert kvm.calls[-1] == ("back", True, 85) and kvm.watermark_blocks == 0  # full sequence forced, watermark restored
assert kvm.allocate_slots(pre, 8192, has_scheduled_reqs=True) is None
assert stock_alloc(kvm, pre, 8192, full_sequence_must_fit=True) is not None  # stock would resume it now
kvm.block_pool.free = 121
assert kvm.allocate_slots(pre, 8192, has_scheduled_reqs=True) is not None  # 36 + 85
# never-preempted waiting requests and running requests: stock path (no margin, caller's full-sequence flag)
assert kvm.allocate_slots(Req("new", 0, RequestStatus.WAITING, tokens=6000), 6000, full_sequence_must_fit=True) \
    is not None and kvm.calls[-1] == ("new", True, 0)
assert kvm.allocate_slots(Req("run", 9000), 1) is not None and kvm.calls[-1] == ("run", False, 0)
# nothing running: stock admission (no margin), so a preempted head cannot deadlock
kvm.block_pool.free = 40
pre2 = Req("alone", 0, RequestStatus.PREEMPTED, tokens=55000, preemptions=2)
assert kvm.allocate_slots(pre2, 8192, has_scheduled_reqs=False) is not None and kvm.calls[-1] == ("alone", False, 0)

recs = [json.loads(x) for x in plog.read_text().splitlines()]
ev = [r["event"] for r in recs]
assert ev.count("install") == 5 and ev.count("victim") == 4, ev
inst = recs[ev.index("install")]
assert inst["modes"] == ["fewest", "headroom"] and inst["fewest"] == "on" and inst["margin_blocks"] == 85
v = [r for r in recs if r["event"] == "victim"]
assert (v[0]["req"], v[0]["stock_req"], v[0]["computed"], v[0]["stock_computed"]) == ("r3", "r4", 300, 5000)
holds = [r for r in recs if r["event"] == "hold"]
resumes = [r for r in recs if r["event"] == "resume"]
assert len(holds) == 1 and holds[0]["req"] == "back" and holds[0]["free_blocks"] == 120
assert [(r["req"], r["held_steps"], r["free_blocks"], r["nothing_running"]) for r in resumes] == \
    [("back", 2, 121, False), ("alone", 0, 40, True)], resumes

# anchors not found: not installed, the reason is reported, schedule() is untouched
other = types.ModuleType("other_sched")
other.Scheduler = type("Scheduler", (), {"schedule": lambda self: None})
assert pp.patch_schedule(other).startswith(("anchors found", "no source"))
print("STUB PREEMPT POLICY TEST OK")
