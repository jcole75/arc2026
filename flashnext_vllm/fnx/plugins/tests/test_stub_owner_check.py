"""Stub-module test of arc2_fnx_plugins.owner_check (stdlib only).
Run: python fnx/plugins/tests/test_stub_owner_check.py [PLUGINS_DIR]"""
import json
import os
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1]))


class Block:
    def __init__(self, bid, ref=1, null=False):
        self.block_id, self.ref_cnt, self.is_null = bid, ref, null


class Req:
    def __init__(self, rid, computed, prompt):
        self.request_id, self.num_computed_tokens, self.num_prompt_tokens = rid, computed, prompt


NULL = Block(0, ref=99, null=True)


class Coord:
    def __init__(self, table):
        self.table = table
        self.single_type_managers = [None] * 3

    def get_blocks(self, rid):
        return self.table.get(rid, ([], [], []))


class Scheduler:
    def __init__(self, table, reqs):
        self.requests = {r.request_id: r for r in reqs}
        self.running = list(reqs)
        self.kv_cache_manager = types.SimpleNamespace(coordinator=Coord(table),
                                                      block_pool=types.SimpleNamespace(null_block=NULL))

    def schedule(self):
        return types.SimpleNamespace(num_scheduled_tokens={r: 256 for r in self.requests})


sched_mod = types.ModuleType("vllm.v1.core.sched.scheduler")
sched_mod.Scheduler = Scheduler
for name in ("vllm", "vllm.v1", "vllm.v1.core", "vllm.v1.core.sched"):
    sys.modules[name] = types.ModuleType(name)
sys.modules["vllm.v1.core.sched.scheduler"] = sched_mod
sys.modules["vllm.v1.core.sched"].scheduler = sched_mod

out = Path(tempfile.mkdtemp()) / "owner.jsonl"
os.environ["ARC2_FNX_OWNER_CHECK"] = str(out)
import arc2_fnx_plugins  # noqa: E402

arc2_fnx_plugins.register()
assert "install" in Scheduler.schedule.__qualname__  # wrapped

# clean: two requests, three groups each, null blocks padded in, no shared IDs
a, b = Req("A", 512, 2000), Req("B", 256, 3000)
clean = {"A": ([Block(1), Block(2)], [NULL, Block(3)], [Block(4)]), "B": ([Block(5)], [NULL, Block(6)], [Block(7)])}
s = Scheduler(clean, [a, b])
for _ in range(3):
    s.schedule()
assert not out.exists() or not [r for r in map(json.loads, out.read_text().splitlines()) if r["kind"] != "summary"]

# violations: block 6 held by A (group 0) and B (group 1); block 8 held but free; block 9 twice in A's group 2
bad = {"A": ([Block(1), Block(6)], [Block(3)], [Block(9), Block(9)]), "B": ([Block(5)], [NULL, Block(6)], [Block(8, ref=0)])}
s = Scheduler(bad, [a, b])
s.schedule()
recs = [json.loads(x) for x in out.read_text().splitlines()]
kinds = sorted(r["kind"] for r in recs if r["kind"] != "summary")
assert kinds == ["dup_in_list", "held_free", "two_owners"], kinds
two = next(r for r in recs if r["kind"] == "two_owners")
assert two["block"] == 6 and {two["a"]["req"], two["b"]["req"]} == {"A", "B"} and two["a"]["sched"] == 256, two
assert {two["a"]["group"], two["b"]["group"]} == {0, 1}
summ = [r for r in recs if r["kind"] == "summary"]
assert summ and summ[-1]["violations"] == 3 and summ[-1]["steps"] == 4, summ
print("STUB OWNER CHECK TEST OK")
