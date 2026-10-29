"""Farm arms S1 / S2 (arc2_loop --mode select): the variants file ships in the fnx_acc bundle, the arm command that
fnx_acc builds (direct_arm base flags + harness swap + variant args) runs arc2_loop in select mode, and the farm box
scorer reads its submission and token usage."""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_arc2_loop import TASK, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FARM = ROOT / "flashnext_vllm/jobs/fnx_acc/farm"
VARIANTS = json.loads((FARM / "h_variants_select.json").read_text())


def test_select_arms_defined():
    by = {v["name"]: v for v in VARIANTS}
    assert set(by) == {"baseline", "S1", "S2"}
    base_v2 = [v for v in json.loads((FARM / "h_variants_farm_v2.json").read_text()) if v["name"] == "baseline"][0]
    assert by["baseline"] == dict(base_v2, args=base_v2["args"] + ["--temperature", "0.6"]), \
        "farm v2 baseline at temperature 0.6 (Lattice 10-28: 0.6 vs default 1.0 is 83 vs 60 of 172), so the arms pair"
    for v in VARIANTS:
        assert v["args"][v["args"].index("--temperature") + 1] == "0.6", "every arm samples at the same temperature"
    for name, passes in (("S1", "1"), ("S2", "2")):
        v, a = by[name], by[name]["args"]
        assert v["harness"] == "arc2_loop.py"
        assert a[a.index("--mode") + 1] == "select" and a[a.index("--effort") + 1] == "xhigh"
        assert a[a.index("--select-tokens") + 1] == "65536" and a[a.index("--passes") + 1] == passes
        assert "--tail-resume" in a and a[a.index("--tail-resume-total") + 1] == "98304", "baseline's tail budget"
        assert a[a.index("--tail-force-tokens") + 1] == "4096"


def test_bundle_ships_select_arms():
    sys.path.insert(0, str(FARM.parent))
    import make_job  # noqa: E402
    assert make_job.FILES["arc2_loop.py"] == ROOT / "scripts/arc2_loop.py"
    shipped = {f.name for f in sorted(FARM.glob("h_*.json"))}  # the glob make_job.main() ships under its own names
    assert "h_variants_select.json" in shipped
    src = (FARM.parent / "make_job.py").read_text()
    assert 'glob("h_*.json")' in src


def arm_cmd(job, challenges, targets, out, base_url, variant):
    """The per-variant command fnx_acc.py builds (base direct_arm flags, then harness swap and variant args)."""
    cmd = [sys.executable, "-u", str(job / "direct_arm_r64farm.py"), "--challenges", str(challenges),
           "--targets", str(targets), "--out", str(out), "--base-url", base_url, "--model", "fnx", "--effort", "xhigh",
           "--max-tokens", "65536", "--attempts", "1", "--concurrency", "48", "--chain-tests",
           "--context-tokens", "98304", "--seed-base", "20261028", "--template", str(job / "arcprize_system_prompt.txt"),
           "--deadline-seconds", "600", "--save-traces"]
    cmd[2] = str(job / variant["harness"])
    return cmd + [str(x) for x in variant["args"]]


def test_arm_command_runs_and_scores(tmp_path):
    import farm_box_score
    reply = "Mirror rows.\n[[3, 0], [4, 0]]\n```python\ndef transform(g):\n    return [r[::-1] for r in g]\n```"
    seen = []
    srv = serve([reply], seen)
    ch = tmp_path / "c.json"
    ch.write_text(json.dumps(TASK))
    tg = tmp_path / "t.json"
    tg.write_text(json.dumps([["t1", 0]]))
    job = tmp_path / "job"
    job.mkdir()
    (job / "arc2_loop.py").write_text((ROOT / "scripts/arc2_loop.py").read_text())
    for v in VARIANTS[1:]:
        out = tmp_path / "box" / "direct" / f"v_{v['name']}"
        subprocess.run(arm_cmd(job, ch, tg, out, f"http://127.0.0.1:{srv.server_port}", v), check=True, timeout=120)
    srv.shutdown()
    assert len(seen) == 3, "S1 one request, S2 two passes"
    assert all(b["max_tokens"] == 65536 and b["chat_template_kwargs"]["reasoning_effort"] == "xhigh" for b in seen)
    assert all(b["temperature"] == 0.6 for b in seen), "the arm's temperature reaches the request"
    rows, usage = farm_box_score.box_rows(tmp_path / "box", [["t1", 0]], {"t1": [[[0, 3], [4, 0]]]}, "s")
    assert {r["arm"]: r["correct"] for r in rows} == {"S1": True, "S2": True}
    assert usage == {"S1": 50, "S2": 100}
    loops = [json.loads(l) for l in (tmp_path / "box/direct/v_S2/records.jsonl").read_text().splitlines()]
    assert [r["source"] for r in loops if r.get("loop")] == ["verified", "verified"]
