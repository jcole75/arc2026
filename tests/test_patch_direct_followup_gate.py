"""CPU-only checks for the NVARC-gated 27B follow-up (scripts/patch_direct_followup_gate.py)."""
import importlib.util
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import patch_direct_admission  # noqa: E402
import patch_direct_followup_gate as gate  # noqa: E402


def load_patched(tmp_path, text):
    path = tmp_path / "direct_arm_gated.py"
    path.write_text(text)
    spec = importlib.util.spec_from_file_location("direct_arm_gated", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["direct_arm_gated"] = module
    spec.loader.exec_module(module)
    return module


def reply(grid):
    return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(grid), "reasoning_content": "r"},
                                               "finish_reason": "stop"}],
                                  "usage": {"prompt_tokens": 100, "completion_tokens": 50}}).encode())


BEST = ROOT / "notebooks/arc2026-n16-auto-nvarclong-nvslot2-v030-20261017.ipynb"  # the 39.31 entry


def frozen_source():
    cells = ["".join(c["source"]) for c in json.loads(BEST.read_text())["cells"]]
    cell = next(c for c in cells if c.startswith("%%writefile ") and c.split("\n", 1)[0].endswith("/scripts/direct_arm.py"))
    return cell.split("\n", 1)[1]


def run(tmp_path, monkeypatch, nvarc, text=None):
    client = load_patched(tmp_path, gate.patch(text or (ROOT / "scripts/direct_arm.py").read_text()))
    tasks = {name: {"train": [{"input": [[1]], "output": [[2]]}], "test": [{"input": [[3]]}]}
             for name in ("differs", "agrees", "empty", "absent")}
    (tmp_path / "ch.json").write_text(json.dumps(tasks))
    argv = ["direct", "--challenges", str(tmp_path / "ch.json"), "--out", str(tmp_path / "out"), "--model", "m",
            "--concurrency", "1", "--second-guess"]
    if nvarc is not None:
        (tmp_path / "nvarc.json").write_text(json.dumps(nvarc))
        argv += ["--nvarc-submission", str(tmp_path / "nvarc.json")]
    sent = []

    def answer(request, **kwargs):
        body = json.loads(request.data)
        sent.append(body)
        return reply([[9]] if body["messages"][-1]["content"] == client.SECOND_GUESS else [[5]])
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(client.urllib.request, "urlopen", answer)
    client.main()
    records = [json.loads(line) for line in (tmp_path / "out/records.jsonl").read_text().splitlines()]
    return client, sent, records, json.loads((tmp_path / "out/submission.json").read_text())


NVARC = {"differs": [{"attempt_1": [[7]], "attempt_2": [[8]]}],
         "agrees": [{"attempt_1": [[0]], "attempt_2": [[5]]}],     # top = attempt_2 when attempt_1 is the placeholder
         "empty": [{"attempt_1": [[0]], "attempt_2": [[0]]}]}      # "absent" has no NVARC row at all


def test_gate_skips_only_followups_the_merge_would_discard(tmp_path, monkeypatch):
    client, sent, records, sub = run(tmp_path, monkeypatch, NVARC)
    followups = [b for b in sent if b["messages"][-1]["content"] == client.SECOND_GUESS]
    assert len(sent) == 4 + 3 and len(followups) == 3
    skipped = [r for r in records if r.get("followup_skipped")]
    assert [(r["task"], r["followup_skipped"]) for r in skipped] == [("differs", "nvarc_top_differs")]
    assert sub["differs"][0]["attempt_2"] == [[0]]
    assert all(sub[t][0]["attempt_2"] == [[9]] for t in ("agrees", "empty", "absent"))


def test_without_nvarc_file_every_followup_runs(tmp_path, monkeypatch):
    client, sent, records, _ = run(tmp_path, monkeypatch, None)
    assert sum(b["messages"][-1]["content"] == client.SECOND_GUESS for b in sent) == 4
    assert not any(r.get("followup_skipped") for r in records)


def test_patch_composes_with_admission_patch():
    text = (ROOT / "scripts/direct_arm.py").read_text()
    both = gate.patch(patch_direct_admission.patch(text))
    assert "AdmissionGate" in both and "NVARC_TOP" in both
    assert gate.patch(text).count("nvarc_top_grids(") == 2


def test_gate_on_the_frozen_notebook_copy(tmp_path, monkeypatch):
    client, sent, records, sub = run(tmp_path, monkeypatch, NVARC, frozen_source())
    assert sum(b["messages"][-1]["content"] == client.SECOND_GUESS for b in sent) == 3
    assert [r["task"] for r in records if r.get("followup_skipped")] == ["differs"]
    assert sub["differs"][0]["attempt_2"] == [[0]] and sub["empty"][0]["attempt_2"] == [[9]]
