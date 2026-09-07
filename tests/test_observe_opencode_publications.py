import hashlib
import json
from scripts.observe_opencode_publications import coherent_snapshot
from scripts import observe_opencode_publications as observer


def test_rejects_torn_output_records_pair(tmp_path):
    submission = tmp_path/'submission.json'
    records = tmp_path/'records.json'
    first = {'a': [{'attempt_1': [[1]]}]}
    digest = hashlib.sha256(json.dumps(first,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    records.write_text(json.dumps({'metadata': {'last_checkpoint_submission_sha256':digest}}))
    submission.write_text(json.dumps({'a': [{'attempt_1': [[2]]}]}))
    assert coherent_snapshot(submission,records) is None
    submission.write_text(json.dumps(first))
    raw, meta = coherent_snapshot(submission,records)
    assert json.loads(raw) == first
    assert meta['last_checkpoint_submission_sha256'] == digest


def test_frozen_arm_is_captured_even_while_queue_unit_active(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import sys
    root = tmp_path / 'run'
    (root / 'pilot').mkdir(parents=True)
    submission = {'a': [{'attempt_1': [[1]], 'attempt_2': [[1]]}]}
    raw = json.dumps(submission)
    digest = hashlib.sha256(json.dumps(submission, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    (root / 'pilot/submission.json').write_text(raw)
    (root / 'pilot/records.json').write_text(json.dumps({'metadata': {
        'checkpoint_sequence': 18, 'last_checkpoint_submission_sha256': digest,
        'started_unix': 1, 'last_checkpoint_unix': 2, 'last_checkpoint_record_count': 17}}))
    (root / 'GENERATION_FROZEN').touch()
    out = tmp_path / 'observations'
    monkeypatch.setattr(sys, 'argv', ['observer', '--run-root', str(root), '--unit', 'active-queue', '--output', str(out)])
    monkeypatch.setattr(observer.subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout='active\n'))
    observer.main()
    assert (out / 'OBSERVER_COMPLETE').exists()
    receipt = json.loads((out / 'checkpoint_000018.receipt.json').read_text())
    assert receipt['record_count'] == 17
    assert receipt['observed_unix'] > receipt['source_checkpoint_unix']
    assert (out / 'checkpoint_000018.submission.json').read_text() == raw
