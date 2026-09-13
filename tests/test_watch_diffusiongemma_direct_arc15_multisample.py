import subprocess

from scripts import watch_diffusiongemma_direct_arc15_multisample as watcher


def test_remote_state_reports_one_status_when_queued_marker_remains(tmp_path, monkeypatch):
    (tmp_path / 'generation').mkdir()
    (tmp_path / 'QUEUED').write_text('queued')
    monkeypatch.setattr(watcher, 'REMOTE', str(tmp_path))
    monkeypatch.setattr(
        watcher, 'remote',
        lambda script: subprocess.run(['bash', '-c', script], check=True,
                                      capture_output=True, text=True).stdout,
    )
    assert watcher.remote_state() == {'status': 'queued'}
    (tmp_path / 'generation/STARTED').write_text('started')
    assert watcher.remote_state() == {'status': 'running'}
    (tmp_path / 'QUEUE_TERMINAL').write_text('done')
    assert watcher.remote_state() == {'status': 'terminal'}
