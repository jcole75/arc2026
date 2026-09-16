"""Inline feedback must be the only explicitly enabled isolated project plugin."""
import hashlib
import json
from pathlib import Path

import pytest

from src.modules.opencode_arc_runner import build_opencode_sandbox_command


ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT/'src/modules/opencode_inline_training_feedback_plugin.js'


def prepared(tmp_path):
    project = tmp_path/'project'
    plugin_dir = project/'.opencode/plugins'
    plugin_dir.mkdir(parents=True)
    path = plugin_dir/'arc-inline-training-feedback.js'
    path.write_bytes(PLUGIN.read_bytes())
    (project/'opencode.json').write_text(json.dumps({'provider': {}}))
    return project, path, hashlib.sha256(path.read_bytes()).hexdigest()


def command(project, digest):
    return build_opencode_sandbox_command(
        scratch_dir=project, relay_dir=project, model='fake/synthetic',
        port=12345, opencode_bin='/usr/bin/true',
        bwrap_bin='/usr/bin/bwrap', prompt='synthetic',
        inline_feedback_plugin_sha256=digest,
    )


def test_exact_feedback_plugin_is_mounted_read_only_without_pure(tmp_path):
    project, path, digest = prepared(tmp_path)
    argv = command(project, digest)
    assert '--pure' not in argv
    index = argv.index(str(path.resolve()))
    assert argv[index-1] == '--ro-bind'
    assert argv[index+1] == '/workspace/.opencode/plugins/arc-inline-training-feedback.js'
    assert 'OPENCODE_DISABLE_MODELS_FETCH' in argv


def test_extra_project_plugin_and_wrong_hash_fail_closed(tmp_path):
    project, path, digest = prepared(tmp_path)
    with pytest.raises(ValueError, match='mismatch'):
        command(project, '0'*64)
    (path.parent/'extra.js').write_text('export default async () => ({})')
    with pytest.raises(ValueError, match='extra project plugins'):
        command(project, digest)
