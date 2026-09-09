"""Run the real JS hook against marked and unmarked message fixtures."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from arc_opencode_compaction_continue import ARC_CONTINUE, DEFAULT_CONTINUE, seed_compaction_continue_plugin


def test_only_exact_marked_synthetic_user_continuation_changes(tmp_path):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node needed for actual plugin hook test')
    receipt = seed_compaction_continue_plugin(tmp_path)
    path = tmp_path / receipt['plugin_path']
    fixtures = []
    for role, synthetic, marked, text in [
        ('user', True, True, DEFAULT_CONTINUE),
        ('user', False, True, DEFAULT_CONTINUE),
        ('user', True, False, DEFAULT_CONTINUE),
        ('assistant', True, True, DEFAULT_CONTINUE),
        ('user', True, True, 'Overflow notice\n' + DEFAULT_CONTINUE),
        ('user', False, False, 'Please stop now.'),
    ]:
        fixtures.append(dict(info=dict(role=role, id=str(len(fixtures))), parts=[dict(
            type='text', text=text, synthetic=synthetic, metadata={'compaction_continue': marked})]))
    runner = f'''import plugin from {json.dumps(path.as_uri())};
const hook = await plugin({{directory:{json.dumps(str(tmp_path))}}});
const output = {{messages:{json.dumps(fixtures)}}};
await hook['experimental.chat.messages.transform']({{}},output);
await hook['experimental.chat.messages.transform']({{}},output);
console.log(JSON.stringify(output.messages));'''
    result = subprocess.run([node, '--input-type=module', '-e', runner], check=True, text=True, capture_output=True)
    changed = json.loads(result.stdout)
    assert changed[0]['parts'][0]['text'] == ARC_CONTINUE
    assert changed[1:] == fixtures[1:]
    logs = (tmp_path / 'compaction-continuation.jsonl').read_text().splitlines()
    assert len(logs) == 1
    assert json.loads(logs[0])['action'] == 'replace_marked_default_continuation'


def test_seed_preserves_different_existing_plugin(tmp_path):
    r = seed_compaction_continue_plugin(tmp_path)
    p = tmp_path / r['plugin_path']
    p.write_text('different')
    with pytest.raises(ValueError):
        seed_compaction_continue_plugin(tmp_path)
    assert p.read_text() == 'different'
