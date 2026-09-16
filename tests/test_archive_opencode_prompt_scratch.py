"""Guard the terminal scratch snapshot's label-free panel admission."""
from __future__ import annotations

import json

import pytest

from scripts.archive_opencode_prompt_scratch_20260914 import verify_label_free_panel


def test_scratch_archive_accepts_prompt_only_panel_and_rejects_test_outputs(tmp_path):
    bundle = tmp_path / 'bundle'
    bundle.mkdir()
    path = bundle / 'challenges.json'
    tasks = {f'{i:08x}': {'train': [{'input': [[1]], 'output': [[2]]}],
                         'test': [{'input': [[3]]}]} for i in range(30)}
    path.write_text(json.dumps(tasks))
    ids, digest = verify_label_free_panel(bundle)
    assert ids == list(tasks) and len(digest) == 64
    tasks['00000000']['test'][0]['output'] = [[4]]
    path.write_text(json.dumps(tasks))
    with pytest.raises(ValueError, match='test outputs cannot enter'):
        verify_label_free_panel(bundle)
