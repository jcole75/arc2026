import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_drm_gpu_activity import audit_activity


@pytest.mark.parametrize('active,pass_expected', [(4, True), (3, False), (0, False)])
@pytest.mark.parametrize('suffix', ['', ' %'])
def test_concurrency(tmp_path, active, pass_expected, suffix):
    path = tmp_path / 'activity.jsonl'
    sample = {'devices': '\n'.join(f'{i}, GPU-{i}, 100{suffix}, 1000' for i in range(4)),
              'processes': '\n'.join(f'GPU-{i}, {100+i}, 1000' for i in range(active))}
    path.write_text('\n'.join(json.dumps(dict(sample, time=t)) for t in (1, 6)))
    if pass_expected:
        assert audit_activity(path)['overlap_samples'] == 2
    else:
        with pytest.raises(ValueError):
            audit_activity(path)
