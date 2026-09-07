import hashlib
import json
import pytest
from scripts.prepare_opencode_capture_view import classify


def test_only_response_empty_orphan_can_be_excluded(tmp_path):
    raw=b'{}'
    (tmp_path/'request.body').write_bytes(raw)
    (tmp_path/'request.json').write_text(json.dumps({'body_bytes':2,'body_sha256':hashlib.sha256(raw).hexdigest()}))
    assert classify(tmp_path)=='exclude_no_response_captured'
    (tmp_path/'response.body.partial').write_bytes(b'event')
    with pytest.raises(ValueError,match='response bytes'):classify(tmp_path)
    (tmp_path/'result.json').write_text('{}')
    assert classify(tmp_path)=='include'
