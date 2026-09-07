from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from nvarc_qwen_task_aug_embedding_lora_ttt import matched_training_stream  # noqa: E402
from nvarc_qwen_task_aug_embedding_lora_ttt_decode_views import (  # noqa: E402
    fixed_training_stream,
    training_stream_sha256,
)
from nvarc_qwen_task_aug_embedding_ttt import make_views  # noqa: E402


def test_decode_only_views_preserve_the_four_view_training_stream() -> None:
    pairs = [{"input": [[index]], "output": [[index]]} for index in range(4)]
    views = make_views(128, 42)

    actual = fixed_training_stream(pairs, views, 64, 4)
    expected = matched_training_stream(pairs, make_views(4, 42), 64)
    confounded = matched_training_stream(pairs, views, 64)

    assert actual == expected
    assert actual != confounded
    assert {view["id"] for _, view in actual} == {0, 1, 2, 3}
    assert training_stream_sha256(actual) == training_stream_sha256(expected)
    assert training_stream_sha256(actual) != training_stream_sha256(confounded)
