from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from train_opencode_compact_lora import schedule


def test_odd_epoch_preserves_every_example_once_and_caps_updates():
    plan = {'seed':20260904, 'gradient_accumulation_steps':2, 'maximum_optimizer_updates':32}
    batches = schedule(list(range(17)), plan)
    assert len(batches) == 9
    assert len(batches[-1]) == 1
    assert sorted(i for batch in batches for i in batch) == list(range(17))
    assert batches == schedule(list(range(17)), plan)
    capped = schedule(list(range(100)), plan)
    assert len(capped) == 32
    assert len({i for batch in capped for i in batch}) == 64
