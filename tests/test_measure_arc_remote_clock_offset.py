import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('arcclock', Path(__file__).parents[1] / 'scripts/measure_arc_remote_clock_offset.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_asymmetric_transport_keeps_true_offset_in_bounds():
    # True remote offset +4; outbound .1s, inbound .8s.
    sample = module.bound_sample(100, 100.9, 104.1, .9)
    assert sample['remote_minus_host_lower_seconds'] <= 4 <= sample['remote_minus_host_upper_seconds']
    assert sample['remote_minus_host_upper_seconds'] - sample['remote_minus_host_lower_seconds'] == pytest.approx(.9)


@pytest.mark.parametrize('values', [(100, 99, 100, 1), (100, 102, 101, 1), (100, 101, float('nan'), 1)])
def test_clock_jump_and_invalid_samples_rejected(values):
    with pytest.raises(ValueError):
        module.bound_sample(*values)
