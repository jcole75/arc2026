from types import SimpleNamespace

import pytest

from src.modules.ttt_recovery import (
    classify_ttt_failure,
    cuda_training_device_status,
    is_cuda_device_failure,
    is_nonfinite_ttt_error,
    require_cuda_training_device,
)


@pytest.mark.parametrize(
    "message",
    [
        "Training failed with code 1; CUDA error: unknown error while sending inference batch",
        "Unable to determine the device handle for GPU0: Unknown Error",
        "CUDA error: unspecified launch failure",
    ],
)
def test_device_failures_are_not_misclassified_as_nonfinite(message):
    exc = RuntimeError(message)
    assert not is_nonfinite_ttt_error(exc)
    assert is_cuda_device_failure(exc)
    assert classify_ttt_failure(exc) == "device"


def test_explicit_nonfinite_error_keeps_precision_retry_classification():
    exc = RuntimeError("TTT produced non-finite logits (loss=NaN)")
    assert is_nonfinite_ttt_error(exc)
    assert classify_ttt_failure(exc) == "nonfinite"


def test_device_failure_wins_when_driver_log_also_contains_nan_text():
    exc = RuntimeError("CUDA error: unspecified launch failure after NaN diagnostic")
    assert not is_nonfinite_ttt_error(exc)
    assert is_cuda_device_failure(exc)
    assert classify_ttt_failure(exc) == "device"


def test_cuda_oom_remains_backoff_eligible_and_not_device_failure():
    exc = RuntimeError("CUDA out of memory while allocating tensor")
    assert classify_ttt_failure(exc) == "oom"
    assert not is_cuda_device_failure(exc)


@pytest.mark.parametrize(
    "cuda, expected_reason",
    [
        (None, "PyTorch CUDA support is unavailable"),
        (SimpleNamespace(is_available=lambda: False, device_count=lambda: 0), "is_available"),
        (SimpleNamespace(is_available=lambda: True, device_count=lambda: 0), "device_count"),
    ],
)
def test_cuda_training_device_guard_rejects_unusable_cuda(cuda, expected_reason):
    available, reason = cuda_training_device_status(cuda)
    assert not available
    assert expected_reason in reason
    with pytest.raises(RuntimeError, match="CUDA training unavailable"):
        require_cuda_training_device(cuda)


def test_cuda_training_device_guard_accepts_one_device():
    cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1)
    assert cuda_training_device_status(cuda) == (True, "")
    require_cuda_training_device(cuda)
