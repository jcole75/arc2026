import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("c10", Path(__file__).parents[1] / "scripts/task_c10_vast_20261012.py")
c10 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c10)


def test_deadline_keeps_credit_floor_and_reserve():
    end = c10.deadline(1000, 9.2975983202, 1.1083333333)
    assert end < 1000 + 7.5 * 3600
    assert 9.2975983202 - (end - 1000) / 3600 * 1.1083333333 >= 1.35 - 1e-9


def test_credit_increases_cannot_extend_authorized_spending():
    assert c10.deadline(1000, 100, 1.1083333333) == c10.deadline(1000, 9.30, 1.1083333333)


@pytest.mark.parametrize("credit", [0.99, 1.19, float("nan")])
def test_watchdog_closes_before_absolute_floor(credit):
    receipt = {"account_credit_before": 9.3, "created_unix": 1000, "hourly_with_disk": 1.1, "destroy_by_unix": 2000}
    assert c10.stop_reason(receipt, credit, 1100) == "credit_floor"


def test_deadline_independent_of_stale_provider_credit():
    receipt = {"account_credit_before": 9.3, "created_unix": 1000, "hourly_with_disk": 1.1, "destroy_by_unix": 2000}
    assert c10.stop_reason(receipt, 9.3, 2000) == "hard_deadline"


def test_offer_identity_disk_and_price_are_required():
    offer = dict(id=c10.OFFER_ID, gpu_name="L4", num_gpus=4, rentable=True, rented=False,
                 disk_space=1334, cpu_ram=257406, dph_base=1.0666666667, storage_cost=0.2)
    assert c10.eligible(offer)
    assert not c10.eligible({**offer, "disk_space": 11})
    assert not c10.eligible({**offer, "id": 1})
    assert not c10.eligible({**offer, "rented": True})
    assert not c10.eligible({**offer, "dph_base": 2})
