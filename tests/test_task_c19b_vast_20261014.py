"""Meaningful spending and offer-boundary checks for the C19b retry."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import task_c19b_vast_20261014 as retry


def offer(**changes):
    result = dict(id=53820327, gpu_name="L4", num_gpus=4, rentable=True,
                  rented=False, disk_space=1325, cpu_ram=257406,
                  reliability2=.9523595, inet_down=1009.6, cuda_max_good=13.2,
                  dph_base=1.0666666666666667, storage_cost=.2)
    result.update(changes)
    return result


@pytest.mark.parametrize("changes", [dict(disk_space=259), dict(cpu_ram=160*1024-1),
    dict(reliability2=.94999), dict(inet_down=499.99), dict(rented=True),
    dict(rentable=False), dict(num_gpus=3), dict(gpu_name="A10"),
    dict(reliability2=float("nan")), dict(dph_base=float("nan"))])
def test_hardware_and_transfer_gates(changes):
    with pytest.raises(RuntimeError, match="no currently rentable"):
        retry.choose([offer(**changes)])


def test_best_offer_not_historical_id_and_260gb_is_eligible():
    retry.configure()
    cheaper = offer(id=123, disk_space=260, dph_base=.9)
    assert retry.choose([offer(), cheaper])["id"] == 123
    assert retry.base.api.DISK_GB == 260
    assert retry.base.old.creation_payload(1)["disk"] == 260


def test_combined_budget_and_fixed_architecture():
    retry.configure()
    row = retry.choose([offer()])
    assert retry.BUDGET + retry.PRIOR_DEBIT == pytest.approx(12)
    usable = retry.BUDGET - retry.base.FLOOR - retry.base.RESERVE
    assert usable + retry.base.RESERVE + retry.PRIOR_DEBIT < 12
    assert 13.154420569700335 - usable - retry.base.RESERVE > 1
    assert usable / retry.base.api.hourly(row) < 10
    assert retry.base.old.MAX_ATTEMPTS == 2
    assert retry.base.old.PREFIX == retry.PREFIX
    assert all(retry.base.old.creation_payload(i)["image"] == retry.STOCK_IMAGE for i in (1, 2))
