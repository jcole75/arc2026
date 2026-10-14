"""Spending and hardware selection gates for the authorized C19 rental."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import task_c19_vast_20261014 as c19
import task_c10_vast_20261012 as api
import task_c10b_vast_20261012 as old


def offer(**changes):
    row = dict(id=53820327, gpu_name="L4", num_gpus=4, rentable=True,
               rented=False, disk_space=1325, cpu_ram=257406,
               cuda_max_good=13.2, dph_base=1.0666666666666667,
               storage_cost=.2)
    row.update(changes)
    return row


def test_frozen_budget_leaves_absolute_floor_and_download_margin():
    c19.configure()
    credit = 13.715390539700252
    usable = min(credit, old.CREDIT_CAP) - api.CREDIT_FLOOR - old.TRANSFER_RESERVE
    rate = api.hourly(offer())
    assert rate == pytest.approx(1.15)
    assert usable + c19.RESERVE < 12
    assert credit - usable - c19.RESERVE > 1
    assert usable / rate < 10
    assert old.MAX_ATTEMPTS == 2
    assert old.PREFIX == c19.PREFIX
    assert old.creation_payload(1)["disk"] == 300


@pytest.mark.parametrize("changes", [dict(id=123), dict(num_gpus=2),
    dict(cpu_ram=100000), dict(disk_space=56), dict(rented=True),
    dict(dph_base=1.20), dict(cuda_max_good=12.4)])
def test_rejects_other_or_inadequate_offers(changes):
    c19.configure()
    with pytest.raises(RuntimeError, match="unavailable"):
        c19.choose([offer(**changes)])


def test_selects_only_preferred_valid_offer():
    c19.configure()
    assert c19.choose([offer(id=123, dph_base=.5), offer()])["id"] == 53820327


def test_rent_refuses_any_third_attempt(tmp_path):
    c19.configure()
    for attempt in (1, 2):
        directory = tmp_path / f"attempt{attempt}"
        directory.mkdir()
        (directory / "creation_intent.json").write_text("{}")
    with pytest.raises(RuntimeError, match="exhausted"):
        old.rent("unused", tmp_path)


def test_watch_fails_closed_at_operational_floor_and_deadline():
    c19.configure()
    receipt = dict(destroy_by_unix=100, ssh_by_unix=50)
    assert old.gate_reason(receipt, 1.35, 20, True) == "credit_floor"
    assert old.gate_reason(receipt, 5, 100, True) == "hard_deadline"
    assert old.gate_reason(receipt, 5, 50, False) == "ssh_not_verified_within_10_minutes"
