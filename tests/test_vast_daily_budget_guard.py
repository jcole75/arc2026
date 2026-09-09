import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import vast_daily_budget_guard as guard  # noqa: E402


def _disk_charge(
    *,
    instance_id: int = 50208893,
    amount: float = 0.181,
    start: int = 1788912000,
    end: int = 1788912000,
    gpu_amount: float = 0.0,
    disk_rate: float = 0.028,
) -> dict:
    return {
        "amount": amount,
        "source": f"instance-{instance_id}",
        "start": start,
        "end": end,
        "metadata": {"label": "retained-test-disk"},
        "items": [
            {"type": "gpu", "amount": gpu_amount, "description": "0.0 hours at $0.667/hour"},
            {
                "type": "disk",
                "amount": amount,
                "description": f"6.526 hours at ${disk_rate:.3f}/hour",
            },
        ],
    }


def test_temporal_scope_marks_provider_utc_bucket_outside_local_window():
    rows = [_disk_charge()]
    scope = guard.provider_charge_temporal_scope(
        rows,
        1788920400,  # 2026-09-09 05:00:00 UTC
        1789006799,  # 2026-09-10 04:59:59 UTC
        local_day="2026-09-09",
        timezone_name="America/Chicago",
    )

    assert scope["exact_local_day"] is False
    assert scope["scope"] == "provider_bucket_outside_requested_local_day"
    assert scope["provider_buckets_utc"][0]["start"] == "2026-09-09T00:00:00+00:00"
    assert scope["label"] == "provider_charge_records_not_exact_local_day"


def test_temporal_scope_can_report_records_within_requested_window():
    rows = [_disk_charge(start=100, end=200)]
    scope = guard.provider_charge_temporal_scope(
        rows,
        100,
        200,
        local_day="test-day",
        timezone_name="UTC",
    )

    assert scope["exact_local_day"] is False
    assert scope["timestamps_fit_requested_window"] is True
    assert scope["scope"] == "provider_records_within_requested_local_day"
    assert scope["exact_local_day_status"] == "unproven_from_charge_records"
    assert scope["label"] == "provider_charge_records_not_exact_local_day"


def test_retained_storage_is_estimated_once_and_excludes_active_gpu_rows():
    retained = _disk_charge()
    retained_second_bucket = _disk_charge(amount=0.2, start=1789000000, end=1789000000)
    active = _disk_charge(instance_id=50192591, amount=0.634, gpu_amount=3.68, disk_rate=0.097)
    summary = guard.retained_storage_summary(
        [retained, retained_second_bucket, active],
        [
            {
                "id": 50208893,
                "actual_status": "stopped",
                "storage_total_cost": 0.028,
                "label": "retained-test-disk",
            }
        ],
    )

    assert summary["status"] == "verified_requested_instances_with_historical_fallback"
    assert summary["hourly_dollars"] == 0.028
    assert summary["daily_dollars"] == 0.672
    assert summary["historical_unverified_hourly_dollars"] == 0.097
    assert summary["currently_charged_dollars"] == 1.015
    assert summary["included_in_charged_dollars"] is True
    assert summary["add_to_projected_dollars"] is False
    assert summary["complete_live_reservation"] is False
    assert [record["instance_id"] for record in summary["records"]] == [50208893, 50192591]
    assert summary["records"][0]["current_binding_verified"] is True
    assert summary["records"][1]["current_binding_verified"] is False


def test_exact_instance_lookup_is_opt_in_and_binds_current_state(monkeypatch):
    calls = []

    def fake_request_json(url, _token):
        calls.append(url)
        return {
            "instances": {
                "id": 50208893,
                "actual_status": "exited",
                "cur_state": "stopped",
                "storage_total_cost": 0.028,
            }
        }

    monkeypatch.setattr(guard, "request_json", fake_request_json)
    resolved, lookups = guard.resolve_known_instances([50208893], "token")

    assert calls == ["https://console.vast.ai/api/v0/instances/50208893/"]
    assert resolved[0]["id"] == 50208893
    assert lookups[0]["verified"] is True

    summary = guard.retained_storage_summary(
        [_disk_charge()],
        resolved,
    )
    assert summary["status"] == "verified_requested_instances_with_historical_fallback"
    assert summary["daily_dollars"] == 0.672
    assert summary["historical_unverified_daily_estimate_dollars"] == 0.0


def test_verified_stopped_instances_use_current_rates_for_reservation():
    rows = [
        _disk_charge(instance_id=50208893, amount=0.181, disk_rate=0.028),
        _disk_charge(instance_id=50192591, amount=0.634, gpu_amount=3.68, disk_rate=0.097),
    ]
    summary = guard.retained_storage_summary(
        rows,
        [
            {"id": 50208893, "actual_status": "exited", "storage_total_cost": 0.028},
            {"id": 50192591, "actual_status": "stopped", "storage_total_cost": 0.097},
        ],
    )

    assert summary["hourly_dollars"] == 0.125
    assert summary["daily_dollars"] == 3.0
    assert summary["historical_unverified_daily_estimate_dollars"] == 0.0
    assert summary["complete_live_reservation"] is False
    assert all(record["current_binding_verified"] for record in summary["records"])


def test_main_labels_scope_and_does_not_double_count_storage(monkeypatch, tmp_path, capsys):
    rows = [_disk_charge()]

    def fake_request_json(url, _token):
        if "/v0/charges?" in url:
            return {"results": rows}
        if "/v0/users/current/" in url:
            return {"credit": 10.0}
        if "/v1/instances/" in url:
            return {"instances": []}
        raise AssertionError(f"unexpected URL: {url}")

    env_file = tmp_path / "vast.env"
    env_file.write_text("VAST_API_KEY=test-token\n", encoding="utf-8")
    monkeypatch.setattr(guard, "request_json", fake_request_json)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "vast_daily_budget_guard.py",
            "--env-file",
            str(env_file),
            "--reserve-dollars",
            "0.100",
        ],
    )

    assert guard.main() == 0
    output = json.loads(capsys.readouterr().out)
    assert output["charged_dollars_is_exact_local_day"] is False
    assert output["charged_dollars_scope"] == "provider_bucket_outside_requested_local_day"
    assert output["projected_dollars"] == 0.281
    reservation = output["retained_storage_reservation"]
    assert reservation["daily_dollars"] == 0.0
    assert reservation["historical_unverified_daily_estimate_dollars"] == 0.672
    assert reservation["complete_live_reservation"] is False
    assert reservation["add_to_projected_dollars"] is False
    assert reservation["currently_charged_dollars"] == 0.181


def test_future_storage_reserves_only_unbilled_remaining_utc_hours():
    from datetime import datetime, timezone
    now = datetime(2026, 9, 9, 13, 30, tzinfo=timezone.utc)
    storage = {'records': [
        {'instance_id': 1, 'current_binding_verified': True, 'reservation_eligible': True, 'hourly_dollars': .10},
        {'instance_id': 2, 'current_binding_verified': True, 'reservation_eligible': True, 'hourly_dollars': .025},
    ]}
    result = guard.remaining_utc_storage_reservation([_disk_charge(amount=100)], storage, [1, 2], now)
    assert result['hours_remaining'] == 10.5
    assert result['reserve_dollars'] == 1.3125
    assert result['billed_storage_added_again'] is False
    assert result['invoice_completeness_proven'] is False


def test_future_storage_refuses_stale_provider_bucket_and_unverified_rates():
    from datetime import datetime, timezone
    import pytest
    now = datetime(2026, 9, 9, 13, 30, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match='current UTC-day'):
        guard.remaining_utc_storage_reservation([_disk_charge(start=1788825600, end=1788825600)], {}, [1], now)
    with pytest.raises(ValueError, match='verified stopped-disk rate'):
        guard.remaining_utc_storage_reservation([_disk_charge()], {'records': [
            {'instance_id': 1, 'current_binding_verified': False, 'reservation_eligible': False, 'hourly_dollars': .01}
        ]}, [1], now)
    with pytest.raises(ValueError, match='explicit known'):
        guard.remaining_utc_storage_reservation([_disk_charge()], {'records': []}, [], now)


def test_future_storage_refuses_partial_or_nonfinite_rate_coverage():
    from datetime import datetime, timezone
    import pytest
    now = datetime(2026, 9, 9, tzinfo=timezone.utc)
    record = {'instance_id': 1, 'current_binding_verified': True, 'reservation_eligible': True, 'hourly_dollars': .1}
    with pytest.raises(ValueError, match='every requested ID'):
        guard.remaining_utc_storage_reservation([_disk_charge()], {'records': [record]}, [1, 2], now)
    record['hourly_dollars'] = float('nan')
    with pytest.raises(ValueError, match='invalid hourly rate'):
        guard.remaining_utc_storage_reservation([_disk_charge()], {'records': [record]}, [1], now)


def test_opt_in_future_storage_can_deny_otherwise_affordable_compute(monkeypatch, tmp_path, capsys):
    from datetime import datetime, timezone
    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 9, 9, 0, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(guard, 'datetime', FixedDateTime)
    env = tmp_path / 'empty.env'
    env.write_text('')
    monkeypatch.setenv('VAST_API_KEY', 'synthetic-test-token')
    def request(url, _token):
        if '/charges?' in url:
            return {'results': [_disk_charge(amount=1)]}
        if '/users/current/' in url:
            return {'credit': 100}
        if '/v1/instances/' in url:
            return {'instances': []}
        raise AssertionError(url)
    monkeypatch.setattr(guard, 'request_json', request)
    monkeypatch.setattr(guard, 'resolve_known_instances', lambda ids, token: ([
        {'id': 1, 'actual_status': 'stopped', 'storage_total_cost': .125}
    ], [{'verified': True}]))
    monkeypatch.setattr(sys, 'argv', ['guard', '--env-file', str(env), '--timezone', 'UTC',
                                   '--known-instance-id', '1', '--reserve-dollars', '2',
                                   '--reserve-remaining-utc-storage'])
    assert guard.main() == 3
    output = json.loads(capsys.readouterr().out)
    assert output['allowed'] is False
    assert output['future_utc_storage_reservation']['reserve_dollars'] == 3
    assert output['projected_dollars'] == 6
    assert output['charged_dollars'] == 1
