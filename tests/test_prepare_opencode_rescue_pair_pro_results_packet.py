import json

import scripts.prepare_opencode_rescue_pair_pro_results_packet_20260915 as packet


def test_curve_uses_observer_schema_and_reconstructs_official_points(tmp_path, monkeypatch):
    monkeypatch.setattr(packet, 'ROOT', tmp_path)
    run_id = 'arm'
    path = tmp_path / 'eval_out' / run_id / 'score_curve.jsonl'
    path.parent.mkdir(parents=True)
    row = {
        'checkpoint_unix': 1234.5,
        'elapsed_seconds_approx': 87.25,
        'complete_tasks': 2,
        'top1_hits': 2,
        'top2_hits': 3,
        'submission_sha256': 'abc',
        'task_rows': [
            {'task_id': 'one', 'query_count': 1, 'top1_hits': 1, 'top2_hits': 1},
            {'task_id': 'two', 'query_count': 2, 'top1_hits': 1, 'top2_hits': 2},
        ],
    }
    path.write_text(json.dumps(row) + '\n')

    assert packet.curve(run_id) == [{
        'elapsed_seconds_approx': 87.25,
        'checkpoint_unix': 1234.5,
        'complete_tasks': 2,
        'top1_hits': 2,
        'top2_hits': 3,
        'official_top1_points': 1.5,
        'official_top2_points': 2.0,
        'submission_sha256': 'abc',
    }]
