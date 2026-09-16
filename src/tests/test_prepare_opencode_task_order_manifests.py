import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import prepare_opencode_task_order_manifests as builder  # noqa: E402
import run_nvarc_opencode_fallback as runner  # noqa: E402


def test_builds_deterministic_complementary_label_free_orders(tmp_path):
    challenges_path = tmp_path / "challenges.json"
    challenges_path.write_text(json.dumps({task_id: {} for task_id in "abcdef"}))
    random_manifest, reverse_manifest = builder.build_manifests(challenges_path, 17)

    assert random_manifest["task_ids"] == list(reversed(reverse_manifest["task_ids"]))
    assert set(random_manifest["task_ids"]) == set("abcdef")
    assert random_manifest["task_ids"] == builder.build_manifests(challenges_path, 17)[0]["task_ids"]
    assert random_manifest["challenges_sha256"] == hashlib.sha256(challenges_path.read_bytes()).hexdigest()
    assert random_manifest["query_outputs_read"] is False
    assert random_manifest["scores_read"] is False
    assert random_manifest["outcomes_read"] is False

    for name, payload in (("random.json", random_manifest), ("reverse.json", reverse_manifest)):
        path = tmp_path / name
        path.write_text(json.dumps(payload))
        task_ids, receipt = runner.load_explicit_job_order(path, challenges_path)
        assert task_ids == payload["task_ids"]
        assert receipt["order_role"] == payload["order_role"]
