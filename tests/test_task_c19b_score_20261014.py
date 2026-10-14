"""C19b cannot turn missing/reset counters into valid throughput evidence."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import task_c19b_score_20261014 as score


def write_series(root, bodies):
    (root/"metrics.jsonl").write_text("".join(json.dumps(dict(unix=100+30*i, metrics=body))+"\n"
                                                  for i,body in enumerate(bodies)))


def test_missing_generation_counter_is_unmeasured(tmp_path):
    write_series(tmp_path,["vllm:num_requests_running 8\n"]*2)
    assert score.counters(tmp_path)["status"]=="unmeasured"


def test_reset_cannot_be_reported_as_throughput(tmp_path):
    write_series(tmp_path,["vllm:generation_tokens_total 900\n","vllm:generation_tokens_total 30\n"])
    result=score.counters(tmp_path)
    assert result["status"]=="counter_reset" and result["aggregate_tok_s"] is None


def test_labelled_counter_delta_includes_unfinished_generation(tmp_path):
    write_series(tmp_path,[f'vllm:generation_tokens_total{{engine="0"}} {value}\n' for value in (100,700)])
    result=score.counters(tmp_path)
    assert result["generated_tokens"]==600 and result["aggregate_tok_s"]==20
