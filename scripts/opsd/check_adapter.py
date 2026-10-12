#!/usr/bin/env python3
"""Prove a trained, renamed, non-zero adapter affects NVFP4+MTP and improves BOTH complete smoke targets."""
import argparse
import json
import math
import urllib.request
from pathlib import Path
import sys
import os
import statistics
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.opsd.common import SCHEMA, file_hash, load_panel, now, output_path, read_json, write_json


def validate_rank(training, config, server):
    """C1d r32 and C1e r16 must bind training, adapter and serving rank exactly."""
    rank = config.get("r")
    if rank not in (16, 32) or training.get("rank") != rank or training.get("kernel_profile") != "torch_segmented":
        raise ValueError("Checkpoint rank/kernel does not match its adapter config")
    argv = server.get("server_argv") or []
    if "--max-lora-rank" not in argv or argv[argv.index("--max-lora-rank") + 1] != str(rank):
        raise ValueError("Server max LoRA rank does not match the checked checkpoint")


def difference_stats(differences):
    values = sorted(differences)
    quantile = lambda p: values[max(0, math.ceil(p * len(values)) - 1)]
    absolute = sorted(abs(x) for x in values)
    return {"count": len(values), "signed_mean": statistics.mean(values),
            "signed_min": values[0], "signed_p01": quantile(.01), "signed_median": statistics.median(values),
            "signed_p90": quantile(.9), "signed_p99": quantile(.99), "signed_max": values[-1],
            "absolute_mean": statistics.mean(absolute), "absolute_median": statistics.median(absolute),
            "absolute_p90": absolute[max(0, math.ceil(.9 * len(absolute)) - 1)],
            "absolute_p99": absolute[max(0, math.ceil(.99 * len(absolute)) - 1)], "absolute_max": absolute[-1]}


def actual_logprobs(response, ids):
    values = response["choices"][0]["prompt_logprobs"]
    if len(values) != len(ids):
        raise ValueError("Server returned an incomplete prompt_logprobs array")
    out = []
    for i, (token, entry) in enumerate(zip(ids, values)):
        if i == 0 and entry is None:
            out.append(None); continue
        if not isinstance(entry, dict):
            raise ValueError("Missing actual-token logprob")
        value = entry.get(str(token), entry.get(token))
        if not isinstance(value, dict) or not math.isfinite(value.get("logprob", float("nan"))):
            raise ValueError("Logprob dictionary omits the actual prompt token")
        out.append(value["logprob"])
    return out


def compare_row(row, base, repeated_base, adapter):
    if not (len(row["input_ids"]) == len(row["loss_mask"]) == len(base) == len(repeated_base) == len(adapter)):
        raise ValueError("Row/logprob lengths differ; zip truncation would conceal missing targets")
    positions = [i for i, x in enumerate(row["loss_mask"]) if x and i > 0]
    if not positions or any(v[i] is None for i in positions for v in (base, repeated_base, adapter)):
        raise ValueError("Missing supervised target logprobs")
    mean = lambda xs: sum(xs) / len(xs)
    noise = mean([abs(base[i] - repeated_base[i]) for i in positions])
    delta = mean([abs(base[i] - adapter[i]) for i in positions])
    gain = mean([adapter[i] - base[i] for i in positions])
    return {"task": row["task"], "test_index": row["test_index"], "tokens": len(base),
            "target_tokens": len(positions), "base_target_sum_logprob": sum(base[i] for i in positions),
            "adapter_target_sum_logprob": sum(adapter[i] for i in positions),
            "target_mean_logprob_gain": gain, "mean_abs_diff": delta, "base_repeat_mean_abs_diff": noise,
            "adapter_minus_base": difference_stats([adapter[i] - base[i] for i in positions]),
            "repeat_minus_base": difference_stats([repeated_base[i] - base[i] for i in positions]),
            "passed": delta > max(1e-3, 5 * noise) and gain > 0}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", required=True); ap.add_argument("--base-model", default="qwen38-nvfp4")
    ap.add_argument("--adapter-model", default="opsd"); ap.add_argument("--adapter", required=True)
    ap.add_argument("--rows", required=True); ap.add_argument("--training-dir", required=True)
    ap.add_argument("--server-receipt", required=True); ap.add_argument("--panel", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--purpose", choices=["overfit", "deployment"], default="overfit")
    ap.add_argument("--source-adapter", help="Unrenamed checkpoint; default TRAINING_DIR/final")
    ap.add_argument("--trainer-logprobs", help="Optional raw BF16 base target vectors for same-token numerical parity")
    ap.add_argument("--control-allow-no-loss-gain", action="store_true",
                    help="C1f control only: retain all application checks without requiring held-out loss gain")
    a = ap.parse_args(); out = output_path(a.out)
    if a.control_allow_no_loss_gain and a.purpose != "deployment":
        ap.error("The control loss-gain waiver is only for deployment")
    rows = [json.loads(l) for l in Path(a.rows).read_text().splitlines() if l.strip()]
    if len(rows) != 2 or len({r["task"] for r in rows}) != 2:
        raise ValueError("Proof requires the two complete audited rows from different training tasks")
    manifest, tasks, solutions = load_panel(a.panel)
    if not {r["task"] for r in rows} <= set(manifest["roles"]["train"]):
        raise ValueError("Proof rows must be in the training role")
    training = read_json(Path(a.training_dir) / "training_receipt.json")
    if a.purpose == "overfit":
        if (training.get("step") != 10 or training.get("overfit_two") is not True
                or training.get("rows_file_sha256") != file_hash(a.rows)):
            raise ValueError("Not the required ten-step overfit-two checkpoint")
    else:
        if training.get("task_disjoint") is not True or (training.get("passed_loss_gate") is not True
                and not a.control_allow_no_loss_gain):
            raise ValueError("Deployment requires the task-disjoint loss gate")
        if file_hash(training["rows_file"]) != training["rows_file_sha256"]:
            raise ValueError("Training rows changed")
        trained = {r["candidate_sha256"]: r for r in map(json.loads, Path(training["rows_file"]).read_text().splitlines())}
        if any(r["candidate_sha256"] not in trained or trained[r["candidate_sha256"]]["input_ids"] != r["input_ids"]
               or trained[r["candidate_sha256"]]["loss_mask"] != r["loss_mask"]
               for r in rows):
            raise ValueError("Deployment check rows were not used in training")
    server = read_json(a.server_receipt)
    validate_rank(training, read_json(Path(a.adapter) / "adapter_config.json"), server)
    if (server.get("base_url") != a.base_url or server.get("image") != "vllm/vllm-openai:v0.30.0"
            or server.get("quantization") != "compressed-tensors" or server.get("mtp_tokens") != 2
            or server.get("enable_lora") is not True or server.get("kv_cache_dtype") != "auto"
            or server.get("attention_backend") != "default" or server.get("adapter") != str(Path(a.adapter).resolve())):
        raise ValueError("Server receipt does not bind this renamed adapter to the required NVFP4+MTP stack")
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    from safetensors.torch import load_file
    import torch
    torch.set_num_threads(8)
    tensors = load_file(str(Path(a.adapter) / "adapter_model.safetensors"), device="cpu")
    if not tensors or not all(".language_model.layers." in k for k in tensors):
        raise ValueError("Adapter was not renamed for vLLM")
    nonzero_b = sum(int(v.count_nonzero()) for k, v in tensors.items() if "lora_B" in k)
    if not nonzero_b:
        raise ValueError("Null adapter: every LoRA B tensor is zero")
    source = Path(a.source_adapter) if a.source_adapter else Path(a.training_dir) / "final"
    if a.purpose == "overfit" and source.resolve() != Path(a.training_dir).resolve() / "final":
        raise ValueError("The ten-step proof must serve the final ten-step checkpoint")
    allowed_sources = {Path(a.training_dir).resolve() / "final", Path(a.training_dir).resolve() / "best"}
    if a.control_allow_no_loss_gain and training.get("step") == 27:
        allowed_sources.add(Path(a.training_dir).resolve() / "step_27")
    if source.resolve() not in allowed_sources:
        raise ValueError("Source checkpoint must belong to this training run")
    original = load_file(str(source / "adapter_model.safetensors"), device="cpu")
    renamed = {k.replace("base_model.model.model.layers.", "base_model.model.model.language_model.layers.", 1): v
               for k, v in original.items()}
    if set(renamed) != set(tensors) or not all(torch.equal(v, tensors[k]) for k, v in renamed.items()):
        raise ValueError("Served adapter is not the renamed trained checkpoint")
    if file_hash(source / "adapter_config.json") != file_hash(Path(a.adapter) / "adapter_config.json"):
        raise ValueError("Served adapter configuration differs from its trained checkpoint")

    def lp(model, row):
        body = {"model": model, "prompt": row["input_ids"], "max_tokens": 1, "prompt_logprobs": 0,
                "temperature": 0, "seed": 20261010}
        request = urllib.request.Request(a.base_url + "/v1/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=600) as response:
            return actual_logprobs(json.load(response), row["input_ids"])

    vectors, values = [], []
    trainer = {r["candidate_sha256"]: r for r in read_json(a.trainer_logprobs)} if a.trainer_logprobs else {}
    for row in rows:
        base, repeated, adapted = lp(a.base_model, row), lp(a.base_model, row), lp(a.adapter_model, row)
        value = compare_row(row, base, repeated, adapted)
        positions = [i for i, m in enumerate(row["loss_mask"]) if m and i > 0]
        if trainer:
            trained = trainer[row["candidate_sha256"]]
            if trained["positions"] != positions or len(trained["logprobs"]) != len(positions):
                raise ValueError("Trainer and server logprob positions differ")
            value["nvfp4_server_minus_bf16_trainer_base"] = difference_stats([
                base[i] - v for i, v in zip(positions, trained["logprobs"])])
        vectors.append({"candidate_sha256": row["candidate_sha256"], "positions": positions,
                        "base": [base[i] for i in positions], "repeated_base": [repeated[i] for i in positions],
                        "adapter": [adapted[i] for i in positions]})
        values.append(value)
    vector_path = out.with_name("raw_logprob_vectors.json")
    write_json(vector_path, vectors)
    result = {"schema": SCHEMA, "created_ct": now(), "purpose": a.purpose, "passed": all(r["passed"] for r in values),
              "rows_file_sha256": file_hash(a.rows), "adapter_sha256": file_hash(Path(a.adapter) / "adapter_model.safetensors"),
              "server_receipt_sha256": file_hash(a.server_receipt), "training_receipt_sha256": file_hash(
                  Path(a.training_dir) / "training_receipt.json"), "nonzero_b_elements": nonzero_b,
              "panel_task_ids_sha256": manifest["task_ids_sha256"], "rows": values}
    result.update(logprob_distribution="raw normalized prompt logprobs; no temperature/top-k/top-p transformation",
                  raw_vectors_sha256=file_hash(vector_path),
                  trainer_logprobs_sha256=file_hash(a.trainer_logprobs) if a.trainer_logprobs else None,
                  control_allow_no_loss_gain=a.control_allow_no_loss_gain,
                  training_passed_loss_gate=training.get("passed_loss_gate"), source_adapter=str(source))
    write_json(out, result); print(json.dumps(result))
    if not result["passed"]:
        raise SystemExit("STOP: adapter unchanged or at least one trained target likelihood failed to improve")


if __name__ == "__main__":
    main()
