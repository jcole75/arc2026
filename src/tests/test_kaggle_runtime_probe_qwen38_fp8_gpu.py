from pathlib import Path

from scripts import kaggle_runtime_probe_qwen38_fp8_gpu as probe


def test_server_command_separates_baseline_from_mtp_challenger():
    model = Path("/kaggle/input/qwen38-fp8")

    baseline = probe.server_command(model, 0)
    mtp = probe.server_command(model, 1, speculative_tokens=1)

    assert baseline[baseline.index("--port") + 1] == "8000"
    assert mtp[mtp.index("--port") + 1] == "8001"
    assert "--tensor-parallel-size" in baseline
    assert baseline[baseline.index("--tensor-parallel-size") + 1] == "2"
    assert "--max-num-seqs" in baseline
    assert baseline[baseline.index("--max-num-seqs") + 1] == "8"
    assert "--max-model-len" in baseline
    assert baseline[baseline.index("--max-model-len") + 1] == "16384"
    assert "--speculative-config" not in baseline
    assert mtp[mtp.index("--speculative-config") + 1] == (
        '{"method":"mtp","num_speculative_tokens":1}'
    )


def test_server_command_supports_tp4_32k_c8_challenger():
    command = probe.server_command(
        Path("/kaggle/input/qwen38-fp8"),
        0,
        tensor_parallel_size=4,
        max_model_len=32768,
        max_num_seqs=8,
    )

    assert command[command.index("--tensor-parallel-size") + 1] == "4"
    assert command[command.index("--max-model-len") + 1] == "32768"
    assert command[command.index("--max-num-seqs") + 1] == "8"
    assert "--speculative-config" not in command


def test_server_command_supports_matched_tp2x2_32k_c4_challenger():
    command = probe.server_command(
        Path("/kaggle/input/qwen38-fp8"),
        1,
        tensor_parallel_size=2,
        max_model_len=32768,
        max_num_seqs=4,
    )

    assert command[command.index("--port") + 1] == "8001"
    assert command[command.index("--tensor-parallel-size") + 1] == "2"
    assert command[command.index("--max-model-len") + 1] == "32768"
    assert command[command.index("--max-num-seqs") + 1] == "4"
    assert "--speculative-config" not in command


def test_run_topology_rejects_shapes_that_do_not_consume_four_gpus():
    try:
        probe.run_topology(
            Path("/kaggle/input/qwen38-fp8"),
            label="invalid",
            replica_count=1,
            tensor_parallel_size=2,
        )
    except ValueError as exc:
        assert "exactly four L4 GPUs" in str(exc)
    else:
        raise AssertionError("invalid four-GPU topology was accepted")


def test_accepted_completion_requires_exact_json_values():
    assert probe.accepted_completion('{"ordinal":2,"checksum":37}', 2)
    assert probe.accepted_completion(
        '```json\n{"ordinal":2,"checksum":37}\n```', 2
    )
    assert not probe.accepted_completion('{"ordinal":2,"checksum":38}', 2)
    assert not probe.accepted_completion("ordinal=2 checksum=37", 2)
    assert not probe.accepted_completion(None, 2)
