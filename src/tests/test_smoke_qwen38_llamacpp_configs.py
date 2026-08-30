from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from smoke_qwen38_llamacpp_configs import CONFIGS, server_command  # noqa: E402


def args():
    return argparse.Namespace(
        llama_server=Path("/runtime/llama-server"),
        model=Path("/models/qwen.gguf"),
        port=8090,
        model_id="qwen",
        threads=4,
        parallel=1,
    )


def test_l4_primary_smoke_config_has_full_context_q8_and_mtp2():
    command = server_command(args(), CONFIGS["q8_ctx65k_mtp2"])
    assert command[command.index("--ctx-size") + 1] == "65536"
    assert command[command.index("--cache-type-k") + 1] == "q8_0"
    assert command[command.index("--cache-type-v") + 1] == "q8_0"
    assert command[command.index("--spec-draft-n-max") + 1] == "2"
    assert command[command.index("--parallel") + 1] == "1"


def test_no_mtp_control_really_omits_speculative_flags():
    command = server_command(args(), CONFIGS["q8_ctx65k_no_mtp"])
    assert "--spec-type" not in command
    assert "--spec-draft-n-max" not in command


def test_speed_matrix_controls_mtp_depth_and_ubatch_independently():
    mtp4 = server_command(args(), CONFIGS["q8_ctx65k_mtp4"])
    ub1024 = server_command(args(), CONFIGS["q8_ctx65k_mtp2_ub1024"])
    assert mtp4[mtp4.index("--spec-draft-n-max") + 1] == "4"
    assert mtp4[mtp4.index("--ubatch-size") + 1] == "512"
    assert ub1024[ub1024.index("--spec-draft-n-max") + 1] == "2"
    assert ub1024[ub1024.index("--ubatch-size") + 1] == "1024"


def test_parallel2_fit_keeps_two_full_contexts_without_forcing_all_layers():
    parallel_args = args()
    parallel_args.parallel = 2
    command = server_command(parallel_args, CONFIGS["q8_ctx131k_mtp2_fit"])
    assert command[command.index("--ctx-size") + 1] == "131072"
    assert command[command.index("--parallel") + 1] == "2"
    assert command[command.index("--cache-type-k") + 1] == "q8_0"
    assert command[command.index("--cache-type-v") + 1] == "q8_0"
    assert command[command.index("--spec-draft-n-max") + 1] == "2"
    assert command[command.index("--fit-target") + 1] == "256"
    assert "--n-gpu-layers" not in command


def test_parallel2_coverage_arms_keep_requested_slot_and_kv_contracts():
    parallel_args = args()
    parallel_args.parallel = 2
    q8_shorter = server_command(parallel_args, CONFIGS["q8_ctx114k_mtp2"])
    q5_full = server_command(parallel_args, CONFIGS["q5_ctx131k_mtp2"])
    assert q8_shorter[q8_shorter.index("--ctx-size") + 1] == "114688"
    assert q8_shorter[q8_shorter.index("--parallel") + 1] == "2"
    assert q8_shorter[q8_shorter.index("--cache-type-k") + 1] == "q8_0"
    assert q5_full[q5_full.index("--ctx-size") + 1] == "131072"
    assert q5_full[q5_full.index("--cache-type-k") + 1] == "q5_1"
    assert q5_full[q5_full.index("--cache-type-v") + 1] == "q5_1"


def test_backend_sampling_arm_changes_only_the_requested_server_flag():
    baseline = server_command(args(), CONFIGS["q8_ctx65k_mtp2"])
    backend_sampling = server_command(args(), CONFIGS["q8_ctx65k_mtp2_backend_sampling"])
    assert backend_sampling == [*baseline, "--backend-sampling"]


def test_cuda_graph_arm_records_environment_without_changing_command():
    baseline = server_command(args(), CONFIGS["q8_ctx65k_mtp2"])
    graph = CONFIGS["q8_ctx65k_mtp2_graph_opt"]
    assert server_command(args(), graph) == baseline
    assert graph["environment"] == {"GGML_CUDA_GRAPH_OPT": "1"}
