from create_opencode_qwen38_fp8_tp2x2_easy4_notebook import build_notebook


def _source(cell: dict) -> str:
    value = cell.get("source", "")
    return "".join(value) if isinstance(value, list) else str(value)


def test_tp2x2_easy4_notebook_has_exact_topology_and_task_panel() -> None:
    notebook = build_notebook()
    joined = "\n".join(_source(cell) for cell in notebook["cells"])

    for task_id in ("332f06d7", "8f215267", "53fb4810", "7666fa5d"):
        assert task_id in joined
    for excluded in ("221dfab4", "2d0172a1", "446ef5d2", "e12f9a14"):
        assert excluded not in joined

    assert 'server_specs = (("0,1", 8085), ("2,3", 8086))' in joined
    assert joined.count('"--tensor-parallel-size", "2"') == 1
    assert joined.count('"--max-model-len", "65536"') == 1
    assert joined.count('"--kv-cache-memory", "3489660928"') == 1
    assert joined.count('"--kv-cache-dtype", "fp8_e4m3"') == 1
    assert joined.count('"--max-num-seqs", "3"') == 1
    assert joined.count('"--max-num-batched-tokens", "8192"') == 1
    assert joined.count('"--disable-custom-all-reduce"') == 1
    assert '"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"' in joined
    assert '"--gpu-memory-utilization", "0.95"' not in joined
    assert '"endpoints": endpoints' in joined
    assert 'ENSEMBLE_OPENCODE_SERVER_COUNT = 2' in joined
    assert 'ENSEMBLE_OPENCODE_CONCURRENCY = 4' in joined
    assert 'ENSEMBLE_OPENCODE_CONTEXT_SIZE = 65536' in joined
    assert 'ENSEMBLE_OPENCODE_SERVER_CONTEXT_SIZE = 65536' in joined
    assert 'ENSEMBLE_OPENCODE_OUTPUT_LIMIT = 28672' in joined
    assert 'ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT = 28672' in joined
    assert 'ENSEMBLE_OPENCODE_OUTPUT_LIMIT = 32768' not in joined
    assert 'ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT = 30720' not in joined
    assert 'TOTAL_RUN_SECONDS = 100 * 60' in joined
    assert 'FINAL_BUFFER_SECONDS = 5 * 60' in joined
    assert "--speculative-config" not in joined
    assert "--enable-prefix-caching" not in joined


def test_tp2x2_easy4_runtime_cell_compiles() -> None:
    notebook = build_notebook()
    compile(_source(notebook["cells"][4]), "<tp2x2-easy4-runtime>", "exec")
