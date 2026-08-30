from create_opencode_qwen38_fp8_tp4_holdout15_notebook import (
    EASY4,
    _server_cell,
    _settings_source,
    build_notebook,
)


def test_corrected_l4_envelope_has_prompt_headroom_and_real_precommit_timeout():
    settings = _settings_source()
    server = "".join(_server_cell()["source"])

    assert "ENSEMBLE_OPENCODE_CONCURRENCY = 4" in settings
    assert "ENSEMBLE_OPENCODE_SERVER_CONTEXT_SIZE = 65536" in settings
    assert "ENSEMBLE_OPENCODE_OUTPUT_LIMIT = 32768" in settings
    assert "ENSEMBLE_OPENCODE_PRECOMMIT_TIMEOUT = 3600" in settings
    assert "ENSEMBLE_OPENCODE_STAGE_TIMEOUT = 3600" in settings
    assert "TOTAL_RUN_SECONDS = 72 * 60" in settings
    assert all(f'"{task_id}"' in settings for task_id in EASY4)
    assert '"221dfab4"' not in settings
    assert '"--max-model-len", "65536"' in server
    assert '"--max-num-seqs", "4"' in server
    assert '== 65536' in server
    assert '"reasoning_effort": "xhigh"' in server
    assert "xhigh template smoke failed" in server


def test_notebook_description_matches_corrected_runtime():
    notebook = build_notebook()
    intro = "".join(notebook["cells"][0]["source"])
    runtime = "".join(notebook["cells"][-1]["source"])

    assert "strict easy4" in intro
    assert "65K/c4" in intro
    assert "32K generation envelope" in intro
    assert "not a holdout15 score estimate" in intro
    assert 'for disposable_name in (".cache", ".home", ".local", ".tmp")' in runtime
    assert "shutil.rmtree(runtime_dir, ignore_errors=True)" in runtime
    assert ".sandbox" in runtime
