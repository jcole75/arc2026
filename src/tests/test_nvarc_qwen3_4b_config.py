import importlib


def test_nvarc_qwen3_4b_uses_original_notebook_batch_defaults(monkeypatch):
    from src.modules.config import env as env_mod

    monkeypatch.setattr(env_mod, "_ENV", {}, raising=False)
    for name in (
        "NVARC_EVAL_BATCH_SIZE",
        "NVARC_NOTEBOOK_DFS_BATCH_SIZE",
        "NVARC_NOTEBOOK_RERANK_SCORE_BATCH_SIZE",
    ):
        monkeypatch.delenv(name, raising=False)

    module = importlib.import_module("src.modules.config.model_configs.nvarc_qwen3_4b")
    module = importlib.reload(module)

    inference = module.MODEL_CONFIG["inference"]
    assert inference["eval_batch_size"] == 4
    assert inference["nvarc_notebook_dfs_batch_size"] == 4
    assert inference["nvarc_notebook_rerank_score_batch_size"] == 4


def test_nvarc_qwen3_4b_honors_fused_optimizer_and_mixed_precision_env(monkeypatch):
    monkeypatch.setenv("NVARC_OPTIM", "adamw_torch_fused")
    monkeypatch.setenv("NVARC_USE_MIXED_PRECISION", "true")
    monkeypatch.delenv("NVARC_USE_BF16", raising=False)

    module = importlib.import_module("src.modules.config.model_configs.nvarc_qwen3_4b")
    module = importlib.reload(module)

    training = module.MODEL_CONFIG["training"]
    assert training["optimizer"] == "adamw_torch_fused"
    assert training["use_bf16"] is True


def test_nvarc_qwen3_4b_splits_ttt_and_inference_support_caps(monkeypatch):
    monkeypatch.setenv("NVARC_MAX_SUPPORT_PAIRS", "3")
    monkeypatch.setenv("NVARC_MAX_TTT_SUPPORT_PAIRS", "2")
    monkeypatch.setenv("NVARC_MAX_INFERENCE_SUPPORT_PAIRS", "1")

    module = importlib.import_module("src.modules.config.model_configs.nvarc_qwen3_4b")
    module = importlib.reload(module)

    training = module.MODEL_CONFIG["training"]
    inference = module.MODEL_CONFIG["inference"]
    assert training["nvarc_notebook_max_support_pairs"] == 3
    assert training["nvarc_notebook_max_ttt_support_pairs"] == 2
    assert inference["nvarc_notebook_max_inference_support_pairs"] == 1


def test_nvarc_qwen3_4b_can_preserve_tasks_for_a_later_ensemble_model(monkeypatch):
    monkeypatch.setenv("NVARC_CONFIDENCE_FILTER_ENABLED", "false")

    module = importlib.import_module("src.modules.config.model_configs.nvarc_qwen3_4b")
    module = importlib.reload(module)

    assert module.MODEL_CONFIG["inference"]["confidence_filter_enabled"] is False


def test_nvarc_qwen3_4b_exposes_qwen_giotto_agreement_guards(monkeypatch):
    monkeypatch.setenv("NVARC_CONSENSUS_QWEN_GIOTTO_AGREEMENT_TOP_K", "6")
    monkeypatch.setenv("NVARC_CONSENSUS_QWEN_GIOTTO_MIN_OCCURRENCE", "7")

    module = importlib.import_module("src.modules.config.model_configs.nvarc_qwen3_4b")
    module = importlib.reload(module)

    consensus = module.MODEL_CONFIG["inference"]["consensus_synthesis"]
    assert consensus["qwen_giotto_agreement_qwen_top_k"] == 6
    assert consensus["qwen_giotto_min_occurrence_count"] == 7
