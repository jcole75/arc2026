from __future__ import annotations

import importlib.metadata
import sys
from types import SimpleNamespace

from modules import pipeline_orchestrator as po
from modules import distributed_executor as de
from modules.distributed_executor import _training_worker_argv
from modules.lora_training_worker import _clear_peft_runtime_state
from modules.peft_compat import disable_incompatible_torchao_for_peft


def _mc(settings: dict) -> po.ModelContext:
    def _get(name: str, section: str | None = None, default=None):
        block = settings.get(section or "general", {}) if isinstance(settings, dict) else {}
        return block.get(name, default) if isinstance(block, dict) else default

    return po.ModelContext(
        model_idx=0,
        model_path="/models/adapter",
        model_basename="adapter",
        settings=settings,
        get=_get,
        is_causal=False,
        is_coda=False,
        ttt_enabled=True,
        airv_enabled=True,
        self_ensemble_runs=1,
        task_group_size=_get("task_group_size", "training", 1),
        group_itemized_test_items=True,
        model_averaging=False,
        ensemble={},
        scaling_enabled_for_model=False,
        prompt_general_prefix="",
        prompt_refine_prefix="",
        prompt_format="digits_holdout",
        power_sampling_cfg=None,
    )


def test_training_worker_argv_preserves_lora_repeat_args():
    argv = _training_worker_argv(
        "/m",
        "/data",
        "/reload",
        {
            "use_lora": True,
            "save_adapter_only": True,
            "learning_rate": 1e-4,
            "lora_target_modules": ["q_proj", "v_proj"],
            "lora_modules_to_save": ["embed_tokens"],
            "run_id": "smoke",
            "save_steps": 0,
            "save_strategy": "no",
        },
    )

    assert "--use_lora" in argv
    assert "--save_adapter_only" in argv
    assert argv.count("--lora_target_modules") == 2
    assert argv.count("--lora_modules_to_save") == 1
    assert argv[argv.index("--learning_rate") + 1] == "0.0001"
    assert argv[argv.index("--run_id") + 1] == "smoke"
    assert argv[argv.index("--save_steps") + 1] == "0"
    assert argv[argv.index("--save_strategy") + 1] == "no"


def test_persistent_lora_ttt_gate_accepts_grouped_adapter_lora(monkeypatch):
    monkeypatch.setattr(po.config, "USE_FLAX", False)
    monkeypatch.setattr(
        po,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 4)),
    )
    settings = {
        "general": {
            "fast_backend": "transformers",
            "use_notebook_runner": False,
        },
        "training": {
            "task_group_size": 1,
            "num_processes": 1,
            "save_adapter_only": True,
            "lora": {"enabled": True},
        },
    }

    ok, reason = po._should_use_persistent_lora_ttt(_mc(settings))

    assert ok is True
    assert "compatible" in reason


def test_persistent_lora_ttt_gate_accepts_single_gpu_without_inference_reservation(monkeypatch):
    monkeypatch.setenv("ARC_PERSISTENT_LORA_RESERVE_GPU_FOR_INFERENCE", "0")
    monkeypatch.setattr(po.config, "USE_FLAX", False)
    monkeypatch.setattr(
        po,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1)),
    )
    settings = {
        "general": {
            "fast_backend": "transformers",
            "use_notebook_runner": False,
        },
        "training": {
            "task_group_size": 1,
            "num_processes": 1,
            "save_adapter_only": True,
            "lora": {"enabled": True},
        },
    }

    ok, reason = po._should_use_persistent_lora_ttt(_mc(settings))

    assert ok is True
    assert "compatible" in reason


def test_persistent_lora_ttt_gate_rejects_multi_process(monkeypatch):
    monkeypatch.setattr(po.config, "USE_FLAX", False)
    monkeypatch.setattr(
        po,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 4)),
    )
    settings = {
        "general": {
            "fast_backend": "transformers",
            "use_notebook_runner": False,
        },
        "training": {
            "task_group_size": 1,
            "num_processes": 4,
            "save_adapter_only": True,
            "lora": {"enabled": True},
        },
    }

    ok, reason = po._should_use_persistent_lora_ttt(_mc(settings))

    assert ok is False
    assert "num_processes=4" in reason


def test_ttt_checkpoint_args_disable_intermediate_checkpoints_by_default(monkeypatch):
    monkeypatch.delenv("ARC_TTT_INTERMEDIATE_CHECKPOINTS", raising=False)
    monkeypatch.setattr(po.config, "SAVE_STEPS", None)
    args = {"per_device_train_batch_size": 1, "gradient_accumulation_steps": 2, "num_train_epochs": 1}

    save_steps = po._configure_ttt_checkpoint_args(args, 500, _mc({}))

    assert save_steps is None
    assert args["save_strategy"] == "no"
    assert args["save_steps"] == 0


def test_ttt_checkpoint_args_honor_global_save_steps(monkeypatch):
    monkeypatch.delenv("ARC_TTT_INTERMEDIATE_CHECKPOINTS", raising=False)
    monkeypatch.setattr(po.config, "SAVE_STEPS", 200)
    args = {"per_device_train_batch_size": 1, "gradient_accumulation_steps": 2, "num_train_epochs": 1}

    save_steps = po._configure_ttt_checkpoint_args(args, 500, _mc({}))

    assert save_steps == 200
    assert args["save_strategy"] == "steps"
    assert args["save_steps"] == 200


def test_ttt_checkpoint_args_can_opt_into_derived_interval(monkeypatch):
    monkeypatch.setenv("ARC_TTT_INTERMEDIATE_CHECKPOINTS", "1")
    monkeypatch.setattr(po.config, "SAVE_STEPS", None)
    args = {"per_device_train_batch_size": 1, "gradient_accumulation_steps": 2, "num_train_epochs": 1}

    save_steps = po._configure_ttt_checkpoint_args(args, 500, _mc({}))

    assert save_steps == 125
    assert args["save_strategy"] == "steps"
    assert args["save_steps"] == 125


def test_ttt_checkpoint_args_honor_ttt_save_steps(monkeypatch):
    monkeypatch.delenv("ARC_TTT_INTERMEDIATE_CHECKPOINTS", raising=False)
    monkeypatch.setattr(po.config, "SAVE_STEPS", None)
    args = {"per_device_train_batch_size": 1, "gradient_accumulation_steps": 2, "num_train_epochs": 1}
    settings = {"training": {"ttt_save_steps": 50}}

    save_steps = po._configure_ttt_checkpoint_args(args, 500, _mc(settings))

    assert save_steps == 50
    assert args["save_strategy"] == "steps"
    assert args["save_steps"] == 50


def test_ttt_oom_batch_backoff_preserves_effective_batch(monkeypatch):
    monkeypatch.delenv("ARC_TTT_OOM_BATCH_BACKOFF", raising=False)
    args = {"per_device_train_batch_size": 2, "gradient_accumulation_steps": 1}

    retry_args = po._build_ttt_oom_batch_backoff_args(
        args,
        RuntimeError("CUDA out of memory"),
        _mc({}),
    )

    assert retry_args is not None
    assert retry_args["per_device_train_batch_size"] == 1
    assert retry_args["train_batch_size"] == 1
    assert retry_args["gradient_accumulation_steps"] == 2
    assert args["per_device_train_batch_size"] == 2


def test_ttt_oom_batch_backoff_can_be_disabled(monkeypatch):
    monkeypatch.setenv("ARC_TTT_OOM_BATCH_BACKOFF", "0")
    args = {"per_device_train_batch_size": 2, "gradient_accumulation_steps": 1}

    retry_args = po._build_ttt_oom_batch_backoff_args(
        args,
        RuntimeError("CUDA out of memory"),
        _mc({}),
    )

    assert retry_args is None


def test_grouped_self_ensemble_schedule_can_repeat_each_group():
    groups = [["a"], ["b"], ["c"]]

    legacy_schedule = po._prepare_task_group_schedule(groups, 2)
    repeated_schedule = po._prepare_task_group_schedule(
        groups,
        2,
        repeat_groups_per_self_ensemble=True,
    )

    assert legacy_schedule == [0, 1, 2]
    assert repeated_schedule == [0, 1, 2, 0, 1, 2]


def test_persistent_lora_session_excludes_reserved_gpu(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(de, "torch", SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 4)))
    session = de.PersistentLoraTrainingSession()
    session._reserved_cuda_visible_devices = "0"

    try:
        assert session.inference_cuda_visible_devices() == "1,2,3"
    finally:
        session.close()


def test_persistent_lora_session_can_pin_explicit_gpu_without_reservation(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(de, "torch", SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 4)))
    session = de.PersistentLoraTrainingSession(cuda_visible_devices="2", reserve_inference_gpu=False)

    try:
        env = session._build_env()
        assert env["CUDA_VISIBLE_DEVICES"] == "2"
        assert session.inference_cuda_visible_devices() is None
    finally:
        session.close()


def test_parallel_persistent_lora_gate_accepts_independent_grouped_lora(monkeypatch):
    monkeypatch.setattr(po.config, "USE_FLAX", False)
    monkeypatch.setattr(
        po,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 4)),
    )
    settings = {
        "general": {
            "airv_enabled": True,
            "fast_backend": "transformers",
            "use_notebook_runner": False,
        },
        "training": {
            "task_group_size": 1,
            "num_processes": 1,
            "save_adapter_only": True,
            "lora": {"enabled": True},
        },
    }
    mc = _mc(settings)
    mc.ensemble = {"reuse_finetuned_base_between_groups": False, "iterative_ensemble_mode": False}

    ok, reason = po._should_use_persistent_lora_ttt(mc)
    parallel_ok, parallel_reason, devices = po._should_use_parallel_persistent_lora_ttt(
        mc,
        model_task_groups=[["a"], ["b"], ["c"]],
        run_plans=[(["a"], True), (["b"], True), (["c"], True)],
        persistent_lora_ok=ok,
        persistent_lora_reason=reason,
        use_distinct_runs=False,
    )

    assert parallel_ok is True
    assert "worker" in parallel_reason
    assert devices == ["0", "1", "2"]


def test_parallel_persistent_lora_gate_accepts_grouped_self_ensemble(monkeypatch):
    monkeypatch.setattr(po.config, "USE_FLAX", False)
    monkeypatch.setattr(
        po,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 4)),
    )
    settings = {
        "general": {
            "airv_enabled": True,
            "fast_backend": "transformers",
            "use_notebook_runner": False,
        },
        "training": {
            "task_group_size": 1,
            "num_processes": 1,
            "save_adapter_only": True,
            "lora": {"enabled": True},
        },
    }
    mc = _mc(settings)
    mc.self_ensemble_runs = 2
    mc.ensemble = {"reuse_finetuned_base_between_groups": False, "iterative_ensemble_mode": False}
    groups = [["a"], ["b"]]
    schedule = po._prepare_task_group_schedule(
        groups,
        mc.self_ensemble_runs,
        repeat_groups_per_self_ensemble=True,
    )
    run_plans = [(groups[idx], True) for idx in schedule]

    ok, reason = po._should_use_persistent_lora_ttt(mc)
    parallel_ok, parallel_reason, devices = po._should_use_parallel_persistent_lora_ttt(
        mc,
        model_task_groups=groups,
        run_plans=run_plans,
        persistent_lora_ok=ok,
        persistent_lora_reason=reason,
        use_distinct_runs=False,
    )

    assert parallel_ok is True
    assert "worker" in parallel_reason
    assert devices == ["0", "1", "2", "3"]
    assert run_plans == [(["a"], True), (["b"], True), (["a"], True), (["b"], True)]


def test_parallel_persistent_lora_gate_rejects_finetuned_reuse(monkeypatch):
    monkeypatch.setattr(po.config, "USE_FLAX", False)
    monkeypatch.setattr(
        po,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 4)),
    )
    settings = {
        "general": {
            "airv_enabled": True,
            "fast_backend": "transformers",
            "use_notebook_runner": False,
        },
        "training": {
            "task_group_size": 1,
            "num_processes": 1,
            "save_adapter_only": True,
            "lora": {"enabled": True},
        },
    }
    mc = _mc(settings)
    mc.ensemble = {"reuse_finetuned_base_between_groups": True, "iterative_ensemble_mode": False}

    ok, reason = po._should_use_persistent_lora_ttt(mc)
    parallel_ok, parallel_reason, devices = po._should_use_parallel_persistent_lora_ttt(
        mc,
        model_task_groups=[["a"], ["b"]],
        run_plans=[(["a"], True), (["b"], True)],
        persistent_lora_ok=ok,
        persistent_lora_reason=reason,
        use_distinct_runs=False,
    )

    assert parallel_ok is False
    assert "reuse_finetuned_base_between_groups" in parallel_reason
    assert devices == []


def test_persistent_lora_inference_uses_resident_session_without_reserved_gpus(monkeypatch):
    class FakeSession:
        def __init__(self):
            self.calls = []

        def predict(self, model_path, inf_payload, keys, settings):
            self.calls.append((model_path, inf_payload, keys, settings))
            return {"task_a": [{"texts": ["ok"]}]}

    session = FakeSession()
    monkeypatch.setattr(po, "build_inference_settings", lambda *_args, **_kwargs: {"timeout": 10})

    def _cold_predict(*_args, **_kwargs):
        raise AssertionError("cold inference should not be called")

    monkeypatch.setattr(po, "predict_distributed", _cold_predict)

    result = po._infer_for_payload(
        "/tmp/reload",
        {"task_a": {"tasks": []}},
        _mc({}),
        inference_session=session,
    )

    assert result == {"task_a": [{"texts": ["ok"]}]}
    assert session.calls and session.calls[0][0] == "/tmp/reload"


def test_persistent_lora_inference_uses_cold_path_when_gpu_is_reserved(monkeypatch):
    class FakeSession:
        def predict(self, *_args, **_kwargs):
            raise AssertionError("resident inference should not be called with reserved GPUs")

    calls = []
    monkeypatch.setattr(po, "build_inference_settings", lambda *_args, **_kwargs: {"timeout": 10})

    def _cold_predict(model_path, inf_payload, keys, settings):
        calls.append((model_path, inf_payload, keys, settings))
        return {"task_a": []}

    monkeypatch.setattr(po, "predict_distributed", _cold_predict)

    result = po._infer_for_payload(
        "/tmp/reload",
        {"task_a": {"tasks": []}},
        _mc({}),
        cuda_visible_devices="1,2,3",
        inference_session=FakeSession(),
    )

    assert result == {"task_a": []}
    assert calls
    assert calls[0][3]["cuda_visible_devices"] == "1,2,3"
    assert calls[0][3]["max_gpu_workers"] == 3


def test_clear_peft_runtime_state_removes_unloaded_adapter_bookkeeping():
    class FakeBase:
        pass

    model = FakeBase()
    model.peft_config = {"default": object()}
    model._hf_peft_config_loaded = True
    model.active_adapter = "default"
    model.active_adapters = ["default"]
    model.base_model_prepare_inputs_for_generation = object()

    _clear_peft_runtime_state(model)

    assert not hasattr(model, "peft_config")
    assert not hasattr(model, "_hf_peft_config_loaded")
    assert not hasattr(model, "active_adapter")
    assert not hasattr(model, "active_adapters")
    assert not hasattr(model, "base_model_prepare_inputs_for_generation")


def test_disable_incompatible_torchao_for_peft_patches_dispatcher(monkeypatch):
    import peft.import_utils as peft_import_utils  # type: ignore

    def _raise_incompatible():
        raise ImportError("Found an incompatible version of torchao. Found version 0.10.0")

    fake_lora_torchao = SimpleNamespace(is_torchao_available=_raise_incompatible)

    monkeypatch.setattr(peft_import_utils, "is_torchao_available", _raise_incompatible)
    monkeypatch.setitem(sys.modules, "peft.tuners.lora.torchao", fake_lora_torchao)
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda name: "0.10.0" if name == "torchao" else "0.0.0",
    )

    assert disable_incompatible_torchao_for_peft() is True
    assert peft_import_utils.is_torchao_available() is False
    assert fake_lora_torchao.is_torchao_available() is False
