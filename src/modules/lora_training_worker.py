"""Persistent LoRA training worker.

This helper keeps the frozen base model resident across a sequence of
adapter-only TTT jobs.  It intentionally delegates the actual Trainer setup,
losses, metrics, early stopping, and save behavior to ``training_worker``.
Only the model loader is overridden so each job attaches a fresh/trainable
adapter to the cached base instead of cold-loading the base checkpoint again.
"""

from __future__ import annotations

import copy
import gc
import json
import os
import pickle
import sys
import traceback
from contextlib import contextmanager
from typing import Any

import torch

try:  # pragma: no cover - package mode
    from . import training_worker
    from . import inference_worker
except Exception:  # pragma: no cover - script mode
    import training_worker  # type: ignore
    import inference_worker  # type: ignore


RESULT_PREFIX = "__ARC_LORA_TRAINING_RESULT__ "


def _abspath(path: str | None) -> str:
    try:
        return os.path.abspath(str(path or ""))
    except Exception:
        return str(path or "")


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return bool(default)
    return raw.strip().lower() in {"1", "true", "yes", "on", "y"}


def _clear_peft_runtime_state(model) -> None:
    """Remove PEFT bookkeeping left on a base model after adapter unload."""
    if model is None:
        return
    for attr in (
        "peft_config",
        "_hf_peft_config_loaded",
        "active_adapter",
        "active_adapters",
        "base_model_prepare_inputs_for_generation",
    ):
        if not hasattr(model, attr):
            continue
        try:
            delattr(model, attr)
        except Exception:
            pass


@contextmanager
def _temporary_model_settings_alias(alias_path: str, source_path: str):
    settings_map = getattr(training_worker.config, "MODEL_SETTINGS", None)
    if not isinstance(settings_map, dict):
        yield
        return
    alias_key = str(alias_path)
    alias_abs = _abspath(alias_path)
    had_alias = alias_key in settings_map
    old_alias = settings_map.get(alias_key)
    had_abs_alias = alias_abs in settings_map
    old_abs_alias = settings_map.get(alias_abs)
    source_settings = (
        settings_map.get(str(source_path))
        or settings_map.get(_abspath(source_path))
        or settings_map.get(os.path.normpath(str(source_path)))
    )
    if isinstance(source_settings, dict) and source_settings:
        settings_map[alias_key] = source_settings
        settings_map[alias_abs] = source_settings
    try:
        yield
    finally:
        if had_alias:
            settings_map[alias_key] = old_alias
        else:
            settings_map.pop(alias_key, None)
        if had_abs_alias:
            settings_map[alias_abs] = old_abs_alias
        else:
            settings_map.pop(alias_abs, None)


class CachedLoraLoader:
    def __init__(self) -> None:
        self.original_loader = training_worker._load_model_and_tokenizer
        self.base_model = None
        self.base_path: str | None = None
        self.tokenizer = None
        self.label_tokenizer = None
        self.base_attrs: dict[str, Any] = {}
        self.current_model = None
        self.current_output_path: str | None = None

    def _copy_base_attrs_to(self, args) -> None:
        for name, value in self.base_attrs.items():
            setattr(args, name, value)

    def _remember_base_attrs(self, args) -> None:
        names = [
            "_model_settings",
            "_general_settings",
            "_base_model_path",
            "bitsandbytes_config",
            "bitsandbytes_is_4bit",
            "bitsandbytes_is_8bit",
            "is_causal_lm",
            "model_type",
            "is_coda_model",
            "is_dream_model",
            "use_unsloth",
        ]
        self.base_attrs = {name: getattr(args, name) for name in names if hasattr(args, name)}

    def _freeze_base(self) -> None:
        if self.base_model is None:
            return
        try:
            self.base_model.requires_grad_(False)
        except Exception:
            pass
        try:
            self.base_model.eval()
        except Exception:
            pass

    def _load_base(self, args, *, base_path: str, settings_source_path: str) -> None:
        print(
            f"[PersistentLoRA] Loading base model once from {base_path} "
            f"(settings source: {settings_source_path})",
            flush=True,
        )
        base_args = copy.copy(args)
        base_args.model_path = base_path
        base_args.use_lora = False
        if hasattr(base_args, "_lora_loaded_from_adapter"):
            delattr(base_args, "_lora_loaded_from_adapter")
        with _temporary_model_settings_alias(base_path, settings_source_path):
            model, tokenizer, label_tokenizer = self.original_loader(base_args, base_path)
        self.base_model = model
        self.base_path = base_path
        self.tokenizer = tokenizer
        self.label_tokenizer = label_tokenizer
        self._remember_base_attrs(base_args)
        self._freeze_base()

    def _load_lora_adapter(self, args, *, adapter_path: str, adapter_cfg: dict[str, Any] | None):
        from peft import PeftModel  # type: ignore
        from peft.utils.other import _set_trainable  # type: ignore

        try:
            from .peft_compat import disable_incompatible_torchao_for_peft
        except Exception:  # pragma: no cover - script mode fallback
            from peft_compat import disable_incompatible_torchao_for_peft  # type: ignore

        try:
            from .t5gemma_dropvision import t5gemma2_lora_adapter_namespace_for_model
        except Exception:  # pragma: no cover - script mode fallback
            from t5gemma_dropvision import t5gemma2_lora_adapter_namespace_for_model  # type: ignore

        model = self.base_model
        if model is None:
            raise RuntimeError("Persistent LoRA base model is not loaded.")

        requested_modules_to_save = (
            training_worker._normalize_lora_list(getattr(args, "lora_modules_to_save", None)) or []
        )
        training_worker._ensure_prepare_inputs_for_generation_compat(model)
        disable_incompatible_torchao_for_peft()
        with training_worker.suppress_hf_progress_bars(), t5gemma2_lora_adapter_namespace_for_model(
            model,
            adapter_path,
        ) as adapter_load_path:
            model = PeftModel.from_pretrained(
                model,
                adapter_load_path,
                is_trainable=bool(getattr(args, "use_lora", False)),
            )

        if requested_modules_to_save:
            adapter_name = getattr(model, "active_adapter", "default")
            if callable(adapter_name):
                adapter_name = adapter_name()
            if isinstance(adapter_name, (list, tuple)):
                adapter_name = adapter_name[0] if adapter_name else "default"
            adapter_name = str(adapter_name or "default")
            peft_config = getattr(model, "peft_config", {}).get(adapter_name)
            existing_modules_to_save = (
                training_worker._normalize_lora_list(getattr(peft_config, "modules_to_save", None))
                if peft_config is not None
                else []
            ) or []
            merged_modules_to_save = list(dict.fromkeys([*existing_modules_to_save, *requested_modules_to_save]))
            if peft_config is not None:
                setattr(peft_config, "modules_to_save", merged_modules_to_save)
            _set_trainable(
                model,
                adapter_name=adapter_name,
                module_names=merged_modules_to_save,
                inference_mode=not bool(getattr(args, "use_lora", False)),
                strict_module_check=True,
            )
            print(
                "[PersistentLoRA] Extending adapter with trainable modules_to_save="
                f"{merged_modules_to_save}",
                flush=True,
            )

        setattr(args, "_adapter_model_path", adapter_path)
        if adapter_cfg:
            setattr(args, "_adapter_config", adapter_cfg)
        setattr(args, "_lora_loaded_from_adapter", True)
        print(f"[PersistentLoRA] Attached trainable adapter from {adapter_path}", flush=True)
        return model

    def loader(self, args, model_id: str):
        if not bool(getattr(args, "use_lora", False)):
            print("[PersistentLoRA] Non-LoRA job received; falling back to cold loader.", flush=True)
            return self.original_loader(args, model_id)

        base_path, adapter_cfg = training_worker._resolve_peft_adapter_source(model_id)
        adapter_path = str(model_id) if base_path else None
        resolved_base_path = str(base_path or model_id)

        if self.current_model is not None:
            self.release_adapter()
        if self.base_model is None or _abspath(self.base_path) != _abspath(resolved_base_path):
            self._load_base(args, base_path=resolved_base_path, settings_source_path=str(model_id))

        self._copy_base_attrs_to(args)
        setattr(args, "_base_model_path", resolved_base_path)
        if adapter_path:
            model = self._load_lora_adapter(args, adapter_path=adapter_path, adapter_cfg=adapter_cfg)
        else:
            setattr(args, "_lora_loaded_from_adapter", False)
            model = training_worker._apply_lora_if_enabled(self.base_model, args)

        training_worker._ensure_generation_config_compat(model)
        if getattr(args, "use_unsloth", False):
            raise RuntimeError("Persistent LoRA training does not support Unsloth-backed models yet.")

        for tok in (self.tokenizer, self.label_tokenizer):
            if tok is None:
                continue
            training_worker.configure_tokenizer_context_limits(
                tok,
                max_input_length=getattr(args, "max_input_length", None),
                max_target_length=getattr(args, "max_target_length", None),
                left_truncation=bool(getattr(args, "left_truncation", False)),
            )

        self.current_model = model
        self.current_output_path = str(getattr(args, "reload_path", "") or "")
        return model, self.tokenizer, self.label_tokenizer

    def release_adapter(self) -> None:
        model = self.current_model
        self.current_model = None
        self.current_output_path = None
        if model is None or model is self.base_model:
            self._freeze_base()
            return
        try:
            unload = getattr(model, "unload", None)
            if not callable(unload):
                raise RuntimeError("PEFT model has no unload() method.")
            self.base_model = unload()
            _clear_peft_runtime_state(self.base_model)
            print("[PersistentLoRA] Detached adapter; base model remains resident.", flush=True)
        except Exception as exc:
            print(
                f"[PersistentLoRA] Could not detach adapter cleanly ({exc}); "
                "discarding cached base for the next job.",
                flush=True,
            )
            self.base_model = None
            self.base_path = None
        finally:
            self._freeze_base()
            if _env_flag("ARC_PERSISTENT_LORA_GC_ON_RELEASE", False):
                gc.collect()
            if torch.cuda.is_available() and _env_flag("ARC_PERSISTENT_LORA_EMPTY_CACHE_ON_RELEASE", False):
                torch.cuda.empty_cache()


def _emit_result(payload: dict[str, Any]) -> None:
    line = RESULT_PREFIX + json.dumps(payload, sort_keys=True) + "\n"
    try:
        os.write(sys.stdout.fileno(), line.encode("utf-8", errors="replace"))
    except Exception:
        print(line, end="", flush=True)


def _emit_log_line(message: str) -> None:
    line = str(message).rstrip("\n") + "\n"
    try:
        os.write(sys.stdout.fileno(), line.encode("utf-8", errors="replace"))
    except Exception:
        print(line, end="", flush=True)


def _run_training_job(
    loader: CachedLoraLoader,
    argv: list[str],
    job_id: str | None,
    *,
    keep_adapter_for_inference: bool = False,
    emit_result: bool = False,
) -> dict[str, Any]:
    old_argv = sys.argv[:]
    old_loader = training_worker._load_model_and_tokenizer
    result: dict[str, Any] | None = None
    try:
        sys.argv = ["training_worker.py", *argv]
        training_worker._load_model_and_tokenizer = loader.loader
        try:
            training_worker.main()
            result = {"ok": True, "job_id": job_id}
            return result
        except SystemExit as exc:
            code = int(exc.code or 0) if isinstance(exc.code, int) else 1
            if code == 0:
                result = {"ok": True, "job_id": job_id}
            else:
                result = {"ok": False, "job_id": job_id, "error": f"training_worker exited with code {code}"}
            return result
        except BaseException as exc:  # noqa: BLE001 - worker must report all failures
            result = {
                "ok": False,
                "job_id": job_id,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
            return result
    finally:
        training_worker._load_model_and_tokenizer = old_loader
        sys.argv = old_argv
        if emit_result:
            if result is None:
                result = {
                    "ok": False,
                    "job_id": job_id,
                    "error": "training job reached post-training cleanup without a result payload",
                }
            _emit_result(result)
        if keep_adapter_for_inference:
            _emit_log_line("[PersistentLoRA] Training result emitted; keeping resident adapter for inference.")
        else:
            loader.release_adapter()


def _run_predict_job(
    loader: CachedLoraLoader,
    *,
    model_path: str,
    infer_data: dict[str, Any],
    settings: dict[str, Any],
    job_id: str | None,
) -> dict[str, Any]:
    model = loader.current_model
    if model is None:
        return {"ok": False, "job_id": job_id, "error": "no resident trained adapter is available"}
    expected_output = _abspath(loader.current_output_path)
    requested_model = _abspath(model_path)
    if expected_output and requested_model and expected_output != requested_model:
        return {
            "ok": False,
            "job_id": job_id,
            "error": f"resident adapter path mismatch: expected {expected_output}, requested {requested_model}",
        }
    if loader.tokenizer is None:
        return {"ok": False, "job_id": job_id, "error": "resident tokenizer is unavailable"}

    rank = 0
    try:
        timeout = int(settings.get("timeout", 3600) or 3600)
    except Exception:
        timeout = 3600
    inference_worker.setup_timeout(timeout)
    try:
        device = next(model.parameters()).device
    except Exception:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        with torch.inference_mode():
            model.to(device)
    with torch.inference_mode():
        try:
            model.eval()
        except Exception:
            pass
        for tok in (loader.tokenizer, loader.label_tokenizer):
            if tok is None:
                continue
            inference_worker.configure_tokenizer_context_limits(
                tok,
                max_input_length=settings.get("max_input_length"),
                max_target_length=settings.get("max_target_length"),
                left_truncation=bool(settings.get("left_truncation", False)),
            )
        return_dict: dict[int, Any] = {}
        try:
            inference_worker.predict_with_loaded_model(
                rank,
                model,
                loader.tokenizer,
                device,
                infer_data,
                model_path,
                settings,
                return_dict,
            )
        finally:
            inference_worker.signal.alarm(0)
            loader.release_adapter()
        payload = return_dict.get(rank)
        if payload is None:
            payload = {}
        return {"ok": True, "job_id": job_id, "predictions": payload}


def main() -> None:
    loader = CachedLoraLoader()
    print("[PersistentLoRA] Worker ready.", flush=True)
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            request = json.loads(raw)
        except Exception as exc:
            _emit_result({"ok": False, "error": f"invalid JSON request: {exc}"})
            continue
        cmd = str(request.get("cmd") or "")
        if cmd == "shutdown":
            _emit_result({"ok": True, "shutdown": True})
            loader.release_adapter()
            break
        if cmd == "predict":
            infer_data = request.get("infer_data") or {}
            settings = request.get("settings") or {}
            payload_path = str(request.get("payload_path") or "")
            if payload_path:
                try:
                    with open(payload_path, "rb") as handle:
                        payload = pickle.load(handle)
                    if isinstance(payload, dict):
                        infer_data = payload.get("infer_data") or {}
                        settings = payload.get("settings") or {}
                except Exception as exc:
                    _emit_result(
                        {
                            "ok": False,
                            "job_id": request.get("job_id"),
                            "error": f"could not read predict payload {payload_path}: {exc}",
                        }
                    )
                    continue
            if not isinstance(infer_data, dict):
                _emit_result({"ok": False, "job_id": request.get("job_id"), "error": "infer_data must be a dict"})
                continue
            if not isinstance(settings, dict):
                _emit_result({"ok": False, "job_id": request.get("job_id"), "error": "settings must be a dict"})
                continue
            result = _run_predict_job(
                loader,
                model_path=str(request.get("model_path") or ""),
                infer_data=infer_data,
                settings=settings,
                job_id=str(request.get("job_id") or ""),
            )
            _emit_result(result)
            continue
        if cmd != "train":
            _emit_result({"ok": False, "error": f"unsupported command: {cmd}"})
            continue
        argv = request.get("argv") or []
        if not isinstance(argv, list) or not all(isinstance(item, str) for item in argv):
            _emit_result({"ok": False, "job_id": request.get("job_id"), "error": "argv must be a string list"})
            continue
        result = _run_training_job(
            loader,
            argv,
            str(request.get("job_id") or ""),
            keep_adapter_for_inference=bool(request.get("keep_adapter_for_inference", False)),
            emit_result=True,
        )


if __name__ == "__main__":
    main()
