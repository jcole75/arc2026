#!/usr/bin/env python3
"""Derive the multi-test-first submission notebook from the audited v4 ensemble."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks/arc2026-nvarc93k-nvfp4-opencode-residual-20260914.ipynb"
SOURCE_SHA256 = "92965e78820e0b333f08917fd13ba3825acd8fe1b9ede6637f0936870e6db9ae"
OUTPUT = ROOT / "notebooks/arc2026-nvarc93k-nvfp4-opencode-multitest-first-20260915.ipynb"
DIST_DIR = ROOT / "dist/kaggle-kernels/nvarc93k-nvfp4-opencode-multi-test-first-20260915"
DIST_OUTPUT = DIST_DIR / OUTPUT.name
RUN_ID = "nvarc93k_nvfp4_opencode_multitest_first_20260915"
HIDDEN_MAX_SECONDS = 11 * 3600 + 45 * 60

UNSLOTH_COMPAT_SHIM = (
    "# Compatibility shim for unsloth dynamic config exec on modern transformers\n"
    "import builtins\n"
    "import sys\n"
    "try:\n"
    "    import transformers\n"
    "    from transformers.utils.import_utils import _LazyModule\n"
    "    class _CompileConfigStub:\n"
    "        def __init__(self, *args, **kwargs):\n"
    "            for k, v in kwargs.items():\n"
    "                setattr(self, k, v)\n"
    "    class _HybridCacheStub:\n"
    "        def __init__(self, *args, **kwargs):\n"
    "            pass\n"
    "    _stubs = {'CompileConfig': _CompileConfigStub, 'HybridCache': _HybridCacheStub}\n"
    "    _orig_getattr = _LazyModule.__getattr__\n"
    "    def _patched_getattr(self, name: str):\n"
    "        if name in _stubs:\n"
    "            val = _stubs[name]\n"
    "            setattr(self, name, val)\n"
    "            return val\n"
    "        return _orig_getattr(self, name)\n"
    "    _LazyModule.__getattr__ = _patched_getattr\n"
    "    _orig_init = _LazyModule.__init__\n"
    "    def _patched_init(self, *args, **kwargs):\n"
    "        _orig_init(self, *args, **kwargs)\n"
    "        if hasattr(self, '_objects'):\n"
    "            for _n, _cls in _stubs.items():\n"
    "                self._objects[_n] = _cls\n"
    "    _LazyModule.__init__ = _patched_init\n"
    "    for _n, _cls in _stubs.items():\n"
    "        setattr(transformers, _n, _cls)\n"
    "        transformers.__dict__[_n] = _cls\n"
    "        if hasattr(transformers, '_objects'):\n"
    "            transformers._objects[_n] = _cls\n"
    "        if hasattr(transformers, '__all__') and _n not in transformers.__all__:\n"
    "            transformers.__all__.append(_n)\n"
    "    def _patch_config_rope_theta(cls):\n"
    "        def _get_rope_theta(self):\n"
    "            if '_unsloth_rope_theta' in self.__dict__:\n"
    "                return self.__dict__['_unsloth_rope_theta']\n"
    "            if hasattr(self, 'rope_parameters') and isinstance(self.rope_parameters, dict) and 'rope_theta' in self.rope_parameters:\n"
    "                return self.rope_parameters['rope_theta']\n"
    "            if hasattr(self, 'rope_scaling') and isinstance(self.rope_scaling, dict) and 'rope_theta' in self.rope_scaling:\n"
    "                return self.rope_scaling['rope_theta']\n"
    "            return 10000.0\n"
    "        def _set_rope_theta(self, val):\n"
    "            self.__dict__['_unsloth_rope_theta'] = val\n"
    "            if hasattr(self, 'rope_parameters') and isinstance(self.rope_parameters, dict):\n"
    "                self.rope_parameters['rope_theta'] = val\n"
    "        cls.rope_theta = property(_get_rope_theta, _set_rope_theta)\n"
    "    if hasattr(transformers, 'PretrainedConfig'):\n"
    "        _patch_config_rope_theta(transformers.PretrainedConfig)\n"
    "    if hasattr(transformers, 'PreTrainedConfig'):\n"
    "        _patch_config_rope_theta(transformers.PreTrainedConfig)\n"
    "    try:\n"
    "        from transformers.configuration_utils import PretrainedConfig as _PUConfig\n"
    "        _patch_config_rope_theta(_PUConfig)\n"
    "    except Exception:\n"
    "        pass\n"
    "    builtins.PreTrainedConfig = getattr(transformers, 'PreTrainedConfig', getattr(transformers, 'PretrainedConfig', None))\n"
    "    builtins.auto_docstring = lambda *a, **k: (lambda f: f)\n"
    "    builtins.strict = lambda f: f\n"
    "    for _name in ('llama', 'mistral', 'gemma', 'gemma2', 'qwen2', 'granite', 'qwen3', 'qwen3_moe', 'falcon_h1'):\n"
    "        try:\n"
    "            _mod = __import__(f'transformers.models.{_name}.configuration_{_name}', fromlist=['*'])\n"
    "            for _k, _v in _mod.__dict__.items():\n"
    "                if not _k.startswith('__') and not hasattr(builtins, _k):\n"
    "                    setattr(builtins, _k, _v)\n"
    "                if isinstance(_v, type) and _k.endswith('Config'):\n"
    "                    _patch_config_rope_theta(_v)\n"
    "        except Exception:\n"
    "            pass\n"
    "    try:\n"
    "        import tokenizers\n"
    "        def _dummy_push_to_hub(*a, **k): pass\n"
    "        _dummy_push_to_hub.__name__ = 'unsloth_push_to_hub'\n"
    "        if hasattr(tokenizers, 'models'):\n"
    "            for _attr in dir(tokenizers.models):\n"
    "                _cls = getattr(tokenizers.models, _attr)\n"
    "                if isinstance(_cls, type):\n"
    "                    setattr(_cls, 'push_to_hub', _dummy_push_to_hub)\n"
    "        if hasattr(tokenizers, 'Tokenizer'):\n"
    "            setattr(tokenizers.Tokenizer, 'push_to_hub', _dummy_push_to_hub)\n"
    "    except Exception:\n"
    "        pass\n"
    "    for _k in list(sys.modules.keys()):\n"
    "        if _k == 'torchao' or _k.startswith('torchao.'):\n"
    "            del sys.modules[_k]\n"
    "    sys.modules['torchao'] = None\n"
    "    if 'arc_solver' in sys.modules:\n"
    "        try:\n"
    "            _as = sys.modules['arc_solver']\n"
    "            if hasattr(_as, 'make_train_args'):\n"
    "                _orig_mta = getattr(_as, '_orig_mta', _as.make_train_args)\n"
    "                _as._orig_mta = _orig_mta\n"
    "                def _clean_mta():\n"
    "                    d = _orig_mta()\n"
    "                    d.pop('half_precision_backend', None)\n"
    "                    d.pop('no_cuda', None)\n"
    "                    return d\n"
    "                _as.make_train_args = _clean_mta\n"
    "        except Exception:\n"
    "            pass\n"
    "    if 'trl' in sys.modules:\n"
    "        try:\n"
    "            import inspect\n"
    "            _trl = sys.modules['trl']\n"
    "            if hasattr(_trl, 'SFTConfig'):\n"
    "                _orig_sft = getattr(_trl.SFTConfig, '_orig_init', _trl.SFTConfig.__init__)\n"
    "                _trl.SFTConfig._orig_init = _orig_sft\n"
    "                _sft_sig = inspect.signature(_orig_sft)\n"
    "                def _clean_sft_init(self, *args, **kwargs):\n"
    "                    clean = {k: v for k, v in kwargs.items() if k in _sft_sig.parameters}\n"
    "                    return _orig_sft(self, *args, **clean)\n"
    "                _trl.SFTConfig.__init__ = _clean_sft_init\n"
    "        except Exception:\n"
    "            pass\n"
    "    if 'transformers' in sys.modules:\n"
    "        try:\n"
    "            import inspect\n"
    "            _tf = sys.modules['transformers']\n"
    "            if hasattr(_tf, 'TrainingArguments'):\n"
    "                _orig_ta = getattr(_tf.TrainingArguments, '_orig_init', _tf.TrainingArguments.__init__)\n"
    "                _tf.TrainingArguments._orig_init = _orig_ta\n"
    "                _ta_sig = inspect.signature(_orig_ta)\n"
    "                def _clean_ta_init(self, *args, **kwargs):\n"
    "                    clean = {k: v for k, v in kwargs.items() if k in _ta_sig.parameters}\n"
    "                    return _orig_ta(self, *args, **clean)\n"
    "                _tf.TrainingArguments.__init__ = _clean_ta_init\n"
    "        except Exception:\n"
    "            pass\n"
    "    try:\n"
    "        import torch\n"
    "        import torch.nn.functional as _F\n"
    "        def _fallback_flash_attn_func(q, k, v, causal=False, window_size=(-1, -1), softmax_scale=None, dropout_p=0.0, **kwargs):\n"
    "            q_sdpa = q.transpose(1, 2)\n"
    "            k_sdpa = k.transpose(1, 2)\n"
    "            v_sdpa = v.transpose(1, 2)\n"
    "            q_len, kv_len = q_sdpa.shape[-2], k_sdpa.shape[-2]\n"
    "            q_heads, kv_heads = q_sdpa.shape[1], k_sdpa.shape[1]\n"
    "            gqa_repeat = None\n"
    "            if q_heads != kv_heads:\n"
    "                if q_heads % kv_heads != 0:\n"
    "                    raise ValueError('GQA head count is not divisible by KV head count')\n"
    "                gqa_repeat = q_heads // kv_heads\n"
    "            left, right = window_size if window_size is not None else (-1, -1)\n"
    "            left, right = int(left), int(right)\n"
    "            use_native_causal = bool(causal) and q_len == kv_len and left < 0 and right < 0\n"
    "            use_native_gqa = gqa_repeat is not None and (\n"
    "                use_native_causal\n"
    "                or (not causal and left < 0 and right < 0)\n"
    "                or (causal and q_len == 1 and left < 0 and right < 0)\n"
    "            )\n"
    "            if gqa_repeat is not None and not use_native_gqa:\n"
    "                # Keep masked/windowed paths on the portable explicit-head\n"
    "                # route; fused SDPA GQA is used only on unmasked fast paths.\n"
    "                k_sdpa = k_sdpa.repeat_interleave(gqa_repeat, dim=1)\n"
    "                v_sdpa = v_sdpa.repeat_interleave(gqa_repeat, dim=1)\n"
    "            attention_kwargs = {'dropout_p': float(dropout_p)}\n"
    "            if use_native_gqa:\n"
    "                # Kaggle's pinned SDPA supports native GQA and avoids\n"
    "                # materializing repeated K/V heads on every decode call.\n"
    "                attention_kwargs['enable_gqa'] = True\n"
    "            if use_native_causal:\n"
    "                attention_kwargs['is_causal'] = True\n"
    "            elif causal and q_len == 1 and left < 0 and right < 0:\n"
    "                # FlashAttention's bottom-right causal semantics make a\n"
    "                # single cached query attend to every KV entry.  Avoid a\n"
    "                # per-token arange/compare/mask CUDA launch in this hot path.\n"
    "                attention_kwargs['is_causal'] = False\n"
    "            elif causal or left >= 0 or right >= 0:\n"
    "                # FlashAttention aligns a shorter query with the bottom-right\n"
    "                # of the KV sequence.  SDPA's is_causal=True uses an upper-left\n"
    "                # bias for non-square inputs, which is wrong for cached decode.\n"
    "                q_pos = torch.arange(q_len, device=q.device) + (kv_len - q_len)\n"
    "                k_pos = torch.arange(kv_len, device=q.device)\n"
    "                allowed = torch.ones((q_len, kv_len), dtype=torch.bool, device=q.device)\n"
    "                if causal:\n"
    "                    allowed &= k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)\n"
    "                if left >= 0:\n"
    "                    allowed &= k_pos.unsqueeze(0) >= (q_pos - left).unsqueeze(1)\n"
    "                if right >= 0:\n"
    "                    allowed &= k_pos.unsqueeze(0) <= (q_pos + right).unsqueeze(1)\n"
    "                attention_kwargs['attn_mask'] = allowed\n"
    "                attention_kwargs['is_causal'] = False\n"
    "            if softmax_scale is not None:\n"
    "                attention_kwargs['scale'] = float(softmax_scale)\n"
    "            try:\n"
    "                out = _F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, **attention_kwargs)\n"
    "            except TypeError:\n"
    "                if not use_native_gqa:\n"
    "                    raise\n"
    "                attention_kwargs.pop('enable_gqa', None)\n"
    "                k_sdpa = k_sdpa.repeat_interleave(gqa_repeat, dim=1)\n"
    "                v_sdpa = v_sdpa.repeat_interleave(gqa_repeat, dim=1)\n"
    "                out = _F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, **attention_kwargs)\n"
    "            return out.transpose(1, 2)\n"
    "        for _mn in ('unsloth.models.qwen3', 'unsloth.models.llama'):\n"
    "            if _mn in sys.modules:\n"
    "                _mod = sys.modules[_mn]\n"
    "                if not hasattr(_mod, 'flash_attn_func') or _mod.flash_attn_func is None:\n"
    "                    _mod.flash_attn_func = _fallback_flash_attn_func\n"
    "    except Exception:\n"
    "        pass\n"
    "except Exception:\n"
    "    pass\n"
)
UNSLOTH_COMPAT_SHIM_INDENTED = "".join("    " + l if l.strip() else l for l in UNSLOTH_COMPAT_SHIM.splitlines(keepends=True))



def _text(cell: dict) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else str(source)


def _set_text(cell: dict, source: str) -> None:
    cell["source"] = source.splitlines(keepends=True)
    if cell.get("cell_type") == "code":
        cell["execution_count"] = None
        cell["outputs"] = []


def _dedent(lines: list[str], spaces: int = 4) -> list[str]:
    prefix = " " * spaces
    return [l[spaces:] if l.startswith(prefix) else l for l in lines]


def _literal_assignment(source: str, name: str) -> tuple[dict, ast.Assign]:
    tree = ast.parse(source)
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == name
        ):
            value = ast.literal_eval(node.value)
            if not isinstance(value, dict):
                raise TypeError(f"{name} must be a dictionary")
            return value, node
    raise ValueError(f"missing assignment: {name}")


def _replace_assignment(source: str, name: str, value: dict) -> str:
    _old, node = _literal_assignment(source, name)
    lines = source.splitlines(keepends=True)
    replacement = f"{name} = {value!r}\n"
    lines[node.lineno - 1 : node.end_lineno] = [replacement]
    return "".join(lines)


def build_notebook() -> dict:
    raw = SOURCE.read_bytes()
    observed = hashlib.sha256(raw).hexdigest()
    if observed != SOURCE_SHA256:
        raise RuntimeError(f"audited source notebook changed: {observed}")
    notebook = copy.deepcopy(json.loads(raw))

    # Cell 0: intro description
    intro = _text(notebook["cells"][0])
    intro += (
        "\n\n## Multi-test-first unattempted residual policy\n\n"
        "The ensemble runs the NVARC primary phase until natural completion (bounded "
        "only by the competition 11h50m hard stop, TOTAL_RUN_SECONDS = 43,200s). "
        "Once complete, the OpenCode residual phase runs on the remaining wall clock "
        "on 4x L4 GPUs using vLLM with TP=4 and concurrency=16. "
        "It prioritizes tasks with more than one test item that were not attempted by NVARC "
        "(descending test count: 3+, then 2), followed by unattempted single-test tasks, "
        "and finally any NVARC hole tasks, while preserving all valid NVARC predictions. "
        "Completed worker slots continuously admit the next task on a shared 11h45m clock. "
        "In visible execution (not is_rerun()), a fast preflight completes immediately.\n"
    )
    _set_text(notebook["cells"][0], intro)

    # Cell 2: Unconditional early clock startup and environment sanitization
    sanitization_preamble = (
        "import os\n"
        "import sys\n\n"
        "# Ensure system site-packages precede any utility script patches (e.g. sorokin)\n"
        "_sorokin = [p for p in sys.path if 'pip_install_unsloth_flash_patch' in p]\n"
        "_other = [p for p in sys.path if 'pip_install_unsloth_flash_patch' not in p]\n"
        "sys.path[:] = _other + _sorokin\n\n"
        "_clean_env = [p for p in os.environ.get('PYTHONPATH', '').split(':') if p and 'pip_install_unsloth_flash_patch' not in p]\n"
        "_sorokin_env = [p for p in os.environ.get('PYTHONPATH', '').split(':') if 'pip_install_unsloth_flash_patch' in p]\n"
        "if not _sorokin_env and _sorokin:\n"
        "    _sorokin_env = list(_sorokin)\n"
        "_sys_dirs = [p for p in sys.path if ('site-packages' in p or 'dist-packages' in p) and 'pip_install_unsloth_flash_patch' not in p]\n"
        "for _d in reversed(_sys_dirs):\n"
        "    if _d not in _clean_env:\n"
        "        _clean_env.insert(0, _d)\n"
        "if _sorokin_env:\n"
        "    os.environ['PYTHONPATH'] = ':'.join(_clean_env + _sorokin_env)\n\n"
        + UNSLOTH_COMPAT_SHIM + "\n"
    )
    cell2_lines = _text(notebook["cells"][2]).splitlines(keepends=True)
    _set_text(notebook["cells"][2], sanitization_preamble + "".join(cell2_lines))

    # Cell 3: settings.py with environment sanitization
    cell3 = _text(notebook["cells"][3])

    old_apply_env = (
        "def apply_runtime_environment() -> None:\n"
        "    for key, value in RUNTIME_ENV.items():\n"
        "        if value is not None:\n"
        "            os.environ.setdefault(key, str(value))\n"
    )
    new_apply_env = (
        "def apply_runtime_environment() -> None:\n"
        "    import sys\n"
        "    _sorokin = [p for p in sys.path if 'pip_install_unsloth_flash_patch' in p]\n"
        "    _other = [p for p in sys.path if 'pip_install_unsloth_flash_patch' not in p]\n"
        "    sys.path[:] = _other + _sorokin\n\n"
        "    clean_env = [p for p in os.environ.get('PYTHONPATH', '').split(':') if p and 'pip_install_unsloth_flash_patch' not in p]\n"
        "    sorokin_env = [p for p in os.environ.get('PYTHONPATH', '').split(':') if 'pip_install_unsloth_flash_patch' in p]\n"
        "    if not sorokin_env and _sorokin:\n"
        "        sorokin_env = list(_sorokin)\n"
        "    sys_dirs = [p for p in sys.path if ('site-packages' in p or 'dist-packages' in p) and 'pip_install_unsloth_flash_patch' not in p]\n"
        "    for d in reversed(sys_dirs):\n"
        "        if d not in clean_env:\n"
        "            clean_env.insert(0, d)\n"
        "    if sorokin_env:\n"
        "        os.environ['PYTHONPATH'] = ':'.join(clean_env + sorokin_env)\n\n"
        + UNSLOTH_COMPAT_SHIM_INDENTED + "\n"
        "    for key, value in RUNTIME_ENV.items():\n"
        "        if value is not None:\n"
        "            os.environ.setdefault(key, str(value))\n"
    )
    if cell3.count(old_apply_env) != 1:
        raise RuntimeError("settings.py apply_runtime_environment block changed")
    cell3 = cell3.replace(old_apply_env, new_apply_env, 1)
    _set_text(notebook["cells"][3], cell3)

    settings_code = cell3.split("\n", 1)[1]
    settings_hash_raw = hashlib.sha256(settings_code.encode()).hexdigest()
    settings_hash_nl = hashlib.sha256((settings_code.rstrip("\n") + "\n").encode()).hexdigest()
    cell3_hash = hashlib.sha256(cell3.encode()).hexdigest()

    # Cell 7: starter.py with environment sanitization
    cell7 = _text(notebook["cells"][7])
    old_starter_prefix = (
        "%%writefile starter.py\n"
        "from __future__ import annotations\n\n"
        "import argparse\n"
    )
    new_starter_prefix = (
        "%%writefile starter.py\n"
        "from __future__ import annotations\n\n"
        "import os\n"
        "import sys\n\n"
        "# Ensure system site-packages precede any utility script patches (e.g. sorokin)\n"
        "_sorokin = [p for p in sys.path if 'pip_install_unsloth_flash_patch' in p]\n"
        "_other = [p for p in sys.path if 'pip_install_unsloth_flash_patch' not in p]\n"
        "sys.path[:] = _other + _sorokin\n\n"
        "_clean_env = [p for p in os.environ.get('PYTHONPATH', '').split(':') if p and 'pip_install_unsloth_flash_patch' not in p]\n"
        "_sorokin_env = [p for p in os.environ.get('PYTHONPATH', '').split(':') if 'pip_install_unsloth_flash_patch' in p]\n"
        "if not _sorokin_env and _sorokin:\n"
        "    _sorokin_env = list(_sorokin)\n"
        "_sys_dirs = [p for p in sys.path if ('site-packages' in p or 'dist-packages' in p) and 'pip_install_unsloth_flash_patch' not in p]\n"
        "for _d in reversed(_sys_dirs):\n"
        "    if _d not in _clean_env:\n"
        "        _clean_env.insert(0, _d)\n"
        "if _sorokin_env:\n"
        "    os.environ['PYTHONPATH'] = ':'.join(_clean_env + _sorokin_env)\n\n"
        + UNSLOTH_COMPAT_SHIM + "\n"
        "_STARTER_FALLBACK_FLASH_ATTN = globals().get('_fallback_flash_attn_func')\n"
        "import argparse\n"
    )
    if cell7.count(old_starter_prefix) != 1:
        raise RuntimeError("starter.py prefix changed")
    cell7 = cell7.replace(old_starter_prefix, new_starter_prefix, 1)

    old_worker = (
        "def local_worker(rank, queue, end_time):\n"
        "    CFG.apply_runtime_environment()\n"
        "    os.environ[\"CUDA_VISIBLE_DEVICES\"] = str(rank)\n\n"
        "    import torch\n"
        "    torch.set_default_device(\"cpu\")\n\n"
        "    # Work around Unsloth global patching races by importing arc_solver in rank order.\n"
        "    if rank > 0:\n"
        "        while not os.path.exists(f\"/kaggle/worker{rank - 1}\"):\n"
        "            time.sleep(2)\n\n"
        "    from arc_solver import worker\n\n"
        "    with open(f\"/kaggle/worker{rank}\", \"w\") as f:\n"
        "        f.write(\"Ok\")\n\n"
        "    print(f\"[Rank {rank}] start!\")\n"
        "    worker(rank, queue, end_time)\n"
        "    print(f\"[Rank {rank}] done!\")"
    )
    new_worker = (
        "def local_worker(rank, queue, end_time):\n"
        "    os.environ[\"CUDA_VISIBLE_DEVICES\"] = str(rank)\n"
        "    CFG.apply_runtime_environment()\n\n"
        "    import torch\n"
        "    torch.set_default_device(\"cpu\")\n\n"
        "    # Work around Unsloth global patching races by importing arc_solver in rank order.\n"
        "    if rank > 0:\n"
        "        while not os.path.exists(f\"/kaggle/worker{rank - 1}\"):\n"
        "            time.sleep(2)\n\n"
        "    import arc_solver\n"
        "    if hasattr(arc_solver, \"make_train_args\"):\n"
        "        _orig_mta = getattr(arc_solver, '_orig_mta', arc_solver.make_train_args)\n"
        "        arc_solver._orig_mta = _orig_mta\n"
        "        def _clean_mta():\n"
        "            d = _orig_mta()\n"
        "            d.pop(\"half_precision_backend\", None)\n"
        "            d.pop(\"no_cuda\", None)\n"
        "            return d\n"
        "        arc_solver.make_train_args = _clean_mta\n"
        "    try:\n"
        "        import inspect\n"
        "        import trl\n"
        "        if hasattr(trl, \"SFTConfig\"):\n"
        "            _orig_sft = getattr(trl.SFTConfig, '_orig_init', trl.SFTConfig.__init__)\n"
        "            trl.SFTConfig._orig_init = _orig_sft\n"
        "            _sft_sig = inspect.signature(_orig_sft)\n"
        "            def _clean_sft_init(self, *args, **kwargs):\n"
        "                clean = {k: v for k, v in kwargs.items() if k in _sft_sig.parameters}\n"
        "                return _orig_sft(self, *args, **clean)\n"
        "            trl.SFTConfig.__init__ = _clean_sft_init\n"
        "    except Exception:\n"
        "        pass\n"
        "    try:\n"
        "        import inspect\n"
        "        import transformers\n"
        "        if hasattr(transformers, \"TrainingArguments\"):\n"
        "            _orig_ta = getattr(transformers.TrainingArguments, '_orig_init', transformers.TrainingArguments.__init__)\n"
        "            transformers.TrainingArguments._orig_init = _orig_ta\n"
        "            _ta_sig = inspect.signature(_orig_ta)\n"
        "            def _clean_ta_init(self, *args, **kwargs):\n"
        "                clean = {k: v for k, v in kwargs.items() if k in _ta_sig.parameters}\n"
        "                return _orig_ta(self, *args, **clean)\n"
        "            transformers.TrainingArguments.__init__ = _clean_ta_init\n"
        "    except Exception:\n"
        "        pass\n"
        "    try:\n"
        "        import torch\n"
        "        import torch.nn.functional as _F\n"
        "        def _fallback_flash_attn_func(q, k, v, causal=False, window_size=(-1, -1), softmax_scale=None, dropout_p=0.0, **kwargs):\n"
        "            q_sdpa = q.transpose(1, 2)\n"
        "            k_sdpa = k.transpose(1, 2)\n"
        "            v_sdpa = v.transpose(1, 2)\n"
        "            q_len, kv_len = q_sdpa.shape[-2], k_sdpa.shape[-2]\n"
        "            q_heads, kv_heads = q_sdpa.shape[1], k_sdpa.shape[1]\n"
        "            gqa_repeat = None\n"
        "            if q_heads != kv_heads:\n"
        "                if q_heads % kv_heads != 0:\n"
        "                    raise ValueError(\"GQA head count is not divisible by KV head count\")\n"
        "                gqa_repeat = q_heads // kv_heads\n"
        "            left, right = window_size if window_size is not None else (-1, -1)\n"
        "            left, right = int(left), int(right)\n"
        "            use_native_causal = bool(causal) and q_len == kv_len and left < 0 and right < 0\n"
        "            use_native_gqa = gqa_repeat is not None and (\n"
        "                use_native_causal\n"
        "                or (not causal and left < 0 and right < 0)\n"
        "                or (causal and q_len == 1 and left < 0 and right < 0)\n"
        "            )\n"
        "            if gqa_repeat is not None and not use_native_gqa:\n"
        "                # Keep masked/windowed paths on the portable explicit-head\n"
        "                # route; fused SDPA GQA is used only on unmasked fast paths.\n"
        "                k_sdpa = k_sdpa.repeat_interleave(gqa_repeat, dim=1)\n"
        "                v_sdpa = v_sdpa.repeat_interleave(gqa_repeat, dim=1)\n"
        "            attention_kwargs = {\"dropout_p\": float(dropout_p)}\n"
        "            if use_native_gqa:\n"
        "                # Kaggle's pinned SDPA supports native GQA and avoids\n"
        "                # materializing repeated K/V heads on every decode call.\n"
        "                attention_kwargs[\"enable_gqa\"] = True\n"
        "            if use_native_causal:\n"
        "                attention_kwargs[\"is_causal\"] = True\n"
        "            elif causal and q_len == 1 and left < 0 and right < 0:\n"
        "                # FlashAttention's bottom-right causal semantics make a\n"
        "                # single cached query attend to every KV entry.  Avoid a\n"
        "                # per-token arange/compare/mask CUDA launch in this hot path.\n"
        "                attention_kwargs[\"is_causal\"] = False\n"
        "            elif causal or left >= 0 or right >= 0:\n"
        "                q_pos = torch.arange(q_len, device=q.device) + (kv_len - q_len)\n"
        "                k_pos = torch.arange(kv_len, device=q.device)\n"
        "                allowed = torch.ones((q_len, kv_len), dtype=torch.bool, device=q.device)\n"
        "                if causal:\n"
        "                    allowed &= k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)\n"
        "                if left >= 0:\n"
        "                    allowed &= k_pos.unsqueeze(0) >= (q_pos - left).unsqueeze(1)\n"
        "                if right >= 0:\n"
        "                    allowed &= k_pos.unsqueeze(0) <= (q_pos + right).unsqueeze(1)\n"
        "                attention_kwargs[\"attn_mask\"] = allowed\n"
        "                attention_kwargs[\"is_causal\"] = False\n"
        "            if softmax_scale is not None:\n"
        "                attention_kwargs[\"scale\"] = float(softmax_scale)\n"
        "            try:\n"
        "                out = _F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, **attention_kwargs)\n"
        "            except TypeError:\n"
        "                if not use_native_gqa:\n"
        "                    raise\n"
        "                attention_kwargs.pop(\"enable_gqa\", None)\n"
        "                k_sdpa = k_sdpa.repeat_interleave(gqa_repeat, dim=1)\n"
        "                v_sdpa = v_sdpa.repeat_interleave(gqa_repeat, dim=1)\n"
        "                out = _F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, **attention_kwargs)\n"
        "            return out.transpose(1, 2)\n"
        "        import unsloth.models.qwen3 as _uq3\n"
        "        if not hasattr(_uq3, \"flash_attn_func\") or _uq3.flash_attn_func is None:\n"
        "            _uq3.flash_attn_func = _fallback_flash_attn_func\n"
        "        import unsloth.models.llama as _ul\n"
        "        if not hasattr(_ul, \"flash_attn_func\") or _ul.flash_attn_func is None:\n"
        "            _ul.flash_attn_func = _fallback_flash_attn_func\n"
        "    except Exception:\n"
        "        pass\n\n"
        "    if rank == 0:\n"
        "        _flash_canary = {\"native_available\": False, \"shim_copy_available\": False, \"fallback_max_abs_error\": None, \"shim_copy_max_abs_error\": None, \"all_false_row_max_abs_error\": None, \"native_max_abs_error\": None}\n"
        "        try:\n"
        "            _device = torch.device(\"cuda\" if torch.cuda.is_available() else \"cpu\")\n"
        "            _dtype = torch.float16 if _device.type == \"cuda\" else torch.float32\n"
        "            _starter_fallback = globals().get(\"_STARTER_FALLBACK_FLASH_ATTN\")\n"
        "            if _starter_fallback is None:\n"
        "                raise RuntimeError(\"starter and worker fallback shims are not both available\")\n"
        "            _flash_canary[\"shim_copy_available\"] = True\n"
        "            _shim_copy_error = 0.0\n"
        "            _fallback_error = 0.0\n"
        "            _all_false_error = 0.0\n"
        "            _native_q = _native_k = _native_v = _native_fallback_out = None\n"
        "            for _q_len, _kv_len in ((1, 4), (4, 1)):\n"
        "                _q = torch.zeros((1, _q_len, 4, 8), device=_device, dtype=_dtype)\n"
        "                _k = torch.zeros((1, _kv_len, 2, 8), device=_device, dtype=_dtype)\n"
        "                _v = (torch.arange(_kv_len, device=_device, dtype=_dtype) * 2 + 2).view(1, _kv_len, 1, 1).expand(1, _kv_len, 2, 8)\n"
        "                _worker_out = _fallback_flash_attn_func(_q, _k, _v, causal=True)\n"
        "                _starter_out = _starter_fallback(_q, _k, _v, causal=True)\n"
        "                _shim_copy_error = max(_shim_copy_error, float((_worker_out - _starter_out).abs().max().item()))\n"
        "                if _q_len == 1:\n"
        "                    _expected = float((torch.arange(_kv_len, device=_device, dtype=_dtype) * 2 + 2).mean().item())\n"
        "                    _fallback_error = max(_fallback_error, float((_worker_out - _expected).abs().max().item()))\n"
        "                    _native_q, _native_k, _native_v, _native_fallback_out = _q, _k, _v, _worker_out\n"
        "                else:\n"
        "                    # FlashAttention's bottom-right causal mask has all-false\n"
        "                    # rows when q_len > kv_len; SDPA must return zeros there.\n"
        "                    _all_false_error = max(_all_false_error, float(_worker_out[:, : _q_len - _kv_len].abs().max().item()))\n"
        "                    _fallback_error = max(_fallback_error, float((_worker_out[:, -_kv_len:] - 2.0).abs().max().item()))\n"
            "            _native_flash = None\n"
        "            try:\n"
        "                from flash_attn import flash_attn_func as _native_flash\n"
        "            except Exception:\n"
        "                pass\n"
        "            if _native_flash is None:\n"
        "                # These imports are local to the worker function; using globals()\n"
        "                # silently skipped an installed Unsloth native kernel.\n"
        "                for _candidate in (locals().get(\"_uq3\"), locals().get(\"_ul\")):\n"
        "                    _candidate_fn = getattr(_candidate, \"flash_attn_func\", None)\n"
        "                    if _candidate_fn is not None and _candidate_fn is not _fallback_flash_attn_func:\n"
        "                        _native_flash = _candidate_fn\n"
        "                        break\n"
        "            _native_error = None\n"
        "            if _native_flash is not None:\n"
        "                _flash_canary[\"native_available\"] = True\n"
        "                _native_out = _native_flash(_native_q, _native_k, _native_v, causal=True)\n"
        "                _native_error = float((_native_out - _native_fallback_out).abs().max().item())\n"
        "            _flash_canary.update({\"fallback_max_abs_error\": _fallback_error, \"shim_copy_max_abs_error\": _shim_copy_error, \"all_false_row_max_abs_error\": _all_false_error, \"native_max_abs_error\": _native_error, \"device\": str(_device)})\n"
        "            _canary_path = \"/kaggle/working/nvarc_flash_attention_fallback_canary.json\"\n"
        "            _canary_tmp = _canary_path + \".tmp\"\n"
        "            with open(_canary_tmp, \"w\") as _stream:\n"
        "                json.dump(_flash_canary, _stream, sort_keys=True)\n"
        "            os.replace(_canary_tmp, _canary_path)\n"
        "            if (_fallback_error > 1e-2 or _shim_copy_error > 1e-2 or _all_false_error > 1e-2 or (_native_error is not None and _native_error > 5e-2)):\n"
        "                raise RuntimeError(f\"flash attention fallback equivalence failed: {_flash_canary}\")\n"
        "        except Exception as _flash_exc:\n"
        "            _flash_canary[\"error\"] = f\"{type(_flash_exc).__name__}: {_flash_exc}\"\n"
        "            if getattr(CFG, \"PUBLIC_L4_VALIDATION\", False):\n"
        "                raise\n"
        "            try:\n"
        "                with open(\"/kaggle/working/nvarc_flash_attention_fallback_canary.json\", \"w\") as _stream:\n"
        "                    json.dump(_flash_canary, _stream, sort_keys=True)\n"
        "            except Exception:\n"
        "                pass\n\n"
        "    with open(f\"/kaggle/worker{rank}\", \"w\") as f:\n"
        "        f.write(\"Ok\")\n\n"
        "    print(f\"[Rank {rank}] start!\")\n"
        "    arc_solver.worker(rank, queue, end_time)\n"
        "    print(f\"[Rank {rank}] done!\")"
    )
    if cell7.count(old_worker) != 1:
        raise RuntimeError("local_worker in starter.py changed")
    cell7 = cell7.replace(old_worker, new_worker, 1)
    _set_text(notebook["cells"][7], cell7)

    starter_code = cell7.split("\n", 1)[1]
    starter_hash_raw = hashlib.sha256(starter_code.encode()).hexdigest()
    starter_hash_nl = hashlib.sha256((starter_code.rstrip("\n") + "\n").encode()).hexdigest()

    # Cell 9: run_all.py with environment sanitization
    cell9 = _text(notebook["cells"][9])
    old_run_all_prefix = (
        "%%writefile run_all.py\n"
        "from __future__ import annotations\n\n"
        "import subprocess\n"
    )
    new_run_all_prefix = (
        "%%writefile run_all.py\n"
        "from __future__ import annotations\n\n"
        "import os\n"
        "import sys\n\n"
        "# Ensure system site-packages precede any utility script patches (e.g. sorokin)\n"
        "_sorokin = [p for p in sys.path if 'pip_install_unsloth_flash_patch' in p]\n"
        "_other = [p for p in sys.path if 'pip_install_unsloth_flash_patch' not in p]\n"
        "sys.path[:] = _other + _sorokin\n\n"
        "_clean_env = [p for p in os.environ.get('PYTHONPATH', '').split(':') if p and 'pip_install_unsloth_flash_patch' not in p]\n"
        "_sorokin_env = [p for p in os.environ.get('PYTHONPATH', '').split(':') if 'pip_install_unsloth_flash_patch' in p]\n"
        "if not _sorokin_env and _sorokin:\n"
        "    _sorokin_env = list(_sorokin)\n"
        "_sys_dirs = [p for p in sys.path if ('site-packages' in p or 'dist-packages' in p) and 'pip_install_unsloth_flash_patch' not in p]\n"
        "for _d in reversed(_sys_dirs):\n"
        "    if _d not in _clean_env:\n"
        "        _clean_env.insert(0, _d)\n"
        "if _sorokin_env:\n"
        "    os.environ['PYTHONPATH'] = ':'.join(_clean_env + _sorokin_env)\n\n"
        + UNSLOTH_COMPAT_SHIM + "\n"
        "import subprocess\n"
    )
    if cell9.count(old_run_all_prefix) != 1:
        raise RuntimeError("run_all.py prefix changed")
    cell9 = cell9.replace(old_run_all_prefix, new_run_all_prefix, 1)
    _set_text(notebook["cells"][9], cell9)

    run_all_code = cell9.split("\n", 1)[1]
    run_all_hash_raw = hashlib.sha256(run_all_code.encode()).hexdigest()
    run_all_hash_nl = hashlib.sha256((run_all_code.rstrip("\n") + "\n").encode()).hexdigest()

    # Cell 11: settings gate and unified runtime clock setup (no dummy runner)
    guard = _text(notebook["cells"][11])
    old_hashes = "'settings.py': ['ab9b7303d9504034bf95158c283aa3328612cc02649083dd4ab2198194933f3f', 'f7af41f97cc73a8c14d24c22374ce7c5257af929a6e5ce361428ab006376e5dc']"
    new_hashes = (
        f"'settings.py': ['ab9b7303d9504034bf95158c283aa3328612cc02649083dd4ab2198194933f3f', "
        f"'f7af41f97cc73a8c14d24c22374ce7c5257af929a6e5ce361428ab006376e5dc', "
        f"'{settings_hash_nl}', '{settings_hash_raw}']"
    )
    if guard.count(old_hashes) != 1:
        raise RuntimeError("expected runtime hashes for settings.py changed")
    guard = guard.replace(old_hashes, new_hashes, 1)

    old_starter_hashes = "'starter.py': ['d9c77230d0b1c50c5166c5040fb4c45dc6406c5aa9355362c67b3d10c53768a3', 'f8acf3c2f2461d4e5b3d864bb276d7f184d31db38e3c3611231eb241e645fac6']"
    new_starter_hashes = (
        f"'starter.py': ['d9c77230d0b1c50c5166c5040fb4c45dc6406c5aa9355362c67b3d10c53768a3', "
        f"'f8acf3c2f2461d4e5b3d864bb276d7f184d31db38e3c3611231eb241e645fac6', "
        f"'{starter_hash_nl}', '{starter_hash_raw}']"
    )
    if guard.count(old_starter_hashes) != 1:
        raise RuntimeError("expected runtime hashes for starter.py changed")
    guard = guard.replace(old_starter_hashes, new_starter_hashes, 1)

    old_run_all_hashes = "'run_all.py': ['3caf0c028a5ba8ad6a721274e57a0bd84883481462b246ae2c55630d7348a413', 'ffc9f82fcf3174bb8be926f04109dbe488a35c25fffe1ca942755b42e2fca823']"
    new_run_all_hashes = (
        f"'run_all.py': ['3caf0c028a5ba8ad6a721274e57a0bd84883481462b246ae2c55630d7348a413', "
        f"'ffc9f82fcf3174bb8be926f04109dbe488a35c25fffe1ca942755b42e2fca823', "
        f"'{run_all_hash_nl}', '{run_all_hash_raw}']"
    )
    if guard.count(old_run_all_hashes) != 1:
        raise RuntimeError("expected runtime hashes for run_all.py changed")
    guard = guard.replace(old_run_all_hashes, new_run_all_hashes, 1)

    old_guard_tail = (
        "if CFG.is_rerun():\n"
        "    if not Path(CFG.MODEL_PATH).is_dir():\n"
        "        raise RuntimeError(f\"canonical NVARC model mount is missing: {CFG.MODEL_PATH}\")\n"
        "    clock_path = Path(\"/kaggle/working/nvarc_opencode_clock.json\")\n"
        "    if not clock_path.is_file():\n"
        "        raise RuntimeError(\"shared deadline receipt is missing; refusing to start primary\")\n"
        "    try:\n"
        "        clock = json.loads(clock_path.read_text())\n"
        "    except (OSError, json.JSONDecodeError) as exc:\n"
        "        raise RuntimeError(\"shared deadline receipt is unreadable\") from exc\n"
        "    if (\n"
        "        not isinstance(clock, dict)\n"
        "        or int(clock.get(\"total_seconds\", -1)) != 12 * 3600\n"
        "        or float(clock.get(\"hard_stop\", 0)) <= float(clock.get(\"start\", 0))\n"
        "        or clock.get(\"deadline_started_in_first_execution_cell\") is not True\n"
        "    ):\n"
        "        raise RuntimeError(\"shared deadline receipt was not started by the first execution cell\")\n"
        "    clock.update(\n"
        "        {\n"
        "            \"format_version\": 2,\n"
        "            \"historical_scored_source_notebook_sha256\": '8b06c5ab5626c93345f58f972d06493fb3c95db0725f23a7f2b5949bf5cf22a8',\n"
        "            \"normalized_settings_cell_sha256\": 'df364fc5e0394b213d384143e768cfbe351909a3de12bb02ff4776ab986d198b',\n"
        "            \"resolved_primary_settings\": resolved_primary_settings,\n"
        "            \"resolved_primary_settings_sha256\": resolved_primary_settings_sha256,\n"
        "            \"canonical_primary_runtime_file_sha256\": observed_runtime_hashes,\n"
        "            \"fallback_source_sha256\": {'src/modules/nvarc_opencode_ensemble.py': '11e5e2946638e3d3d362dd8d7f52dd072ea13c0ee237a9cdcb261a1a8cf962c7', 'src/modules/opencode_arc_runner.py': '916a116af604907e8bbda027daa9cc1aac827c16c01b64786955e9d7e1fa4291', 'src/modules/arc_tools.py': '59e1a4d3fbf8ea7f7c0afc4f8015281f55d79d3eaa1411f9354c33d8d73001a3', 'scripts/arc_eval_parse.py': '95ffd37dc837639d8125bfd2c73a52fd46f9a1ee74217ffb5ee591c6883de3f0', 'scripts/eval_opencode_precommit_reconcile_arc2.py': 'd9d606e0d49791d85bc005226641e7c02cdef70c1d042d89e875d02bae333b08', 'scripts/run_nvarc_opencode_fallback.py': '79dbbdb704731f9ed9c63f19faf225269bf1aa4720422ed7f3e4fca5d842263b'},\n"
        "            \"policy\": \"scored-equivalent-primary-then-residual-time-holes-only\",\n"
        "        }\n"
        "    )\n"
        "    temporary = clock_path.with_name(clock_path.name + \".tmp\")\n"
        "    temporary.write_text(json.dumps(clock, sort_keys=True) + \"\\n\")\n"
        "    temporary.replace(clock_path)\n"
        "    print(\"Canonical NVARC primary clock:\", json.dumps(clock, sort_keys=True))\n"
        "else:\n"
        "    Path(\"run_all.py\").write_text('from __future__ import annotations\\n\\nimport json\\nfrom pathlib import Path\\n\\nimport settings as CFG\\n\\n\\ndef main() -> None:\\n    challenges = json.loads(Path(\"/kaggle/input/arc-prize-2026-arc-agi-2/arc-agi_evaluation_challenges.json\").read_text())\\n    submission = {\\n        str(task_id): [\\n            {\"attempt_1\": [[0]], \"attempt_2\": [[0]]}\\n            for _query in task.get(\"test\", [])\\n        ]\\n        for task_id, task in challenges.items()\\n    }\\n    output = Path(CFG.SUBMISSION_PATH)\\n    temporary = output.with_name(output.name + \".tmp\")\\n    temporary.write_text(json.dumps(submission) + \"\\\\n\")\\n    temporary.replace(output)\\n    print(\\n        \"VISIBLE_FAST_COMPLETE: wrote structural output without starting \"\\n        \"NVARC or OpenCode; hidden competition reruns use the scored-equivalent primary\",\\n        \"tasks=\", len(submission),\\n    )\\n\\n\\nif __name__ == \"__main__\":\\n    main()\\n')\n"
        "    print(\"Installed visible-only quota-saving runner; hidden primary is unchanged\")"
    )
    new_guard_tail = (
        "if CFG.is_rerun():\n"
        "    if not Path(CFG.MODEL_PATH).is_dir():\n"
        "        raise RuntimeError(f\"canonical NVARC model mount is missing: {CFG.MODEL_PATH}\")\n"
        "    clock_path = Path(\"/kaggle/working/nvarc_opencode_clock.json\")\n"
        "    if not clock_path.is_file():\n"
        "        raise RuntimeError(\"shared deadline receipt is missing; refusing to start primary\")\n"
        "    try:\n"
        "        clock = json.loads(clock_path.read_text())\n"
        "    except (OSError, json.JSONDecodeError) as exc:\n"
        "        raise RuntimeError(\"shared deadline receipt is unreadable\") from exc\n"
        "    if (\n"
        "        not isinstance(clock, dict)\n"
        "        or int(clock.get(\"total_seconds\", -1)) != 12 * 3600\n"
        "        or float(clock.get(\"hard_stop\", 0)) <= float(clock.get(\"start\", 0))\n"
        "        or clock.get(\"deadline_started_in_first_execution_cell\") is not True\n"
        "    ):\n"
        "        raise RuntimeError(\"shared deadline receipt was not started by the first execution cell\")\n"
        "    clock.update(\n"
        "        {\n"
        "            \"format_version\": 2,\n"
        "            \"historical_scored_source_notebook_sha256\": '8b06c5ab5626c93345f58f972d06493fb3c95db0725f23a7f2b5949bf5cf22a8',\n"
        f"            \"normalized_settings_cell_sha256\": {cell3_hash!r},\n"
        "            \"resolved_primary_settings\": resolved_primary_settings,\n"
        "            \"resolved_primary_settings_sha256\": resolved_primary_settings_sha256,\n"
        "            \"canonical_primary_runtime_file_sha256\": observed_runtime_hashes,\n"
        "            \"fallback_source_sha256\": {'src/modules/nvarc_opencode_ensemble.py': '11e5e2946638e3d3d362dd8d7f52dd072ea13c0ee237a9cdcb261a1a8cf962c7', 'src/modules/opencode_arc_runner.py': '916a116af604907e8bbda027daa9cc1aac827c16c01b64786955e9d7e1fa4291', 'src/modules/arc_tools.py': '59e1a4d3fbf8ea7f7c0afc4f8015281f55d79d3eaa1411f9354c33d8d73001a3', 'scripts/arc_eval_parse.py': '95ffd37dc837639d8125bfd2c73a52fd46f9a1ee74217ffb5ee591c6883de3f0', 'scripts/eval_opencode_precommit_reconcile_arc2.py': 'd9d606e0d49791d85bc005226641e7c02cdef70c1d042d89e875d02bae333b08', 'scripts/run_nvarc_opencode_fallback.py': '79dbbdb704731f9ed9c63f19faf225269bf1aa4720422ed7f3e4fca5d842263b'},\n"
        "            \"policy\": \"scored-equivalent-primary-then-residual-time-holes-only\",\n"
        "        }\n"
        "    )\n"
        "    temporary = clock_path.with_name(clock_path.name + \".tmp\")\n"
        "    temporary.write_text(json.dumps(clock, sort_keys=True) + \"\\n\")\n"
        "    temporary.replace(clock_path)\n"
        "    print(\"Canonical NVARC primary clock:\", json.dumps(clock, sort_keys=True))\n"
        "else:\n"
        "    Path(\"run_all.py\").write_text('from __future__ import annotations\\n\\nimport json\\nfrom pathlib import Path\\n\\nimport settings as CFG\\n\\n\\ndef main() -> None:\\n    p = Path(CFG.challenges_path())\\n    if not p.is_file():\\n        candidates = [\\n            Path(\"/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_challenges.json\"),\\n            Path(\"/kaggle/input/arc-prize-2026-arc-agi-2/arc-agi_evaluation_challenges.json\"),\\n            Path(\"/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json\"),\\n            Path(\"/kaggle/input/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json\"),\\n        ]\\n        p = next((c for c in candidates if c.is_file()), None)\\n    if p is None or not p.is_file():\\n        raise FileNotFoundError(f\"cannot find challenges: {CFG.challenges_path()}\")\\n    challenges = json.loads(p.read_text())\\n    submission = {\\n        str(task_id): [\\n            {\"attempt_1\": [[0]], \"attempt_2\": [[0]]}\\n            for _query in task.get(\"test\", [])\\n        ]\\n        for task_id, task in challenges.items()\\n    }\\n    output = Path(CFG.SUBMISSION_PATH)\\n    temporary = output.with_name(output.name + \".tmp\")\\n    temporary.write_text(json.dumps(submission) + \"\\\\n\")\\n    temporary.replace(output)\\n    print(\\n        \"VISIBLE_FAST_COMPLETE: wrote structural output without starting \"\\n        \"NVARC or OpenCode; hidden competition reruns use the scored-equivalent primary\",\\n        \"tasks=\", len(submission),\\n    )\\n\\n\\nif __name__ == \"__main__\":\\n    main()\\n')\n"
        "    print(\"Installed visible-only quota-saving runner; hidden primary is unchanged\")"
    )
    if guard.count(old_guard_tail) != 1:
        raise RuntimeError("old guard tail block changed")
    guard = guard.replace(old_guard_tail, new_guard_tail, 1)
    _set_text(notebook["cells"][11], guard)

    # Cell 12: Ensure hidden-rerun execution has sanitization shim
    c12_text = _text(notebook["cells"][12])
    old_c12_run = (
        "    try:\n"
        "        try:\n"
        "            result = subprocess.run([sys.executable, \"run_all.py\"], check=False)\n"
    )
    new_c12_run = (
        "    try:\n"
        "        try:\n"
        "            _sorokin = [p for p in sys.path if \"pip_install_unsloth_flash_patch\" in p]\n"
        "            _other = [p for p in sys.path if \"pip_install_unsloth_flash_patch\" not in p]\n"
        "            sys.path[:] = _other + _sorokin\n"
        "            _clean_env = [p for p in os.environ.get(\"PYTHONPATH\", \"\").split(\":\") if p and \"pip_install_unsloth_flash_patch\" not in p]\n"
        "            _sorokin_env = [p for p in os.environ.get(\"PYTHONPATH\", \"\").split(\":\") if \"pip_install_unsloth_flash_patch\" in p]\n"
        "            if not _sorokin_env and _sorokin:\n"
        "                _sorokin_env = list(_sorokin)\n"
        "            _sys_dirs = [p for p in sys.path if (\"site-packages\" in p or \"dist-packages\" in p) and \"pip_install_unsloth_flash_patch\" not in p]\n"
        "            for _d in reversed(_sys_dirs):\n"
        "                if _d not in _clean_env:\n"
        "                    _clean_env.insert(0, _d)\n"
        "            if _sorokin_env:\n"
        "                os.environ[\"PYTHONPATH\"] = \":\".join(_clean_env + _sorokin_env)\n"
        + "".join("            " + l if l.strip() else l for l in UNSLOTH_COMPAT_SHIM.splitlines(keepends=True))
        + "            result = subprocess.run([sys.executable, \"run_all.py\"], check=False)\n"
    )
    if c12_text.count(old_c12_run) != 1:
        raise RuntimeError("Cell 12 run_all invocation block changed")
    c12_text = c12_text.replace(old_c12_run, new_c12_run, 1)
    _set_text(notebook["cells"][12], c12_text)

    # Cell 17: OpenCode metadata, unattempted multi-test order, and public smoke test execution
    runtime = _text(notebook["cells"][17])
    constants, _node = _literal_assignment(runtime, "CONSTANTS")
    metadata = constants["METADATA"]
    metadata["run_id"] = RUN_ID
    metadata["hidden_max_seconds"] = float(HIDDEN_MAX_SECONDS)
    metadata["submission_policy"] = (
        "nvarc-primary-holes-only-opencode-unattempted-multi-test-descending-continuous-admission"
    )
    metadata["task_order_policy"] = {
        "primary": "unattempted multi-test tasks first (3+ then 2), then unattempted single-test, then attempted holes",
        "buckets": "unattempted multi-test (3+, 2) -> unattempted single-test (1) -> attempted multi-test holes -> attempted single-test holes",
        "within_bucket": "original audited NVARC hole-plan order",
        "query_labels_read": False,
        "scores_read": False,
    }
    runtime = _replace_assignment(runtime, "CONSTANTS", constants)

    old_clock_read = (
        "HIDDEN_RERUN = os.getenv(\"KAGGLE_IS_COMPETITION_RERUN\", \"\").strip().lower() in {\"1\", \"true\", \"yes\", \"on\"}\n"
        "if HIDDEN_RERUN:\n"
        "    _shared_clock_path = Path(\"/kaggle/working/nvarc_opencode_clock.json\")\n"
        "    if not _shared_clock_path.is_file():\n"
        "        raise RuntimeError(\"NVARC shared competition clock is missing\")\n"
        "    _shared_clock = json.loads(_shared_clock_path.read_text())\n"
        "    STARTED = float(_shared_clock[\"start\"])\n"
        "else:\n"
        "    STARTED = time.time()"
    )
    new_clock_read = (
        "HIDDEN_RERUN = os.getenv(\"KAGGLE_IS_COMPETITION_RERUN\", \"\").strip().lower() in {\"1\", \"true\", \"yes\", \"on\"}\n"
        "_shared_clock_path = Path(\"/kaggle/working/nvarc_opencode_clock.json\")\n"
        "if _shared_clock_path.is_file():\n"
        "    _shared_clock = json.loads(_shared_clock_path.read_text())\n"
        "    STARTED = float(_shared_clock[\"start\"])\n"
        "else:\n"
        "    STARTED = time.time()"
    )
    if runtime.count(old_clock_read) != 1:
        raise RuntimeError("clock read block changed")
    runtime = runtime.replace(old_clock_read, new_clock_read, 1)

    old_order = """        random.Random(20260909).shuffle(hole_ids)
        ordered_ids = hole_ids + [task_id for task_id in sorted(challenges) if task_id not in set(hole_ids)]"""
    new_order = """        original_hole_order = {task_id: index for index, task_id in enumerate(hole_ids)}

        def is_unattempted(task_id):
            task_rows = slot_payload.get("slots", {}).get(task_id, [])
            if not task_rows:
                return True
            if not isinstance(task_rows, list) or any(not isinstance(row, dict) for row in task_rows):
                return False
            return all(
                len(row.get("kept", [])) == 0
                and all(row.get(att, {}).get("occurrences", 0) == 0 for att in ("attempt_1", "attempt_2"))
                for row in task_rows
            )

        def task_priority_key(task_id):
            unattempted = is_unattempted(task_id)
            num_tests = len(challenges[task_id].get("test", []))
            if unattempted and num_tests > 1:
                tier = 0
            elif unattempted:
                tier = 1
            elif num_tests > 1:
                tier = 2
            else:
                tier = 3
            return (
                tier,
                -num_tests,
                original_hole_order[task_id],
                task_id,
            )

        hole_ids = sorted(hole_ids, key=task_priority_key)
        ordered_ids = hole_ids + [task_id for task_id in sorted(challenges) if task_id not in set(hole_ids)]"""
    if runtime.count(old_order) != 1:
        raise RuntimeError("hidden task-order block changed")
    runtime = runtime.replace(old_order, new_order, 1)

    old_selection = '"selection": "explicit NVARC hole tasks only; shuffled with Python Random seed 20260909",\n            "task_order_seed": 20260909,'
    new_selection = '"selection": "unattempted multi-test tasks first (3+ then 2), then unattempted single-test, then attempted holes, preserving stable plan order within each bucket",\n            "task_order_seed": None,\n            "task_order_policy": "unattempted-multi-test-count-descending",'
    if runtime.count(old_selection) != 1:
        raise RuntimeError("hidden task-order receipt changed")
    runtime = runtime.replace(old_selection, new_selection, 1)

    _set_text(notebook["cells"][17], runtime)

    kaggle = notebook.setdefault("metadata", {}).setdefault("kaggle", {})
    kaggle["accelerator"] = "nvidiaL4"
    kaggle["isInternetEnabled"] = False
    return notebook


def main() -> None:
    notebook = build_notebook()
    payload = json.dumps(notebook, indent=1) + "\n"
    OUTPUT.write_text(payload)
    if DIST_DIR.is_dir():
        DIST_OUTPUT.write_text(payload)
    print(f"Generated {OUTPUT} (sha256={hashlib.sha256(payload.encode()).hexdigest()})")
    if DIST_DIR.is_dir():
        print(f"Synced {DIST_OUTPUT}")


if __name__ == "__main__":
    main()
