"""
Author: Claude Opus 5.5 (Dr. Opus, autoresearch-arena session)
Date: 13-October-2026
PURPOSE: Give Qwen3.8-27B's MTP draft head a trimmed output vocabulary inside vLLM, without touching the target
    model. On ARC thinking the model emits only a few thousand of its 248,320 token ids (5,396 in 791k generated
    tokens, 12-Oct census), yet every draft step reads the full lm_head shard (~636 MB a card in bf16 at TP4) six
    times a step. With a K-row draft head the reads shrink by 248320/K.
    Lossless by construction: the draft only proposes, and the target verifies every token against its full
    vocabulary. A token outside the kept set simply cannot be drafted, which can only lower acceptance.
    How: vLLM 0.31's LocalArgmaxMixin (Qwen3_5MTP inherits it) already maps a reduced draft head back to target ids
    through `draft_id_to_target_id` (the EAGLE-3 d2t path) when the speculative config sets
    "use_local_argmax_reduction": true. This module swaps in a K-row ParallelLMHead loaded from lm_head.weight[kept],
    registers the d2t offsets, and makes compute_logits() scatter back to the full vocabulary (with -inf elsewhere)
    so any path that still asks for full logits stays correct.
    Activation: `import draft_vocab_trim; draft_vocab_trim.install()` in every vLLM process, done by the
    sitecustomize.py next to this file when its directory is on PYTHONPATH and ARC2_DRAFT_VOCAB points at a JSON list
    of kept token ids. Without ARC2_DRAFT_VOCAB nothing is patched.
SRP/DRY check: Pass - one patch, applied at import of vllm's qwen3_5_mtp module; kept-id selection is elsewhere.
"""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import json
import os
import sys

TARGET_MODULE = "vllm.model_executor.models.qwen3_5_mtp"


def _kept_ids() -> list[int] | None:
    path = os.environ.get("ARC2_DRAFT_VOCAB")
    if not path:
        return None
    ids = sorted({int(x) for x in json.load(open(path))})
    return ids or None


def patch_module(mod) -> None:
    """Patch Qwen3_5MTP in an already imported vllm qwen3_5_mtp module."""
    kept = _kept_ids()
    if kept is None or getattr(mod, "_ARC2_DRAFT_TRIM", False):
        return
    import torch
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    cls = mod.Qwen3_5MTP
    orig_init, orig_load, orig_logits = cls.__init__, cls.load_weights, cls.compute_logits
    k = len(kept)

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        if not isinstance(getattr(self, "lm_head", None), ParallelLMHead):
            return  # not the last pipeline rank
        cfg = self.config
        if getattr(cfg, "tie_word_embeddings", False):
            raise RuntimeError("draft vocab trim: tied embeddings are not supported")
        full = cfg.vocab_size
        if kept[-1] >= full:
            raise RuntimeError(f"draft vocab trim: kept id {kept[-1]} >= vocab_size {full}")
        prefix = getattr(self.lm_head, "prefix", "lm_head")
        del self.lm_head
        torch.cuda.empty_cache()
        self.lm_head = ParallelLMHead(k, cfg.hidden_size, quant_config=self.quant_config, prefix=prefix)
        self.logits_processor = LogitsProcessor(k)
        # load_eagle_model() swaps the draft head for the target's full lm_head unless the draft declares its own
        # and that copy differs (eagle/utils.py _should_share); a K-row head always differs in shape.
        self.has_own_lm_head = True
        spec = getattr(kwargs.get("vllm_config"), "speculative_config", None)
        if spec is not None and not getattr(spec, "use_local_argmax_reduction", False):
            print("[draft_vocab_trim] note: use_local_argmax_reduction is off, so drafts take the scatter path in "
                  "compute_logits (correct, but the gather is not saved)", file=sys.stderr, flush=True)
        dev = self.lm_head.weight.device
        ids = torch.tensor(kept, dtype=torch.long, device=dev)
        # LocalArgmaxMixin.get_top_tokens maps draft index j to target id j + d2t[j].
        self.register_buffer("draft_id_to_target_id", ids - torch.arange(k, dtype=torch.long, device=dev),
                             persistent=False)
        self.register_buffer("_arc2_kept_ids", ids, persistent=False)
        self._arc2_full_vocab = full

    def load_weights(self, weights):
        idx = None

        def trimmed():
            nonlocal idx
            for name, w in weights:
                if "lm_head" in name and name.endswith("weight") and w.dim() == 2 and w.shape[0] >= kept[-1] + 1:
                    if idx is None:
                        idx = torch.tensor(kept, dtype=torch.long, device=w.device)
                    w = w.index_select(0, idx)
                yield name, w

        return orig_load(self, trimmed())

    def compute_logits(self, hidden_states, *args, **kwargs):
        logits = orig_logits(self, hidden_states, *args, **kwargs)
        kept_ids = getattr(self, "_arc2_kept_ids", None)
        if logits is None or kept_ids is None:
            return logits
        out = logits.new_full((*logits.shape[:-1], self._arc2_full_vocab), float("-inf"))
        out[..., kept_ids] = logits[..., :k]
        return out

    cls.__init__, cls.load_weights, cls.compute_logits = __init__, load_weights, compute_logits
    mod._ARC2_DRAFT_TRIM = True
    print(f"[draft_vocab_trim] Qwen3_5MTP draft head trimmed to {k} of the target vocabulary "
          f"(pid {os.getpid()})", file=sys.stderr, flush=True)


class _Finder(importlib.abc.MetaPathFinder):
    """Patch qwen3_5_mtp right after vLLM imports it, in whichever process that happens."""

    def find_spec(self, fullname, path, target=None):
        if fullname != TARGET_MODULE:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                break
        else:
            return None
        loader = spec.loader
        exec_module = loader.exec_module

        def exec_and_patch(module):
            exec_module(module)
            patch_module(module)

        loader.exec_module = exec_and_patch
        return spec


def install() -> None:
    if _kept_ids() is None:
        return
    if TARGET_MODULE in sys.modules:
        patch_module(sys.modules[TARGET_MODULE])
    elif not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
