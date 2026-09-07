import importlib.util
from pathlib import Path


def test_native_audit_rejects_unfinished_stage(tmp_path):
    import pytest
    p=Path(__file__).resolve().parents[1]/'scripts/audit_drm_memory_native_stage.py'
    spec=importlib.util.spec_from_file_location('native_audit',p)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    with pytest.raises(FileNotFoundError):
        m.audit(tmp_path)


def test_legacy_names_normalize_without_losing_tensors():
    import torch
    p=Path(__file__).resolve().parents[1]/'scripts/audit_drm_memory_native_stage.py'
    spec=importlib.util.spec_from_file_location('native_audit',p)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    x=torch.ones(2)
    normalized=m.normalize({'model.inner.embed_tokens.weight':x,'model.inner.L_init':x})
    assert set(normalized)=={'core.embed_tokens.weight','core.embed_tokens_labels.weight','core.scratchpad_init'}
