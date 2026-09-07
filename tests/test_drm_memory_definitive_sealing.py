import importlib.util
from pathlib import Path
import hashlib
import pytest


def load(monkeypatch):
    scripts=Path(__file__).resolve().parents[1]/'scripts'
    monkeypatch.syspath_prepend(str(scripts))
    spec=importlib.util.spec_from_file_location('seal_study',scripts/'seal_drm_memory_definitive_study.py')
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_sealing_refuses_unfinished_before_report_or_labels(tmp_path,monkeypatch):
    m=load(monkeypatch)
    with pytest.raises(AssertionError,match='All generation'):
        m.seal(tmp_path,tmp_path/'absent_report',tmp_path/'absent_solutions')


def test_sealing_refuses_existing_seal(tmp_path,monkeypatch):
    m=load(monkeypatch)
    (tmp_path/'ALL_GENERATION_COMPLETE').touch()
    (tmp_path/'FINAL_SEAL.json').write_text('preserve')
    with pytest.raises(AssertionError,match='Refuse overwrite'):
        m.seal(tmp_path,tmp_path/'absent_report',tmp_path/'absent_solutions')
    assert (tmp_path/'FINAL_SEAL.json').read_text()=='preserve'


def test_inventory_does_not_follow_external_links(tmp_path,monkeypatch):
    m=load(monkeypatch)
    root=tmp_path/'root';root.mkdir()
    outside=tmp_path/'outside';outside.mkdir()
    (root/'external').symlink_to(outside,target_is_directory=True)
    with pytest.raises(AssertionError,match='External symlink'):
        m.inventory(root)


def test_inventory_records_internal_links_and_hashes(tmp_path,monkeypatch):
    m=load(monkeypatch)
    p=tmp_path/'artifact';p.write_bytes(b'known content')
    (tmp_path/'alias').symlink_to(p)
    files,links=m.inventory(tmp_path)
    assert len(files)==2 and links=={'alias':str(p)}
    assert m.file_hash(p)==hashlib.sha256(b'known content').hexdigest()
