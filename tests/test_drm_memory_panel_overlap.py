import importlib.util
from pathlib import Path


def test_joint_color_and_rotation_invariance():
    path=Path(__file__).resolve().parents[1]/'scripts/audit_drm_memory_panel_overlap.py'
    spec=importlib.util.spec_from_file_location('overlap',path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    a={'input':[[1,2],[1,1]],'output':[[2,1],[1,2]]}
    b={'input':[[8,7],[7,7]],'output':[[7,8],[8,7]]}
    assert m.canonical_pair(a)==m.canonical_pair(b)
    b['output']=[[7,7],[7,7]]
    assert m.canonical_pair(a)!=m.canonical_pair(b)
