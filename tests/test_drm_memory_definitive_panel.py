import importlib.util
from pathlib import Path


def test_panel_selection_is_label_blind_and_excludes_demo_reuse():
    path=Path(__file__).resolve().parents[1]/'scripts/prepare_drm_memory_definitive_panel.py'
    spec=importlib.util.spec_from_file_location('panel',path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    tasks={str(i):{'train':[{'input':[[i]],'output':[[i+1]]},
                           {'input':[[i+100]],'output':[[i+101]]}],
                  'test':[{'input':[[0]],'output':[[999]]}]} for i in range(20)}
    tasks['copy']=tasks['0']
    panel,_=m.select_panel(tasks,{'0'},6)
    assert '0' not in panel and 'copy' not in panel
    assert all(set(q)=={'input'} for t in panel.values() for q in t['test'])
    for task in tasks.values():
        task['test'][0]['output']=[[888]]
    changed,_=m.select_panel(tasks,{'0'},6)
    assert panel==changed
