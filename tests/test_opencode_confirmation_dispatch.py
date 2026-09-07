from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_opencode_reserved_confirmation import command


def test_confirmation_dispatch_preserves_model_adapter_and_role():
    args=(Path('/bundle'),Path('/runtime'),Path('/output'),1,'confirmation.service')
    compact=command({'kind':'compact','model':'teacher','adapter':'/adapter'},*args)
    assert compact[1]=='/bundle/run_opencode_compact_bf16_arm.sh' and compact[-1]=='/adapter'
    cascade=command({'kind':'cascade','model':'teacher','adapter':'/adapter'},*args)
    assert cascade[-3:]==['confirmation.service','/adapter','teacher27b']
    student=command({'kind':'cascade','model':'student','adapter':None},*args)
    assert student[-2:]==['','student']
    handoff=command({'kind':'handoff','model':'student','adapter':None},*args)
    assert handoff[1]=='/bundle/run_opencode_text_handoff_arm.sh'
    with pytest.raises(ValueError):command({'kind':'handoff','model':'teacher'},*args)
