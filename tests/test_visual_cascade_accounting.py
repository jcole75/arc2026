import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from observe_arc_visual_pair import combined_tokens

def test_combined_tokens_count_refinement_once_for_multiple_queries():
    stage={'model_result':{'usage':{'prompt_tokens':10,'completion_tokens':20}}}
    executable={'usage':{'prompt_tokens':100,'completion_tokens':200}}
    result=combined_tokens({'stages':[stage],'executable_records':[executable,executable]})
    assert result=={'prompt':110,'completion':220,'total':330}
