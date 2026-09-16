import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'dsl_audit', ROOT / 'scripts/audit_opencode_generic_dsl_use_live.py')
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def test_repeated_stage_summary_is_one_tool_call():
    call = {'call_id': 'same-tool-call',
            'arguments': {'filePath': '/workspace/arc_dsl_quickstart.md'},
            'output': 'quickstart content'}
    row = {'task_id': 'example', 'status': 'PASS', 'top1_hits': 1,
           'top2_hits': 1, 'query_count': 1, 'seconds': 10}
    detail = {'task_id': 'example', 'arm': AUDIT.ARM, 'source': 'def transform(grid): return grid',
              'prompts': ['Optional generic grid primitives are available in dsl.py'],
              'tool_trace': [[call], [dict(call)]]}
    result = AUDIT.inspect_detail(row, detail)
    assert result['tool_calls'] == 1
    assert result['quickstart_argument_calls'] == 1
    detail['tool_trace'][1][0]['call_id'] = 'new-tool-call'
    result = AUDIT.inspect_detail(row, detail)
    assert result['tool_calls'] == 2
    assert result['quickstart_argument_calls'] == 2
