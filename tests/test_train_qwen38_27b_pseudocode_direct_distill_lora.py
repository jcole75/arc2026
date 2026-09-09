from types import SimpleNamespace
from scripts.train_qwen38_27b_pseudocode_direct_distill_lora import causal_target_positions, encode_direct_rows

def test_causal_target_positions_predict_only_assistant_tokens():
    example=SimpleNamespace(labels=[-100,-100,-100,7,8,9])
    assert causal_target_positions(example)==[2,3,4]

def test_causal_target_positions_handles_single_suffix_token():
    assert causal_target_positions(SimpleNamespace(labels=[-100,4]))==[0]

class TemplateTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert enable_thinking is False
        return "PREFIX\n<think>\n\n</think>\n\n"
    def __call__(self,text,add_special_tokens=False):
        return {"input_ids":[ord(x) for x in text]}

def test_direct_encoding_matches_qwen_no_thinking_prefix():
    row={"task_id":"abc","messages":[{"role":"user","content":"u"},{"role":"assistant","content":"PSEUDOCODE\nx\n\nPYTHON\n```python\ndef transform(grid): return grid\n```"}]}
    examples,stats=encode_direct_rows(TemplateTokenizer(),[row],10000)
    assert stats["kept"]==1
    ex=examples[0]; boundary=next(i for i,x in enumerate(ex.labels) if x!=-100)
    assert "<think>\n\n</think>\n\n" in "".join(map(chr,ex.input_ids[:boundary]))
    assert "".join(map(chr,ex.input_ids[boundary:])).startswith("PSEUDOCODE")

def test_direct_encoding_drops_only_rows_over_configured_cap():
    short={"task_id":"short","messages":[{"role":"user","content":"u"},{"role":"assistant","content":"x"}]}
    long={"task_id":"long","messages":[{"role":"user","content":"u"},{"role":"assistant","content":"x"*100}]}
    examples,stats=encode_direct_rows(TemplateTokenizer(),[short,long],80)
    assert [example.task_id for example in examples]==["short"]
    assert stats=={"rows":2,"kept":1,"skipped_long":1}
