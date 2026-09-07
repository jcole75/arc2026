import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from tokenize_opencode_compact_sft import encode_row


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs['enable_thinking'] is False
        return 'INPUT<assistant>' + (messages[-1]['content']+'<end>' if len(messages)==3 else '')

    def encode(self, text, **kwargs):
        return [ord(c) for c in text]


def example():
    return {'id':'x', 'task_id':'a', 'task_weight':1.0,
            'messages':[{'role':'system','content':'s'}, {'role':'user','content':'u'},
                        {'role':'assistant','content':'ANSWER'}]}


def test_assistant_only_includes_termination():
    row = encode_row(example(), Tokenizer(), 100)
    boundary = row['prefix_tokens']
    assert row['labels'][:boundary] == [-100]*boundary
    assert ''.join(chr(i) for i in row['labels'][boundary:]) == 'ANSWER<end>'


def test_no_truncation_and_boundary_mismatch():
    with pytest.raises(ValueError, match='exceeds'):
        encode_row(example(), Tokenizer(), 10)

    class BrokenTokenizer(Tokenizer):
        def encode(self, text, **kwargs):
            values = super().encode(text, **kwargs)
            if 'ANSWER' in text:
                values[0] += 1
            return values

    with pytest.raises(ValueError, match='tokenized assistant boundary'):
        encode_row(example(), BrokenTokenizer(), 100)


def test_model_generation_stop_mapping(tmp_path, monkeypatch):
    import tokenize_opencode_compact_sft as module
    (tmp_path/'SNAPSHOT_COMPLETE.json').write_text('{}')
    monkeypatch.setattr(module, 'MODEL_MARKER_SHA256', module.digest(tmp_path/'SNAPSHOT_COMPLETE.json'))
    (tmp_path/'config.json').write_text(json.dumps({'model_type':'qwen3_5',
        'architectures':['Qwen3_5ForConditionalGeneration'],
        'text_config':{'vocab_size':100, 'eos_token_id':1}}))
    class MetadataTokenizer:
        eos_token_id = 2
        pad_token_id = 1
        def __len__(self): return 100
        def convert_tokens_to_ids(self,value):return {'<|im_end|>':2,'<|endoftext|>':1}[value]
    generation = tmp_path/'generation_config.json'
    generation.write_text(json.dumps({'eos_token_id':[1,2], 'pad_token_id':1}))
    assert module.check_model(tmp_path, MetadataTokenizer())['generation_eos_token_ids'] == [1,2]
    generation.write_text(json.dumps({'eos_token_id':[1], 'pad_token_id':1}))
    with pytest.raises(ValueError, match='termination mapping'):
        module.check_model(tmp_path, MetadataTokenizer())
    generation.unlink()
    result=module.check_model(tmp_path,MetadataTokenizer())
    assert result['explicit_generation_override_required'] is True
    assert result['generation_eos_token_ids']==[2,1]
