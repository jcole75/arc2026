from dataclasses import replace

import pytest
import torch
from transformers import LongT5Config, LongT5ForConditionalGeneration

from src.modules import giotto as g


class Tokenizer:
    pad_token_id = 0

    def __call__(self, payload, *, max_length, **kwargs):
        if isinstance(payload, str):
            texts = [payload]
        else:
            texts = [p[0] if isinstance(p, tuple) else p for p in payload]
        ids = [[2 + ord(c) % 20 for c in text][:max_length-1] + [1] for text in texts]
        width = max(map(len, ids))
        ids = torch.tensor([row + [0] * (width-len(row)) for row in ids])
        return {'input_ids': ids, 'attention_mask': ids.ne(0).long()}


@pytest.fixture
def model():
    torch.manual_seed(73)
    return LongT5ForConditionalGeneration(LongT5Config(
        vocab_size=32, d_model=16, d_kv=4, d_ff=32, num_layers=1,
        num_decoder_layers=1, num_heads=4, local_radius=4, global_block_size=2,
        dropout_rate=0, decoder_start_token_id=0, pad_token_id=0, eos_token_id=1,
    )).eval()


def test_exact_scores_reuse_and_cache_lifetime(model, monkeypatch):
    tokenizer = Tokenizer()
    # Interleaved groups, variable target lengths, and two texts that tokenize
    # identically exercise restoration of order and exact-input grouping.
    records = [{'prompt_text': p, 'target_text': t} for p,t in
               [('abc','x'), ('q','xyz'), ('abc','xy'), ('uvw','zz')]]
    settings = g.GiottoSettings()
    monkeypatch.delenv('GIOTTO_SCORING_ENCODER_REUSE', raising=False)
    baseline = g._batched_component_loglikelihoods(model, tokenizer, 'cpu', records, settings)
    calls = []
    handle = model.get_encoder().register_forward_hook(lambda *args: calls.append(1))
    monkeypatch.setenv('GIOTTO_SCORING_ENCODER_REUSE', 'true')
    cached = g._batched_component_loglikelihoods(model, tokenizer, 'cpu', records, settings)
    assert cached == baseline
    assert len(calls) == 2  # abc and uvw have identical token IDs.
    with torch.no_grad():
        model.shared.weight.mul_(0.7)
    again = g._batched_component_loglikelihoods(model, tokenizer, 'cpu', records, settings)
    assert len(calls) == 4
    monkeypatch.delenv('GIOTTO_SCORING_ENCODER_REUSE')
    assert again == g._batched_component_loglikelihoods(model, tokenizer, 'cpu', records, settings)
    assert again != baseline
    handle.remove()


def test_oom_retries_whole_scalar_call(monkeypatch):
    monkeypatch.setenv('GIOTTO_SCORING_ENCODER_REUSE', 'true')
    def oom(*args):
        raise torch.cuda.OutOfMemoryError('injected')
    monkeypatch.setattr(g, '_encoder_reuse_component_loglikelihoods', oom)
    seen = []
    def scalar(m, t, prompt, target, device, **kwargs):
        seen.append(target)
        return float(len(seen))
    monkeypatch.setattr(g, 'teacher_forced_loglikelihood', scalar)
    records = [{'prompt_text':'same','target_text':str(i)} for i in range(3)]
    assert g._batched_component_loglikelihoods(None,None,'cpu',records,g.GiottoSettings()) == [1.,2.,3.]
    assert seen == ['0','1','2']


def test_reuse_rejects_training_or_decoder_batching(model, monkeypatch):
    monkeypatch.setenv('GIOTTO_SCORING_ENCODER_REUSE','true')
    records = [{'prompt_text':'a','target_text':'b'}]
    with pytest.raises(ValueError, match='scalar decoder'):
        g._batched_component_loglikelihoods(model,Tokenizer(),'cpu',records,
            replace(g.GiottoSettings(),scoring_batch_size=2))
    model.train()
    with pytest.raises(ValueError, match='model.eval'):
        g._batched_component_loglikelihoods(model,Tokenizer(),'cpu',records,g.GiottoSettings())
