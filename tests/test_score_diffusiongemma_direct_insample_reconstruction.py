import hashlib
import json

from scripts import score_diffusiongemma_direct_insample_reconstruction as scorer


def test_reconstruction_score_separates_selected_from_oracle(tmp_path, monkeypatch):
    monkeypatch.setattr(scorer, 'ROOT', tmp_path)
    (tmp_path / 'data').mkdir()
    (tmp_path / 'generation').mkdir()
    prompts = [{'item_id': f'train_{i:02d}', 'source_id': f'source_{i}'}
               for i in range(15)]
    targets = {row['item_id']: [[1]] for row in prompts}
    prompt_file = tmp_path / 'data/PROMPTS.json'
    prompt_file.write_text(json.dumps(prompts))
    (tmp_path / 'PLAN.json').write_text(json.dumps({
        'schema': 'diffusiongemma-direct-insample-reconstruction-v1',
        'run_id': 'test_reconstruction',
        'prompts_sha256': hashlib.sha256(prompt_file.read_bytes()).hexdigest(),
    }))
    (tmp_path / 'TARGETS_HOST_ONLY.json').write_text(json.dumps(targets))
    with (tmp_path / 'generation/records.jsonl').open('w') as out:
        for i, row in enumerate(prompts):
            for sample in range(16):
                exact = (i == 0 and sample < 9) or (i == 1 and sample == 15)
                value = 1 if exact else 2 if i == 1 and sample >= 8 else 0
                out.write(json.dumps({
                    'item_id': row['item_id'], 'sample_index': sample,
                    'prediction': [[value]],
                }) + '\n')
    (tmp_path / 'generation/COMPLETED').write_text('done')
    scorer.main()
    result = json.loads((tmp_path / 'HOST_DIAGNOSTIC.json').read_text())
    assert result['not_an_arc_evaluation_score']
    assert result['selected_top1_exact'] == 1
    assert result['selected_top2_exact'] == 1
    assert result['oracle_exact_at_16'] == 2
