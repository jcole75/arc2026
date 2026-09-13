from scripts.prepare_diffusiongemma_code_pilot import compact_grid_rows


def test_all_grid_widths_use_letters_without_changing_prompt_metadata():
    prompt = (
        'Grid symbols: a=0, b=1.\n'
        'Train Example 1:\n\nInput:\n6\n6\n\nOutput:\n6 6\n6 6\n\n'
        'Train Example 2:\n\nInput:\n1 2 3\n\nOutput:\nbcd\n\n'
        'Test Input:\n9 0\n\n'
    )
    converted, rows = compact_grid_rows(prompt)
    assert rows == 6
    assert 'Grid symbols: a=0, b=1.' in converted
    assert 'Input:\ng\ng\n\nOutput:\ngg\ngg' in converted
    assert 'Input:\nbcd\n\nOutput:\nbcd' in converted
    assert 'Test Input:\nja\n' in converted
