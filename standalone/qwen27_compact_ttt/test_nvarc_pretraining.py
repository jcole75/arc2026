from standalone.qwen27_compact_ttt.nvarc_pretraining import digit_grid, pairs_from_messages, puzzle_root


def test_parse_numeric_chat_pairs_and_reject_non_grid_content():
    messages=[{'role':'user','content':'012\n345'},
              {'role':'assistant','content':'543\n210'},
              {'role':'user','content':'67\n89'},
              {'role':'assistant','content':'76\n98'}]
    pairs=pairs_from_messages(messages)
    assert len(pairs)==2 and pairs[0]['input']==[[0,1,2],[3,4,5]]
    assert pairs[1]['output']==[[7,6],[9,8]]
    assert digit_grid('01\n2') is None
    assert pairs_from_messages(messages+[{'role':'user','content':'query without target'}]) is None
    messages[1]['content']='the answer is 543'
    assert pairs_from_messages(messages) is None


def test_augmented_variants_share_one_root():
    assert puzzle_root('nvarc_full-0934a4d8_00576224-000') == puzzle_root(
        'nvarc_full-0934a4d8_00576224-041')
