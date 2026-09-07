from scripts.run_arc_lang_lite import diff, follow_prompt, similarity


def test_similarity_requires_matching_shape_and_counts_cells():
    assert similarity([[1, 2]], [[1, 0]]) == .5
    assert similarity([[1, 2]], [[1], [2]]) == 0


def test_follow_prompt_never_includes_heldout_output_unless_passed_as_demonstration():
    prompt = follow_prompt('copy', [{'input': [[1]], 'output': [[2]]}], [[9]])
    assert 'Final input\n\n9' in prompt
    assert 'Final input\n\n9\n\noutput' not in prompt.lower()
    assert 'Demonstration 0: input\n\n1\n\noutput\n\n2' in prompt


def test_diff_is_bounded_and_reports_shape():
    assert diff([[1]], [[2]]) == 'Cell corrections: (0,0) 2->1'
    assert 'expected 1x1' in diff([[1]], [[1, 2]])
