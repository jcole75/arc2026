from scripts.run_arc_pseudocode_compiled import COMPILE_PSEUDOCODE, PROMPT, PSEUDOCODE_ONLY, compare_training, execute_sandboxed, extract_python_source, strip_fence, validate_source


def test_strip_fence_and_source_validation():
    source=strip_fence("```python\ndef transform(grid):\n return [r[:] for r in grid]\n```")
    validate_source(source)
    assert source.startswith("def transform")


def test_source_rejects_file_access():
    try: validate_source("def transform(grid):\n open('/tmp/x','w')\n return grid\n")
    except ValueError as exc: assert "forbidden call" in str(exc)
    else: raise AssertionError("unsafe source accepted")


def test_sandbox_executes_pure_transform():
    assert execute_sandboxed("def transform(grid):\n return [r[:] for r in grid]\n", [[[1,2],[3,4]]]) == [[[1,2],[3,4]]]


def test_training_feedback_is_bounded():
    task={"train":[{"input":[[0]],"output":[[1,1],[1,1]]}]}
    result=compare_training(task,[[[0]]])
    assert not result["exact"] and result["pairs"][0]["actual_shape"] == [1,1]


def test_two_pass_prompts_separate_induction_and_compilation():
    assert "pseudocode" in PSEUDOCODE_ONLY.lower() and "Python" not in PSEUDOCODE_ONLY
    assert "transform(grid)" in COMPILE_PSEUDOCODE and "PSEUDOCODE" in COMPILE_PSEUDOCODE
    assert "list[list[int]]" in COMPILE_PSEUDOCODE
    assert "categorical colors" in PROMPT and "hard-code" in PROMPT


def test_extract_python_source_ignores_explanation_around_fence():
    source = extract_python_source("Here is the implementation:\n```python\ndef transform(grid):\n return grid\n```\nDone.")
    assert source == "def transform(grid):\n return grid\n"
