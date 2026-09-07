from scripts.prepare_qwen35_9b_pseudocode_distillation import select_stratified


def _task(size):
    grid = [[0] * size for _ in range(size)]
    return {"train": [{"input": grid, "output": grid}], "test": [{"input": grid}]}


def test_selection_is_deterministic_disjoint_and_complexity_stratified():
    challenges = {f"task-{index:02d}": _task(index + 1) for index in range(20)}
    excluded = {"task-03", "task-17"}
    first = select_stratified(challenges, excluded, 8, 7)
    second = select_stratified(challenges, excluded, 8, 7)
    assert first == second
    assert len(first) == len(set(first)) == 8
    assert not set(first) & excluded
    # Selection draws two tasks from each contiguous complexity quartile.
    eligible = sorted(
        (task_id for task_id in challenges if task_id not in excluded),
        key=lambda task_id: (len(challenges[task_id]["test"][0]["input"]), task_id),
    )
    boundaries = [round(len(eligible) * index / 4) for index in range(5)]
    for index in range(4):
        stratum = set(eligible[boundaries[index] : boundaries[index + 1]])
        assert len(set(first) & stratum) == 2
