from pathlib import Path
import sys

import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from train_qwen35_arc_opsd_lora import (
    _adapter_merged_for_inference,
    privileged_teacher_prompt,
    topk_forward_distillation_loss,
)


def test_privileged_prompt_keeps_oracle_out_of_student_prompt() -> None:
    student = "ordinary prompt<|im_start|>assistant\n"
    oracle = [[1, 2], [3, 4]]
    teacher = privileged_teacher_prompt(student, oracle)
    assert "[[1,2],[3,4]]" not in student
    assert "[[1,2],[3,4]]" in teacher
    assert teacher.endswith("<|im_start|>assistant\n")


def test_topk_forward_distillation_prefers_teacher_distribution() -> None:
    teacher_values = torch.tensor([[4.0, 1.0]])
    teacher_indices = torch.tensor([[2, 0]])
    aligned = torch.tensor([[1.0, -1.0, 4.0]], requires_grad=True)
    reversed_logits = torch.tensor([[4.0, -1.0, 1.0]], requires_grad=True)
    aligned_loss = topk_forward_distillation_loss(aligned, teacher_values, teacher_indices, temperature=1.0)
    reversed_loss = topk_forward_distillation_loss(reversed_logits, teacher_values, teacher_indices, temperature=1.0)
    assert aligned_loss < reversed_loss
    aligned_loss.backward()
    assert aligned.grad is not None


def test_topk_forward_distillation_rejects_bad_shapes() -> None:
    try:
        topk_forward_distillation_loss(
            torch.zeros(2, 4),
            torch.zeros(1, 2),
            torch.zeros(1, 2, dtype=torch.long),
            temperature=1.0,
        )
    except ValueError as exc:
        assert "token dimensions" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_adapter_merge_for_inference_is_reversible() -> None:
    events: list[str] = []

    class FakeLoraModel:
        def merge_adapter(self) -> None:
            events.append("merge")

        def unmerge_adapter(self) -> None:
            events.append("unmerge")

    class FakePeftModel:
        base_model = FakeLoraModel()

    with _adapter_merged_for_inference(FakePeftModel()) as merged:
        assert merged is True
        events.append("evaluate")

    assert events == ["merge", "evaluate", "unmerge"]


def test_adapter_merge_for_inference_unmerges_after_failure() -> None:
    events: list[str] = []

    class FakeLoraModel:
        def merge_adapter(self) -> None:
            events.append("merge")

        def unmerge_adapter(self) -> None:
            events.append("unmerge")

    class FakePeftModel:
        base_model = FakeLoraModel()

    try:
        with _adapter_merged_for_inference(FakePeftModel()):
            raise RuntimeError("evaluation failed")
    except RuntimeError as exc:
        assert str(exc) == "evaluation failed"
    else:
        raise AssertionError("expected RuntimeError")

    assert events == ["merge", "unmerge"]
