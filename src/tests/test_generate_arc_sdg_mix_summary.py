from __future__ import annotations

from scripts.generate_arc_sdg_mix_summary import build_mix_prompt, record_id


def test_mix_prompt_requires_both_sources_and_five_sections() -> None:
    prompt = build_mix_prompt("summary A", "summary B")
    assert "summary A" in prompt and "summary B" in prompt
    assert "Use both source concepts materially" in prompt
    assert "<rules_summary>" in prompt
    assert "<puzzle_concepts>" in prompt


def test_record_id_is_stable_and_names_both_sources() -> None:
    source_a = {"task_id": "aaa"}
    source_b = {"task_id": "bbb"}
    assert record_id(source_a, source_b, "prompt") == record_id(source_a, source_b, "prompt")
    assert record_id(source_a, source_b, "prompt").startswith("mix_aaa_bbb_")
