from __future__ import annotations

from scripts.probe_opencode_proot_native_tools import (
    EXPECTED_REPLACEMENT,
    validate_native_tools_replacement,
    validate_replacement,
)


def test_validate_replacement_requires_bash_read_then_existing_write():
    result = validate_replacement(
        before="stub\n",
        after=EXPECTED_REPLACEMENT,
        tool_sequence=["bash", "write"],
        bash_output="stub\n",
        write_event={"state": {"metadata": {"exists": True}}},
    )
    assert result == {
        "bash_read_after_start": True,
        "bash_read_observed_existing_content": True,
        "native_write_followed_bash": True,
        "native_write_did_not_require_native_read": True,
        "native_write_replaced_existing_file": True,
        "native_write_metadata_exists": True,
        "native_read_or_edit_used": False,
    }


def test_validate_replacement_rejects_new_file_only_or_missing_read():
    result = validate_replacement(
        before="stub\n",
        after=EXPECTED_REPLACEMENT,
        tool_sequence=["write"],
        bash_output="",
        write_event={"state": {"metadata": {"exists": False}}},
    )
    assert result["bash_read_after_start"] is False
    assert result["bash_read_observed_existing_content"] is False
    assert result["native_write_followed_bash"] is False
    assert result["native_write_did_not_require_native_read"] is False
    assert result["native_write_replaced_existing_file"] is True
    assert result["native_write_metadata_exists"] is False


def test_validate_replacement_flags_native_read_or_edit_in_sequence():
    result = validate_replacement(
        before="stub\n",
        after=EXPECTED_REPLACEMENT,
        tool_sequence=["bash", "read", "write"],
        bash_output="stub\n",
        write_event={"state": {"metadata": {"exists": True}}},
    )
    assert result["native_read_or_edit_used"] is True


def test_validate_native_tools_replacement_requires_read_write_bash_order():
    result = validate_native_tools_replacement(
        before="stub\n",
        after=EXPECTED_REPLACEMENT,
        tool_sequence=["read", "write", "bash"],
        read_output="stub\n",
        bash_output=EXPECTED_REPLACEMENT,
        write_event={"state": {"metadata": {"exists": True}}},
    )
    assert result == {
        "native_read_after_start": True,
        "native_read_observed_existing_content": True,
        "native_write_followed_native_read": True,
        "bash_verified_after_native_write": True,
        "native_write_replaced_existing_file": True,
        "native_write_metadata_exists": True,
    }
