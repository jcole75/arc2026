import json

import pytest

from src.modules.opencode_arc_runner import enforce_proot_agent_permissions


@pytest.mark.parametrize(
    "hardened,verified,bash,read,expected_bash,expected_read",
    [
        (False, False, "allow", "allow", "deny", "allow"),
        (True, False, "allow", "allow", "allow", "deny"),
        (True, True, "allow", "allow", "allow", "allow"),
        (True, True, "deny", "deny", "deny", "deny"),
        (True, True, "allow", "deny", "allow", "deny"),
    ],
)
def test_native_opt_in_preserves_stage_restrictions_and_legacy_defaults(
    tmp_path, hardened, verified, bash, read, expected_bash, expected_read
):
    path = tmp_path / "opencode.json"
    path.write_text(json.dumps({"permission": {
        "bash": bash, "read": read, "edit": "deny", "external_directory": "allow",
        "webfetch": "allow", "websearch": "allow",
    }}))
    allowed = enforce_proot_agent_permissions(
        tmp_path, allow_hardened_shell=hardened, proot_native_tools_verified=verified
    )
    permission = json.loads(path.read_text())["permission"]
    assert allowed is (expected_bash == "allow")
    assert permission["bash"] == expected_bash
    assert permission["read"] == expected_read
    assert permission["edit"] == "deny"
    assert all(permission[k] == "deny" for k in ("external_directory", "webfetch", "websearch"))


def test_native_opt_in_without_hardening_fails_before_mutation(tmp_path):
    path = tmp_path / "opencode.json"
    original = '{"permission":{"bash":"allow","read":"allow"}}'
    path.write_text(original)
    with pytest.raises(ValueError, match="requires allow_hardened_shell"):
        enforce_proot_agent_permissions(tmp_path, proot_native_tools_verified=True)
    assert path.read_text() == original
