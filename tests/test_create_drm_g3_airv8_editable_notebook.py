from __future__ import annotations

import hashlib
import json

from scripts.create_drm_g3_airv8_editable_notebook import (
    EXPECTED_RUNNER_SHA256,
    OUTPUT,
    SETTINGS,
    SOURCE,
    build_notebook,
    effective_user_config,
)


def test_airv8_notebook_has_visible_effective_settings() -> None:
    notebook = build_notebook()
    assert len(notebook["cells"]) == 3
    assert notebook["cells"][1]["id"] == "editable-drm-recipe"
    settings_source = "".join(notebook["cells"][1]["source"])
    assert "DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM = 8" in settings_source
    config = effective_user_config(notebook)
    for key, value in SETTINGS.items():
        assert config[key] == str(value).lower()


def test_only_recipe_bindings_change_in_audited_runner() -> None:
    source = json.loads(SOURCE.read_text())
    built = build_notebook()
    old = "".join(source["cells"][1]["source"])
    new = "".join(built["cells"][2]["source"])
    assert hashlib.sha256(old.encode()).hexdigest() == EXPECTED_RUNNER_SHA256
    for key, value in SETTINGS.items():
        assert f"globals().get({key!r}, {value!r})" in new
    assert len(old) < len(new)
    compile(new, "drm-g3-airv8", "exec")


def test_checked_in_notebook_matches_builder() -> None:
    assert json.loads(OUTPUT.read_text()) == build_notebook()
