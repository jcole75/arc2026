from scripts.build_qwen4b_original_nvarc_drm import (
    EXPECTED_ROWS,
    EXPECTED_TOTAL_ROWS,
    parent_ids,
)


def test_qwen4b_source_row_contract() -> None:
    assert sum(EXPECTED_ROWS.values()) == EXPECTED_TOTAL_ROWS == 3_255_481
    assert set(EXPECTED_ROWS) == {
        "nvarc_full",
        "nvarc_training",
        "arc2_training",
        "rearc",
        "mini",
        "concept",
    }


def test_parent_ids_respect_hex_boundaries() -> None:
    assert parent_ids("nvarc_full-0934a4d8_deadbeef-001") == {"0934a4d8", "deadbeef"}
    assert parent_ids("00576224_84db8fc4") == {"00576224", "84db8fc4"}
    assert parent_ids("AboveBelow1") == set()
    assert parent_ids("x00576224f") == set()
