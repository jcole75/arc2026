from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.create_nvarc_llada_opencode_ensemble_notebook import (  # noqa: E402
    build_notebook,
)


def test_combined_notebook_orders_phases_and_freezes_budget() -> None:
    notebook = build_notebook()
    sources = ["".join(cell["source"]) for cell in notebook["cells"]]
    nvarc = next(i for i, source in enumerate(sources) if "Starting NVARC primary solver" in source)
    llada = next(i for i, source in enumerate(sources) if "occurrence-second-llada2" in source)
    handoff = next(i for i, source in enumerate(sources) if "OpenCode atomic task plan" in source)
    runtime = next(i for i, source in enumerate(sources) if "OpenCode server startup" in source)

    assert nvarc < llada < handoff < runtime
    assert "ENSEMBLE_LLADA_PHASE_SECONDS = 4500" in sources[2]
    assert "ENSEMBLE_POST_LLADA_OPENCODE_RESERVE_SECONDS = 16200" in sources[2]
    assert "visible smoke skips LLaDA" in sources[llada]
    assert '"--include-low-occurrence"' in sources[llada]
    assert '"--fixed-second-llada-attempt", "attempt_2"' in sources[llada]
    assert notebook["metadata"]["nvarc_llada_opencode"]["actual_l4_gate_approved"] is True
    assert notebook["metadata"]["nvarc_llada_opencode"][
        "llada_zero_shot_agreement_early_stop"
    ] is True
    assert '"early_stop_on_zero_shot_agreement": true' in sources[llada]
    compile(sources[llada], "combined_llada_phase", "exec")
