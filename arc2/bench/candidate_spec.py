"""Candidate spec format + helpers.

A candidate is a single Python file under `arc2/bench/candidates/<name>.py`
that exports the following module-level constants:

  NAME              str       — unique identifier (also folder name for outputs)
  DESCRIPTION       str       — one-line summary
  HYPOTHESIS        str       — what we expect to learn
  EXPECTED_GAIN_PP  float     — point-estimate vs current champion (signed)
  HARDWARE          str       — '4090' | 'h100' | 'spark' (where to run)
  EVAL_TIER         str       — 'T0' | 'T1' | 'T2' | 'T3' (start tier)

Plus EXACTLY ONE of:

  PATCHES = [(find, replace), ...]
      List of string substitutions applied to arc2/runner/arc_solver.py.
      Simplest case — most candidates fit here (rank tweaks, decode params,
      new lines, etc.).

  apply_patches(src: str) -> str
      Function form for complex transformations (multi-region edits, AST-level
      changes). Receives the base arc_solver.py source, returns modified.

The bench runner (`arc2/bench/run_candidate.py`) loads a candidate by name,
materialises a workdir with the patched arc_solver.py + the standard
arc_loader/arc_decoder/starter, runs the chosen tier, and scores.
"""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional


@dataclass
class CandidateSpec:
    name: str
    description: str
    hypothesis: str
    expected_gain_pp: float
    hardware: str
    eval_tier: str
    patches: Optional[list[tuple[str, str]]] = None
    apply_patches_fn: Optional[Callable[[str], str]] = None
    module: Any = None  # source module for late-bound access
    submittable: bool = True  # False = H100-only research; can't deploy to Kaggle

    def apply(self, src: str) -> str:
        if self.apply_patches_fn is not None:
            return self.apply_patches_fn(src)
        if self.patches is None:
            raise ValueError(f"candidate {self.name}: no PATCHES or apply_patches_fn")
        out = src
        for find, replace in self.patches:
            if find not in out:
                raise SystemExit(
                    f"candidate {self.name}: patch not found in arc_solver.py:\n  {find[:120]}"
                )
            out = out.replace(find, replace)
        return out


def load(candidate_name_or_path: str) -> CandidateSpec:
    """Load a candidate by `<name>` (resolves to bench/candidates/<name>.py)
    or by absolute file path."""
    p = Path(candidate_name_or_path)
    if not p.is_absolute() and not p.exists():
        p = Path(__file__).parent / "candidates" / f"{candidate_name_or_path}.py"
    if not p.exists():
        raise SystemExit(f"candidate file not found: {p}")

    spec = importlib.util.spec_from_file_location(p.stem, str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    return CandidateSpec(
        name=getattr(mod, "NAME"),
        description=getattr(mod, "DESCRIPTION"),
        hypothesis=getattr(mod, "HYPOTHESIS"),
        expected_gain_pp=float(getattr(mod, "EXPECTED_GAIN_PP", 0.0)),
        hardware=getattr(mod, "HARDWARE", "4090"),
        eval_tier=getattr(mod, "EVAL_TIER", "T1"),
        patches=getattr(mod, "PATCHES", None),
        apply_patches_fn=getattr(mod, "apply_patches", None),
        submittable=getattr(mod, "SUBMITTABLE", True),
        module=mod,
    )
