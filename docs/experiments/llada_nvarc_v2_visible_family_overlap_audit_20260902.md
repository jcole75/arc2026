# LLaDA NVARC-v2 visible-overlap audit

This audit addresses a methodological risk in the LLaDA global-QLoRA curve:
task-ID disjointness does not by itself prove that ARC1.5 Hard tasks are absent
from the rebuilt balanced NVARC-v2 continuation sample.

The label-safe audit compared only the four visible training demonstrations for
ARC1.5 Hard tasks 51–80. It accepted no solution file and asserted that every
test item contained only an input grid. The comparison corpus was the exact
17,920-row balanced sample used by the live continuation run.

Across 98,721 NVARC-v2 demonstration pairs, the audit found:

- 0/30 ARC1.5 tasks with an exact training-pair match;
- 0/30 tasks with a training-pair match after a shared D4 rotation/reflection
  and first-seen color renaming.

This rules out direct demonstration-pair reuse under those invariances. It does
not prove generator-family independence: the ARC1.5 Hard challenge file exposes
anonymous `task_51`–`task_80` IDs and no generator-family metadata. Any selected
or confirmed QLoRA effect must therefore still be treated as transfer evidence
with an unresolved family-relatedness caveat, and the deployment decision must
come from a fresh ARC-2/NVARC-union gate.

Artifacts:

- auditor: `scripts/audit_llada_nvarc_v2_visible_family_overlap.py`, SHA-256
  `9cb5547f3dc8d2c555990b6a77b721bccdcfc0603c92739578b7f81f093ee013`;
- unit tests: `tests/test_audit_llada_nvarc_v2_visible_family_overlap.py`,
  SHA-256 `6968278c8a7bef527306e83810fef7eab82171c7a2b3706142266c0a773a0b96`;
- report: `eval_out/llada_nvarc_v2_visible_overlap_audit_20260902/tasks51_80.json`,
  SHA-256 `745e8a38e31da83f2dfd477738ccc18b4860a6bec7404dada9245753e5ddd6f5`;
- comparison corpus SHA-256:
  `be268ff4a5a613af694cf7f8da96d0a25649625dbb0893d65f374ac7c0e6f23d`;
- ARC1.5 challenges SHA-256:
  `eaa16c575179ceda0216905c050f334622b088e9ba5a5078524e1ed17f709014`.

Validation: Ruff formatting/checking, Python byte-compilation, and all four
focused pytest cases pass. The tests cover D4/color invariance, rejection of a
different output, positive visible-pair detection, and fail-closed rejection of
any challenge carrying a test output.
