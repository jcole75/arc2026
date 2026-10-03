# Qwen-27B bounded ledger with visible-test regime check, disjoint dev8

The basic bounded-ledger arm produced one training-perfect development program but no query solves; untouched confirmation produced no exact training pairs. Inspection of the development fit showed a legitimate ambiguity: row-major scan and object-chain order coincided on both training layouts and diverged on the visible test layout.

This treatment adds one general, label-safe requirement from the executable-induction protocol: compare visible test-input object counts, topology, orientation, sizes, and layout, and reject a rule whose training agreement relies on an accidental arrangement absent from the visible test regime. It never receives test outputs. All other sampling, token, code, verifier, and stop settings remain unchanged.

The panel is a new deterministic public-evaluation dev8 excluding every prior public30/dev15/basic-ledger task. Eight additional tasks are frozen as confirmation. The gate is at least two tasks with a normalized training-perfect candidate, syntax and contract rates at least 85%, and at least one query hit. Otherwise stop this direct two-stage branch without confirmation, repair, or more seeds.
