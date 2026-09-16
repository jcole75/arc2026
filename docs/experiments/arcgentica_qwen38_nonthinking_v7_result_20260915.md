# Arcgentica explicit-nonthinking diagnostic

Explicit nonthinking changed the interface behavior materially: eight provider rounds completed in 27.0 solving seconds using 3,474 output tokens, compared with v6's 16,384-token reasoning-only second round.

The eighth response defined `transform` and executed a training check, but used the `accuracy` API incorrectly. The resulting tool error arrived at the hard eight-round boundary, so no repair or `FinalSolution` was possible. The run produced 0 valid outputs and remains excluded from efficacy inference.

Decision: `test_same_nonthinking_contract_with_measured_12_round_allowance`.
