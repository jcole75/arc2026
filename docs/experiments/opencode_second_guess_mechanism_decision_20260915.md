# Compact second-answer mechanism decision

**Decision: reject the tested branch for now.**

- Same-session diff: 0/4 accepted; 481.6 seconds total optional-stage time; all four tried a denied tool; +0 correct top-2 outputs.
- Direct raw diff: 0/3 accepted. The diagnostically reconstructed first patch also failed a training pair.
- Corrected structured nonthinking: 0/4 query-valid alternatives (one formatting-only edit, three declines).
- Final structured thinking request: truncated invalid JSON after 20.4 seconds and 3,072 completion tokens.
- No query labels were deployed. The warmed vLLM server remains useful for the next compatible experiment.

The mechanism did not produce a deployable second answer at reasonable cost. Resume the seed-19 allocation comparison, then move to passive candidate preservation or earlier structured verifier feedback rather than another attempt-2 formatting variant.
