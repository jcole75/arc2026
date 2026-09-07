# mdlARC holdout30 protocol clarification

The AIRV128 zero-TTT holdout30 run was completed and scored before the protocol
was clarified on 2026-09-04. It remains historical diagnostic evidence only.
It must not be used for checkpoint selection, hyperparameter selection, or a
repeatable private-submission recipe.

The authoritative mdlARC holdout30 result is task-local full-support TTT1000
followed by AIRV128. Every private task receives a newly appended
mean-pretrained embedding row, the frozen checkpoint is restored before the
next task, and no test output is present in the challenge file.

Supplementary challenge-only verification proves:

- 30/30 task receipts match the exact number of original labeled supports;
- all original supports form one complete-task batch at every optimizer step;
- each task performs exactly 1,000 optimizer steps;
- 94 original supports produce 94,000 support-pair presentations in total;
- the verification contains no solution-file input or score-derived decision.

Artifact SHA-256 values:

- TTT submission: `7fca6cfebe0c49ed922f61952aaf3f50dd86e7c03a988adb62f4add867f7d3c6`
- Original final verification: `f396ff81d00b34c01b0f568eefeda3878cbd3dd94672781cf05ebb6314275b01`
- Full-support supplementary verification: `02c98009c38805aeeed333ab716bbdf5d85463f9630314445f53da1d29172035`
- Full-support verifier: `8fa6b0a88b58b815a06f55d130e072a6b9f7d1b5c0c0a46386b8e02f8494eaee`
