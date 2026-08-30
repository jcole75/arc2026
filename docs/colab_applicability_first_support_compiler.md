# Colab replay: applicability-first support compiler

Open `notebooks/applicability_first_support_compiler_colab.ipynb` in Colab,
select a GPU runtime, and upload the v10 bundle and checksum from
`artifacts/colab`.
The expected archive SHA-256 is
`26ecceb50a9c4923d7a01b2b67d1f05fcd890f0c71657a99f0c466d3f48084a6`.

The notebook runs the 12 relevant tests and replays the support-only compiler,
equivariance, deterministic-replay, cohort, and analytic-gradient gates. The
expected outcome is the immutable failure with an empty terminal-validation
partition. The archive intentionally excludes the ARC training-solutions file,
so the replay cannot open query targets or start the prohibited terminal stage.
