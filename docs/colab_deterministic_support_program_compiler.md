# Colab replay: deterministic support-program compiler

Use `notebooks/deterministic_support_program_compiler_colab.ipynb` with a GPU
runtime. Upload `deterministic_support_program_compiler_bundle_v9.zip` and its
SHA-256 record from `artifacts/colab` when prompted.
The expected archive digest is
`de5605e6e6d7f33fa500d0dc05aa0c150fb58d52135413c7da23e55a06c679d7`.

The notebook verifies the portable archive, runs the nine relevant unit tests,
replays the clean zero-parameter compiler recovery, materializes the frozen
28/16 terminal cohorts, and reruns all twelve scalar fits and sixteen matched
evaluations. Expected decisions are 3/3 recovery and 0/3 terminal transfer.

The replay intentionally contains no causal-action, reinforcement-learning,
full-model fine-tuning, or sealed-evaluation step because the terminal gate
failed.
