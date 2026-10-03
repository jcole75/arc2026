# NVARC93K dual-learning-rate Kaggle notebook upload

Status: competition rerun failed under Python 3.12; version 8 applies the
runtime compatibility fixes at the points where the modern libraries load and
deliberately tests on Kaggle's current image

Kaggle notebook:
https://www.kaggle.com/code/jcole75/nvarc93k-dual-lr-first-candidate-ensemble-20260919

The notebook splits four L4 workers into two independent NVARC arms. Ranks 0-1
use four training augmentation passes at LR `2.5e-5`; ranks 2-3 use the same
policy at LR `5e-5`. Both arms receive the same label-free shortest-job-first
task queue. The final submission assigns the lower-LR first candidate to
`attempt_1` and the current-LR first candidate to `attempt_2`. If a first
candidate is missing or duplicates the other slot, distinct second candidates
are used as fallbacks.

Local validation:

- all seven generated Python files compile;
- the embedded merge function reproduces 4/11 on hard11, solving tasks 31,
  53, 57, and 62;
- the generated notebook records two workers per arm and four training
  augmentation passes.

Remote verification:

- kernel id: `jcole75/nvarc93k-dual-lr-first-candidate-ensemble-20260919`
- private: yes
- internet: disabled
- machine shape: `NvidiaL4` (Kaggle L4x4)
- notebook accelerator: `nvidiaL4`
- competition source: `arc-prize-2026-arc-agi-2`
- model source: `jcole75/nvarc-qwen3-4b-step93000/Transformers/bfloat16/1`
- utility kernel: `sorokin/pip-install-unsloth-flash-patch`
- pulled notebook cell content matches the generated local notebook exactly;
- remote custom dual-LR metadata matches local metadata.

First visible-run failure and repair:

- the first upload ran under Kaggle's current Python 3.12 image and failed in
  the mounted utility kernel before inference;
- the exact error was `ModuleNotFoundError: No module named
  'numpy._core._multiarray_umath'`, followed by NumPy and PyTorch extension
  import failures;
- the repaired version pins Docker image digest
  `sha256:320043e14c68293f1c946585b9257123385205a58af4b94b17d31868cae4e868`,
  matching the previously completed NVARC notebook that uses the same utility
  kernel and BF16 model;
- repaired Kaggle version: 2;
- repaired local notebook SHA-256:
  `d12a32e742c1311453407b57cd99325fe593c558704037812632506449f2a3aa`;
- the final notebook cell now rejects a run unless `submission.json` exists,
  covers every challenge task and test row, and contains two valid grids per
  row. This prevents an internally failed run from appearing successful merely
  because the wrapper preserved partial work and returned zero.

No competition submission was made in this action.

## Python 3.12 acceptance repair (versions 11-18)

The apparently successful version 8 was not usable: its training loss was
`nan`, it decoded only one output per LR arm, and the visible panel score was
0/5. Versions 11-16 were bounded one-task diagnostics used to identify the
Python 3.12 migration defects: mixed Python 3.11 binary modules, an `xxhash`
extension mismatch, CUDA initialization before per-worker GPU isolation, and
two over-strict diagnostic assertions.

Version 17 is the accepted one-task proof. It used Unsloth 2025.9.7 with
Transformers 4.55.4, assigned one worker to each visible L4, and produced
finite first-batch loss `0.0068413`. Final training loss was `0.0119371` for
LR `2.5e-5` and `0.0121666` for LR `5e-5`. Both arms decoded both test outputs
for `36a08778`; the strict 120-task/172-row artifact validator passed; and the
merged output scored 2/2 official top-2 on that task, with both correct grids
coming from the LR `2.5e-5` first candidate.

Version 18 removes the one-task diagnostic filter and is the full uploaded
notebook. Local notebook SHA-256:
`046291f253d663c2badd8bbba8d8d991cf1af634e895339487bf754e39d9fb51`.
Its visible four-task acceptance run completed successfully (confirmed from
Kaggle and downloaded outputs on September 20). Both LR arms decoded all five
test outputs, all reported training losses were finite, and the final validator
accepted the 120-task/172-row submission artifact. The four-task public panel
scored 4/5 exact top-2 in approximately 40 minutes 10 seconds: both outputs of
`36a08778`, `981571dc`, and `aa4ec2a5` were correct; `0934a4d8` was missed.
Unprocessed public tasks have placeholders because this acceptance run retains
the four-task limit. This verifies the visible run, not a hidden competition
rerun. Downloaded evidence is in `/tmp/nvarc-current-check-20260920/output`.

Interactive startup check, September 20: the editor failed before executing
any cell with `unknown error, status code 56`, after `Waiting for Jupyter`.
This reproduced with the June 30 environment pin and with latest environment.
A CPU session with the Sorokin utility temporarily detached reached `Running`.
That narrows the issue to startup/configuration, but does not isolate utility
attachment from accelerator differences. The original utility was reattached,
the diagnostic session stopped, and L4x4 restored. No solver code or saved
version was changed; the draft now selects latest environment. Interactive
startup with the complete dependency set is not yet verified as repaired.

## Scored version 20 and allocation diagnosis

Competition submission `56410645` completed with public score `23.89`. This is
well below the established NVARC submission range in this account (roughly
28-30), so the four-task 4/5 acceptance result did not transfer.

The submitted policy was not a coverage fallback. It permanently split the
L4x4 into two two-GPU arms, made both arms repeat the full task queue, and
merged the first candidate from each LR into the two official slots. Thus the
proven 5e-5 policy received only half the task throughput until the global
deadline. The 23.89 score is consistent with incomplete task coverage, but
hidden rerun logs are unavailable, so it does not distinguish incomplete
coverage from lower-LR or candidate-allocation effects.

Prepared successor policy:

- all four L4s first run the complete 5e-5 queue;
- after that phase, expected test rows without a 5e-5 artifact define the only
  tasks eligible for the 2e-5 fallback;
- both 5e-5 candidates are preserved for every primary-attempted row;
- 2e-5 candidates are used only where no 5e-5 row exists.

Local successor notebook:
`notebooks/nvarc93k-5e5-primary-2e5-unattempted-fill-20260921.ipynb`, SHA-256
`f2f7f7edc6c89b2bc96c95d7b5087d54cae91cddb7b5b8f493f415427b92382a`.
Embedded Python compilation, scheduling assertions, and task-fallback merge
tests pass.

Uploaded privately as Kaggle kernel version 1 on 2026-09-21:
https://www.kaggle.com/code/jcole75/nvarc93k-5e5-primary-2e5-unattempted-fill-20260921

A fresh Kaggle pull matched every local executable and markdown cell. The
remote metadata reports L4x4 (`NvidiaL4`), internet disabled, and the intended
competition, package-kernel, and NVARC model inputs. Kaggle started the kernel
run automatically after upload. This upload has not been submitted to the
competition.

Kaggle created repaired version 2 as run `351180764`, but the upload command
mistakenly used `--timeout 60`. In Kaggle CLI 2.2.3 this is the kernel session
runtime limit, not a client request timeout. Kaggle therefore cancelled the run
normally after one minute and returned `CANCEL_ACKNOWLEDGED` with no failure
message. This was unrelated to the other active GPU notebook.

Version 3 was uploaded with the same pinned runtime and no artificial session
timeout. Its visible acceptance run completed successfully in about 28.4
minutes. All four workers exited normally, both LR arms returned candidates for
all five test outputs across the four configured evaluation tasks, and the
final artifact validator accepted all 120 tasks and 172 test-output rows.

Visible four-task panel score (five test outputs):

- LR `2.5e-5` first candidates: 4/5 exact (80%);
- LR `5e-5` first candidates: 0/5 exact;
- official top-2 equivalent after merging: 4/5 exact (80%);
- solved: both outputs of `36a08778`, `981571dc`, and `aa4ec2a5`;
- missed: `0934a4d8`;
- no traceback, OOM, CUDA error, worker failure, or submission-coverage error.

Because the visible run intentionally evaluates only these four tasks, the
full 120-task public-equivalent score of the emitted file is 4/172 (2.33%): all
other rows are placeholders. That number is not an estimate of the hidden
rerun, where the four-task filter is disabled.

Competition rerun failure and Python 3.12 repair:

- submission `56376190` (`scriptVersionId=351188635`) completed with no score
  because the hidden notebook rerun hit an unhandled error;
- despite the successful visible run's pinned Python 3.11 image, the hidden
  rerun used Python 3.12 and again loaded binary NumPy/PyTorch packages from
  `sorokin/pip-install-unsloth-flash-patch` ahead of Kaggle's system packages;
- the starter failed before any worker could run, `submission.json` was never
  produced, and the strict final validator correctly raised an error;
- version 5 wrote `runtime_compat.py` and imported it before scientific/model
  packages in every generated subprocess. It reorders system site-packages
  ahead of the utility kernel and applies the Transformers/Unsloth shims from
  `arc2026-nvarc93k-nvfp4-opencode-multitest-first-20260915.ipynb`, whose hidden
  Python 3.12 rerun completed rather than crashing;
- compatibility source SHA-256:
  `90ed3870ca6518167df7786908ad414533ade5af26a6edf92fbf86270abb216c`;
- version 5 verified that Python 3.12 loaded NumPy 2.2.6 and Torch 2.10.0 from
  system site-packages and that all four L4 workers loaded the model. It then
  exposed a second modern-TRL incompatibility: all workers rejected the
  obsolete `half_precision_backend="cpu_amp"` argument before training;
- version 6 removed that argument, then exposed the paired obsolete argument
  `no_cuda=False`; its four workers again produced zero decoded outputs;
- version 7 removes both fields exactly as the proven compatibility notebook
  does while retaining BF16 training. The final validator now rejects either
  arm reporting zero decoded outputs, so placeholder-only output cannot appear
  successful;
- version 7 notebook SHA-256:
  `53e47f8df3c906b29ed5d1f71ec9cc8f3208f9d9df15d43f6be72f38af5eed3a`;
- version 7 reached training, then every inference call failed because the
  utility kernel's xFormers extension is incompatible with Python 3.12 and its
  SDPA replacement had been installed before Unsloth loaded the affected
  modules;
- version 8 installs that fallback immediately after importing Unsloth, when
  `unsloth.models.qwen3` and `unsloth.models.llama` exist. This is the same
  replacement implementation used by the hidden-compatible reference
  notebook;
- version 8 notebook SHA-256:
  `9fefecbf39593d6a639fb351672fc6cc4de51fdec275f82b42abcf308564b181`;
- the acceptance uploads intentionally omit Docker pinning so their visible run
  exercises Kaggle's current Python 3.12 runtime rather than repeating the
  misleading Python 3.11 success.
