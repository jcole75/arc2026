# R74 continuation preparation after R73's bounded no-signal stop

This preparation includes a **frozen, CPU-preflighted R74 bundle**. Following
the user's explicit continuation correction, R74 was dispatched as a separate
bounded service. R73 and all earlier bundles and receipts remain immutable.

R73 ended at thirteen fully accepted updates and thirteen saved optimizer steps,
short of its cumulative target32. Its accepted UPDATES ledger is contiguous
9..13, SHA256 `be30af9d9cd309c19b99f2700efd165a55be263bfbd8dd513c45dd42ea4aed12`.
Independent stop review
`R73_BOUNDED_NO_SIGNAL_STOP_REVIEW_20260925T055937Z.json`, SHA256
`bbb64143ab74ddf2fb592995652c209d75955d66356bed0d57231d2ad13918ab`,
verified that groups27..30 each had four valid siblings and zero reward
contrast. They were skipped with zero selected actions. Group30, the final
candidate, was complete; no update14 was created. The service exited with the
frozen bounded no-signal exception and released the GPU. This was the intended
admission stop, not a numerical failure or a reason to optimize failure traces.

The next separately admitted segment would start from the **exact fully
accepted update13 state**: adapter SHA256
`a1309e7a5a7f5953d93bac8f845a1a0fadf4797b6a71725edaa5b2cf60c5c6a1`
and optimizer SHA256
`15cf1afaebf74925ad7ae6991e0999c92408a53b4c846f40cd253e7c913c315c`.
It would preserve the same `host_verified_outputs_v2` reward, full-support
sampling, full-action 65,536-cap connected gradients, bounded numerical gate,
992-state optimizer continuity, positive served effect, bitwise export, native
general-solver gate, and complete new four-sibling group before each accepted
ledger entry. Base stays selected for inference.

The one-pass curriculum's next unused group index is31 (`3a301edc`, official
training, size quartile3). There is no inherited pending group: group30 was
consumed as the fourth no-signal candidate for update14. A new bundle must
explicitly admit a **fresh** group31 under adapter13 after obtaining the
exclusive GPU lock and checking actual GPU/container/process ownership. The
existing seed schedule, 600-second group budget, four siblings and at most
four candidates per update remain. Do not reuse groups27..30, wrap the
curriculum, or overwrite their diagnostics. For a proposed 13-to-32 segment,
the worst-case index is `31 + 4*(32-13) = 107`, below the 1,089-task
curriculum length; preflight must verify the exact inequality in the new
controller. Failure of another four-candidate window must stop again without
automatic restart or bound extension.

Parent admission must rehash R73's frozen bundle and independent stop review,
verify the accepted ledger and update13 result/adapter/optimizer hashes, all
992 exact 12-to-13 optimizer counters, completed group30/diagnostics hashes,
expected bounded-stop reason, no update14 artifacts, and exited R73 service.
The new controller must explicitly support a `(13,32)` entry and fresh initial
group; the frozen R73 controller's `(8,32)` entry and its historical service
must not be edited or restarted. Preflight must perform zero generation or
optimizer operations. Dispatch requires a new immutable bundle, a new output
root, a four-day service runtime cap, and fresh resource checks.

The next full base-versus-trained holdout comparison remains at **fully
accepted32**, and requires a separately frozen fixed-opportunity evaluation
protocol before dispatch. The current R72 one-hour comparison is only a
throughput screen because its last four tasks received about eight seconds.
The evaluation preparation note
`docs/experiments/arc2_fixed_opportunity_evaluation_preparation_20260925.md`
specifies the scheduler/timing fixes. No comparison is triggered merely by
R73's stop at13.

Before any R74 GPU dispatch, finish the new controller and focused tests,
freeze/hash its bundle, run a CPU-only parent admission, and present the
concrete admitted attempt for the separate transition decision required by
the no-automatic-restart constraint.

At September 25 06:18 UTC, a **local, unfrozen draft** segment runner was
started at `scripts/run_arc2_fresh_rl_segment_r74_20260925.py`. It is a copy
of the accepted R73 pilot flow with its entry narrowed to `(13,32)` and an
explicit fresh initial group after a verified bounded stop. Python syntax
passes. The hash-bound R73 parent admitter, focused tests, frozen bundle,
CPU-only preflight and dispatch receipt do not yet exist. This draft is not
an admitted or running continuation.

At September 25 06:28 UTC, the **local, unfrozen** entry point
`scripts/run_arc2_fresh_rl_r74_20260925.py` was drafted. It binds the exact
R73 bundle, bounded-stop review, accepted13 review, terminal status, ledger,
curriculum, adapter13 and optimizer13 hashes. It requires the expected failed
service state, verifies that no update14 artifact exists, and selects fresh
curriculum index31. The segment runner still holds the unchanged four-group
bound and accepted32 target. Both draft files pass Python syntax compilation.
No remote bundle was created and no CPU admission or GPU dispatch occurred.
Focused acceptance and failure tests are still required before freezing.

At September 25 06:38 UTC, 90 focused local tests passed, including new
accepted13 parent-admission rejection cases and the existing pilot/extended
tests. A hash-identical **draft** copy of the two new scripts was placed under
`/lambda/nfs/east-3/arc2026-drm/runs/arc2_fresh_rl_r74_20260925_prepared/draft/rlvr`.
Its CPU-only parent admission passed in 2.24 seconds, selecting index31 with
no pending inherited group and the exact R73 adapter13/optimizer13 paths;
the review performed zero generation and optimizer operations. Draft script
SHA256 values are `6c06ba52ca93ca6bb58c441126ab5c1e2a98aeba3f54af979d4528fec4a9e860`
for the entry point and
`df61398a46a039932ff2adf1d69c0f0935ffb72df0e0f4687036647d8847b5c1`
for the segment runner. This was **not** a complete frozen-bundle preflight
or GPU admission. The remaining gates are broader focused tests, an immutable
bundle/manifest, full CPU-only preflight, explicit transition decision, then
fresh resource checks before any dispatch.

At September 25 about 06:53 UTC, the broader local RLVR suite passed **505
tests** in 10.92 seconds. One pre-existing test-order dependency in
`tests/test_rlvr_selected_sampling.py` was corrected by explicitly setting
the selected-sampling environment for that test. No runtime sampling code
changed. The final R74 segment and entry-point script SHA256 values are
`4d135c4562c5ae22129bb266e4f50baed23d1ea8b718333c495b50af5a70b217`
and `6c06ba52ca93ca6bb58c441126ab5c1e2a98aeba3f54af979d4528fec4a9e860`.

Two preliminary bundle copies were preserved as `bundle_discarded_v1` and
`bundle_discarded_v2`: the first copied unlisted runtime cache files and the
second accumulated Python cache files during its draft preflight. Neither was
admitted. The final clean `bundle` was rebuilt solely from the 77 files in
R73's original manifest plus the two new R74 scripts. It has 79 manifest
entries and exactly 80 files including `SHA256SUMS`; its manifest SHA256 is
`ecb2abbd060e5d8a8b179efc37b8d7613e9dc9881e85bf8b84dcdd10bd4bb56c`.
All listed hashes passed, and the bundle was made read-only.

The **final-path** CPU-only preflight passed with bytecode writing disabled.
It independently admitted exact accepted13 adapter/optimizer hashes, the
bounded R73 stop, fresh group31, cumulative target32, and 1,090 eligible
actor tasks. It issued zero generation requests and zero optimizer operations;
the R73 service remained failed as expected and there were no GPU compute
processes. Receipt
`/lambda/nfs/east-3/arc2026-drm/runs/arc2_fresh_rl_r74_20260925_prepared/R74_CPU_PREFLIGHT_20260925.json`
has SHA256
`2d2c4dbf33e762363224d85aed05eb6a5652ffa8e6f3e244c2ddef799c42f3aa`.
The final bundle was prepared at this point; no GPU work had yet been
dispatched.

At September 25 about 10:46 UTC, the user explicitly rejected treating the
earlier no-automatic-continuation wording as a permission gate and reiterated
that the GH200 should stay productively used. Fresh resource inspection found
no GPU compute app or competing ARC process, and R73 remained exited.
The separately frozen R74 bundle was dispatched as
`arc2-fresh-rl-r74-20260925.service`, MainPID `2375842`, with four-day
`RuntimeMaxSec`, `KillMode=control-group` and 90-second stop timeout.
Output is under
`/lambda/nfs/east-3/arc2026-drm/runs/arc2_fresh_rl_r74_20260925_prepared/work/acceptance`.
The controller reacquired the common exclusive GPU lock and wrote
`DISPATCH_RECEIPT.json`, SHA256
`221fb238353e97b2b90b786a68ceaf8614c15a34b12723c496566275a2c483e4`,
binding parent RESULT13. A sole owned `VLLM::EngineCore` process used about
53 GiB GPU memory during updated-policy canary startup. Subsequent read-only
review found actual terminal HTTP POST captures `000002` and `000003` in
`current_canary_013/capture`, with observed completion-token counts 85 and
145 and no usage parse errors; the sole owned GPU engine was using about
83 GiB. This verifies real generation after dispatch. **No update14 is saved
or accepted yet.** The next review must verify complete canary/native gate,
fresh group31, then actual replay and optimizer computation.
The base remains selected for inference. No evaluation was run at R73's stop;
the planned full paired evaluation is at fully accepted32 with a corrected
fixed-opportunity protocol.

At September 25 about 10:59 UTC, fresh group31 `3a301edc` completed under
adapter13. `GROUP.json` SHA256 is
`823ef605da6554b4ae9c369813f21de517577fb0759869df8a7d677bc7e8dd88`:
all four siblings are valid, with rewards 0.3820242915, 2.9144195557,
2.9301788330 and 0. The quality contrast admitted update14. Its `PREFLIGHT`
SHA256 `0aeede7165cedbfdb3d7fe8cb566755c6d7e827d3f5770f0e6896b4bbe8dd062`
selected all 78,691 actual captured actions across 28 requests, dropped zero,
and exercised a maximum actual prompt-plus-generation sequence of 36,370
tokens under the 65,536 cap. Sole updater PID `2418016` was doing GPU work
under R74 MainPID `2375842`, with exact R73 adapter13/optimizer13 inputs and
`torch_segmented` kernel. **Update14 remains unsaved and unaccepted** until
the numerical, optimizer, served-effect, native, new-group and ledger gates
finish. No evaluation was dispatched.

At September 25 about 11:19 UTC, independent CPU review
`UPDATE14_NUMERICAL_GATE_VERIFIED_20260925.json` passed (SHA256
`2fc72426ae8e702b08948334bb3a0a94445c9bded8271fc30f4561b6505c8deb`).
It rehashed group31, preflight and `BACKEND_AUDIT.json` SHA256
`9fb4ec5bbc0fe4bbf1a9038a9c1678857dd914bf074c234956a79d11e07072d2`,
recomputed all 28 requests / 78,691 generated and selected actions with zero
dropped, and confirmed maximum actual sequence 36,370. The unchanged
pre-optimization drift gate passed: mean absolute 0.0101767, p99 absolute
0.1209602, max positive 0.5510743, zero upper-capped and zero absolute
tail above one. Sole updater PID `2418016` was in R74's service cgroup and
on GPU, backpropagating request 7/28. `RESULT14` did not exist; **14 is not
saved or accepted**. The review issued zero generation or optimizer operations.

## Accepted update14 and R74's invalid-candidate stop

R74 saved optimizer14 after differentiating all 28 requests and 78,691
captured actions with zero dropped actions. Its RESULT SHA256 is
`2552dbebc0c0faf618115d1c9e2e1303488ca894eeb7a16c65ba00ef11d89b88`;
adapter14 is `8d95b2fc2ec39bc958cfd539ba3780e1e6a26b30a58e1674d67986d903469aeb`
and optimizer14 is
`41c2e1f874c1f4d01019e755fd6a759fb5305d0974d9102a2130f8c5f327ae32`.
The controller passed its complete replay, finite all-992-state single-step
optimizer continuity, positive live served effect, byte-identical export,
and fresh native training-only solver gates. New group32 under adapter14 had
four valid siblings and completed before `UPDATES.json` recorded update14.
The accepted R74 ledger SHA256 is
`95308913b2e9cb72f054a967b2bbead5ef707eb8aceea1d7d2936d0ac30af8f5`.
There are **14 cumulative fully accepted updates and 14 saved optimizer steps**.

Group32 SHA256
`b50c66d8f79ffb735da9084258d840b63d43cdcbdba4b1f978eaa1cf1200de26`
had rewards `[0.95, 0.95, 0.95, 0.95]`, so it was skipped as the first
zero-contrast candidate for update15. Group33 SHA256
`aa8a67f8d54a12f601b1031f55b45ef3973f29ace7ac5a1165b7a5c0e8b6b650`
completed four sibling attempts, but only three passed. The fourth had a
preserved `FAILED.json` after model requests that conflicted with the frozen
sampling temperature; the proxy rejected those requests. The remaining
three had too little reward contrast. Group33 is the second consumed,
unusable candidate for update15 and cannot be optimized. R74's strict group
check stopped at 12:08:28 UTC with a group identity/validity error, before
any optimizer15. The service failed and released the GPU. The frozen R74
bundle and all original receipts remain unchanged. This is an invalid
rollout-candidate stop, not evidence of holdout regression.

## New bounded R75 continuation

After diagnosis, a new bundle was frozen at
`/lambda/nfs/east-3/arc2026-drm/runs/arc2_fresh_rl_r75_20260925_prepared/bundle`.
Its manifest SHA256 is
`88e94b1bd790c424dc6501bb5a94956811ebd006b567e5f84329d5121d30be48`;
81 listed files plus the manifest were hash-verified. Relative to R74,
only two new R75 controller files were added. The new controller starts from
the exact accepted adapter14 and optimizer14, preserves groups32 and33 as
the first two consumed candidates for update15, and permits only fresh
groups34 and35 as its remaining candidates. It does not replay either group,
reset the optimizer, change reward/sampling, or extend the four-group bound.
The focused RLVR suite passed 505 tests. Final-path CPU-only admission
rehash-checked the parent, verified complete update14 replay and all 992
optimizer states' 13-to-14 continuity, checked serving export and both
consumed groups, and issued zero generation or optimizer operations. Its
receipt SHA256 is
`b5f445c9508053e8421894596319c518fee7ae35afe5a2645175a2c8871e37b9`.

Fresh resource inspection found no GPU process, container or competing
remote ARC workload. R75 started as
`arc2-fresh-rl-r75-20260925.service`, MainPID `2791681`, with the same
four-day service cap, control-group cleanup and 90-second stop timeout. By
about 12:23 UTC, current-policy canary captures contained complete HTTP
200 POST generations with 104, 193 and 197 completion tokens, each bound
to adapter14, while the sole owned GPU engine used about 83 GiB. This is
actual GPU generation. **No optimizer15 is saved or accepted yet.** The base
remains selected; the corrected full evaluation awaits accepted32.
