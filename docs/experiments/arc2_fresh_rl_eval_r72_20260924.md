# R72: fresh matched comparison after eight fully accepted updates

R72 **completed at 21:40:04 UTC on September 24**. Fresh base scored
**12/50 exact top1/top2** in **3,578.461233 fully charged seconds**
(**12.072228 correct outputs/hour**); the eight-update candidate scored
**8/50** in **3,581.947439 seconds** (**8.040319/hour**). Both arms actually
attempted and returned all 50 outputs, with zero evaluator errors or deadline
skips. Written coverage was base 24 versus trained 25, and training-verified
coverage was 21 for each. RL gained five outputs, lost nine and shared three.
The final task-prompt, system-prompt and tool-schema pair checks passed.

The base remains selected. Eight fully accepted updates establish a working
RL loop, but this matched trial shows no efficacy improvement. This is one
sequential seed on the repeatedly used public development holdout30; it does
not establish a general regression. No ninth update, duplicate comparison or
successor was launched. The bounded experiment and its evaluation are complete.

Independent `POSTRUN_PAIR_REVIEW_20260924T214415Z.json`, SHA256
`ff2266e5bf9eeb98266fc3c2d5927e37bbae433abc1012e0ba82a6006dbd7bdc`,
passed at **21:44:15 UTC**. It rehashed all 74 admitted evidence files and the
exact eighth adapter and optimizer, verified both 992-tensor serving exports
bitwise, recomputed both positive-effect probes and both stable repeated-base
controls per arm, and rechecked the native captures and independent training-only
solver receipts. It recomputed all 50 unique score rows per arm from the frozen
submissions and host-only labels in the original multiple-test-first order,
replayed the execution and all 30 initial-presentation audits per arm, and
independently reproduced the final paired gains/losses and charged rates.
The CPU review issued zero generation requests and zero optimizer operations.

All **824 forwarded generation requests** retained the frozen filtered sampling,
xhigh thinking, seed and declared model route. Base had 364 complete and 48
controlled incomplete requests with 424 parsed native tool calls; trained had
359 complete and 53 controlled incomplete requests with 426 native tool calls.
No request was pending. Observed base usage was 7,355,247 prompt, 2,425,220
completion and 2,270,186 reasoning tokens; trained usage was 6,871,305 prompt,
2,295,982 completion and 2,129,057 reasoning tokens. Interrupted accounting
remains incomplete, so these totals do not establish causal token savings.

Final `RESULT.json` SHA256 is
`c842290d6471e76bbfbe700f333b70511acf263ea4d1b2e085d71b06f31cb30c`;
`TERMINAL.json` is
`7067512454f9d6750cc0eb31e26f366c7540e884a20b1fbe36ffc5e348b43381`.
Base `SCORE.json` is
`5e150eb9973680ecb7107799c93ff92adf5a7c469c785a613c3627448d041992`;
trained `SCORE.json` remains
`b1bc95464b3ead78137de450acbba7b4f6a945d27f23a38bb90a583ac4b6feb9`.
The service is inactive with exit zero and MainPID zero, both owned engines
have exited, both containers are removed, and the GPU has no compute owner.
Final artifacts and the independent review have hash-verified local copies
under the prepared run's `evidence` directory. At **21:43:30**, the dashboard
showed the completed comparison with both valid arm scores, terminal history
synchronized, 1,283 archived task details retained and no queued successor.
The completed evaluation heartbeat was deleted after these final checks; the
dashboard collector remains active. Its prior configuration and all 74,167
characters of supervision instructions are preserved in
`evidence/SUPERVISOR_COMPLETED_20260924T214415Z.json`, SHA256
`10f27fa2d553ee738032b38c3b36e6c21ce781a292cc3db6d8a65de2fa352ec8`.

The following retains the historical observations without changing their
original evidence or treating partial snapshots as completed acceptance.

At **20:45 UTC**, the trained arm was complete and the fresh base arm was
evaluating. The trained candidate scored **8/50 exact top1/top2** in
**3,581.947439 fully charged seconds**, or **8.040319 correct outputs/hour**.
It attempted and returned all 50 outputs, with zero evaluator errors or deadline
skips; 25 outputs had written solvers and 21 had training-verified solvers.
The paired result was pending, and the base remained selected.

`TRAINED_COMPLETE_REVIEW_20260924T204517Z.json`, SHA256
`20c91fdc0f9756f6733099feb20d099ffb281119d0f9b9631513d32f3bac5aa9`,
independently recomputed the score from the frozen submission and host-only
labels in the frozen multiple-test-first task order. It verified all 50 unique
score rows, all 30 initial presentations, execution isolation, actual sampling,
seed and route across **412 forwarded generation requests**: 359 complete and
53 controlled incomplete, with 426 parsed native tool calls. All 74 admitted
evidence files and the exact candidate adapter and optimizer were rehashed.
The trained container was removed and engine 195708 exited before the fresh
base server started. Charged `trained/SCORE.json` SHA256 is
`b1bc95464b3ead78137de450acbba7b4f6a945d27f23a38bb90a583ac4b6feb9`.
Observed usage was 6,871,305 prompt, 2,295,982 completion and 2,129,057
reasoning tokens; interrupted token accounting remains incomplete.

The fresh base server started at **20:40:28**, passed its native gate at
**20:43:15**, and began actual holdout generation. Independent
`BASE_LAUNCH_REVIEW_20260924T204403Z.json`, SHA256
`33c5c484d9c6531e0d234cf47d3fef5606cbc3cabe620219ea06dc9c9966b55d`,
verified the base launch at **20:44:15**. Its 992 finite F32 serving tensors
remain bitwise equal to the accepted candidate export. Effect differences were
1.2498826981 and 0.7879619598, with a greedy divergence at token 57 and both
repeated-base controls exactly stable. Holdout requests use the unmodified
`qwen38-nvfp4` route with the same frozen filtered policy.

The base canary wrote a verified solver with four forwarded requests, three
complete responses, one controlled incomplete response and seven native tools.
A fresh CPU sandbox execution of its source, supplied training data only and
no query inputs, independently passed **5/5 training pairs**. The separate
`BASE_NATIVE_TRAINING_RECHECK_20260924T204403Z/HOST_TRAINING_RECEIPT.json`
has SHA256 `cb227777bdaa45dbfc33049c2676a8551b8c321b44af81eb1e86ba9ed537f251`.
Base native acceptance SHA256 is
`c8a81622e3695c573a114ddcc614b4d3c93ee11be2fdefc22e1b5ed0c7217e9d`.

At the independent base snapshot, holdout generation had 68 forwarded requests,
53 complete responses, 96 parsed native tool calls and 15 verified initial
presentations. These are live counts. Base holdout `LAUNCH_VERIFIED.json` SHA256
is `ac9f2d6d1822190c277c04da40bf9c777c996211b5573cb44a8a95dd03d82ea8`.
The sole GPU owner was engine **372809**, at 100% utilization with 72,292 MiB
process memory, in `arc2-fresh-eight-eval-base-4024027`. Its cgroup and actual
container command matched the owned server. The other inspected project task,
“Fix DRM Kaggle score regression,” remained idle. All reviews issued zero
generation requests and zero optimizer operations and have hash-verified local
evidence copies. The dashboard at **20:45:00** shows base evaluation, eight
accepted candidate updates, zero new updates and no queued successor, retaining
all 1,283 archived task details. Remaining work at that observation was base completion and the final
paired audit; no ninth update or duplicate evaluation is permitted.

The following preserves the initial dispatch and trained-launch observations.

R72 dispatched at **19:40:32 UTC**, after R71 completed at 19:38:45 with
**eight cumulative fully accepted updates**, terminal cleanup and service exit
zero. Its frozen admission rechecked the completed ancestry and each new
update's full acceptance chain before acquiring the exclusive GPU lock and
verifying a free GPU. At 19:40:57 the trained arm was starting its server;
actual generation acceptance was still pending. No efficacy result existed yet.
At that observation, R69 remained the last completed full comparison, fresh base 11/50 versus
two-update RL 10/50; the base remains selected.

Actual trained evaluation was independently verified at **19:47:02 UTC**.
`TRAINED_LAUNCH_REVIEW_20260924T194654Z.json`, SHA256
`815dc6b12d52dea0436aeb66207f40a60432b00343a654e49355043a9b12e906`,
rehashes all 74 admitted evidence files and the frozen plan/dispatch, checks the
exact eighth adapter and optimizer, and verifies all 992 serving-export tensors
are finite and bitwise equal. Evaluation-backend logprob differences were
1.2498826981 and 0.7879619598, with one greedy divergence at token 57; both
repeated-base controls were exactly stable.

The trained native gate passed at **19:43:50**, with one written,
training-verified canary output, four actual forwarded generation requests,
three complete responses, one controlled incomplete response and three native
tool calls. An independent CPU sandbox execution of the frozen solver source
reconfirmed **5/5 training pairs**, supplying training data only and no query
inputs. Its separate receipt, `NATIVE_TRAINING_RECHECK_20260924T194654Z/`
`HOST_TRAINING_RECEIPT.json`, has SHA256
`08892b11e23e4927dd00a403de23ee83a918b24adbd51fa14ff23edc0532b404`.
Native acceptance SHA256 is
`995ecbb4862ff865e164bda33fb9ed7d8cb4686f4693a3f7b66ade924e6c5d7e`.

The live holdout audit observed **79 forwarded requests**, 62 complete and two
controlled incomplete responses, 103 parsed native tool calls and 15 verified
initial task presentations. Actual bodies used the frozen filtered sampling,
xhigh thinking and `fresh-rl-eight` route. These are partial live counts, not
final coverage or efficacy. Holdout `LAUNCH_VERIFIED.json` SHA256 is
`d4b35280874e10b5349b7d8a5e8497ef121d59fb224c3f6a3f333f1f828203d0`.
The sole GPU owner was engine **195708**, at 100% utilization with 75,986 MiB,
in `arc2-fresh-eight-eval-trained-4024027`; its container command matched the
frozen server command. The fresh base arm had not started. Review issued zero
generation requests and zero optimizer operations. Both review receipts have
hash-verified local copies.

Dispatch receipt SHA256 is
`2108edd2b39a7e3382175ad7485c15267cb12910f8797e725f3bd02ea7b2a5bb`;
plan SHA256 is
`c695b92175d28507dd7139aff5fb14031d03dc745ec3875e805e1c0432e8f4de`.
The dashboard at **19:48:38** correctly shows R72 evaluating the trained arm,
eight accepted candidate updates, zero new optimizer steps and no queued
successor. Compact refresh retains all **1,283** archived task details and the
earlier terminal synchronization. At that observation, remaining acceptance work was the trained
arm's completion, a fresh base arm with its own gates, and the final paired audit.

Remote: `/lambda/nfs/east-3/arc2026-drm/runs/arc2_fresh_rl_eval_r72_20260924`.
Prepared bundle:
`/media/jcole75/8T/arc2026-runs/arc2_fresh_rl_eval_r72_20260924_prepared`.
Entry: `run_arc2_fresh_rl_eight_update_evaluation_20260924.py`.
Service: `arc2-fresh-rl-eval-r72-20260924.service`.
Bundle SHA256:
`9f23ade828d071cb403cf3405c11a1117966189ce814a1be22aecf70189d1fcf`.
Parent R71 bundle SHA256:
`f185ab6b691ac041182af8bd40bdbd78fc17defff592fd3b5efc521c1b0f4acd`.

Only the new evaluation controller and `SHA256SUMS` differ from frozen R71.
The existing evaluator remains SHA256
`00b8914da487699fcae1ba98b593997795457cd4d350cd95bd0da4509d338fcc`.
An AST comparison verifies that server construction, prompt reference building,
actual-generation observation, paired checks and per-arm execution match R69,
apart from the new owned-container prefix. The trained route is explicitly
`fresh-rl-eight`; the unmodified base route is `qwen38-nvfp4`.

Admission requires R71's completed status at eight, successful service exit,
MainPID zero, terminal cleanup, complete result and the contiguous ledger
containing updates 5, 6, 7 and 8. It re-admits the complete R70/R69 and earlier
accepted lineage, then independently replays every R71 group in unchanged
curriculum order, including skipped groups and every four-group bound. Each
update must preserve exact adapter/optimizer input paths, learning rate 2e-6,
all captured actions, numerical acceptance before optimization and connected
FP32 segmented recurrence over the full 65,536-token window.

CPU admission additionally checks all 992 finite optimizer states with identical
parameter order and exactly one step increment per update, every finite bitwise
serving export, actual positive effect with both stable repeated-base controls,
fresh native solver acceptance, host training verification, exact captures and
presentation, host-only query scoring and the complete subsequent four-sibling
group. It rejects extra optimization commands, extra groups and changed final
paths. Candidate weights, optimizer and evidence hashes are rechecked before and
after each evaluation arm. No optimizer step is permitted in R72.

The queue is bounded to 32,400 seconds. A failed or incomplete terminal R71
stops R72 before GPU work. After the queue, an 8,100-second watchdog covers CPU
admission and the pair; the total service watchdog is 43,200 seconds. Dispatch
requires the common exclusive GPU lock and a free GPU. Waiting in a CPU queue
is not generation acceptance; each arm must separately produce actual captured
requests, native tools and measured GPU computation.

The evaluation is trained first, then a **fresh base**, each with a maximum of
3,600 fully charged seconds including export, server startup, positive effect,
native solver acceptance, evaluation and cleanup. Both enable LoRA with the
same candidate export; only the trained efficacy route applies it. Native
canaries are official-training acceptance tasks, limited to 600 seconds and
charged within each arm, excluded from efficacy scores.

Both arms retain R69's filtered NVFP4/MTP2 vLLM 0.29 policy, qwen3_xml tools and
qwen3 reasoning, 40 GiB KV, 262,144 server/65,536 client context, temperature 1,
top_p .95/top_k 20, neutral penalties and xhigh thinking. Seed 2026092301,
multiple-test-first c15, external boards, one answer phase, default compaction,
thinking-enabled rescue and the fixed September 24 system date stay unchanged.
This explicitly differs from unfiltered BF16/no-MTP training.

The existing public development holdout30 contains 30 tasks and 50 outputs and
remains excluded from training. Report exact full-denominator top1/top2,
attempted/returned/written/training-verified coverage, errors and skips, paired
gains/losses, observed tokens and exact solves per fully charged hour. Missing
outputs count wrong. Preserve failed-pair annotations and valid individual-arm
observations if a final pair check fails. Interrupted token accounting remains
incomplete; no causal token-saving claim is supported.

Validation: **228 focused tests passed**, covering the new eight-update gate,
optimizer continuity, export namespace/bitwise identity, strict queue failures,
unchanged R69 evaluation core, earlier pilot/evaluation behavior and dashboard
labels including eight updates. Remote CPU preflight passed at **17:33:50 UTC**,
rechecking the immutable bundle, 1,090 eligible tasks, the existing holdout30/50
outputs, all 30 prompt references, R71's frozen entry contract and the complete
accepted four-update parent ancestry. It is explicitly
`PASS_CPU_ONLY_PARENT_PENDING`; R71 must still finish eight and be fully
re-admitted before dispatch. Preflight SHA256 is
`165ec5efadc39ed486d6e4f8c9ffbfe5aa409b6a69a02b342a0a4387557ce6fc`.

The CPU queue started at **17:35:26 UTC**, MainPID **4024027**. At 17:36:02,
`QUEUE_STATUS.json` said `waiting_for_r71`, required accepted count 8 and
`gpu_job_started=false`. No comparison directory, dispatch receipt, generation
request or optimizer operation exists. Sole GPU owner remained R71 updater PID
3974619 under service MainPID 3207817. The only other inspected project task,
“Fix DRM Kaggle score regression,” was idle, and no other remote research
process or running container was observed. The immutable queue ownership
receipt has SHA256
`068f8b4aa37b82bd8621893e7e8b289b64b2ff3c026ed21cb13a9c20e60a5f9b`.
Both CPU receipts have verified local evidence copies. Queued startup does not
count as live evaluation acceptance.


## Retrospective training and evaluation charts

Generated with `scripts/report_arc2_fresh_rl_charts_20260924.py` from a compact, read-only snapshot of 37 hash-bound evidence sources. The report is stored at `/media/jcole75/8T/arc2026-runs/arc2_fresh_rl_eval_r72_20260924_prepared/charts_20260924/fresh_rl_charts.pdf`, with `training.png`, `evaluation.png`, `chart_data.json` and `SHA256SUMS.json` alongside it. Zero generation requests or optimizer operations were performed.

The training charts include all 17 generated groups in the accepted lineage, including the original failed group 4 and its separate recovery, skipped groups and final post-update generation. They show valid-sibling exactness, captured action lengths, episode time, reward ranges, gradients and full-action update cost. Task identities change across groups; these are training diagnostics, not a fixed-task learning curve. They are separate from the invalidated R29 charts still present in the historical dashboard.

The evaluation curve reconstructs task-result arrival from the frozen scheduler’s remaining-budget records and measured task duration. It is approximate final-result timing, not first-correct discovery or an immutable host-score checkpoint series. Its clock begins with holdout dispatch, excluding startup, canaries and cleanup; the original fully charged endpoint remains unchanged. Each arm gave the final four tasks only about eight seconds apiece. All 50 outputs were administratively attempted, but the experiment did not provide equal time per task. By 30 minutes after holdout dispatch the reconstructed curve has base 12 exact outputs and trained 3; trained reaches 8 later.

R72 is therefore a throughput measurement under this particular one-hour rolling-queue policy. The endpoint alone is an inadequate diagnostic of RL learning or a policy’s ability to improve with more reasoning time. It does not justify a general verdict on LEGO-RL or a claim that the broader research objective is complete.
