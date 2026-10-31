# GB300 kit: keep192 Flash-Next RL continuation

This kit continues an RL run that has been going on a GH200. You run it on a GB300 and send the new checkpoints back.

- **Model:** Qwen3.8-Flash-Next (W4A16 experts, FP8 PLE), pruned to 192 of 512 experts per layer (`keep192_reapsum_tau`), with a LoRA r32 adapter.
- **Starting point:** the checkpoint in `work/runs/fnrl_k192_from33_20261030/rl/adapter_step<N>`. `BASE_STEP` gives N.
- **Training:** steps are numbered N+1, N+2, … in the same directory.
- **Results so far:** on our holdout (47 ARC-AGI-2 eval outputs × 4 seeds, temperature 0.6), step 39 of this line scores 14.00 correct per seed. The keep256 base model (256 experts, no RL) scores 12.50, using about 25% more tokens. Every new step is checked on that holdout on our side.

## Hardware

- **GB300:** Grace (aarch64) plus B300 (sm_103). The kit uses one GPU, set with `GPU` (default 0).
- **GPU kernels:** the images carry generic sm_100 kernels (torch 2.13 + cu130, and vLLM 0.30's marlin MoE), which sm_103 runs. `setup` prints the torch build list and the device capability, so a mismatch shows up there.
- **Disk:** about 240 GB free under `work/`: 121 GB base model + 31 GB keep192 + 39 GB keep256 prunes + runs. Plus about 45 GB of docker images.
- **Software:** docker with the NVIDIA runtime, `nvidia-smi`, `python3` (standard library only) on the host, and internet access for setup (docker pulls, pip, and the public HF repo).
- **Docker without root:** if `docker` needs sudo, prefix every command with `DOCKER="sudo docker"`.

## Steps

```
bash setup.sh                              # ~30-60 min (mostly the 121 GB download); SETUP PASS / SETUP FAIL; loaded images are reused
bash run.sh A1 0 SEED=1001                 # one RL line on GPU 0 (open-ended; run under nohup/tmux)
bash run.sh A2 1 SEED=1002                 # a second line on GPU 1, and so on
bash run_all.sh                            # or: launch the planned lines below, as many as host RAM fits; rerun after an interruption
bash pack.sh                               # any time: out/return_<time>.tar with every line's new steps + summary.tsv -> send back
bash stop.sh [LINE|all]                    # stop lines cleanly after their next saved step
```

**`setup.sh`**: builds `arc/moeprune-train:v1` unless it is already loaded (vLLM 0.30 + fla 0.5.2 + transformers 5.18; `vllm/vllm-openai:v0.30.0`
is pulled only if missing), downloads `albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE` at revision `c6af9fee` (public; `HF_TOKEN` only if set;
rerun to resume), prunes to keep192 and checks the prune against the GH200's receipt, then runs the smoke check (host CPUs/RAM/GPUs, arch
and torch build list, fla-vs-torch GDN parity, one served request that must answer 391).

**`run.sh LINE GPU [K=V ...]`**: one independent line pinned to one GPU, in `work/runs/LINE/rl` (own vLLM port 18100+GPU, own containers
and logs). On first use the line is seeded with a copy of the bundled step N; after any interruption it resumes from its own last saved
step (saves are atomic: a step is either complete or absent). Per line: a tolerant HF-vs-vLLM logprob gate once (stops the line if it
fails), then training with crash relaunch. Autotune is on: the GDN training kernel settings are re-tuned on this GPU from the candidates
file under a parity gate, with the GH200 winner (torch_segmented, segment 8192) as the fallback. Overrides: `SEED` (task draws and token
selection), `TPS`/`LANES`, `LR`, `CAPPEN`, `LENSOFT`, `PGHEAD`/`PGMAX`, `EXTRA` (extended pool files `pool_EXTRA.json` etc. in staged/).

## One adapter on all GPUs (`run_dp.sh`)

```
bash run_dp.sh N=8 TPS=24 LANES=192 CHUNK=16384          # ranks D0..D7 on GPUs 0..7, one shared adapter
```

Data parallel (fn_rl `--dp-*`): every rank serves its own copy of the model and draws its own tasks (seed 8000+rank), computes its
token-weighted LoRA gradients and writes them to `work/dp/stepK/rankR.pt`; rank 0 fixes the members (waits up to `DPTIMEOUT`, 1800 s),
then every rank sums the same files in rank order and takes the same clip + AdamW step, so all ranks hold the identical adapter
(tested bitwise). A relaunched rank rejoins from rank 0's newest step. Autotune is off in DP (a trial step on one rank would stall the
rest; `AUTOTUNE=1` to override). `pack.sh` ships rank 0's adapters + optimizer and every rank's rl_log and groups. Per step the model
sees 8 x TPS x 8 answers (TPS=24: 1,536).

## Asynchronous RL (`run_async.sh`, 10-31)

```
bash run_async.sh NGEN=3 NTRAIN=5 LANES=320 MAXTOK=65536 AG=8 STALE=4     # G0..G2 generate on GPUs 0-2, D0..D4 train on GPUs 3-7
nohup python3 monitor.py --work work > work/monitor.out 2>&1 &            # dashboard: ssh -L 8090:127.0.0.1:8090 HOST, open /dashboard.html
bash kit.sh stop all; touch work/queue/STOP_GEN                          # stop: trainers after their next update, generators after in-flight
```

Generators (`kit.sh gen`) each run a server and `fn_rl_gen.py`: LANES answers in flight, every finished group of 8 goes to
`work/queue/ready/` tagged with the weights version it started on, and each newly published version is loaded in flight. Trainer
ranks (`kit.sh run ... ASYNC=1`) run no server: they claim AG groups per update in total (split across ranks), drop groups more than
STALE versions old, average gradients as in `run_dp.sh`, and rank 0 publishes merged weights to `work/queue/weights/` after each update.
Trainers start first; generators wait for the starting weights. The trainer and generator logs are `work/runs/{D*,G*}/fn_rl.log` and `gen.log`.

## Judge (`eval.sh`, GPU 7)

```
bash eval.sh K1 3                 # x3 holdout on line K1's adapter_step3 (GPU 7 by default)
bash eval.sh base256 0 7 MODEL=k256   # the keep256_reap base (step 0) on the same judge: the bar for k256 lines
bash eval.sh base192 0 7          # the keep192 base; a k192 line's bundled step is: bash eval.sh P1 40
```

The box's x3 holdout, run here: the 47 holdout outputs, Son's finish scheduler (`h_variants_h2h_a.json`: attempts, second guess, tail
pass with resume, adaptive cap), T 0.6, top_p 1.0, 64k cap, 98k context, seed 20261030, with the line's model settings (k256: skip-4).
The adapter is merged into a dense overlay (`merge_lora_overlay.py`; bit-identical to the trainer's own merge, checked on step 40) and
loaded with `arc_load`, as the RL sync does. Output `work/evals/<LINE>_s<STEP>/summary.json`: `submission_2att` (the harness's
attempt_1/attempt_2, what Kaggle scores; = the box's x3 number), `first_pass`, and `at_budget` (solved at 2.5M-6M cumulative tokens,
first two distinct grids per output). Checked on the box's records: keep256 26 / first pass 18, RL27 19 / 14, RL33 19 / 10,
step 39 19 / 13. The judge never touches a line's trainer.

## Lines (run_all.sh, in launch order)

Two models (`MODEL=`): `k192` (default) is keep192_reapsum_tau resumed from the bundled step, no expert skipping; `k256` is Son's entry
mask keep256_reap, served with the entry's skip-4 (`ARC2_FNX_SKIP_EXPERTS=4`, `SKIP_MIN_ROWS=8`), from a fresh zero adapter (steps 1, 2,
...). setup.sh prunes both (~39 s each; +39 GB disk for keep256). A line keeps the model it started with.

| line | model | change from the cap-penalty recipe | why |
|---|---|---|---|
| K1 | k256 | none (seed 9001) | keep256 control: RL the model we submit |
| K2, K3 | k256 | `PASSK=2` (seeds 9002, 9003) | pass@2 reward: wrong samples in often-solved groups get credit c/(n-1), so solved tasks stop being sharpened (the 10-30 holdout with 3 attempts showed RL raising pass@1 but not pass@k) |
| K4 | k256 | `PASSK=2 RTEMP=1.2` | pass@2 reward + hotter rollouts (slightly off-policy) |
| P1 | k192 | `PASSK=2` (seed 7001) | the same on the step-40 keep192 line |
| PT | k192 | `PASSK=2 RTEMP=1.2` | |
| W | k192 | `PGHEAD=8192 PGMAX=32768` | supervise 32k of each sample instead of 12k (see "PG tokens") |
| by hand | k192 | A1 `SEED=1001`; P2 `SEED=7002 PASSK=2`; T `SEED=8001 RTEMP=1.2`; PL `SEED=7004 PASSK=2 LR=2.5e-6`; E `SEED=5001 EXTRA=nvarc` | spares |

Judge lines by the 3-attempt holdout on our side; `summary.tsv`'s pass2 (unbiased pass@2 from each group's 8 samples) and distinct_grids
are the cheap per-step signal.

Judge lines by the 3-attempt holdout on our side; `summary.tsv`'s pass2 (unbiased pass@2 from each group's 8 samples) and distinct_grids
are the cheap per-step signal.

Trainer CPU threads: each trainer gets `OMP_NUM_THREADS` = CPUs / `NLINES` (default 8 lines; 4-32), with passive waits. Without it,
7 trainers on the 10-31 B300 ran ~180 OpenMP threads each and spun at 0 % GPU (load 690 on 240 CPUs). Override with `TRAIN_THREADS`.
Host RAM is the likely limit: a GH200 line held about 270 GB of host RAM (vLLM sleep mode, PLE/engram offload, the trainer's offloader).
`run_all.sh` launches a line only if `MemAvailable` covers the per-line estimate + 15 %, re-measuring after each launch. The trainer
uses about one CPU core; `rl_log.jsonl` records per step the GPU-busy fraction and CPU cores of the rollout and training phases and the
rollout tail (time from the 90th-percentile request to the last).

**Resume guarantee**: adapters, AdamW state (exp_avg, exp_avg_sq, step), the sampler's cooldown map, autotune state and the step log are
restored exactly (tested bitwise against an uninterrupted run, including kills mid-save). Rollout *tokens* are not reproducible: vLLM's
sampling and kernels differ by GPU, kernel choice and batch composition, so a resumed or GB300 step samples different tokens from the
same state.

## What to send back

Run `bash pack.sh` every 3 steps or so (and at the end), then send the newest `out/return_*.tar`. Each tar holds, per line (plus `summary.tsv`):
- every step after N: `adapter.safetensors` + `adapter.json` + `groups.jsonl`, about 177 MB per step;
- the latest step's `optimizer.pt` (350 MB), so we can resume elsewhere;
- `rl_log.jsonl`, `autotune_state.json` and the logs.

## Expected speed and memory

These are GH200 numbers, per step:
- rollouts: 21–24 min. That is 64 samples (8 tasks × 8) of up to 64k tokens.
- training: 47–64 min. About 250 grad tokens/s; the torch DeltaNet loop is partly CPU-bound.
- total: about 80 min a step.
- memory: trainer peak 55–60 GiB, while vLLM is asleep. vLLM takes 0.88 of the GPU while awake. Host RAM used: about 80–100 GB.

A B300 should do the rollouts faster. Training is likely similar per step, because of the CPU-bound loop.

## The recipe

The recipe is fixed in `kit.sh` and matches the run that produced step 39.

- **Reward: `--reward-mode correct_len`.** A solved sample gets 1 minus a linear length penalty that starts at 32k tokens and reaches −0.5 at 64k (`--len-soft-start 32768 --len-penalty 0.5`). A sample that stops without a grid gets −0.5. A sample that hits the 64k cap gets −0.5 (`--cap-penalty 0.5`). A wrong committed answer gets 0.
  - Why: without the cap penalty, a capped sample scored like a wrong one, and mean length drifted up (steps 30–39). The penalty made long-and-unfinished worse than wrong; holdout tokens fell from 40–42k to 39.7k while accuracy rose.
- **`--lr 5e-6`**, AdamW (0.9, 0.95), gradient clip 1.0 (it never triggers; grad norms are about 0.013). The LR was halved from 1e-5 on 10-29; the steps that scored best ran at 5e-6.
- **`--train-groups mixed`.** Only tasks whose 8 samples disagree (some right, some wrong) give a group-relative signal; all-right and all-wrong groups are skipped.
- **`--sampler weighted --base-rates base_rates.json`.** Training outputs are drawn in proportion to p(1−p) × cap rate of the base model, so the steps go to tasks the model sometimes solves.
- **`--zero-var-cooldown 3`.** An output whose group had no reward variance is not drawn again for 3 steps.
- **`--pg-tokens headtail --pg-head-tokens 4096 --pg-max-tokens 12288`.** The gradient covers the first 4k and the last 8k tokens of each sample, where the plan and the answer are. Everything is still in the forward pass. This bounds memory and time at 64k samples.
- **PG tokens (what the reward signal reaches).** Every sample's whole sequence goes through the forward pass, but the policy-gradient
  loss (advantage × token log-prob) is taken only on the first `PGHEAD` tokens and the last `PGMAX − PGHEAD` tokens: 4k + 8k by
  default. A sample of up to 12k tokens is supervised in full. In a typical 45k sample, the roughly 33k middle tokens get no gradient,
  so the reward moves the opening plan and the final answer, not the middle of the reasoning. Line W supervises 8k + 24k (32k of a 45k
  sample).
  - Cost: training time grows with the number of supervised tokens. On the GH200 that's about 2.2× at 32k, or about 2 h of training
    per step.
  - Peak memory barely moves, because the backward pass runs in windows of at most `--max-window 16384` tokens.
  - If W's steps run longer than about 90 min on the GB300, restart it with `PGMAX=24576`. That's a normal resume: PG settings are not
    part of the saved state.
- **`--kernels torch_segmented --segment-tokens 8192`** (prefill chunk 8192). This is the GDN training kernel setting that won the GH200 autotune at parity with the reference.
- **Pool:** 122 ARC-AGI-2 eval outputs plus synthetic tasks. `holdout.json` is excluded: fn_rl refuses to start if any pool task is in it. Never train on it.
- **No expert skipping** on the RL server. This keep192 line never used it.

### Line B1: `bash run.sh B1 <GPU> TPS=16 LANES=96`

The policy-gradient loss is normalized by the total number of trained tokens, so 16 tasks per step gives the same expected gradient scale with lower variance. **The effective LR does not change.**

Each step does twice the rollouts and twice the backward passes:
- with `LANES=96`, 96 of the 128 samples run at once and the rest queue (128 x 64k would not fit the KV of a 144 GB GPU), so rollouts take about 1.3-1.5x as long;
- training time doubles, so you get about half as many optimizer updates by Sunday.

The holdout gains so far came at 8 tasks per step, so the default stays 8. Use 16 only if the step time on the GB300 is well under 60 min.

## Files

- `kit.sh`: the engine; the other `.sh` files call it.
- `staged/`: the training data (ARC-AGI-2 eval challenges/solutions, pool, synthetic pool, holdout, base rates, prompt template), `direct_arm.py` (the answer parser and prompt), `src/scripts/router_kd/` (trainer: fn_rl.py, lora.py, kernels.py, …), `rl_check.py`, `prune_experts.py`, the vLLM plugin wheels (`arc2_fnx_plugins`: weight sync, loaders), `masks/keep192_reapsum_tau.json`, and the GH200 prune receipt.
- `work/`: the model, prune, runs and logs (created by setup).
- `MANIFEST.sha256`: checksums of everything shipped. Check with `sha256sum -c MANIFEST.sha256`.
