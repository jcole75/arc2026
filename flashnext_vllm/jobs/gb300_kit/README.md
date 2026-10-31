# GB300 kit: keep192 Flash-Next RL continuation

This kit continues an RL run that has been going on a GH200. You run it on a GB300 and send the new checkpoints back.

- **Model:** Qwen3.8-Flash-Next (W4A16 experts, FP8 PLE), pruned to 192 of 512 experts per layer (`keep192_reapsum_tau`), with a LoRA r32 adapter.
- **Starting point:** the checkpoint in `work/runs/fnrl_k192_from33_20261030/rl/adapter_step<N>`. `BASE_STEP` gives N.
- **Training:** steps are numbered N+1, N+2, … in the same directory.
- **Results so far:** on our holdout (47 ARC-AGI-2 eval outputs × 4 seeds, temperature 0.6), step 39 of this line scores 14.00 correct per seed. The keep256 base model (256 experts, no RL) scores 12.50, using about 25% more tokens. Every new step is checked on that holdout on our side.

## Hardware

- **GB300:** Grace (aarch64) plus B300 (sm_103). The kit uses one GPU, set with `GPU` (default 0).
- **GPU kernels:** the images carry generic sm_100 kernels (torch 2.13 + cu130, and vLLM 0.30's marlin MoE), which sm_103 runs. `setup` prints the torch build list and the device capability, so a mismatch shows up there.
- **Disk:** about 200 GB free under `work/`: 121 GB base model + 31 GB prune + runs. Plus about 45 GB of docker images.
- **Software:** docker with the NVIDIA runtime, `nvidia-smi`, `python3` (standard library only) on the host, and internet access for setup (docker pulls, pip, and the public HF repo).
- **Docker without root:** if `docker` needs sudo, prefix every command with `DOCKER="sudo docker"`.

## Steps

```
bash setup.sh            # ~30-60 min, mostly the 121 GB download; ends with SETUP PASS or SETUP FAIL
bash run.sh              # open-ended; run inside tmux/screen.  Log: work/runs/kit.txt (+ work/runs/kit_fn_rl.log)
bash pack.sh             # any time: out/return_<time>.tar with the new steps -> send this file back
bash stop.sh             # ends the run cleanly after the next saved step (run.sh then exits)
```

**`setup.sh`** does the following:
- builds `arc/moeprune-train:v1` (vLLM 0.30 + fla 0.5.2 + transformers 5.18);
- downloads `albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE` at revision `c6af9fee`. The repo is public; `HF_TOKEN` is used only if set. Rerun `setup` and the download resumes.
- prunes to keep192 and checks the prune against the GH200's receipt (same mask hash, per-layer counts and bytes);
- runs the smoke check: arch, fla vs torch GDN forward/backward parity, and one served request (it must answer 391).

**`run.sh`** does the following:
- serves the pruned model with vLLM (sleep mode on, 64 lanes, FP8 KV);
- once per host, runs a tolerant HF-vs-vLLM logprob gate: sleep/wake, weight-sync identity, perturbation response, restore. If the gate fails it stops and does nothing else;
- trains. After every step it saves `adapter_stepK/` (adapter + optimizer + groups.jsonl) and a line in `rl_log.jsonl`;
- if the trainer or server dies, it relaunches from the last saved step automatically.

Training should end by **Sun 11-01 12:00 CST**. Our final entry needs a holdout check and a build after that. Run `bash stop.sh` around 11:00 CST, or we will ask.

## What to send back

Run `bash pack.sh` every 3 steps or so (and at the end), then send the newest `out/return_*.tar`. Each tar holds:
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
- **`--kernels torch_segmented --segment-tokens 8192`** (prefill chunk 8192). This is the GDN training kernel setting that won the GH200 autotune at parity with the reference.
- **Pool:** 122 ARC-AGI-2 eval outputs plus synthetic tasks. `holdout.json` is excluded: fn_rl refuses to start if any pool task is in it. Never train on it.
- **No expert skipping** on the RL server. This keep192 line never used it.

### Optional: `TPS=16 LANES=128 bash run.sh`

The policy-gradient loss is normalized by the total number of trained tokens, so 16 tasks per step gives the same expected gradient scale with lower variance. **The effective LR does not change.**

Each step does twice the rollouts and twice the backward passes:
- with `LANES=128`, rollout wall time stays about the same;
- training time doubles, so you get about half as many optimizer updates by Sunday.

The holdout gains so far came at 8 tasks per step, so the default stays 8. Use 16 only if the step time on the GB300 is well under 60 min.

## Files

- `kit.sh`: the engine; the other `.sh` files call it.
- `staged/`: the training data (ARC-AGI-2 eval challenges/solutions, pool, synthetic pool, holdout, base rates, prompt template), `direct_arm.py` (the answer parser and prompt), `src/scripts/router_kd/` (trainer: fn_rl.py, lora.py, kernels.py, …), `rl_check.py`, `prune_experts.py`, the vLLM plugin wheels (`arc2_fnx_plugins`: weight sync, loaders), `masks/keep192_reapsum_tau.json`, and the GH200 prune receipt.
- `work/`: the model, prune, runs and logs (created by setup).
- `MANIFEST.sha256`: checksums of everything shipped. Check with `sha256sum -c MANIFEST.sha256`.
