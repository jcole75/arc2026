# Jack: our 4×L4 boxes are yours to use (arc2-jobs, 2026-10-20)

You can now run your own code on the same hardware Kaggle scores us on: **one Spot 4× L4 box per job**
(`g2-standard-48`), running **Kaggle's GPU image**, launched and torn down for you. It's the ARC-2 team's own job
service (`arc2-jobs`). You get an API key and a one-file client; there's nothing to install on our side.

**What you need to do:** get the key from Son, run the 1-minute test below, then point your own experiments at it.

## 1. Setup (5 minutes)

1. **Key:** Son sends it to you privately. Save it as one line in `~/.arc2jobs/key`; open the file in an editor and
   paste it there, don't put it on a command line.
2. **Client:** `tools/arc2jobs/boxjobs.py` in this repo. It needs only `pip install requests`.
3. **URL:** `export ARC2JOBS_URL=https://arc2-jobs-api-rjpdrh53ia-uc.a.run.app`
4. **Check:** `python tools/arc2jobs/boxjobs.py me` should print `"user": "jack"`, `"kinds": ["box"]`, your limits,
   and the box types (`l4x4`, `rtx6000x1`, `rtx6000x4`; see section 4b).

## 2. First test (about $0.20)

```bash
mkdir hello && printf 'nvidia-smi\nnvidia-smi topo -m\ndf -h /kaggle/working\n' > hello/run.sh
python tools/arc2jobs/boxjobs.py submit-box --client-key hello-001 --dir ./hello --entry run.sh --hours 0.1
python tools/arc2jobs/boxjobs.py wait hello-001
python tools/arc2jobs/boxjobs.py download hello-001 ./out/hello-001
cat out/hello-001/run.log
```

Our own test (`smoke-002`) started its code **23 s after the box booted** and cost $0.17. If capacity is tight, the
job waits in the queue; `python tools/arc2jobs/boxjobs.py status hello-001` says why.

## 3. How a job runs

| | |
|---|---|
| Your folder | at `/kaggle/input/job/`, **read-only** |
| Entry | an `.ipynb` (run like a Kaggle notebook), `.py` or `.sh` in that folder |
| Outputs | everything you write to `/kaggle/working` comes back; stdout is `/kaggle/working/run.log` |
| Time | `--hours` is a hard limit, at most 24 |
| Internet | off by default, like a submission; `--network` turns it on (pip, HF). The box's own credentials and private networks stay blocked either way |
| Spot preemption | the job restarts on a new box with `/kaggle/working` put back (it's saved every 5 minutes), so write checkpoints there and resume from them. `--no-resume` starts clean instead |
| Same label, same job | resubmitting a `--client-key` returns the existing job; use a new label per experiment, including a rerun after a fix |

```bash
python tools/arc2jobs/boxjobs.py submit-box --client-key exp001 --dir ./exp001 --entry run.py --hours 6 --network --env SEED=1
python tools/arc2jobs/boxjobs.py logs exp001        # end of run.log, refreshed every 5 min
python tools/arc2jobs/boxjobs.py list               # your jobs, status, cost
python tools/arc2jobs/boxjobs.py cancel exp001
python tools/arc2jobs/boxjobs.py download exp001 ./out/exp001    # every file is checked against its sha256
```

**Running a Kaggle notebook as it is:** upload each Kaggle dataset it reads once, then mount it under the same name,
so `/kaggle/input/<name>/` paths work unchanged:

```bash
python tools/arc2jobs/boxjobs.py upload-dir ./my-wheelhouse        # prints an upload id
python tools/arc2jobs/boxjobs.py submit-box --client-key nb-001 --dir ./nb --entry notebook.ipynb --hours 3 \
    --mount my-wheelhouse=<upload id> --mount qwen38-27b-nvfp4=<upload id>
```

Mount names are lowercase, at most 32 characters, start with a letter, and can't be `job`. With `--network`,
downloading the 27B NVFP4 from HF on the box (`hf_transfer`) takes under 2 minutes, usually simpler than uploading it.

## 4. The box

- 4× NVIDIA L4 (23 GB each), driver 580; Kaggle's image has torch with CUDA 12.8.
- `nvidia-smi topo -m` shows PHB between all pairs, and `torch.cuda.can_device_access_peer` is true for every pair.
- 48 vCPUs, 192 GB RAM, 64 GB `/dev/shm`, about 400 GB free disk.

## 4b. RTX PRO 6000 boxes (new, 21-Oct)

Add `--machine` to `submit-box` (get the updated `tools/arc2jobs/boxjobs.py`; the old one always asks for L4):

| `--machine` | Box | GPUs |
|---|---|---|
| `l4x4` (default) | g2-standard-48 | 4× L4 23 GB: the Kaggle setup |
| `rtx6000x1` | g4-standard-48: 48 vCPUs, 180 GB RAM | 1× RTX PRO 6000 Blackwell, 96 GB |
| `rtx6000x4` | g4-standard-192: 192 vCPUs, 720 GB RAM | 4× RTX PRO 6000 Blackwell, 96 GB each |

```bash
python tools/arc2jobs/boxjobs.py submit-box --machine rtx6000x1 --client-key rtx-001 --dir ./exp --entry run.sh --hours 2 --network
```

Everything else is the same: Kaggle's image, `/kaggle/input/job/` in, `/kaggle/working` out, same commands.
What our smoke box (`rtx6000-smoke-001`) measured on `rtx6000x1`:
- `nvidia-smi`: NVIDIA RTX PRO 6000 Blackwell Server Edition, 97,887 MiB, driver 580.178.04, compute capability 12.0.
- Kaggle's own torch (2.10.0+cu128) already lists `sm_120` and runs on it, so there's nothing to install. A bf16
  8192³ matmul ran at 393.5 TFLOPS.
- Spot preempted it twice (us-central1-c, then us-east4-c) before it finished in us-east1-d. Resume worked, but
  checkpointing to `/kaggle/working` matters more here than on L4.
- Not tested yet: vLLM or SGLang wheels on SM120, and the 4-GPU box. Google's G4 notes say to set
  `NCCL_P2P_LEVEL=PHB` on 2- and 4-GPU boxes.

## 4c. On-demand boxes and US zones (new, 22-Oct)

Two more `submit-box` flags (get the updated `tools/arc2jobs/boxjobs.py`). Until the service knows them, the client
stops with an error instead of quietly running a plain Spot job.

| Flag | What it does |
|---|---|
| `--on-demand` | An on-demand box instead of Spot: Google doesn't take it back, so no preemption restarts. It costs more: about $4.00/h for `l4x4` (Spot is $2.13–2.70), $4.50 for `rtx6000x1`, $18 for `rtx6000x4`. **One on-demand box at a time for the whole team** (you and Son together). A second on-demand job waits in the queue until the first one ends, and `status` shows `waiting: on-demand boxes: 1 at a time ...`. Spot jobs never wait for it. |
| `--prefer-us` | The box goes to a US zone whenever one has capacity, at the first launch and after every restart. It tries Canada, then Europe/Asia, only once every US zone has said no. Without it, the first launch also tries US zones first, but a restart after a preemption can try Canada before the other US zones. For `rtx6000x1`/`rtx6000x4` every regular zone is already in the US, so it changes nothing there. |

```bash
python tools/arc2jobs/boxjobs.py submit-box --on-demand --prefer-us --client-key long-001 --dir ./exp --entry run.py --hours 8
```

- In Python: `c.submit_box("long-001", "./exp", "run.py", hours=8, on_demand=True, prefer_us=True)`.
- An on-demand box can still be stopped by Google's host maintenance (rare). It then restarts on a new box with
  `/kaggle/working` put back, as after a Spot preemption, so keep checkpointing.
- It counts against your daily cap at the on-demand price: a 24-hour `l4x4` run is about $96 of your $100.

## 5. Things that cost us time on this image

- **No `python3-venv`:** use `python3 -m pip install uv`, then `python3 -m uv venv --seed --python /usr/bin/python3 /tmp/venv`.
- **Kaggle's `sitecustomize` imports `wrapt`:** install `wrapt` into any venv, or every Python start prints an error.
- **Read-only input:** `pip install /kaggle/input/job/<pkg>` fails writing egg-info; copy the package to `/tmp` first.
- **Caches:** point `HF_HOME`, `VLLM_CACHE_ROOT`, `TRITON_CACHE_DIR` and `TORCHINDUCTOR_CACHE_DIR` under `/tmp`.
- vLLM 0.30 at TP4 takes about 8 minutes to be ready with the 27B.

## 6. What we measured on these boxes with your 27B serving

Your 39.31 flags (vLLM 0.30, TP4, MTP-2, fp8 KV, 16 streams, `direct_arm.py` on eval120, 30-minute windows):

| Change | tok/s vs your flags | Verdict |
|---|---|---|
| Your flags as they are | 347–351 | baseline (one box to the next varies ±1.5%) |
| NCCL P2P forced | −54% | NCCL's default (SHM) is already best on these boxes |
| NCCL LL128 | −15% | also changes greedy outputs |
| Triton attention with full CUDA graphs | −8% | FlashInfer's kernel wins even with piecewise graphs |
| FP8 linears through Marlin (W8A16) | +2.5% | inside the noise; not worth it |
| `--prefix-cache-retention-interval 1600` | +8.8% in a speed A/B | see below |

**Second-guess cache miss.** By default, vLLM 0.30 doesn't keep the GDN layers' state built while generating. So
each second-guess follow-up re-reads its whole history: on a 19.8k-token follow-up only 57% came from cache. With
`--prefix-cache-retention-interval 1600` it reached 89%, and the cached answers stay coherent (same greedy behaviour
as cached prompt prefixes already have). The speed A/B showed +8.8%. But on a 1.5-hour run over 30 holdout puzzles
it showed no throughput gain (291 vs 291 tok/s) and 9 vs 11 pass@2, which is inside the noise (the 11 also got
extra time from a Spot restart). We're still checking
it; **don't ship it yet.**

## 7. Limits

- Up to **4 boxes at once** (any mix of types) and **$100 per New York day**. An L4 box costs about $2.13–2.70 an
  hour in the US, more if it lands in Europe or Asia (only when every US/Canada zone is out of capacity). RTX PRO 6000
  boxes are billed at an estimated $1.20 (`rtx6000x1`) and $4.80 (`rtx6000x4`) an hour until we have real bills.
- **One on-demand box at a time** for the whole team (section 4c), billed at Google's on-demand list prices.
- L4 Spot capacity is tight some nights; queued jobs are retried every 2 minutes.

## 8. What would help us

1. Your result from the first test.
2. What a typical run of yours needs: hours, internet or not, input and output sizes, and whether 96 GB of GPU
   memory is enough.
3. Whether your code resumes from `/kaggle/working` (if not, every Spot preemption restarts it from zero).

Questions or problems: ask Son.
