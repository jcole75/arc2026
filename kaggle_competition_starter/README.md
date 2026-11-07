# Kaggle Competition Starter Kit

A production-ready, modular template for Kaggle code competitions featuring:
1. **Automated Kaggle Packaging:** Private code dataset syncing, kernel bundling, GPU quota checks, and push CLI automation.
2. **Team GCP GPU API (`arc2-jobs`):** Seamless offloading of heavy training/evaluation runs to team-managed Google Cloud GPU boxes (Spot and On-Demand **4× L4** or **RTX PRO 6000 96GB**) running Kaggle's official container image.
3. **Live Submission Monitoring:** Real-time polling of submission progress, runtime bounding, and scoring feedback.
4. **Clean Engineering Structure:** Decoupled `src/` modules, notebook templates, in-container environment bootstrap, and submission tracking ledger.

---

## Quickstart

### 1. Prerequisites & Credentials

* **Kaggle API:** Ensure your Kaggle API key is at `~/.kaggle/kaggle.json` (or set `KAGGLE_USERNAME` and `KAGGLE_KEY`).
* **Team GCP API:** Ensure your private API key is saved as a single line in `~/.arc2jobs/key` (or set `ARC2JOBS_KEY`).
* **Python Environment:**
  ```bash
  pip install -r requirements.txt
  ```

### 2. Configure Your Competition

Edit [`competition.yaml`](competition.yaml):
```yaml
competition:
  name: "arc-prize-2026-arc-agi-2"       # Competition URL slug

kaggle:
  username: "jcole75"
  code_dataset:
    id: "jcole75/arc2026-solution-code"
  kernel:
    id: "jcole75/arc2026-submission"
    notebook: "notebooks/baseline_submission.ipynb"
    accelerator: "l4x4"                  # 'l4x4', 't4', 'p100', 'a100', or 'none'

team_gcp:
  api_url: "https://arc2-jobs-api-rjpdrh53ia-uc.a.run.app"
  default_machine: "l4x4"               # 'l4x4', 'rtx6000x1', 'rtx6000x4'
```

Verify your setup:
```bash
python run.py config
```

---

## Daily Workflow Commands (`run.py`)

All primary workflows are available through the unified `run.py` CLI:

### 1. Package & Sync Code to Kaggle
Upload the `src/` and `tools/` codebase to your private Kaggle code dataset so your submission notebooks can import it:
```bash
python run.py dataset push -m "Add new feature engineering pipeline"
```

### 2. Export & Push Submission Kernel
Bundle your notebook with metadata, accelerator settings, and attached datasets, then push to Kaggle:
```bash
# Push kernel to Kaggle
python run.py kernel push

# Monitor active submission
python run.py kernel watch
```

### 3. Run Experiments on Team GCP GPU Boxes
Offload long runs to the team's GCP GPU boxes (running Kaggle's GPU container image):
```bash
# Check team quota, daily spend, and machine prices
python run.py gcp me

# Submit a notebook to run on a 4x L4 box for 2 hours
python run.py gcp submit --notebook notebooks/baseline_submission.ipynb --hours 2

# Check status of a running job
python run.py gcp status <job-key>

# Tail live output logs
python run.py gcp logs <job-key>

# Download finished results and artifacts
python run.py gcp download <job-key> ./results/<job-key>
```

---

## Project Structure

```
├── competition.yaml                   # Core competition configuration
├── run.py                             # Unified CLI runner
├── config.py                          # Config loader with env-var support
├── requirements.txt                   # Project dependencies
├── pyproject.toml                     # Python package definition
├── .kaggleignore                      # Rules for Kaggle dataset bundling
│
├── tools/
│   ├── kaggle/
│   │   ├── setup_kaggle_env.py        # In-notebook setup helper (discovers datasets, sets seeds)
│   │   ├── upload_dataset.py          # Packages & uploads code/datasets to Kaggle
│   │   ├── export_kernel.py           # Generates clean kernel bundles under dist/
│   │   ├── push_kernel.py             # Validates quota & pushes kernel via Kaggle CLI
│   │   └── watch_submission.py        # Real-time submission & kernel status polling
│   │
│   └── team_gcp/
│       ├── boxjobs.py                 # The team GCP box-job client
│       └── submit_experiment.py       # Helper script to launch GCP box experiments
│
├── src/                               # Modular solution source code
│   ├── data.py                        # Dataset loading & preprocessing
│   ├── model.py                       # Model architectures & training routines
│   └── utils.py                       # Seed, timing, and submission validation
│
├── notebooks/
│   └── baseline_submission.ipynb      # Submission notebook template
│
└── docs/
    ├── OPERATING_GUIDANCE.md          # Best practices, GPU quota budgeting & hygiene
    └── SUBMISSION_LEDGER.md           # Submission tracker with CV vs LB validation
```

---

## How It Works in Kaggle Notebooks

In your submission notebook (`notebooks/baseline_submission.ipynb`), call the bootstrap helper in the very first cell:

```python
from tools.kaggle.setup_kaggle_env import setup_environment

# Sets random seeds, discovers attached code dataset, and adds /kaggle/working to sys.path
env = setup_environment(seed=42)
```

Now you can import your project modules directly:
```python
from src.data import load_raw_dataset
from src.model import BaselineModel
from src.utils import validate_submission_file
```

---

## Team GCP GPU Box Options

The GCP box service (`arc2-jobs`) supports three machine types:

| Profile | GPUs | CPU / RAM | Best For |
|---|---|---|---|
| `l4x4` *(default)* | 4× NVIDIA L4 (23 GB VRAM each) | 48 vCPUs / 192 GB RAM | Exact reproduction of Kaggle L4x4 runtime |
| `rtx6000x1` | 1× RTX PRO 6000 Blackwell (96 GB) | 48 vCPUs / 180 GB RAM | Large single-GPU models & high VRAM needs |
| `rtx6000x4` | 4× RTX PRO 6000 Blackwell (384 GB) | 192 vCPUs / 720 GB RAM | Massive parallel training / full-context MoE |

* **Spot Instances:** Automatically saves `/kaggle/working` checkpoints every 5 minutes and resumes upon preemption.
* **On-Demand (`--on-demand`):** Guaranteed execution with no preemption restarts (one active on-demand box per team).
