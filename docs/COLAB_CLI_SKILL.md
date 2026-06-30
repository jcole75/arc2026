# Colab CLI Skill

Operate Google Colab environments via the `colab` CLI: provision GPU/TPU sessions, run Python or shell on the VM, sync files, and capture work as notebooks.

## When To Use

- Creating or managing TPU/GPU sessions.
- Running Python or shell on a remote Colab VM.
- Syncing files between local and remote.
- Automating environment setup.
- Exporting session history as a Jupyter notebook.

## Workflow

### Provision

- `colab new -s <name>` creates a CPU session.
- Add `--gpu A100`, `--gpu L4`, `--gpu H100`, or another supported accelerator.
- After provisioning, run `colab status` to confirm the VM is responsive.

### Execute

- Prefer `colab exec -s <name> -f <script.py>` for automation. The kernel starts in `/content`.
- For shell snippets, pipe commands into `colab console -s <name>`.
- Avoid interactive `colab repl` or `colab console` from agents because they expect a TTY.
- Use a large `--timeout` for long training/eval jobs.

### Sync

- `colab upload -s <name> local_path remote_path` uploads one file.
- `colab download -s <name> remote_path local_path` downloads one file.
- Package directories as tarballs before upload/download.

### Inspect

- `colab sessions` lists known sessions.
- `colab log -s <name> -n 20` shows recent actions.
- `colab log -s <name> -o summary.ipynb` saves a notebook artifact.

## Safety

- Always stop sessions with `colab stop -s <name>` when finished.
- Do not edit `~/.config/colab-cli/sessions.json` by hand.
- If auth fails, verify local OAuth/gcloud credentials before retrying.
