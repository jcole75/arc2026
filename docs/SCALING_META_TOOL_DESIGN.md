# Scaling Meta-Tool Design

## 1. Background & Motivation
ARC scaling runs now require a repeatable workflow: launch SkyPilot jobs, monitor five-phase pipelines, harvest metrics/checkpoints from NFS, and fold new results into the scaling report and summaries. These steps are currently manual (hand-written `sky` commands, ad-hoc `scp`, and manual edits to documentation). A meta-tool will streamline the process, reduce human error, and keep telemetry/reporting consistent as the cadence of scaling experiments increases.

The tool must execute in environments where the Codex CLI is available. Whether surfaced as a browser UI or an interactive CLI, all orchestration steps ultimately dispatch through Codex (so we can reuse existing automation and guardrails).

## 2. Development Goals
1. **One-command launches**: fire off a test or production scaling run (SkyPilot YAML + env overrides) without manually retyping long `sky jobs launch` strings.
2. **Progress insight**: surface queue status, job logs, per-phase health, and expected completion times in one place.
3. **Automated harvesting**: pull scaling metrics, TTFT CSVs, checkpoints, and stdout logs back to the workstation; archive them with a consistent naming scheme.
4. **Reporting pipeline**: ingest harvested artefacts, update the scaling run plan / summary doc, and generate deltas ready for inclusion in written reports/notebooks.
5. **Codex-first automation**: every action should be expressible as a Codex CLI call (shell commands or repo scripts) so users can run the meta-tool from any shell with Codex installed.
6. **Extensibility**: modular design supports new model configs, additional datasets (e.g., OOD panels), and future metrics without rewriting the control surface.

## 3. Constraints & Assumptions
- SkyPilot remains the orchestrator for remote compute; we do not replace it.
- Shared NFS mounts remain the source of truth, but scaling metrics are staged into `~/sky_logs/...` so managed jobs can be harvested without direct SSH.
- Codex CLI can execute shell commands locally and on remote nodes when provided an SSH target.
- We target CLI first; a web UI is optional once the backend command layer exists.

## 4. Solution Options
| Option | Pros | Cons |
| --- | --- | --- |
| **A. Web dashboard (Flask/FastAPI + lightweight frontend)** | Visual status board; easier multi-run visibility; potential for rich plots | Requires long-lived service, ingress/auth story; more work to keep Codex-in-the-loop; harder to run from restricted environments |
| **B. Interactive CLI (text UI on top of Codex commands)** | Runs anywhere Codex does; simple dependency chain; easy to script; natural fit for SSH/tmux workflows | Less visual; multiple concurrent runs require tabular summaries | 

Given the emphasis on Codex-first automation, existing terminal workflows, and the need to run from jump hosts without additional infrastructure, **Option B (Interactive CLI)** is the recommended first implementation. A web layer can later wrap the same command engine if richer visualization is needed.

## 5. Proposed Architecture (CLI)
```
+-------------------------+
| codex-scaling-manager   |
+-------------------------+
| Command Router          |
|  └─ Parses user intents |
| SkyPilot Driver         |
|  └─ Launch/queue/tasks  |
| Artefact Harvester      |
|  └─ Pull logs & metrics |
| Report Integrator       |
|  └─ Update docs/notebooks |
| State Cache             |
|  └─ Local YAML/JSON     |
+-------------------------+
```

### 5.1 Command Router
- Handles interactive prompts or scripted subcommands (`launch`, `status`, `harvest`, `report`, `history`).
- Validates model configs, phases, and environment presets before dispatch.

### 5.2 SkyPilot Driver
- Wraps `sky jobs launch`, `sky jobs queue`, `sky jobs logs`, `sky jobs cancel`.
- Provides templates for common runs (test vs. full). Reads definitions from YAML directory (`skypilot/*.yaml`).
- Supports dry-run mode to emit the command without executing.

### 5.3 Artefact Harvester
- Reuses `sky jobs logs <JOB_ID> --sync-down --no-follow` to sync the staged `~/sky_logs/<task>/scaling/` directory written by the run.
- Copies the synced files into `artifacts/scaling_runs/<run_id>/`, including `run_logs/`, `session_logs/`, and `training_logs/` when present.
- Decompresses and indexes key files (`scaling_metrics.csv`, `ttft_task_metrics.csv`, `summaries.jsonl`).

### 5.4 Report Integrator
- Consumes harvested metrics and produces:
  - Updated `docs/SCALING_RUN_PLAN.md` status snapshot (auto-insert latest run, timestamp).
  - Optional Markdown/Notebook appendices (e.g., `reports/scaling_runs/<run_id>.md`).
  - Summary tables (top-level stats, deltas vs. prior run) ready for inclusion in papers.
- Tracks provenance (git commit, run ID, timestamps).

### 5.5 State Cache
- Maintains `~/.config/arc-scaling/runs.yml` with mappings `run_label -> job_id, task_id, local_path`.
- Allows resuming harvest/report steps after laptop reconnects.

### 5.6 Codex Bridge
- Menu option 6 and the forthcoming prompt channel call `codex --dangerously-bypass-approvals-and-sandbox <PROMPT>`, matching the CLI documented in `codex --help`.
- The interactive loop treats Codex responses as advisory output; any follow-up shell commands still route through the scaling manager subcommands.
- Users can override Codex flags via future configuration, but the default keeps automation parity with existing Codex CLI usage.

## 6. Interaction Model
- **Menu Mode**: `arc-scale menu` (or `make scaling-menu`) launches a numbered dashboard (launch preset, status, history, harvest, report, send a Codex prompt, quit). Each selection proxies to the underlying subcommands, and free-form entries such as `launch test --label run_smoke` are also accepted. Menu prompts that target Codex call `codex --dangerously-bypass-approvals-and-sandbox` so the same automation pipeline used by the CLI is available interactively.
  - Menu selection echoes the underlying `sky`/`arc-scale` output so you see job submissions, queue snapshots, and harvested paths immediately.
  - Providing a label automatically names the SkyPilot job (spaces replaced by dashes) so queue listings line up with your local metadata.
- **CLI Mode**: `python -m tools.scaling_manager` (or packaged console script `arc-scale`). Example session:
  ```
  arc-scale> launch test
   - Using config: skypilot/arc_t5gemma_pretrain_test.yaml
   - Job submitted: 214 (task: arc-t5gemma-pretrain-test)

  arc-scale> wait 214
   - Monitoring logs (Ctrl+C to detach)...

  arc-scale> harvest run_20250924_t5g2b_test
   - Synced SkyPilot logs and copied scaling metrics to artifacts/scaling_runs/run_20250924_t5g2b_test/

  arc-scale> report run_20250924_t5g2b_test --update-plan --note "smoke test"
   - Updated docs/SCALING_RUN_PLAN.md
   - Generated reports/scaling_runs/run_20250924_t5g2b_test.md
  ```
- **Non-interactive**: `arc-scale launch test --wait --harvest --report` for scripted operation/CI.

## 7. Key Workstreams
1. **Command-line skeleton**: Typer/Click-based CLI, config discovery, logging, and the new menu-driven interactive loop.
2. **SkyPilot wrappers**: `subprocess` helpers with structured error handling and timeouts.
3. **Harvest module**: Trigger `sky jobs logs --sync-down`, copy staged `~/sky_logs/<task>/scaling` locally, and handle optional checkpoint packaging.
4. **Report module**: Parsers for scaling CSV/JSONL, Markdown writers, plan doc updater (idempotent).
5. **State management**: YAML/JSON persistence, concurrency guards, cache pruning.
6. **Optional web shell**: Later, embed CLI within a simple TUI (Textual) or expose via a small Flask UI calling the same command router.

## 8. Incremental Roadmap
1. **MVP (Weeks 1-2)**
   - CLI with `launch`, `status`, `harvest` commands.
   - Config-driven run templates.
   - Local state tracking (job ID ↔ label ↔ task ID).
2. **Phase 2 (Weeks 3-4)**
   - `report` command updating plan + generating per-run summary Markdown.
   - Basic regression plots (tokens vs. loss) using matplotlib saved to `reports/plots/`.
3. **Phase 3 (Weeks 5+)**
   - Optional Textual-based TUI or thin web wrapper.
   - Integration with Google Sheets/Notion (if external reporting is desired).
   - Hook to auto-open dashboards or push Slack notifications.

## 9. Testing Strategy
- Unit tests for command parsing, SkyPilot command generation (dry-run).
- Integration test using `TEST_MODE=true` config to ensure harvest/report paths populate expected artefacts.
- Golden-file tests for doc updates to prevent formatting drift.

## 10. Risks & Mitigations
- **SkyPilot API variance**: use wrapper functions and unit tests; expose `--raw` flag to run original commands.
- **Long-running harvests**: add retries, resume support, and checksum validation for downloads.
- **Doc merge conflicts**: isolate auto-generated sections (delimited markers) to minimise diffs.
- **Credentials**: rely on existing env variables; expose warnings if tokens missing.

## 11. Open Questions
- Should the CLI auto-trigger OOD panel downloads if missing locally?
- Preferred output format for aggregated reports (Markdown vs. HTML vs. Notebook)?
- Is long-term storage (e.g., pushing to an S3 bucket) required beyond local archives?

---
A CLI-first meta-tool aligns with current workflows, keeps the dependency footprint light, and can be extended as the research programme scales up. Future work can layer richer UIs on top of the same command router once the automation backbone is proven.

## 12. Current Status
- 2025-09-24: Initial CLI skeleton landed (`tools/scaling_manager/cli.py`). Commands available: `launch`, `status`, `history`, `tag`, `harvest`, `report`. Uses local JSON cache at `~/.config/arc-scaling/runs.json` to track jobs and generates Markdown summaries under `reports/scaling_runs/`.
- 2025-09-24: Harvests now rely on `sky jobs logs --sync-down`; the run automatically stages `~/sky_logs/<task>/scaling/`. `arc-scale harvest` copies from the synced bundle and no longer shells into the cluster.
- Next iteration: richer per-phase deltas/plots surfaced in the generated Markdown and menu shortcuts for checkpoint packaging.
## 13. Smoke Tests
- Run `python -m tools.scaling_manager report sample_run --path fixtures/sample_run` against a fixture directory to confirm CSV parsing.
- Use `arc-scale report sample_run --update-plan --plan-path docs/SCALING_RUN_PLAN.md --note \"fixture validation\"` to exercise the plan-update logic (revert the doc afterwards).
- `arc-scale launch test --dry-run` validates SkyPilot command generation without submitting jobs.
- `arc-scale harvest <JOB_ID> --dry-run` shows the sync + copy steps without touching files.
- Unit test: `pytest tools/scaling_manager/tests/test_cli_report.py` (uses fixture data to check report + plan update).
