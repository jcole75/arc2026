#!/usr/bin/env python3
"""Freeze the same Arcgentica pilot with measured-sufficient generation caps."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "arcgentica_qwen38_nvfp4_public6_c6_a2_20260914_v5"
DEST = Path("/media/jcole75/8T/arc2026-runs") / f"{RUN_ID}_prepared" / "bundle"
SOURCE_PANEL = Path("/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_clean_control_repeat_20260914_v1_prepared/bundle/challenges.json")
ARCGENTICA = Path("/tmp/arcgentica-audit-20260914-7640")
SERVER = Path("/tmp/agentica-server-audit-20260914-24077")
ARCGENTICA_COMMIT = "bbba64d047e7e043619e50e336dd75c60f234d00"
SERVER_COMMIT = "8db268f44ef8d09bd706b49e72e329348bb4b8b3"
SALT = "arcgentica-qwen38-feasibility-v1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def commit(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def copy_tree(source: Path, target: Path, ignored: tuple[str, ...]) -> None:
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(*ignored))


def main() -> None:
    if DEST.exists():
        if (DEST / "PLAN.json").exists() or (DEST / "SHA256SUMS").exists():
            raise FileExistsError(f"immutable preparation already exists: {DEST}")
        shutil.rmtree(DEST)
    if commit(ARCGENTICA) != ARCGENTICA_COMMIT or commit(SERVER) != SERVER_COMMIT:
        raise ValueError("upstream commit changed")
    DEST.mkdir(parents=True)
    copy_tree(
        ARCGENTICA,
        DEST / "arcgentica",
        (".git", ".venv", "output", "__pycache__"),
    )
    copy_tree(
        SERVER,
        DEST / "agentica-server",
        (".git", ".venv", "test", "__pycache__", "uv.lock"),
    )

    agent_path = DEST / "arcgentica" / "arc_agent" / "agent.py"
    agent = agent_path.read_text()
    agent = agent.replace(
        "from agentica.common import ReasoningEffort",
        "from agentica.common import MaxTokens, ReasoningEffort",
    )
    agent = agent.replace(
        "            reasoning_effort=self.reasoning_effort,\n            cache_ttl=\"1h\",",
        "            reasoning_effort=self.reasoning_effort,\n"
        "            max_tokens=MaxTokens(\n"
        "                per_invocation=int(os.environ[\"ARCGENTICA_MAX_AGENT_TOKENS\"]),\n"
        "                per_round=int(os.environ[\"ARCGENTICA_MAX_ROUND_TOKENS\"]),\n"
        "                rounds=int(os.environ[\"ARCGENTICA_MAX_AGENT_ROUNDS\"]),\n"
        "            ),\n"
        "            cache_ttl=None,",
    )
    if "ARCGENTICA_MAX_AGENT_TOKENS" not in agent:
        raise ValueError("failed to install bounded agent policy")
    agent_path.write_text(agent)

    endpoint_path = DEST / "agentica-server" / "src" / "inference" / "endpoint.py"
    endpoint = endpoint_path.read_text()
    old = "model = inference_config.model\n        if self._is_direct and '/' in model:"
    new = (
        "model = inference_config.model\n"
        "        if self.model.provider == 'local' and '/' in model:\n"
        "            model = model.split('/', 1)[1]\n"
        "        elif self._is_direct and '/' in model:"
    )
    endpoint, count = endpoint.replace(old, new), endpoint.count(old)
    if count != 4:
        raise ValueError(f"expected four local model transport patches, saw {count}")
    endpoint_path.write_text(endpoint)

    challenges = json.loads(SOURCE_PANEL.read_text())
    ids = sorted(challenges, key=lambda task_id: hashlib.sha256(f"{SALT}:{task_id}".encode()).hexdigest())[:6]
    subset = {task_id: challenges[task_id] for task_id in ids}
    (DEST / "challenges.json").write_text(json.dumps(subset, separators=(",", ":")) + "\n")
    shutil.copy2(ROOT / "scripts" / "run_arcgentica_qwen38_pilot.py", DEST / "run_pilot.py")

    dockerfile = """FROM python:3.12.11-slim@sha256:e66b9bf7c7d6fee0ef658764cc76a3d60450a3096318b1e92daced4c1276120f\nENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1\nRUN pip install --no-cache-dir symbolica-agentica==0.4.0 datasets==4.4.1 asynciolimiter==1.2.0 litellm==1.78.2 numpy scipy sympy scikit-image python-dotenv openai==2.16.0 litestar==2.24.0 uvicorn==0.35.0 anthropic==1.5.0 omegaconf==2.3.1 ansi2html==1.9.5 psutil==7.2.2 prometheus-client==0.26.0 typeguard==4.6.0 h2==4.4.1 xxhash==3.6.0\nCOPY arcgentica /opt/arcgentica\nCOPY agentica-server /opt/agentica-server\nCOPY run_pilot.py /opt/run_pilot.py\nENV PYTHONPATH=/opt/agentica-server/src:/opt/arcgentica\nWORKDIR /opt/arcgentica\n"""
    (DEST / "Dockerfile").write_text(dockerfile)

    remote_runner = r'''#!/bin/bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
out="$root/output"
model_container=arcgentica-qwen38-model-v5
agent_container=arcgentica-qwen38-agent-v5
network=arcgentica-qwen38-v5
agent_image=arcgentica-qwen38:v5
model_image=sha256:2c211a1273b48e8929f893b267aeb1509e6b84654cdbde1bad56d79e3964224d
model_path=/lambda/nfs/east-3/arc2026-drm/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
archive=/lambda/nfs/east-3/arc2026-drm/runs/arcgentica_qwen38_nvfp4_public6_c6_a2_20260914_v5
mkdir -p "$out" "$archive"
chmod 0777 "$out"
cd "$root"
sha256sum -c --quiet SHA256SUMS
started=$(date +%s)
completed=false
python3 - "$out/status.json" "$started" <<'PY'
import json,os,sys
path=sys.argv[1]; tmp=path+'.tmp'
json.dump({'status':'building','charged_started_unix':int(sys.argv[2])},open(tmp,'w'))
os.replace(tmp,path)
PY
cleanup() {
  rc=$?
  set +e
  sudo -n docker logs "$model_container" >"$out/model.log" 2>&1 || true
  sudo -n docker rm -f "$agent_container" "$model_container" >/dev/null 2>&1 || true
  sudo -n docker network rm "$network" >/dev/null 2>&1 || true
  released=$(date +%s)
  python3 - "$out/status.json" "$started" "$released" "$rc" "$completed" <<'PY'
import json,os,sys
path=sys.argv[1]; tmp=path+'.tmp'; completed=sys.argv[5]=='true'; rc=int(sys.argv[4])
json.dump({'status':'complete' if completed and rc==0 else 'infrastructure_failure',
           'charged_started_unix':int(sys.argv[2]),'resource_release_unix':int(sys.argv[3]),
           'charged_seconds':int(sys.argv[3])-int(sys.argv[2]),'exit_code':rc},open(tmp,'w'),indent=2)
os.replace(tmp,path)
PY
  cp -a "$out/." "$archive/" || true
  python3 - "$archive/terminal.json" "$started" "$released" "$rc" "$completed" <<'PY'
import json,os,sys
path=sys.argv[1]; tmp=path+'.tmp'; completed=sys.argv[5]=='true'; rc=int(sys.argv[4])
json.dump({'status':'complete' if completed and rc==0 else 'infrastructure_failure',
           'charged_started_unix':int(sys.argv[2]),'resource_release_unix':int(sys.argv[3]),
           'charged_seconds':int(sys.argv[3])-int(sys.argv[2]),'exit_code':rc},open(tmp,'w'),indent=2)
os.replace(tmp,path)
PY
  touch "$archive/TERMINAL"
  exit "$rc"
}
trap cleanup EXIT
sudo -n docker build --pull=false -t "$agent_image" "$root"
sudo -n docker network create --internal "$network" >/dev/null
sudo -n docker run -d --gpus all --name "$model_container" --network "$network" \
  --ipc=host --cap-drop=ALL --security-opt=no-new-privileges \
  -v "$model_path:/models/Qwen3.8-27B-NVFP4:ro" "$model_image" \
  --model /models/Qwen3.8-27B-NVFP4 --host 0.0.0.0 --port 8042 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --max-model-len 65536 --quantization compressed-tensors --served-model-name qwen38-nvfp4 \
  --kv-cache-memory-bytes 55834574848 --enable-prefix-caching --language-model-only \
  --max-num-batched-tokens 32768 --max-num-seqs 12 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' >/dev/null
for i in $(seq 1 180); do
  if sudo -n docker run --rm --network "$network" "$agent_image" python -c \
    "import urllib.request; urllib.request.urlopen('http://$model_container:8042/health',timeout=2)" >/dev/null 2>&1; then
    break
  fi
  sleep 2
done
sudo -n docker run --rm --network "$network" "$agent_image" python -c \
  "import urllib.request; urllib.request.urlopen('http://$model_container:8042/health',timeout=2)"
sudo -n docker run --rm --name "$agent_container" --network "$network" \
  --user 65534:65534 --read-only --tmpfs /tmp:rw,noexec,nosuid,size=8g \
  --cap-drop=ALL --security-opt=no-new-privileges --pids-limit=4096 --memory=64g --cpus=32 \
  -v "$root/challenges.json:/input/challenges.json:ro" -v "$out:/output:rw" \
  -e S_M_BASE_URL=http://127.0.0.1:2345 \
  -e ARCGENTICA_MAX_AGENT_TOKENS=65536 -e ARCGENTICA_MAX_ROUND_TOKENS=32768 \
  -e ARCGENTICA_MAX_AGENT_ROUNDS=8 "$agent_image" sh -lc \
  "python -m application.main --inference-endpoint http://$model_container:8042/v1/chat/completions --inference-token dummy --sandbox-mode no_sandbox --max-concurrent-invocations 12 --disable-otel --no-tui --no-version-check > /output/server.log 2>&1 & server=\$!; for i in \$(seq 1 60); do python -c \"import urllib.request; urllib.request.urlopen('http://127.0.0.1:2345/schema',timeout=1)\" >/dev/null 2>&1 && break; sleep 1; done; python -c \"import urllib.request; urllib.request.urlopen('http://127.0.0.1:2345/schema',timeout=2)\"; python /opt/run_pilot.py --challenges /input/challenges.json --output /output --concurrency 6 --max-num-agents 2 > /output/runner.log 2>&1; rc=\$?; kill \$server 2>/dev/null || true; exit \$rc"
completed=true
'''
    (DEST / "run_remote.sh").write_text(remote_runner)
    (DEST / "run_remote.sh").chmod(0o755)

    plan = {
        "schema": "arcgentica-qwen38-pilot-v5",
        "run_id": RUN_ID,
        "status": "prepared_not_dispatched_or_scored",
        "purpose": "Repeat the identical Arcgentica six-task pilot after all six v4 roots hit the 16,384-token per-round hard error.",
        "predecessor": "arcgentica_qwen38_nvfp4_public6_c6_a2_20260914_v4",
        "task_ids": ids,
        "task_count": len(ids),
        "task_selection": f"lowest SHA256({SALT}:task_id) from the frozen exposed public30 development panel",
        "query_labels_deployed": False,
        "model": "Qwen3.8-27B NVFP4",
        "model_id": "local/qwen38-nvfp4",
        "concurrency": 6,
        "attempts_per_task": 1,
        "max_agents_per_task": 2,
        "max_agent_tokens": 65536,
        "max_round_tokens": 32768,
        "max_agent_rounds": 8,
        "external_budget_seconds": 3600,
        "upstream": {
            "arcgentica_url": "https://github.com/symbolica-ai/arcgentica",
            "arcgentica_commit": ARCGENTICA_COMMIT,
            "agentica_server_url": "https://github.com/symbolica-ai/agentica-server",
            "agentica_server_commit": SERVER_COMMIT,
        },
        "changes_from_upstream": [
            "label-free runner accepts a frozen challenge JSON and never loads query solutions",
            "one attempt, at most two total agents, 65,536 tokens per agent, 32,768 per round, eight rounds",
            "local provider prefix is stripped only when forwarding the vLLM model name",
            "the upstream Arcgentica initial and sub-agent prompts are unchanged",
            "no_sandbox executes inside a restricted disposable container with no label or host mounts",
            "pin xxhash 3.6.0 because symbolica-agentica 0.4.0 is incompatible with xxhash 4.0 string hashing",
            "write terminal lifecycle state atomically after container and network release, including failures",
            "increase only generation allowances from v4: per invocation 32,768 to 65,536 and per round 16,384 to 32,768 after 6/6 v4 roots hit the smaller round cap",
        ],
        "panel_sha256": sha(DEST / "challenges.json"),
    }
    (DEST / "PLAN.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    files = sorted(path for path in DEST.rglob("*") if path.is_file())
    sums = "".join(f"{sha(path)}  {path.relative_to(DEST)}\n" for path in files)
    (DEST / "SHA256SUMS").write_text(sums)
    receipt = ROOT / "docs" / "experiments" / "arcgentica_qwen38_pilot_v5_preparation_20260914.json"
    receipt.write_text(json.dumps(plan | {"bundle": str(DEST), "manifest_sha256": sha(DEST / "SHA256SUMS")}, indent=2, sort_keys=True) + "\n")
    print(receipt)
    print(json.dumps(plan, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
