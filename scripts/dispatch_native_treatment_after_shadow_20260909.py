#!/usr/bin/env python3
"""Dispatch the frozen native-treatment run after the shadow screen closes.

The default is read-only validation.  ``--run`` waits for the exact successful
shadow completion, revalidates the local and remote frozen bundle, then uses a
remote lock and one unique receipt before starting the unchanged runner.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Mapping


ARCHIVE_ROOT = Path("/media/jcole75/8T")
RECEIPT_NAME = "NATIVE_TREATMENT_AFTER_SHADOW_DISPATCH.json"


class DispatchError(ValueError):
    pass


def sha256_file(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise DispatchError(f"regular file required: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path, label: str) -> Any:
    if path.is_symlink() or not path.is_file():
        raise DispatchError(f"{label} must be a regular file: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DispatchError(f"invalid {label}: {path}") from exc


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(dict(value), handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def publish_no_clobber(path: Path, value: Mapping[str, Any]) -> None:
    """Publish an immutable local intent/receipt without replacing it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(dict(value), indent=2, sort_keys=True) + "\n").encode()
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise DispatchError(f"refusing to overwrite immutable file: {path}") from exc
    finally:
        temporary.unlink(missing_ok=True)


def shadow_state(root: Path, *, run_id: str, plan_sha256: str) -> str:
    """Return waiting, ready, or error without inferring success from a poll."""
    if (root / "FAILED").exists() or (root / "FAILED.json").exists():
        return "error"
    if not (root / "TERMINAL").is_file() or not (root / "COMPLETED").is_file():
        return "waiting"
    plan = root / "PLAN.json"
    try:
        if sha256_file(plan) != plan_sha256:
            return "error"
        result = read_json(root / "RESULT.json", "shadow result")
    except DispatchError:
        return "error"
    if not isinstance(result, Mapping) or result.get("status") != "complete":
        return "error"
    if result.get("run_id") != run_id:
        return "error"
    return "ready"


def _required(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise DispatchError(f"{label} is required")
    return value


def load_config(path: Path) -> dict[str, Any]:
    cfg = read_json(path, "dispatch config")
    if not isinstance(cfg, Mapping):
        raise DispatchError("dispatch config must be an object")
    shadow = cfg.get("shadow") if isinstance(cfg.get("shadow"), Mapping) else cfg
    target = cfg.get("target") if isinstance(cfg.get("target"), Mapping) else cfg
    def pick(section: Mapping[str, Any], *names: str) -> Any:
        for name in names:
            if name in section:
                return section[name]
        return None
    result = {
        "shadow_root": Path(_required(pick(shadow, "root", "shadow_root"), "shadow_root")),
        "shadow_run_id": _required(pick(shadow, "run_id", "shadow_run_id"), "shadow_run_id"),
        "shadow_plan_sha256": _required(pick(shadow, "plan_sha256", "plan_sha"), "shadow_plan_sha"),
        "run_id": _required(pick(target, "run_id", "target_run_id"), "target run_id"),
        "local_bundle": Path(_required(pick(target, "local_bundle"), "local_bundle")),
        "remote_bundle": _required(pick(target, "remote_bundle"), "remote_bundle"),
        "remote_output": _required(pick(target, "remote_output"), "remote_output"),
        "plan_sha256": _required(pick(target, "plan_sha256", "plan_sha"), "target plan_sha"),
        "manifest_sha256": _required(pick(target, "manifest_sha256", "manifest_sha"), "target manifest_sha"),
        "ssh_host": _required(pick(cfg, "ssh_host"), "ssh_host"),
        "ssh_key": Path(_required(pick(cfg, "ssh_key"), "ssh_key")),
        "output_root": Path(_required(pick(cfg, "output_root"), "output_root")),
        "remote_python": pick(target, "remote_python") or cfg.get("remote_python") or "/lambda/nfs/east-3/arc2026-drm/venv/bin/python",
    }
    for key in ("shadow_root", "local_bundle", "output_root"):
        if not result[key].expanduser().resolve().is_relative_to(ARCHIVE_ROOT.resolve()):
            raise DispatchError(f"{key} must be under {ARCHIVE_ROOT}")
    if any(c.isspace() or c == "\x00" for c in result["ssh_host"]):
        raise DispatchError("ssh_host contains whitespace or NUL")
    return result


def validate_local(cfg: Mapping[str, Any]) -> None:
    bundle = Path(cfg["local_bundle"]).expanduser().resolve()
    plan_path, manifest_path = bundle / "PLAN.json", bundle / "SHA256SUMS"
    if sha256_file(plan_path) != cfg["plan_sha256"]:
        raise DispatchError("local target PLAN hash mismatch")
    if sha256_file(manifest_path) != cfg["manifest_sha256"]:
        raise DispatchError("local target SHA256SUMS hash mismatch")
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=bundle, check=True,
                   capture_output=True, text=True)
    plan = read_json(plan_path, "local target PLAN")
    if not isinstance(plan, Mapping) or plan.get("run_id") != cfg["run_id"]:
        raise DispatchError("local target PLAN run_id mismatch")
    for plan_key, config_key in (("remote_bundle", "remote_bundle"),
                                 ("remote_output", "remote_output"),
                                 ("python", "remote_python")):
        if plan.get(plan_key) != cfg[config_key]:
            raise DispatchError(f"local target PLAN {plan_key} mismatch")
    key = Path(cfg["ssh_key"])
    if key.is_symlink() or not key.is_file():
        raise DispatchError(f"SSH key must be a regular file: {key}")


def remote_script(cfg: Mapping[str, Any], *, dispatch: bool) -> str:
    payload = json.dumps({
        "run_id": cfg["run_id"], "bundle": cfg["remote_bundle"],
        "output": cfg["remote_output"], "plan_sha256": cfg["plan_sha256"],
        "manifest_sha256": cfg["manifest_sha256"], "python": cfg["remote_python"],
        "receipt": RECEIPT_NAME, "dispatch": dispatch,
    }, sort_keys=True)
    return r'''import fcntl,hashlib,json,os,pathlib,subprocess,time
p=json.loads(%s); b=pathlib.Path(p["bundle"]); out=pathlib.Path(p["output"])
def sha(x):
 h=hashlib.sha256(); h.update(pathlib.Path(x).read_bytes()); return h.hexdigest()
def fail(msg): print(json.dumps({"state":"error","error":msg})); raise SystemExit(2)
if sha(b/"PLAN.json") != p["plan_sha256"]: fail("remote target PLAN hash mismatch")
if sha(b/"SHA256SUMS") != p["manifest_sha256"]: fail("remote target SHA256SUMS hash mismatch")
try: subprocess.run(["sha256sum","-c","--quiet","SHA256SUMS"],cwd=b,check=True,capture_output=True)
except Exception: fail("remote target source manifest verification failed")
try: plan=json.loads((b/"PLAN.json").read_text())
except Exception: fail("remote target PLAN is invalid")
if plan.get("run_id") != p["run_id"]: fail("remote target PLAN run_id mismatch")
if plan.get("remote_bundle") != p["bundle"]: fail("remote target PLAN remote_bundle mismatch")
if plan.get("remote_output") != p["output"]: fail("remote target PLAN remote_output mismatch")
if plan.get("python") != p["python"]: fail("remote target PLAN python mismatch")
receipt=out/p["receipt"]
out.mkdir(parents=True,exist_ok=True)
lock_path=out/"native_treatment_after_shadow.dispatch.lock"
with lock_path.open("a") as lock:
 try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError: fail("native-treatment dispatch lock is held")
 if receipt.exists():
  try: old=json.loads(receipt.read_text())
  except Exception: fail("existing native-treatment receipt is invalid")
  if old.get("run_id") != p["run_id"] or old.get("plan_sha256") != p["plan_sha256"] or old.get("manifest_sha256") != p["manifest_sha256"]: fail("existing receipt binding mismatch")
  print(json.dumps({"state":"duplicate","receipt":old})); raise SystemExit(0)
 markers=("STARTED","STARTED.json","GLOBAL_STARTED_UNIX","SERVER_READY","SERVER_READY.json","text/STARTED","text/STARTED.json")
 if any((out/x).exists() for x in markers): fail("target output has a STARTED marker")
 runner_lock=out/"runner.lock"
 if runner_lock.exists():
  with runner_lock.open("a+") as held:
   try: fcntl.flock(held,fcntl.LOCK_EX|fcntl.LOCK_NB); fcntl.flock(held,fcntl.LOCK_UN)
   except BlockingIOError: fail("target runner.lock is held")
 for entry in pathlib.Path("/proc").iterdir():
  if not entry.name.isdigit(): continue
  try: argv=[x.decode() for x in (entry/"cmdline").read_bytes().split(bytes([0])) if x]
  except Exception: continue
  if "run_rlm_vision_pair.py" in " ".join(argv) and p["bundle"] in " ".join(argv): fail("target runner already live")
 argv=[p["python"],"-u",str(b/"scripts/run_rlm_vision_pair.py"),"--bundle",str(b)]
 if not p["dispatch"]: print(json.dumps({"state":"ready","argv":argv})); raise SystemExit(0)
 with (out/"runner.log").open("ab") as log: child=subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 value={"state":"dispatched","pid":child.pid,"argv":argv,"run_id":p["run_id"],"plan_sha256":p["plan_sha256"],"manifest_sha256":p["manifest_sha256"],"dispatched_unix":time.time()}
 fd=os.open(receipt,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
 with os.fdopen(fd,"w") as handle: json.dump(value,handle,sort_keys=True); handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
 print(json.dumps(value))
''' % repr(payload)


def run_remote(cfg: Mapping[str, Any], *, dispatch: bool) -> dict[str, Any]:
    argv=["ssh","-i",str(cfg["ssh_key"]),"-o","BatchMode=yes","-o","ConnectTimeout=10",cfg["ssh_host"],"python3","-"]
    result=subprocess.run(argv,input=remote_script(cfg,dispatch=dispatch),text=True,capture_output=True,timeout=60)
    if result.returncode:
        raise DispatchError(f"remote validation/dispatch failed: {result.stderr.strip() or result.stdout.strip()}")
    try: value=json.loads(result.stdout)
    except json.JSONDecodeError as exc: raise DispatchError("remote response is not JSON") from exc
    if value.get("state") == "error": raise DispatchError(str(value.get("error")))
    return value


def main(argv: list[str] | None = None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",required=True,type=Path)
    parser.add_argument("--run",action="store_true")
    parser.add_argument("--poll-seconds",type=float,default=30.0)
    args=parser.parse_args(argv)
    cfg: dict[str, Any] = {}
    try:
        cfg=load_config(args.config); cfg["config_sha256"] = sha256_file(args.config); validate_local(cfg)
        state=shadow_state(cfg["shadow_root"],run_id=cfg["shadow_run_id"],plan_sha256=cfg["shadow_plan_sha256"])
        public_state = {"waiting":"waiting_for_shadow","ready":"ready","error":"error"}[state]
        status={"state":public_state,"run_id":cfg["run_id"],"config_sha256":cfg["config_sha256"],"gate_pid":os.getpid(),"observed_unix":time.time(),"dispatch_started_by_gate":False}
        if not args.run:
            print(json.dumps(status,sort_keys=True)); return 0
        output_root = Path(cfg["output_root"])
        atomic_json(output_root/"STATUS.json",status)
        if args.poll_seconds <= 0: raise DispatchError("poll-seconds must be positive")
        while state == "waiting":
            time.sleep(args.poll_seconds)
            if sha256_file(args.config) != cfg["config_sha256"]:
                raise DispatchError("dispatch config changed while waiting; manual review required")
            validate_local(cfg)
            state=shadow_state(cfg["shadow_root"],run_id=cfg["shadow_run_id"],plan_sha256=cfg["shadow_plan_sha256"])
            atomic_json(output_root/"STATUS.json",{**status,"state":"waiting_for_shadow","observed_unix":time.time()})
        if state != "ready": raise DispatchError("shadow gate failed")
        status={**status,"state":"ready","observed_unix":time.time()}
        atomic_json(output_root/"STATUS.json",status)
        if sha256_file(args.config) != cfg["config_sha256"]:
            raise DispatchError("dispatch config changed before dispatch; manual review required")
        validate_local(cfg)
        state=shadow_state(cfg["shadow_root"],run_id=cfg["shadow_run_id"],plan_sha256=cfg["shadow_plan_sha256"])
        if state != "ready": raise DispatchError("shadow plan/result changed before dispatch")
        local_receipt = output_root/"REMOTE_DISPATCH_RECEIPT.json"
        local_attempt = output_root/"DISPATCH_ATTEMPT.json"
        if local_receipt.is_file():
            saved=read_json(local_receipt,"local remote dispatch receipt")
            if not isinstance(saved,Mapping) or saved.get("run_id") != cfg["run_id"] or saved.get("plan_sha256") != cfg["plan_sha256"]:
                raise DispatchError("existing local dispatch receipt binding mismatch")
            status={**status,"state":"remote_runner_dispatched","observed_unix":time.time(),"remote":saved,"dispatch_reused":True}
            atomic_json(output_root/"STATUS.json",status)
            print(json.dumps(status,sort_keys=True)); return 0
        if local_attempt.exists():
            raise DispatchError("dispatch attempt already exists; inspect remote before retry")
        publish_no_clobber(local_attempt,{"run_id":cfg["run_id"],"config_sha256":cfg["config_sha256"],"plan_sha256":cfg["plan_sha256"],"manifest_sha256":cfg["manifest_sha256"],"gate_pid":os.getpid(),"attempted_unix":time.time()})
        remote=run_remote(cfg,dispatch=True)
        status={"state":"remote_runner_dispatched","run_id":cfg["run_id"],"config_sha256":cfg["config_sha256"],"gate_pid":os.getpid(),"observed_unix":time.time(),"remote":remote,"dispatch_started_by_gate":True}
        atomic_json(Path(cfg["output_root"])/"STATUS.json",status)
        publish_no_clobber(local_receipt,remote.get("receipt",remote))
        print(json.dumps(status,sort_keys=True)); return 0
    except (DispatchError,OSError,subprocess.SubprocessError) as exc:
        try:
            if args.run:
                atomic_json(Path(cfg["output_root"])/"STATUS.json",{"state":"error","run_id":cfg.get("run_id"),"config_sha256":cfg.get("config_sha256"),"gate_pid":os.getpid(),"observed_unix":time.time(),"error":str(exc)})
        except Exception: pass
        print(f"ERROR: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
