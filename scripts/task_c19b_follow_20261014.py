#!/usr/bin/env python3
"""Preserve the dedicated C19b contract's progress and allowlisted receipts."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from zoneinfo import ZoneInfo


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    args=parser.parse_args()
    root=args.root
    state=root/"state"
    transport=Path(__file__).with_name("task_c19_ssh_20261014.py")
    prefix=[sys.executable,str(transport)]
    shared=["--direct","--state-dir",str(state)]
    last_export=0
    previous_phase=None
    while not (state/"finished.json").exists() and not (state/"attempt1/destroyed.json").exists():
        begin=time.time()
        try:
            r=subprocess.run(prefix+["run",*shared,"python3 /root/task_c10/task_c19b_remote_20261014.py status"],
                             capture_output=True,text=True,timeout=45)
            if r.returncode:
                raise RuntimeError(f"status SSH exit {r.returncode}: {r.stderr[-200:]}")
            status=json.loads(r.stdout)
            with (root/"evidence/progress.jsonl").open("a") as out:
                out.write(json.dumps(status)+"\n")
            runs=status["runs"]
            phase=json.dumps({key:sorted(value.keys()) for key,value in runs.items()},sort_keys=True)
            summary={"ct":datetime.fromtimestamp(status["unix"],ZoneInfo("America/Chicago")).isoformat(),
                "complete_GB":round(status["complete_bytes"]/1e9,3),
                "partial_GB":round(status["partial_bytes"]/1e9,3),"verified":status["verified"],
                "gpu":status["gpu_csv"].strip().replace("\n","; "),
                "runs":{key:{name:value for name,value in run.items() if name!="server_tail"} for key,run in runs.items()}}
            if phase!=previous_phase:
                summary["server_tails"]={key:run.get("server_tail","") for key,run in runs.items()}
            budget=state/"attempt1/budget_status.json"
            if budget.exists():
                value=json.loads(budget.read_text())
                summary.update(credit=value["account_credit"],debit=value["observed_debit"],guard_reason=value["reason"])
            print(json.dumps(summary),flush=True)
            if phase!=previous_phase or time.time()-last_export>=300:
                subprocess.run(prefix+["run",*shared,"python3 /root/task_c10/task_c19b_remote_20261014.py archive"],
                               capture_output=True,text=True,timeout=180,check=True)
                temporary=root/"evidence/current_remote_artifacts.tmp.tgz"
                subprocess.run(prefix+["pull",*shared,"/root/task_c10/artifacts.tgz",str(temporary)],
                               capture_output=True,text=True,timeout=180,check=True)
                with tarfile.open(temporary) as archive:
                    for member in archive.getmembers():
                        path=Path(member.name)
                        if (not member.isfile() or path.is_absolute() or '..' in path.parts
                                or 'model' in path.parts or 'cache' in path.parts
                                or path.suffix in ('.safetensors','.pt','.ckpt','.gguf')):
                            raise RuntimeError('receipt archive contains a non-allowlisted member')
                    archive.extractall(root/"evidence/remote",filter="data")
                temporary.replace(root/"evidence/current_remote_artifacts.tgz")
                last_export=time.time()
            previous_phase=phase
        except Exception as error:
            print(json.dumps(dict(ct=datetime.now(ZoneInfo("America/Chicago")).isoformat(),
                                  follow_error=type(error).__name__,detail=str(error)[:250])),flush=True)
        time.sleep(max(1,45-(time.time()-begin)))
    print(json.dumps(dict(follow_status="contract_destroyed_or_task_closed")),flush=True)


if __name__=="__main__":
    main()
