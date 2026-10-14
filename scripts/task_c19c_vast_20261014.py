#!/usr/bin/env python3
"""C19c: $10 debit cap, $1 floor, <=9 h, two attempts; revoke task key on exit."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import time

import task_c10_vast_20261012 as api
import task_c10b_vast_20261012 as old
import task_c19b_vast_20261014 as prior
from task_c19c_key_20261014 import cleanup

PREFIX = "task-c19c-20261014-l4x4"
BUDGET = 10.0
FLOOR = 1.35
RESERVE = 0.90
MAX_HOURS = 8.90
STOCK_IMAGE = prior.STOCK_IMAGE


def configure():
    api.DISK_GB=300
    api.MAX_HOURS=MAX_HOURS
    api.CREDIT_FLOOR=FLOOR
    old.PREFIX=PREFIX
    old.CREDIT_CAP=BUDGET
    old.TRANSFER_RESERVE=RESERVE
    old.IMAGES=(STOCK_IMAGE,STOCK_IMAGE)


def usable(credit, remaining):
    return min(credit-FLOOR, remaining)-RESERVE


def destroy(token, root, reason):
    result=[]
    try:
        for path in old.attempts(root):
            result.append(old.destroy_attempt(token,path.parent,reason))
    finally:
        cleanup(root)
    return result


def rent(token, root):
    root.mkdir(parents=True,exist_ok=True)
    with (root/"creation.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        paths=old.attempts(root)
        if len(paths)>=2 or (root/"finished.json").exists():
            raise RuntimeError("creation attempts exhausted or task closed")
        heartbeat=json.loads((root/"heartbeat.json").read_text())
        if time.time()-heartbeat["unix"]>40:
            raise RuntimeError("independent budget watcher is not live")
        for path in paths:
            if not (path.parent/"destroyed.json").exists() or not (path.parent/"rental.json").exists():
                raise RuntimeError("prior creation lacks confirmed receipt and absence")
        cleanup(root)
        if api.list_instances(token):
            raise RuntimeError("an account instance already exists; do not rent")
        credit=float(api.api(token,"/v0/users/current/")["credit"])
        if not math.isfinite(credit) or credit<8:
            raise RuntimeError("live credit is below the preflight minimum")
        offers=api.api(token,"/v0/bundles/","POST",old.QUERY).get("offers") or []
        number=len(paths)+1
        directory=root/f"attempt{number}"
        api.save(directory/"offer_search.json",dict(at_utc=api.stamp(),query=old.QUERY,offers=offers))
        offer=prior.choose(offers)
        now=time.time()
        if not (root/"session.json").exists():
            api.save(root/"session.json",dict(initial_account_credit=credit,
                authorized_initial_credit=min(credit-FLOOR,BUDGET),created_unix=now,
                absolute_destroy_by_unix=now+MAX_HOURS*3600))
        session=json.loads((root/"session.json").read_text())
        remaining=min(old.initial_remaining(root),BUDGET-max(0,session["initial_account_credit"]-credit))
        allowance=usable(credit,remaining)
        if allowance<=0: raise RuntimeError("no guarded credit remains")
        deadline=min(session["absolute_destroy_by_unix"],now+allowance/api.hourly(offer)*3600)
        if "conservative_destroy_by_unix" not in session:
            session["conservative_destroy_by_unix"]=deadline
            api.save(root/"session.json",session)
        deadline=min(deadline,session["conservative_destroy_by_unix"])
        payload=old.creation_payload(number)
        intent=dict(attempt=number,created_unix=now,at_utc=api.stamp(),account_credit_before=credit,
            label=payload["label"],offer=offer,hourly_with_disk=api.hourly(offer),create_payload=payload,
            ssh_by_unix=now+600,destroy_by_unix=deadline)
        api.save(directory/"creation_intent.json",intent)
        result=api.api(token,f"/v0/asks/{offer['id']}/","PUT",payload)
        api.save(directory/"create_response.json",result)
        if not result.get("success") or not result.get("new_contract"):
            raise RuntimeError("creation outcome unconfirmed; guard will reconcile; no retry")
        receipt=dict(**intent,instance_id=int(result["new_contract"]),offer_id=offer["id"])
        api.save(directory/"rental.json",receipt)
        return receipt


def watch(token, root):
    root.mkdir(parents=True,exist_ok=True)
    errors=0
    while not (root/"finished.json").exists():
        api.save(root/"heartbeat.json",dict(unix=time.time(),at_utc=api.stamp()))
        try:
            paths=old.attempts(root)
            active=[p for p in paths if not (p.parent/"destroyed.json").exists()]
            if paths and not active:
                cleanup(root)
            if active:
                credit=float(api.api(token,"/v0/users/current/")["credit"])
                session=json.loads((root/"session.json").read_text())
                debit=session["initial_account_credit"]-credit
                conservative=old.initial_remaining(root)
                for path in active:
                    receipt=json.loads(path.read_text())
                    reason=old.gate_reason(receipt,credit,time.time(),(path.parent/"ssh_verified.json").exists())
                    if conservative<=RESERVE: reason="conservative_budget_reserve"
                    if debit>=BUDGET-0.45: reason="observed_debit_limit_with_settlement_margin"
                    if not (path.parent/"rental.json").exists() and time.time()-receipt["created_unix"]>120:
                        reason="ambiguous_creation_without_receipt"
                    status=dict(at_utc=api.stamp(),account_credit=credit,observed_debit=debit,
                        conservative_remaining=conservative,remaining_seconds=receipt["destroy_by_unix"]-time.time(),reason=reason)
                    api.save(path.parent/"budget_status.json",status)
                    with (root/"credit_samples.jsonl").open("a") as out: out.write(json.dumps(status)+"\n")
                    if reason: destroy(token,root,reason)
            errors=0
        except Exception as error:
            errors+=1
            api.log(root,dict(event="watch_error",type=type(error).__name__,detail=str(error)[:300],consecutive=errors))
            if errors>=3:
                try: destroy(token,root,"fail_closed_guard_errors")
                except Exception as failure: api.log(root,dict(event="cleanup_retry",detail=str(failure)[:300]))
        time.sleep(15)
    cleanup(root)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("rent","watch","verify-ssh","status","destroy","close"))
    parser.add_argument("--state-dir",type=Path,required=True)
    parser.add_argument("--attempt",type=int,choices=(1,2))
    args=parser.parse_args();configure()
    token=api.key(Path('/home/jcole75/arc2026/.env'));root=args.state_dir
    if args.action=="watch": watch(token,root);return
    if args.action=="rent": result=rent(token,root)
    elif args.action=="verify-ssh":
        if args.attempt is None: parser.error("verify-ssh needs --attempt")
        result=old.verify_ssh(token,root/f"attempt{args.attempt}")
    elif args.action in ("destroy","close"):
        result=destroy(token,root,"explicit_c19c_cleanup")
        if args.action=="close":
            if any(r.get("label","").startswith(PREFIX) for r in api.list_instances(token)):
                raise RuntimeError("cannot close with a live C19c contract")
            api.save(root/"finished.json",dict(at_utc=api.stamp(),destruction=result))
    else:
        result=dict(at_utc=api.stamp(),credit=api.api(token,"/v0/users/current/")["credit"],
            instances=[{k:r.get(k) for k in ('id','label','actual_status','ssh_host','ssh_port','public_ipaddr','ports','dph_total')}
                       for r in api.list_instances(token)])
        api.save(root/"provider_status.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__": main()
