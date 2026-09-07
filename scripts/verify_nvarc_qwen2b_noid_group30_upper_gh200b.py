#!/usr/bin/env python3
"""Verify the accelerated no-ID 256/512/1024 group-30 frontier."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from analyze_nvarc_qwen2b_groupwise_frontier import score_submission

EXPECTED = {f"no_id_lora2e3_s{s}": s for s in (256, 512, 1024)}


def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()


def load(path: Path) -> dict[str, Any]: return json.loads(path.read_text())


def require(ok: bool, message: str) -> None:
    if not ok: raise ValueError(message)


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True); parser.add_argument("--solutions",type=Path,required=True); parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args(); root=args.root.resolve(); repo=Path("/lambda/nfs/east-3/arc2026-nvarc-qwen2b-taskid-v2-20260903/repo")
    for p in (root/"preregistration.json",root/"FRONTIER_COMPLETE",root/"SCHEDULE_AUDITS_COMPLETE",root/"analysis.json"): require(p.is_file(),f"missing {p}")
    prereg=load(root/"preregistration.json"); require(prereg.get("schema")=="nvarc-qwen2b-noid-group30-upper-gh200b-v1","schema drift"); require(prereg.get("solutions_not_opened_or_hashed") is True,"label boundary drift"); require(prereg.get("candidate_steps")==[256,512,1024],"horizon drift")
    inputs={"EVALUATOR":repo/"nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split_gh200_compat.py","BASE_EVALUATOR":repo/"nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split.py","DEPENDENCY":repo/"nvarc_qwen_groupwise_task_id_lora_ttt.py","AUDITOR":repo/"audit_nvarc_qwen_prediction_only.py","SCHEDULE_AUDITOR":repo/"audit_nvarc_horizon_schedule_prefix.py","SCHEDULE_DEPENDENCY":repo/"audit_nvarc_noid_horizon_prefix.py","ANALYZER":repo/"analyze_nvarc_qwen2b_single_group_frontier.py","VERIFIER":Path(__file__).resolve(),"RUNNER":repo/"run_gh200b_nvarc_qwen2b_noid_group30_upper.sh"}
    require(set(inputs)==set(prereg["input_hashes"]),"input coverage drift")
    for k,p in inputs.items(): require(prereg["input_hashes"][k]==sha256(p),f"input drift: {k}")
    tasks=prereg["task_ids"]; frozen={}
    for arm,steps in EXPECTED.items():
        d=root/arm
        for n in ("COMPLETE","config.json","result.json","submission.json","prediction_audit.json"): require((d/n).is_file(),f"missing {arm}/{n}")
        result,submission,audit=(load(d/n) for n in ("result.json","submission.json","prediction_audit.json"))
        require(result.get("task_ids")==tasks and len(tasks)==30,f"task drift: {arm}"); require(result.get("prompt_enabled") is False and int(result.get("prompt_steps",-1))==0,f"ID leakage: {arm}"); require(int(result.get("steps_per_group",-1))==steps and int(result.get("task_group_size",-1))==30,f"recipe drift: {arm}"); require(int(result.get("decode_view_count",-1))==128,f"AIRV drift: {arm}"); require(result.get("score") is None and result.get("score_receipt") is None,f"inline score: {arm}"); require(audit.get("status")=="verified_prediction_only" and audit.get("score_state") is None,f"audit: {arm}")
        for k,n in (("config_sha256","config.json"),("result_sha256","result.json"),("submission_sha256","submission.json")): require(audit[k]==sha256(d/n),f"hash drift: {arm}/{n}")
        frozen[arm]={"result":result,"submission":submission}
    for name,short,long in (("schedule_s256_s512.json",256,512),("schedule_s512_s1024.json",512,1024)):
        x=load(root/name); require(x.get("status")=="verified_exact_schedule_prefix" and x.get("prompt_enabled") is False,"schedule audit failed"); require((int(x["short_steps"]),int(x["long_steps"]))==(short,long),"schedule horizon drift")
    analysis=load(root/"analysis.json"); require(analysis.get("status")=="complete" and analysis.get("solutions_opened_after_frontier_complete") is True,"analysis boundary drift"); rows={x["arm"]:x for x in analysis["records"]}; require(set(rows)==set(EXPECTED),"analysis coverage drift"); solutions=args.solutions.resolve(); require(analysis.get("solutions_sha256")==sha256(solutions),"solutions hash drift"); labels=load(solutions); scores={}
    for arm in EXPECTED:
        score=score_submission(frozen[arm]["submission"],labels,tasks); require(score==rows[arm]["score"],f"score mismatch: {arm}"); scores[arm]=score
    selected=min(EXPECTED,key=lambda arm:(-scores[arm]["exact_task_count"],-scores[arm]["macro_best_attempt_cell_accuracy"],float(frozen[arm]["result"]["group_reports"][0]["ttt_seconds"]),EXPECTED[arm])); endpoint=(scores["no_id_lora2e3_s1024"]["exact_task_count"],scores["no_id_lora2e3_s1024"]["macro_best_attempt_cell_accuracy"])>(scores["no_id_lora2e3_s512"]["exact_task_count"],scores["no_id_lora2e3_s512"]["macro_best_attempt_cell_accuracy"])
    receipt={"schema":"nvarc-qwen2b-noid-group30-upper-gh200b-verification-v1","status":"verified","selected_arm":selected,"scores":scores,"endpoint_extension_required":endpoint,"solutions_sha256":sha256(solutions),"solutions_opened_after_predictions_frozen":True,"preregistration_sha256":sha256(root/"preregistration.json"),"analysis_sha256":sha256(root/"analysis.json")}
    tmp=args.output.with_suffix(".json.tmp"); tmp.write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n"); os.replace(tmp,args.output); print(json.dumps(receipt,indent=2,sort_keys=True)); return 0


if __name__=="__main__": raise SystemExit(main())
