#!/usr/bin/env python3
"""Synthetic caller-bound gate for the corrected verifier-receipt treatment."""
from __future__ import annotations
import hashlib, importlib.util, json, shutil, subprocess, sys, tempfile, time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BUNDLE=Path('/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_first_candidate_receipt_treatment_seed20260919_20260915_v4_prepared/bundle')
SOURCE=Path('/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_transfer_on_seed20260918_pair_20260915_v1_prepared/bundle')
OUT=ROOT/'docs/experiments/opencode_c15_first_candidate_receipt_v4_integration_gate_20260915.json'

def sha(p:Path)->str: return hashlib.sha256(p.read_bytes()).hexdigest()
def load(path:Path,name:str):
 spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec)
 assert spec and spec.loader; spec.loader.exec_module(mod); return mod

def main():
 if OUT.exists(): raise FileExistsError(OUT)
 subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=BUNDLE,check=True)
 sys.path[:0]=[str(BUNDLE),str(BUNDLE/'scripts')]
 protocol=load(BUNDLE/'scripts/eval_opencode_precommit_reconcile_arc2.py','receipt_v4_integration_protocol')
 candidate=b'def transform(grid):\n    return grid\n'
 with tempfile.TemporaryDirectory() as raw:
  scratch=Path(raw)/'scratch'; scratch.mkdir()
  (scratch/'README.md').write_text('training only synthetic gate\n')
  (scratch/'arc_data.json').write_text('{"train":[]}\n')
  (scratch/'tests.py').write_text(
   "from solver import transform\n"
   "assert transform([[1]]) == [[1]]\n"
   "print('FAILED on training pairs: synthetic mismatch')\n"
   "print('TRAINING_ONLY_VERIFICATION=true')\n"
   "raise SystemExit(1)\n")
  (scratch/'opencode.json').write_text('{}\n'); (scratch/'solver.py').write_bytes(candidate)
  fixture=protocol.create_host_fixture(scratch); fixture_dir=Path(fixture['host_fixture_dir'])
  validation=Path(raw)/'validation'; validation.mkdir()
  for name in ('README.md','arc_data.json','tests.py','opencode.json'):
   shutil.copy2(fixture_dir/name,validation/name)
  (validation/'solver.py').write_bytes(candidate)
  python_bin=protocol._solver_python_bin(sandbox=True,sandbox_network_mode='isolated',sandbox_python_bin=None)
  completed=protocol._run_solver_command(validation,[python_bin,'tests.py'],bwrap_bin='/usr/bin/bwrap',sandbox=True,sandbox_network_mode='isolated',timeout_s=15)
  initial_context=protocol.candidate_receipt.fixture_context_identity(
   {name:fixture_dir/name for name in ('arc_data.json','tests.py')},python_bin=python_bin,sandbox_mode='isolated')
  receipt=protocol.candidate_receipt.make_receipt(solver_source=candidate,context_identity=initial_context,
   returncode=completed.returncode,stdout=completed.stdout,stderr=completed.stderr,execution_status='completed',timeout_seconds=15)
  handoff_context=protocol.candidate_receipt.fixture_context_identity(
   {name:scratch/name for name in ('arc_data.json','tests.py')},python_bin=python_bin,sandbox_mode='isolated')
  prompt,decision=protocol.candidate_receipt.render_repair_prompt(enabled=True,receipt=receipt,
   solver_source=(scratch/'solver.py').read_bytes(),context_identity=handoff_context)
  control,disabled=protocol.candidate_receipt.render_repair_prompt(enabled=False,receipt=receipt,
   solver_source=candidate,context_identity=handoff_context)
  assert completed.returncode==1 and 'TRAINING_ONLY_VERIFICATION=true' in completed.stdout
  assert initial_context['identity_sha256']==handoff_context['identity_sha256']
  assert decision.get('delivered') is True and decision.get('reason')=='bound_receipt'
  assert 'synthetic mismatch' in prompt and control==protocol.candidate_receipt.CONTROL_REPAIR_PROMPT
  assert disabled=={'eligible':False,'delivered':False,'reason':'disabled'}
 evaluator=(BUNDLE/'scripts/eval_opencode_precommit_reconcile_arc2.py').read_text()
 source_evaluator=(SOURCE/'scripts/eval_opencode_precommit_reconcile_arc2.py').read_text()
 caller_checks={
  'verifier_invocation_count_unchanged':evaluator.count('_run_solver_command(')==source_evaluator.count('_run_solver_command('),
  'receipt_created_once':evaluator.count('first_candidate_training_receipt = candidate_receipt.make_receipt(')==1,
  'receipt_rendered_once':evaluator.count('repair_prompt, receipt_delivery = candidate_receipt.render_repair_prompt(')==1,
  'rendered_prompt_passed_once':evaluator.count(
      "name='first_candidate_thinking_repair',\n                prompt=repair_prompt,"
  )==1,
  'delivery_logged_once':evaluator.count("thinking_repair['verifier_receipt_delivery'] = receipt_delivery")==1,
  'source_rebound_at_handoff':evaluator.count("repair_source = (scratch_dir / 'solver.py').read_bytes()") == 1,
  'context_rebound_at_handoff':evaluator.count('repair_context = candidate_receipt.fixture_context_identity(')==1,
 }
 if not all(caller_checks.values()): raise RuntimeError(caller_checks)
 result={
  'schema':'opencode-first-candidate-receipt-v4-integration-gate-v1','status':'passed','generated_unix':time.time(),
  'bundle':str(BUNDLE),'bundle_manifest_sha256':sha(BUNDLE/'SHA256SUMS'),
  'helper_sha256':sha(BUNDLE/'scripts/opencode_first_candidate_verifier_receipt.py'),
  'evaluator_sha256':sha(BUNDLE/'scripts/eval_opencode_precommit_reconcile_arc2.py'),
  'actual_training_command':[python_bin,'tests.py'],'sandbox':True,'sandbox_network_mode':'isolated',
  'candidate_source_sha256':hashlib.sha256(candidate).hexdigest(),
  'fixture_identity_sha256':initial_context['identity_sha256'],
  'verifier_returncode':completed.returncode,'training_only_marker_observed':True,
  'receipt_delivered':decision,'disabled_control_prompt_byte_identical':True,
  'caller_checks':caller_checks,'query_inputs_or_labels_used':False,
  'scope':'Synthetic protected-fixture execution plus actual prepared-caller source binding; no model request and no ARC query execution.'
 }
 OUT.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n'); print(OUT)
if __name__=='__main__': main()
