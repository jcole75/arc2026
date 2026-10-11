#!/usr/bin/env bash
# All generation artifacts and analysis outputs remain outside Git.
set -euo pipefail
cd /home/jcole75/arc2026
c6_base=/media/jcole75/8T/arc2026-runs/promptopt/27b
c6_out=/media/jcole75/8T/arc2026-runs/task_c6_20261011
test "$(findmnt -T /media/jcole75/8T/arc2026-runs -n -o TARGET)" = /media/jcole75/8T
python3 -m scripts.score_model.build_curves \
  --challenges data/arc-agi-2_evaluation_challenges.json \
  --solutions data/arc-agi-2_evaluation_solutions.json \
  --records "$c6_base/direct_xhigh_uncapped_a1_chain3_eval120_modelsampling_gh200_20261008/records.jsonl" \
  --followups \
    "$c6_base/second_guess_alt16k_chain3_eval120_vllm030_gh200_20261008/records.jsonl" \
    "$c6_base/second_guess_alt16k_seed2000_chain3_eval120_vllm030_gh200_20261009/records.jsonl" \
  --rates 12=308 16=370 18=395 32=264 32=328 16=308 16=328 \
  --out "$c6_out/curves.json"
python3 -m scripts.score_model.run --curves "$c6_out/curves.json" --out "$c6_out"
python3 -m unittest discover -s scripts/score_model -p 'test_*.py' -v
.venv/bin/python -m pytest -q tests/test_order_policy_sim.py
python3 -S - <<'PY'
import sys
from scripts.score_model.model import Exposure, calibrate, expected
p = calibrate(Exposure(.4, 0, .54), Exposure(.36, .29, .54))
assert abs(expected(Exposure(.4, 0, .54), p, 5)['score'] - .37775) < 1e-12
assert not {'torch', 'numpy', 'sklearn', 'requests', 'kaggle'} & set(sys.modules)
print('STDLIB_ONLY_MODEL_OK')
PY
python3 - <<'PY'
import hashlib, json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from scripts.score_model.run import row_for
from scripts.score_model.model import Parameters, expected
out = Path('/media/jcole75/8T/arc2026-runs/task_c6_20261011')
curves = json.loads((out / 'curves.json').read_text())
c3 = json.loads(Path('/media/jcole75/8T/arc2026-runs/task_c3_20261010/proxy80_main.json').read_text())
checked = 0
for old in c3['rows']:
    if old['nvarc_hours'] not in (0, 1, 5):
        continue
    new = row_for(curves, 80, old['streams'], old['tok_s'], old['nvarc_hours'])
    assert abs(new['outputs_reached']['mean'] - old['outputs_reached']['mean']) < 1e-9
    direct = new['macro_first_correct']['mean'] + new['macro_followup_gain']['mean']
    assert abs(direct - old['direct_pass2_task_macro']['mean']) < 1e-9
    checked += 1
print('C3_SCHEDULER_PARITY_OK', checked)
for path, digest in curves['source_sha256'].items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
print('CURVE_INPUT_HASHES_OK', len(curves['source_sha256']))
analysis = json.loads((out / 'analysis.json').read_text())
for fit in analysis['profile']['fits']:
    params = Parameters(**fit['parameters'])
    assumed = fit['assumptions']
    from scripts.score_model.run import exposure
    no_sg = exposure(row_for(curves, assumed['proxy'], 32, assumed['historical_rate'], 5, 'no_sg'))
    sg = exposure(row_for(curves, assumed['proxy'], 32, assumed['historical_rate'], 5))
    baseline = expected(no_sg, params, 5)['score']
    followup = expected(sg, params, 5, 'followup')['score']
    assert all(abs(baseline - obs) <= .02 + 1e-10 for obs in (.3694, .3861))
    assert abs(followup - .3403) <= .02 + 1e-10
    assert abs(params.n_top2 - .29) <= .02 + 1e-10
print('ALL_CALIBRATIONS_WITHIN_NOISE_OK', len(analysis['profile']['fits']))
script = Path('scripts/score_model/reproduce.sh')
(out / 'commands.sh').write_bytes(script.read_bytes())
artifacts = [out / name for name in ('curves.json', 'analysis.json', 'tables.md', 'commands.sh')]
sources = sorted(Path('scripts/score_model').glob('*.py')) + [script, Path('scripts/order_policy_sim.py')]
manifest = {'completed_central': datetime.now(ZoneInfo('America/Chicago')).isoformat(timespec='seconds'),
            'artifact_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in artifacts},
            'script_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
            'input_sha256': curves['source_sha256']}
(out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
print(json.dumps(manifest['artifact_sha256'], indent=2))
PY
