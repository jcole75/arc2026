"""Compare frozen predictions, never feed this report into generation."""
import json

from audit_drm569_terminal import score_complete
from prepare_drm_g3_airv128_replay import SOURCE
from verify_drm569_reproduction_settings import ROOT


def main():
    assert (ROOT / 'COMPLETE').exists() and (ROOT / 'GENERATION_COMPLETE').exists()
    assert not (ROOT / 'FAILED').exists() and (SOURCE / 'COMPLETE').exists()
    old = json.loads((SOURCE / 'submission.json').read_text())
    new = json.loads((ROOT / 'submission.json').read_text())
    gold = json.loads((SOURCE / 'suite/solutions.json').read_text())
    scores = {name: score_complete(pred, gold)
              for name, pred in [('historical', old), ('reproduction', new)]}
    counts = {'both_hit': 0, 'historical_only': 0, 'reproduction_only': 0,
              'neither_hit': 0, 'identical_query_rows': 0}
    for task, answers in gold.items():
        for i, answer in enumerate(answers):
            a, b = old[task][i], new[task][i]
            ah = answer in [a['attempt_1'], a['attempt_2']]
            bh = answer in [b['attempt_1'], b['attempt_2']]
            key = ('both_hit' if ah and bh else 'historical_only' if ah
                   else 'reproduction_only' if bh else 'neither_hit')
            counts[key] += 1
            counts['identical_query_rows'] += a == b
    reports = [json.loads((root / 'output/run_report.json').read_text())
               for root in (SOURCE, ROOT)]
    groups = [{frozenset(c['task_ids']) for c in r['cohorts'].values()}
              for r in reports]
    print(json.dumps({'scores': scores, 'query_overlap': counts,
                      'identical_task_groups': len(groups[0] & groups[1]),
                      'causal_comparison': False}, indent=2))


if __name__ == '__main__':
    main()
