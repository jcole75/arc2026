"""Freeze a score-blind confirmation panel; never reads query solutions."""
import hashlib
import json
from pathlib import Path

ROOT = Path('/media/jcole75/8T/arc2026-runs/drm_memory_definitive48_seed3_20260905')
SOURCE = Path('/home/jcole75/arc2026/data/arc-agi-2_evaluation_challenges.json')
PRIOR = Path('/media/jcole75/8T/arc2026-runs/drm_w1280_g3_s1750_airv128_replay_20260904/plan.json')
SALT = 'drm-memory-confirm48-v1-20260905'


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def demo_pairs(task):
    return {digest([p['input'],p['output']]) for p in task['train']}


def select_panel(challenges, excluded, count=48):
    old_pairs=set().union(*(demo_pairs(challenges[t]) for t in excluded if t in challenges))
    eligible=[t for t,x in challenges.items() if t not in excluded and len(x['train'])>=2
              and not demo_pairs(x).intersection(old_pairs)]
    order=sorted(eligible,key=lambda t:hashlib.sha256((SALT+':'+t).encode()).hexdigest())
    assert len(order)>=count
    selected=order[:count]
    panel={t:{'train':challenges[t]['train'],
              'test':[{'input':q['input']} for q in challenges[t]['test']]} for t in selected}
    return panel,dict(eligible_count=len(eligible),excluded_ids=sorted(excluded),
                     exact_demo_pair_exclusion=True,canonical_overlap_checked=False)


def main():
    assert not ROOT.exists(), 'Frozen output root must be new'
    challenges=json.loads(SOURCE.read_text())
    prior=json.loads(PRIOR.read_text())
    excluded={t for c in prior['cohorts'] for t in c['task_ids']}
    panel,selection=select_panel(challenges,excluded)
    ids=list(panel)
    manifest=dict(status='PANEL_FROZEN_RUNNER_NOT_READY',panel_tasks=48,
          query_count=sum(len(t['test']) for t in panel.values()),
          groups=[ids[i:i+3] for i in range(0,48,3)],
          paired_seeds=[20260905,20260906,20260907],selection_salt=SALT,
          selection=selection,source=str(SOURCE),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
          panel_content_sha256=digest(panel),query_labels_available=False,
          warning='Disjoint from previous memory panels and historical30; pretraining contamination and globally unseen provenance not established',
          primary_comparison='ordinary_TTT_plus_memory minus ordinary_TTT_plus_reset',
          secondary_comparisons=['ordinary_TTT_plus_memory minus ordinary_TTT',
             'base_plus_memory minus base_plus_reset','ordinary_TTT minus base_frozen'],
          inference=dict(airv=128,batch=32,calls=16),
          statistics='Average paired-seed task scores; paired bootstrap over 16 shared-TTT task groups, not 144 independent tasks; report 95% CI, individual seeds and gains/losses',
          decision='Report effect and uncertainty. A nonsignificant result is inconclusive, not equivalence. Deployment support requires positive primary CI and no negative mean versus ordinary TTT, with cost reported.',
          scheduling='Measure exact local ordinary-TTT cost before full dispatch; no remote GPUs or Kaggle changes')
    ROOT.mkdir()
    for name,value in [('challenges.json',panel),('panel_manifest.json',manifest)]:
        (ROOT/name).write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':
    main()
