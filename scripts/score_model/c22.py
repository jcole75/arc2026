"""CPU-only C22 overlap/confidence analysis of saved artifacts; no solver calls.

Run from the repository root: python3 -m scripts.score_model.c22 --help.
Raw artifacts must be written to the mounted run volume, never to Git.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
from datetime import datetime
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re
import statistics as st
from zoneinfo import ZoneInfo

from scripts import order_policy_sim as sim
from scripts.score_model.build_curves import bank_metrics, safe_path
from scripts.score_model.model import Parameters, probability


SEED = 20261014
THRESHOLDS = {"vote_share": [.25, .5, .75, .9, 1.0],
              "top1_votes": [1, 2, 4, 8, 16, 32, 64],
              "kgmon": [0, 2, 4, 8, 16, 32, 64]}
BUDGETS = {"long": (5.0, 6.5), "medium": (3.5, 8.0), "fast": (2.5, 9.5),
           "direct_only": (0.0, 11.2)}


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(safe_path(Path(path)).read_text())


def grid_valid(grid):
    return (isinstance(grid, list) and 0 < len(grid) <= 30
            and all(isinstance(r, list) and 0 < len(r) == len(grid[0]) <= 30
                    and all(type(v) is int and 0 <= v <= 9 for v in r) for r in grid))


def interval(values, low=.025, high=.975):
    if not values:
        return None
    values = sorted(values)
    return [values[round((len(values) - 1) * p)] for p in (low, high)]


def wilson(successes, count):
    if not count:
        return None
    z, p = 1.959963984540054, successes / count
    d = 1 + z*z/count
    center = (p + z*z/(2*count))/d
    half = z*math.sqrt(p*(1-p)/count + z*z/(4*count*count))/d
    return [max(0, center-half), min(1, center+half)]


def feature_rows(submission, receipt):
    """Bind scores to their exact top grid and baseline; no labels opened here.

    Receipts were made for pair replacement, so some real top predictions have
    no score when their pair was incomplete. They remain unknown, never high.
    """
    if canonical_hash(submission) != receipt["baseline_submission_sha256"]:
        raise ValueError("confidence receipt does not bind to this NVARC baseline")
    if receipt.get("metric") != "score_kgmon" or receipt.get("labels_used_for_selection") is not False:
        raise ValueError("expected label-free native KGMon receipt")
    indexed = {}
    for r in receipt["all_rows"]:
        key = r["task_id"], r["test_index"]
        if key in indexed:
            raise ValueError("duplicate confidence row")
        indexed[key] = r
    rows = []
    for task, answers in sorted(submission.items()):
        for index, answer in enumerate(answers):
            r = indexed.get((task, index), {})
            row = {"task": task, "index": index, "top": answer.get("attempt_1"),
                   "second": answer.get("attempt_2"), "kgmon": None,
                   "top1_votes": None, "vote_share": None}
            score = r.get("top1_score")
            if score is not None:
                if r.get("baseline_grid") != row["top"] or not grid_valid(row["top"]):
                    raise ValueError("confidence is attached to a different/invalid grid")
                votes, count = r["score_sample_count"], r["decoded_sample_count"]
                if not (math.isfinite(score) and 0 < votes <= count):
                    raise ValueError("invalid confidence counts/score")
                row.update(kgmon=score, top1_votes=votes, vote_share=votes/count)
            rows.append(row)
    return rows


def selected(rows, metric, threshold):
    return [r for r in rows if r.get(metric) is not None and r[metric] >= threshold]


def selection_stats(rows, metric, threshold):
    chosen = selected(rows, metric, threshold)
    correct = sum(r["correct"] for r in chosen)
    tasks = {r["task"] for r in rows}
    sizes = {t: sum(r["task"] == t for r in rows) for t in tasks}
    macro_mass = sum(1/sizes[r["task"]] for r in chosen)/len(tasks)
    return {"metric": metric, "threshold": threshold, "selected": len(chosen),
            "selected_tasks": len({r["task"] for r in chosen}), "correct": correct,
            "precision": correct/len(chosen) if chosen else None,
            "fraction_outputs": len(chosen)/len(rows), "fraction_task_macro": macro_mass,
            "wilson_95": wilson(correct, len(chosen))}


def best_threshold(rows, metric, thresholds, min_tasks=1, target=.8, certified=False):
    eligible = []
    for threshold in thresholds:
        s = selection_stats(rows, metric, threshold)
        bound = s["wilson_95"][0] if certified and s["wilson_95"] else s["precision"]
        if s["selected_tasks"] >= min_tasks and bound is not None and bound >= target-1e-12:
            eligible.append(s)
    return max(eligible, key=lambda s: (s["selected"], s["precision"], s["threshold"])) if eligible else None


def grouped_resample(rows, rng):
    by_task = defaultdict(list)
    for row in rows:
        by_task[row["task"]].append(row)
    tasks = sorted(by_task)
    # Retain all outputs of each sampled task, and its multiplicity.
    return [r for _ in tasks for r in by_task[rng.choice(tasks)]]


def precision_bootstrap(rows, metric, threshold, count=10000):
    rng, values = random.Random(SEED), []
    for _ in range(count):
        chosen = selected(grouped_resample(rows, rng), metric, threshold)
        if chosen:
            values.append(sum(r["correct"] for r in chosen)/len(chosen))
    return {"task_bootstrap_95": interval(values), "nonempty_replicates": len(values),
            "replicates": count, "warning": "Fixed threshold percentile CI; post-selection optimism is unaccounted. A one-success cohort degenerates to [1,1]; use its Wilson interval, not that degenerate bootstrap, for precision."}


def crossfit(rows, metric, seed=SEED):
    tasks = sorted({r["task"] for r in rows})
    random.Random(seed).shuffle(tasks)
    folds = [set(tasks[k::5]) for k in range(5)]
    chosen, details = [], []
    for test in folds:
        train = [r for r in rows if r["task"] not in test]
        setting = best_threshold(train, metric, THRESHOLDS[metric], min_tasks=3)
        held = selected([r for r in rows if r["task"] in test], metric, setting["threshold"]) if setting else []
        chosen.extend(held)
        details.append({"held_out_tasks": sorted(test), "training_choice": setting,
                        "test_selected": len(held), "test_correct": sum(r["correct"] for r in held)})
    return {"selected": len(chosen), "correct": sum(r["correct"] for r in chosen),
            "precision": sum(r["correct"] for r in chosen)/len(chosen) if chosen else None,
            "fraction_outputs": len(chosen)/len(rows), "folds": details}


def confidence_analysis(rows, solutions, bootstraps):
    for r in rows:
        truth = solutions[r["task"]][r["index"]]
        r.update(correct=r["top"] == truth, pair_correct=truth in [r["top"], r["second"]])
    result = {"outputs": len(rows), "tasks": len({r["task"] for r in rows}),
              "scored_confidence": sum(r["kgmon"] is not None for r in rows),
              "top1_correct": sum(r["correct"] for r in rows),
              "top2_correct": sum(r["pair_correct"] for r in rows), "metrics": {}}
    for metric, thresholds in THRESHOLDS.items():
        exploratory = best_threshold(rows, metric, sorted({r[metric] for r in rows if r[metric] is not None}))
        if exploratory:
            exploratory.update(precision_bootstrap(rows, metric, exploratory["threshold"], bootstraps))
        result["metrics"][metric] = {
            "fixed_thresholds": [selection_stats(rows, metric, t) for t in thresholds],
            "exploratory_80pct": exploratory,
            "fixed_80pct_min3tasks": best_threshold(rows, metric, thresholds, min_tasks=3),
            "fixed_wilson_lower80": best_threshold(rows, metric, thresholds, certified=True),
            "task_crossfit": [crossfit(rows, metric, SEED+k) for k in range(3)]}
    return result


def coverage_curves(challenges, solutions, replays, replicates):
    """C3 scheduling unchanged; labels only score banks after scheduling."""
    curves = []
    first_only = {t: [replace(s, second_tokens=None, second_grid=None) for s in outputs]
                  for t, outputs in replays[0].items()}
    sizes = {t: len(json.dumps(v)) for t, v in challenges.items()}
    for proxy in (60, 80, 120):
        pool = sim.choose_proxy(challenges, proxy)
        rng = random.Random(20261010)  # C3/C6 paired task panels.
        panels = [[rng.choice(pool) for _ in range(240)] for _ in range(replicates)]
        for rate, hours, pipeline in itertools.product((328, 360, 390), (6.5, 8.0, 9.5, 11.2), ("sg", "first_only")):
            runs = replays if pipeline == "sg" else [first_only]
            metrics = defaultdict(list)
            replicate_exposure = []
            for panel in panels:
                exposures = []
                for samples in runs:
                    schedule = sim.simulate_schedule(panel, samples, sizes, 16, rate, hours*3600)
                    for key in ("outputs_started", "outputs_reached", "outputs_answered", "completion_tokens"):
                        metrics[key].append(schedule[key])
                    metrics["total_outputs"].append(sum(len(solutions[t]) for t in panel))
                    m = bank_metrics(panel, schedule["bank"], solutions)
                    for key, value in m.items():
                        metrics[key].append(value)
                    exposures.append([m.get("macro_first", 0), m.get("macro_second", 0)])
                replicate_exposure.append([st.mean(e[k] for e in exposures) for k in (0, 1)])
            curves.append({"proxy": proxy, "rate": rate, "hours": hours, "pipeline": pipeline,
                           **{k: {"mean": st.mean(v), "p05_p95": interval(v, .05, .95)} for k, v in metrics.items()},
                           "replicate_exposure": replicate_exposure})
    return curves


def curve_for(curves, hours, pipeline="sg", proxy=80, rate=360):
    return next(c for c in curves if (c["hours"], c["pipeline"], c["proxy"], c["rate"]) == (hours, pipeline, proxy, rate))


def fit_overlap(first, second, first_only_exposure, n1=.261, n2=.29,
                baseline=.3708, direct_score=None, p_prior=.345939, f=(8/97)/(133/161)):
    """One observed n16 union fits q given p, or fits both once X is observed.

    No n24 score is allowed to set n16 quality or overlap. It has a separate
    effective delivery/correlation diagnostic below.
    """
    for value in (first, second, n1, n2, baseline, f):
        probability(value, "overlap input")
    if not 0 < first <= 1 or second > first:
        raise ValueError("nonzero first exposure and second <= first required")
    p = p_prior
    if direct_score is not None:
        a, b = first_only_exposure
        if not 0 <= b <= a <= 1 or a-b*f <= 0:
            raise ValueError("invalid direct-only exposure")
        p = (direct_score-b*f)/(a-b*f)
    union = n2 + (baseline-n2)/first
    if not 0 <= p < 1:
        raise ValueError("infeasible 27B accuracy")
    params = Parameters(p, n1, n2, (union-p)/(1-p), f, .5)
    return {"parameters": vars(params), "union_when_first_present": union,
            "correlation": params.correlation(), "p_identified_by_x": direct_score is not None}


def allocation_score(a, b, fit, n1, n2, policy="retain_n", quality_mode="scale_joint"):
    p, f = fit["parameters"]["p_direct"], fit["parameters"]["q_followup"]
    base = fit["parameters"]
    if quality_mode == "scale_joint":
        # Additional NVARC correctness has the same D-failure mix as the fast bank.
        q = base["q_n"]*n1/base["n_top1"]
    elif quality_mode == "new_n_disjoint":
        q = base["q_n"]+(n1-base["n_top1"])/(1-p)
    elif quality_mode == "new_n_overlaps":
        q = base["q_n"]
    else:
        raise ValueError("unknown NVARC dose transport")
    Parameters(p, n1, n2, q, f, .5)
    if policy in ("retain_n", "n_first_high"):
        return (1-a)*n2+a*(p+(1-p)*q)
    if policy == "followup_displaces_n":
        return (1-a)*n2+a*p+(1-p)*((a-b)*q+b*f)
    raise ValueError("unknown pair policy")


def feasible_direct_interval(first_exposure, n1, n2, score=.3708):
    """All p compatible with one two-slot union, before observing X."""
    if not 0 < first_exposure <= 1 or not 0 <= n1 <= n2 <= 1:
        raise ValueError('invalid overlap interval inputs')
    union=n2+(score-n2)/first_exposure
    if not n1 <= union <= 1:
        raise ValueError('infeasible union')
    return max(0,union-n1), min(union,1-1e-12)


def split_confidence(fit, high_fraction, high_precision):
    """Partition a feasible N/D joint using measured N precision, no oracle.

    Transport assumption: confidence and D correctness are independent given
    N correctness. This fixes a partition, not a hidden calibration claim.
    """
    h, precision = high_fraction, high_precision
    probability(h, "high fraction")
    probability(precision, "high precision")
    p, n, n2, q = (fit["parameters"][k] for k in ("p_direct", "n_top1", "n_top2", "q_n"))
    if h >= 1 or h*precision > n+1e-10 or h*(1-precision) > 1-n+1e-10:
        raise ValueError("confidence partition exceeds N correctness mass")
    joint = n-(1-p)*q
    d_if_n = joint/n if n else 0
    d_if_wrong_n = (p-joint)/(1-n) if n < 1 else 0
    high_d = precision*d_if_n+(1-precision)*d_if_wrong_n
    high_joint = precision*d_if_n
    low_p = (p-h*high_d)/(1-h)
    low_n = (n-h*precision)/(1-h)
    low_joint = (joint-h*high_joint)/(1-h)
    q_low = (low_n-low_joint)/(1-low_p)
    extra_n = (n2-n)/(1-n) if n < 1 else 0
    high_pair = precision+(1-precision)*extra_n
    low_pair = (n2-h*high_pair)/(1-h)
    Parameters(low_p, low_n, low_pair, q_low, fit["parameters"]["q_followup"], .5)
    return {"h": h, "high_pair": high_pair, "p_low": low_p, "n1_low": low_n,
            "n2_low": low_pair, "q_low": q_low, "p_high": high_d}


def route_score(fit, high_fraction, high_precision, capacity, baseline_a, retry_gain=22/111,
                retry_cost=1.0, strategy="coverage_first", retain_n=False, high_cost_fraction=None):
    """Conserve valid-answer-equivalent compute; a declared aggregate approximation.

    capacity is the no-SG first-answer exposure at this clock. High outputs
    are skipped. Coverage-first fills low outputs before independent retries;
    saved-retry keeps baseline low exposure and spends remaining capacity on
    retries. A retry replaces N only when its distinct pair is selected.
    """
    probability(capacity, "capacity")
    probability(baseline_a, "baseline exposure")
    probability(retry_gain, "retry gain")
    if not math.isfinite(retry_cost) or retry_cost <= 0:
        raise ValueError("positive retry cost required")
    s = split_confidence(fit, high_fraction, high_precision)
    h = s["h"]
    k = h if high_cost_fraction is None else probability(high_cost_fraction, "high cost fraction")
    if k >= 1:
        raise ValueError("nonempty low-confidence cost cohort required")
    a = min(1, capacity/(1-k)) if strategy == "coverage_first" else min(baseline_a, capacity/(1-k))
    if strategy not in ("coverage_first", "saved_retry"):
        raise ValueError("unknown routing strategy")
    b = min(a, max(0, capacity-(1-k)*a)/((1-k)*retry_cost))
    p, q = s["p_low"], s["q_low"]
    score = h*s["high_pair"]+(1-h)*((1-a)*s["n2_low"]+a*(p+(1-p)*q))
    if not retain_n:
        score += (1-h)*b*(1-p)*(retry_gain-q)
    return {"score": score, "primary_low": a, "retry_low": b,
            "primary_equivalents": (1-k)*a, "retry_equivalents": (1-k)*b*retry_cost,
            "retry_gain": retry_gain, "retry_cost": retry_cost, "strategy": strategy,
            "retain_n_on_retry": retain_n, "high_cost_fraction": k, **s}


def cost_share(rows, metric, threshold, replays, pipeline):
    """Matched holdout token share; no solutions or correctness consulted."""
    high = {(r['task'],r['index']) for r in selected(rows,metric,threshold)}
    costs = {}
    for r in rows:
        cost = 0
        for replay in replays:
            sample = replay[r['task']][r['index']]
            cost += min(102400,sample.first_tokens)
            if pipeline == 'sg' and sample.first_grid is not None and sample.first_finish == 'stop':
                cost += min(16384,sample.second_tokens or 0)
        costs[r['task'],r['index']] = cost/len(replays)
    saved = sum(v for key,v in costs.items() if key in high)
    return {'selected_tokens': saved, 'cohort_tokens': sum(costs.values()),
            'fraction': saved/sum(costs.values()) if costs else 0}


def confidence_mass(rows, metric, threshold):
    """Task-macro high mass with resampling multiplicities already in weights."""
    tasks = defaultdict(list)
    for r in rows:
        tasks[r['task']].append(r)
    return st.mean(sum(r.get(metric) is not None and r[metric]>=threshold for r in rs)/len(rs)
                   for rs in tasks.values())


def conditional_route_intervals(routes, arms, curves, fit, replays, bootstraps):
    """Conditional intervals, not a CI for unobserved hidden solver accuracy.

    Fixed hidden fit/dose. Task bootstrap the public cost/coverage proxy and
    confidence frequency; precision is a Jeffreys beta uncertainty distribution
    because one success cannot yield a useful nonparametric precision CI.
    Retry probability uses the supplied 22/111 binomial summary, not fake task
    labels. The result is explicitly a mixed conditional projection interval.
    """
    output = []
    rows = arms['gh200_93k_t16']
    tasks = sorted({r['task'] for r in rows})
    grouped = {t:[r for r in rows if r['task']==t] for t in tasks}
    for candidate in routes:
        if candidate['retain_n_on_retry'] or candidate['retry_gain'] != 22/111:
            continue
        name,metric,threshold=candidate['layout'],candidate['metric'],candidate['threshold']
        nh,dh=BUDGETS[name]
        n2=.29+max(0,min(1,(nh-2.5)/2.5))*.04
        extended={**fit,'parameters':{**fit['parameters'],'n_top1':.9*n2,'n_top2':n2,'q_n':fit['parameters']['q_n']*n2/.29}}
        e=curve_for(curves,dh)
        cap=curve_for(curves,dh,'first_only' if candidate['clock']=='drop_sg' else 'sg')
        chosen=selected(rows,metric,threshold)
        good=sum(r['correct'] for r in chosen)
        rng=random.Random(SEED)
        values=[]
        deltas=[]
        for _ in range(bootstraps):
            # New task names keep each resampled task as one macro unit.
            sample=[{**r,'task':f'{t}@{i}'} for i,t in enumerate(rng.choices(tasks,k=len(tasks))) for r in grouped[t]]
            h=confidence_mass(sample,metric,threshold)
            precision=rng.betavariate(good+.5,len(chosen)-good+.5)
            gain=rng.betavariate(22+.5,89+.5)
            rep=rng.randrange(len(e['replicate_exposure']))
            a,b=e['replicate_exposure'][rep]
            capacity=cap['replicate_exposure'][rep][0]
            # Preserve measured relative high cost per unit confidence mass.
            k=min(.999,h*candidate['high_cost_fraction']/candidate['h']) if candidate['h'] else 0
            try:
                v=route_score(extended,h,precision,capacity,a,retry_gain=gain,
                              strategy=candidate['strategy'],high_cost_fraction=k)
            except ValueError:
                continue
            values.append(v['score'])
            baseline=allocation_score(a,b,extended,.9*n2,n2)
            deltas.append(v['score']-baseline)
        output.append({**candidate,'conditional_95_projection_interval':interval(values),
                       'paired_delta_95_projection_interval':interval(deltas),
                       'accepted':len(values),'draws':bootstraps,
                       'warning':'Conditional on fixed hidden overlap, dose, transport, threshold and uniform within-low costs. Mixed task-bootstrap/Jeffreys projection, not an unconditional hidden-score CI; threshold search and serving risk excluded.'})
    return output


def n24_diagnostic(curves, n1=.261, n2=.29, f=(8/97)/(133/161)):
    """Partial identification, not an n24 throughput/accuracy claim.

    Profile first-answer quality; infer effective exposure from the 24.03
    direct-only score. Couple shorter exposure by the n16 cost-curve ratio as
    an explicit nuisance assumption. Solve separate n24 overlap for 28.61.
    """
    c0, c1 = curve_for(curves, 11.2), curve_for(curves, 9.5)
    a0, b0, a1 = (c0["macro_first"]["mean"], c0["macro_second"]["mean"], c1["macro_first"]["mean"])
    rows = []
    for step in range(1, 1000):
        p = step/1000
        a = .2403/(p+(1-p)*(b0/a0)*f)
        if not 0 < a <= 1:
            continue
        with_n = a*a1/a0
        union = n2+(.2861-n2)/with_n
        try:
            par = Parameters(p, n1, n2, (union-p)/(1-p), f, .5)
        except ValueError:
            continue
        rows.append({"p_direct": p, "direct_only_exposure": a, "with_n_exposure": with_n,
                     "union": union, **par.correlation()})
    return {"feasible": rows, "warning": "Separate n24 effective delivery/overlap; does not identify n16 or causal N rescue."}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=Path('/media/jcole75/8T/arc2026-runs'))
    ap.add_argument("--out", type=Path, default=Path('/media/jcole75/8T/arc2026-runs/task_c22_20261014'))
    ap.add_argument("--replicates", type=int, default=500)
    ap.add_argument("--bootstraps", type=int, default=10000)
    args = ap.parse_args()
    out, root = safe_path(args.out), safe_path(args.runs)
    if not Path('/media/jcole75/8T').is_mount() or not out.resolve().is_relative_to(root.resolve()):
        ap.error("mounted run volume and output under --runs required")
    if min(args.replicates, args.bootstraps) <= 0:
        ap.error("positive resampling counts required")
    out.mkdir(parents=True, exist_ok=True)
    source_paths = [Path(__file__), Path(sim.__file__), Path('scripts/score_model/model.py'),
                    Path('scripts/score_model/build_curves.py'), Path('docs/SUBMISSION_LEDGER.md')]
    snapshot_path = root/'task_c2_selector_20261010/snapshot.json'
    snapshot = read_json(snapshot_path)
    source_paths.append(snapshot_path)
    arms = {"gh200_93k_t16": feature_rows(snapshot["nvarc"]["submission.json"], snapshot["nvarc"]["nvarc_kgmon_admission.json"])}
    locations = {"gh200_93k_r3_32items": root/'nvarc93k_holdout30_r3_32items',
                 "local3090_93k_r256_v16": root/'nvarc_ttt_local3090/nvarc93k_t16_r256a32_v16_holdout30_3090',
                 "local3090_93k_r256_v16_guard700": root/'nvarc_ttt_local3090/nvarc93k_t16_r256a32_v16_b8guard700_holdout30_3090'}
    for name, folder in locations.items():
        paths = [folder/'submission.json', folder/'nvarc_kgmon_admission.json']
        arms[name] = feature_rows(*(read_json(p) for p in paths))
        source_paths += paths
    # Persist the confidence-only view before opening any solution file.
    (out/'confidence_features.json').write_text(json.dumps(arms, indent=2, allow_nan=False)+'\n')
    challenges_path, solutions_path = (Path(f'data/arc-agi-2_evaluation_{part}.json') for part in ('challenges', 'solutions'))
    challenges, solutions = read_json(challenges_path), read_json(solutions_path)
    source_paths += [challenges_path, solutions_path]
    confidence = {name: confidence_analysis(rows, solutions, args.bootstraps) for name, rows in arms.items()}
    (out/'confidence.json').write_text(json.dumps(confidence, indent=2, allow_nan=False)+'\n')
    print('CONFIDENCE_COMPLETE', {name: {k: v[k] for k in ('outputs','scored_confidence','top1_correct','top2_correct')} for name,v in confidence.items()}, flush=True)
    base = root/'promptopt/27b'
    records = base/'direct_xhigh_uncapped_a1_chain3_eval120_modelsampling_gh200_20261008/records.jsonl'
    followups = [base/f'{name}/records.jsonl' for name in ('second_guess_alt16k_chain3_eval120_vllm030_gh200_20261008', 'second_guess_alt16k_seed2000_chain3_eval120_vllm030_gh200_20261009')]
    replays = [sim.load_samples(challenges, records, f)[0] for f in followups]
    source_paths += [records, *followups]
    curves = coverage_curves(challenges, solutions, replays, args.replicates)
    (out/'coverage.json').write_text(json.dumps(curves, indent=2, allow_nan=False)+'\n')
    fast, direct = curve_for(curves, 9.5), curve_for(curves, 11.2)
    a, b = fast['macro_first']['mean'], fast['macro_second']['mean']
    # X may be supplied only by the on-disk submission ledger.
    row = next(l for l in Path('docs/SUBMISSION_LEDGER.md').read_text().splitlines() if l.startswith('| 2026-10-15 '))
    score_match = re.match(r'\s*\*{0,2}(\d+(?:\.\d+)?)', row.split('|')[2])
    x = float(score_match.group(1))/100 if score_match else None
    fit = fit_overlap(a, b, (direct['macro_first']['mean'], direct['macro_second']['mean']), direct_score=x)
    allocations = []
    for name, (n_hours, d_hours) in BUDGETS.items():
        c = curve_for(curves, d_hours)
        if name == 'direct_only':
            p, f = fit['parameters']['p_direct'], fit['parameters']['q_followup']
            score = c['macro_first']['mean']*p+c['macro_second']['mean']*(1-p)*f
            allocations.append({'layout': name, 'score': score})
            continue
        n2 = .29+min(1, max(0, (n_hours-2.5)/2.5))*(.33-.29)
        n1 = .9*n2
        for policy in ('retain_n','n_first_high','followup_displaces_n'):
            allocations.append({'layout': name, 'n_hours': n_hours, 'd_hours': d_hours, 'n1':n1,'n2':n2,'policy':policy,
                                'score': allocation_score(c['macro_first']['mean'],c['macro_second']['mean'],fit,n1,n2,policy)})
    # Profiles are assumption envelopes, never confidence intervals.
    profiles = []
    for proxy, rate, full_n2, retention, ratio, p_mode, mode in itertools.product(
            (60,80,120),(328,360,390),(.29,.32,.33,.34),(.75,.88,1.0),(.8,.9,1.0),(0,.25,.5,.75,1,'c6'),
            ('scale_joint','new_n_disjoint','new_n_overlaps')):
        if x is not None and p_mode != 'c6':
            continue  # X identifies p conditional on each curve.
        n2 = full_n2*retention
        c=curve_for(curves,9.5,proxy=proxy,rate=rate)
        d=curve_for(curves,11.2,proxy=proxy,rate=rate)
        try:
            lower,upper=feasible_direct_interval(c['macro_first']['mean'],n2*ratio,n2)
            p=.345939 if p_mode=='c6' else lower+p_mode*(upper-lower)
            fitted=fit_overlap(c['macro_first']['mean'],c['macro_second']['mean'],
                               (d['macro_first']['mean'],d['macro_second']['mean']),
                               n1=n2*ratio,n2=n2,p_prior=p,direct_score=x)
            scores={}
            for name,(nh,dh) in BUDGETS.items():
                if name=='direct_only':
                    pp=fitted['parameters']['p_direct'];ff=fitted['parameters']['q_followup']
                    scores[name]=d['macro_first']['mean']*pp+d['macro_second']['mean']*(1-pp)*ff
                else:
                    pair=n2+max(0,min(1,(nh-2.5)/2.5))*(full_n2-n2)
                    e=curve_for(curves,dh,proxy=proxy,rate=rate)
                    scores[name]=allocation_score(e['macro_first']['mean'],e['macro_second']['mean'],fitted,pair*ratio,pair,quality_mode=mode)
            profiles.append({'assumptions':{'proxy':proxy,'rate':rate,'full_n2':full_n2,'retention':retention,'top_ratio':ratio,'p_prior':p,'p_mode':p_mode,'dose':mode},'fit':fitted,'scores':scores})
        except ValueError:
            pass
    # Expose all hypothetical confidence candidates; no deployment selection.
    routes=[]
    no_route=[]
    for name,(nh,dh) in BUDGETS.items():
        if name=='direct_only':
            continue
        n2=.29+max(0,min(1,(nh-2.5)/2.5))*.04
        c=curve_for(curves,dh,'first_only')
        no_route.append({'layout':name,'clock':'drop_sg','h':0,
                         'score':allocation_score(c['macro_first']['mean'],0,fit,.9*n2,n2)})
    for metric, diagnostic in confidence['gh200_93k_t16']['metrics'].items():
        chosen=diagnostic['exploratory_80pct']
        if not chosen:
            continue
        h, precision=chosen['fraction_task_macro'], chosen['precision']
        for name,(nh,dh) in BUDGETS.items():
            if name=='direct_only':
                continue
            n2=.29+max(0,min(1,(nh-2.5)/2.5))*.04
            extended={**fit,'parameters':{**fit['parameters'],'n_top1':.9*n2,'n_top2':n2,'q_n':fit['parameters']['q_n']*n2/.29}}
            e=curve_for(curves,dh)
            for clock,strategy,gain,retain in itertools.product(('preserve_sg','drop_sg'),('coverage_first','saved_retry'),(22/111,5/20),(False,True)):
                pipeline='first_only' if clock=='drop_sg' else 'sg'
                capacity=curve_for(curves,dh,pipeline)['macro_first']['mean']
                costs=cost_share(arms['gh200_93k_t16'],metric,chosen['threshold'],replays,pipeline)
                try:
                    score=route_score(extended,h,precision,capacity,e['macro_first']['mean'],retry_gain=gain,strategy=strategy,retain_n=retain,high_cost_fraction=costs['fraction'])
                    routes.append({'layout':name,'metric':metric,'threshold':chosen['threshold'],
                                   'clock':clock,'skip_costs':costs,
                                   'precision':precision,'output_skip_fraction':chosen['fraction_outputs'],**score})
                except ValueError:
                    pass
    projected=conditional_route_intervals(routes,arms,curves,fit,replays,args.bootstraps)
    token_summary=[]
    for proxy in (60,80,120):
        pool=sim.choose_proxy(challenges,proxy)
        samples=[s for t in pool for s in replays[0][t]]
        tokens=[min(s.first_tokens,102400) for s in samples]
        token_summary.append({'proxy':proxy,'outputs':len(tokens),'capped_tokens':sum(tokens),
                              'median':st.median(tokens),'mean':st.mean(tokens),
                              'valid_first':sum(s.first_grid is not None for s in samples),
                              'imputed':sum(s.imputed for s in samples)})
    summary={'schema':'c22-offline-v1','created_central':datetime.now(ZoneInfo('America/Chicago')).isoformat(),
             'x':x,'x_ledger_row':row,'fit':fit,'allocations':allocations,'profiles':profiles,
             'n24':n24_diagnostic(curves),'routes':routes,'no_route_drop_sg':no_route,
             'route_intervals':projected,'token_summary':token_summary,
             'retry_prior':{'eval120':{'increment':22,'first_wrong':111,'wilson_95':wilson(22,111)},
                            'dev40':{'increment':5,'first_wrong':20,'wilson_95':wilson(5,20)}}}
    (out/'analysis.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    paths=[out/name for name in ('confidence_features.json','confidence.json','coverage.json','analysis.json')]
    manifest={'created_central':summary['created_central'],'replicates':args.replicates,'bootstraps':args.bootstraps,
              'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
              'artifact_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
              'nvarc_snapshot_sources':snapshot['nvarc']['files']}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('C22_COMPLETE',out,'fit',fit,'allocations',allocations,flush=True)


if __name__=='__main__':
    main()
