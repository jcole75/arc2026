"""Paired group-cluster analysis. Input is scorer-produced task scores only."""
import numpy as np


def paired_group_summary(control, treatment, groups, *, bootstrap_seed=20260905, draws=20000):
    """Arrays are seed x task official scores; groups index shared TTT tasks.

    Bootstrap averages the fixed three seeds, then resamples whole groups.
    Its interval concerns sampled task groups conditional on these seeds, not
    an unlimited population of model random seeds. No query-count weighting.
    """
    a=np.asarray(control,dtype=float)
    b=np.asarray(treatment,dtype=float)
    if a.shape!=b.shape or a.ndim!=2 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Finite matched seed x task arrays required')
    if np.any((a<0)|(a>1)|(b<0)|(b>1)):
        raise ValueError('Official task scores must lie in [0,1]')
    flat=[i for g in groups for i in g]
    if sorted(flat)!=list(range(a.shape[1])) or any(not g for g in groups):
        raise ValueError('Groups must partition every task exactly once')
    if len(groups)<2 or draws<100:
        raise ValueError('At least two groups and 100 draws required')
    delta=b-a
    # Task-weighted total even when future groups have unequal sizes.
    group_totals=np.array([delta[:,g].mean(axis=0).sum() for g in groups])
    group_sizes=np.array([len(g) for g in groups])
    rng=np.random.default_rng(bootstrap_seed)
    selected=rng.integers(len(groups),size=(draws,len(groups)))
    means=group_totals[selected].sum(axis=1)/group_sizes[selected].sum(axis=1)
    interval=np.quantile(means,[.025,.975])
    return dict(task_count=a.shape[1],seed_count=a.shape[0],independent_clusters=len(groups),
                mean_control_points=float(a.sum(axis=1).mean()),
                mean_treatment_points=float(b.sum(axis=1).mean()),
                mean_delta_points=float(delta.sum(axis=1).mean()),
                paired_seed_delta_points=delta.sum(axis=1).tolist(),
                task_average_deltas=delta.mean(axis=0).tolist(),
                delta_mean_task_score_ci95=interval.tolist(),
                delta_points_ci95=(interval*a.shape[1]).tolist(),
                gains_by_seed=(delta>0).sum(axis=1).tolist(),
                losses_by_seed=(delta<0).sum(axis=1).tolist(),
                interpretation='Group bootstrap conditional on fixed paired seeds; overlap with zero is not equivalence',
                bootstrap_seed=bootstrap_seed,bootstrap_draws=draws)
