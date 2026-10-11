"""Calibrate hidden-score anchors and profile explicit, unidentifiable assumptions."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import itertools
import json
from pathlib import Path

from .build_curves import safe_path
from .model import Dose, Exposure, calibrate, expected


def row_for(curves, proxy, streams, rate, hours, pipeline="sg"):
    rows = [r for r in curves["rows"] if (r["proxy_count"], r["streams"], r["tok_s"],
                                         r["hours"], r["pipeline"]) == (proxy, streams, rate, hours, pipeline)]
    if len(rows) != 1:
        raise ValueError(f"expected one curve for {(proxy, streams, rate, hours, pipeline)}")
    return rows[0]


def exposure(row, weighting="macro"):
    a = row[f"{weighting}_first"]["mean"]
    return Exposure(a, row[f"{weighting}_second"]["mean"],
                    row[f"{weighting}_first_correct"]["mean"] / a if a else 0)


def predictions(curves, params, proxy=80, dose=Dose(), slope=0):
    specs = [("n16_fast_nvarc", 2.3, "nvarc", "sg"),
             ("n16_zero_followup", 0, "followup", "sg"),
             ("n16_one_nvarc", 1, "nvarc", "sg"),
             ("n16_fast_choice", 2.3, "choice", "sg"),
             ("n16_full_nvarc", 5, "nvarc", "sg"),
             ("n16_fast_no_sg", 2.3, "nvarc", "no_sg")]
    result = {}
    for name, hours, policy, pipeline in specs:
        row = row_for(curves, proxy, 16, 370, hours, pipeline)
        result[name] = {"hours": hours, "policy": policy, "pipeline": pipeline,
                        "reached": row["outputs_reached"], "answered": row["outputs_answered"],
                        "macro": expected(exposure(row), params, hours, policy, dose, slope),
                        "outputs": expected(exposure(row, "outputs"), params, hours, policy, dose, slope)}
    return result


def retain(bounds, key, value, witness):
    bound = bounds.setdefault(key, {"count": 0, "min": value, "max": value,
                                   "min_witness": witness, "max_witness": witness})
    bound["count"] += 1
    if value < bound["min"]:
        bound["min"], bound["min_witness"] = value, witness
    if value > bound["max"]:
        bound["max"], bound["max_witness"] = value, witness


def profile(curves):
    """Finite sensitivity grid, with no prior weights or confidence interpretation."""
    grid = {"proxy": [60, 80, 120], "historical_rate": [264, 328],
            "n_top2": [0.27, 0.29, 0.31], "n_top1_fraction": [0.8, 0.9, 1.0],
            # Intersection of +/-2 points around both baseline replicates.
            "baseline_mean": [0.3661, 0.37775, 0.3894],
            "followup_mean": [0.3203, 0.3403, 0.3603],
            "followup_rate": [(6 / 97) * 0.75 / (133 / 161),
                              (8 / 97) / (133 / 161),
                              (10 / 97) * 1.25 / (133 / 161)],
            "fast_quality": [0.75, 0.95, 1.0], "quality_slope": [0, 1],
            "early_exponent": [0.25, 1.0, 1.5], "early_boost": [1, 1.5, 2],
            "coverage_overlap": [-1, 0, 1], "choice_low_fraction": [0.1, 0.3, 0.5],
            "choice_low_ratio": [0, 0.25, 1]}
    bounds, fits, attempted, rejected_forecasts = {}, [], 0, 0
    names = ["proxy", "historical_rate", "n_top2", "n_top1_fraction",
             "baseline_mean", "followup_mean", "followup_rate"]
    for values in itertools.product(*(grid[n] for n in names)):
        assumed = dict(zip(names, values))
        attempted += 1
        proxy, rate, n2, fraction, s_n, s_f, f = values
        no_sg = exposure(row_for(curves, proxy, 32, rate, 5, "no_sg"))
        sg = exposure(row_for(curves, proxy, 32, rate, 5))
        try:
            params = calibrate(no_sg, sg, s_n, s_f, fraction * n2, n2, f)
        except ValueError:
            continue
        fits.append({"assumptions": assumed, "parameters": asdict(params)})
        retain(bounds, "p_direct", params.p_direct, assumed)
        retain(bounds, "q_n", params.q_n, assumed)
        for fast_quality, slope in itertools.product(grid["fast_quality"], grid["quality_slope"]):
            dose = Dose(fast_quality=fast_quality)
            witness = {**assumed, "fast_quality": fast_quality, "quality_slope": slope,
                       "parameters": asdict(params)}
            e_fast = exposure(row_for(curves, proxy, 16, 370, 2.3))
            e_zero = exposure(row_for(curves, proxy, 16, 370, 0))
            e_full = exposure(row_for(curves, proxy, 16, 370, 5))
            try:
                fast = expected(e_fast, params, 2.3, dose=dose, quality_slope=slope)["score"]
                zero = expected(e_zero, params, 0, "followup", dose, slope)["score"]
                full = expected(e_full, params, 5, dose=dose, quality_slope=slope)["score"]
                fast_f = expected(e_fast, params, 2.3, "followup", dose, slope)["score"]
            except ValueError:
                rejected_forecasts += 1
                continue
            for key, value in [("n16_fast_nvarc", fast), ("n16_zero_followup", zero),
                               ("n16_full_nvarc", full), ("fast_minus_zero", fast - zero),
                               ("fast_minus_full", fast - full), ("slot_n_minus_f", fast - fast_f)]:
                retain(bounds, key, value, witness)
            for exponent, boost, overlap in itertools.product(grid["early_exponent"], grid["early_boost"], grid["coverage_overlap"]):
                partial_dose = replace(dose, early_exponent=exponent, early_quality_boost=boost, overlap=overlap)
                try:
                    one = expected(exposure(row_for(curves, proxy, 16, 370, 1)), params, 1,
                                   dose=partial_dose, quality_slope=slope)["score"]
                except ValueError:
                    rejected_forecasts += 1
                    continue
                partial_witness = {**witness, "dose": asdict(partial_dose)}
                retain(bounds, "n16_one_nvarc", one, partial_witness)
                retain(bounds, "one_minus_fast", one - fast, partial_witness)
            for low_fraction, low_ratio in itertools.product(grid["choice_low_fraction"], grid["choice_low_ratio"]):
                try:
                    choice = expected(e_fast, params, 2.3, "choice", dose, slope,
                                      low_fraction, low_ratio)["score"]
                except ValueError:
                    rejected_forecasts += 1
                    continue
                choice_witness = {**witness, "low_fraction": low_fraction, "low_ratio": low_ratio}
                retain(bounds, "n16_fast_choice", choice, choice_witness)
                retain(bounds, "choice_minus_nvarc", choice - fast, choice_witness)
    return {"grid": grid, "attempted_calibrations": attempted, "accepted_calibrations": len(fits),
            "rejected_forecasts_infeasible_joint": rejected_forecasts, "bounds": bounds, "fits": fits,
            "warning": "Min/max over a declared finite assumption grid; neither a posterior nor a confidence interval."}


def analyze(curves):
    no_sg = exposure(row_for(curves, 80, 32, 264, 5, "no_sg"))
    sg = exposure(row_for(curves, 80, 32, 264, 5))
    params = calibrate(no_sg, sg)
    pred = predictions(curves, params)
    fit_n = expected(no_sg, params, 5)["score"]
    fit_f = expected(sg, params, 5, "followup")["score"]
    anchors = [{"anchor": "NVARC only", "observed": 0.29, "fitted": params.n_top2},
               {"anchor": "fp32 replicate 1", "observed": 0.3694, "fitted": fit_n},
               {"anchor": "fp32 replicate 2", "observed": 0.3861, "fitted": fit_n},
               {"anchor": "chain + second guess", "observed": 0.3403, "fitted": fit_f}]
    for anchor in anchors:
        anchor["residual_points"] = 100 * (anchor["fitted"] - anchor["observed"])
        if abs(anchor["residual_points"]) > 2 + 1e-10:
            raise ValueError("central fit fails requested tolerance")
    streams = []
    for n, rate in [(12, 308), (16, 370), (18, 395), (32, 264), (32, 328)]:
        for hours, policy in [(0, "followup"), (1, "nvarc"), (2.3, "nvarc"), (5, "nvarc")]:
            row = row_for(curves, 80, n, rate, hours)
            streams.append({"streams": n, "tok_s": rate, "hours": hours,
                            "reached": row["outputs_reached"]["mean"],
                            "score": expected(exposure(row), params, hours, policy)["score"]})
    runtime_sensitivity = []
    for rate in (308, 328, 370):
        row = row_for(curves, 80, 16, rate, 2.3)
        runtime_sensitivity.append({"tok_s": rate, "reached": row["outputs_reached"]["mean"],
                                    "score": expected(exposure(row), params, 2.3)["score"]})
    one = exposure(row_for(curves, 80, 16, 370, 1))
    # Linear in coverage when banked quality and overlap are fixed.
    one_without = expected(one, params, 0)["score"]
    one_complete = expected(one, params, 2.3)["score"]
    fast = pred["n16_fast_nvarc"]["macro"]["score"]
    required_coverage = (fast - one_without) / (one_complete - one_without)
    duplicate = expected(exposure(row_for(curves, 80, 16, 370, 2.3)), params, 2.3,
                         duplicate_wrong_rate=0.1)["score"]
    fast_exposure = exposure(row_for(curves, 80, 16, 370, 2.3))
    fast_direct = fast_exposure.first * params.p_direct
    fast_n_mass = ((1 - fast_exposure.first) * params.n_top2
                   + fast_exposure.first * (1 - params.p_direct) * params.q_n)
    sg_with_n = expected(sg, params, 5)["score"]
    return {"schema": "task-c6-score-model-v1", "parameters": asdict(params),
            "dose": asdict(Dose()), "correlation": params.correlation(),
            "anchors": anchors, "historical_exposure": {"no_sg": asdict(no_sg), "sg": asdict(sg)},
            "predictions": pred, "stream_table": streams, "runtime_sensitivity": runtime_sensitivity,
            "one_hour_break_even_coverage": required_coverage,
            "historical_sg_with_n_score": sg_with_n,
            "historical_coverage_cost_points": 100 * (fit_n - sg_with_n),
            "historical_displacement_cost_points": 100 * (sg_with_n - fit_f),
            "fast_quality_break_even_full": (pred["n16_full_nvarc"]["macro"]["score"] - fast_direct) / fast_n_mass,
            "fast_quality_break_even_zero": (pred["n16_zero_followup"]["macro"]["score"] - fast_direct) / fast_n_mass,
            "fast_followup_policy_score": expected(fast_exposure, params, 2.3, "followup")["score"],
            "fast_duplicate_10pct_score": duplicate, "profile": profile(curves)}


def markdown(result):
    lines = ["Calibrated parameters (probabilities):", "", "| parameter | value |", "|---|---:|"]
    for name, value in {**result["parameters"], **result["correlation"]}.items():
        lines.append(f"| {name} | {value:.6f} |")
    lines += ["", "| calibration anchor | observed | fitted | residual points |", "|---|---:|---:|---:|"]
    for row in result["anchors"]:
        lines.append(f"| {row['anchor']} | {100*row['observed']:.2f} | {100*row['fitted']:.3f} | {row['residual_points']:+.3f} |")
    lines += ["", "Forecasts: conditional expected task-macro pass@2; envelopes are finite assumption ranges.", "",
              "| scenario | NVARC h | reached (p05-p95) | valid first | expected | output-weighted | assumption envelope |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, row in result["predictions"].items():
        r = row["reached"]
        bound = result["profile"]["bounds"].get(name)
        interval = f"{100*bound['min']:.2f}-{100*bound['max']:.2f}" if bound else "not profiled"
        lines.append(f"| {name} | {row['hours']:g} | {r['mean']:.2f} ({r['p05']:.0f}-{r['p95']:.0f}) "
                     f"| {row['answered']['mean']:.2f} | {100*row['macro']['score']:.2f} "
                     f"| {100*row['outputs']['score']:.2f} | {interval} |")
    lines += ["", "| streams | tok/s | NVARC h | reached | expected score |", "|---:|---:|---:|---:|---:|"]
    for row in result["stream_table"]:
        lines.append(f"| {row['streams']} | {row['tok_s']:g} | {row['hours']:g} | {row['reached']:.2f} | {100*row['score']:.2f} |")
    lines += ["", "| paired comparison | min points | max points |", "|---|---:|---:|"]
    for name in ("fast_minus_zero", "fast_minus_full", "slot_n_minus_f", "one_minus_fast", "choice_minus_nvarc"):
        b = result["profile"]["bounds"][name]
        lines.append(f"| {name} | {100*b['min']:+.2f} | {100*b['max']:+.2f} |")
    lines += ["", "| n16 aggregate tok/s | fast-pass reached | expected score |", "|---:|---:|---:|"]
    for row in result["runtime_sensitivity"]:
        lines.append(f"| {row['tok_s']} | {row['reached']:.2f} | {100*row['score']:.2f} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        safe_path(args.curves)
        safe_path(args.out)
        curves = json.loads(args.curves.read_text())
        result = analyze(curves)
        result["curve_sha256"] = hashlib.sha256(args.curves.read_bytes()).hexdigest()
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "analysis.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        (args.out / "tables.md").write_text(markdown(result))
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(markdown(result))


if __name__ == "__main__":
    main()
