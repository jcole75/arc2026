"""A two-slot probability model, conditional on simulator answer availability.

Probabilities are per test output, weighted equally within each task for the
leaderboard proxy. NVARC and the 27B need not be independent: q_n explicitly
means P(NVARC top answer correct | valid 27B first answer is wrong).
"""
from __future__ import annotations

from dataclasses import dataclass
import math


def probability(value: float, name: str) -> float:
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a finite probability")
    return value


@dataclass(frozen=True)
class Exposure:
    first: float
    second: float
    offline_first_accuracy: float

    def __post_init__(self):
        for name in ("first", "second", "offline_first_accuracy"):
            probability(getattr(self, name), name)
        if self.second > self.first:
            raise ValueError("a follow-up requires a valid first answer")


@dataclass(frozen=True)
class Parameters:
    p_direct: float
    n_top1: float
    n_top2: float
    q_n: float
    q_followup: float
    reference_offline_accuracy: float

    def __post_init__(self):
        for name, value in vars(self).items():
            probability(value, name)
        if self.n_top1 > self.n_top2:
            raise ValueError("NVARC pass@1 cannot exceed pass@2")
        self.check_joint(self.p_direct, self.n_top1, self.q_n)

    @staticmethod
    def check_joint(p: float, n: float, q: float):
        # Remaining NVARC correctness mass must fit in D-correct outputs.
        remainder = n - (1 - p) * q
        if remainder < -1e-10 or remainder > p + 1e-10:
            raise ValueError("infeasible NVARC/27B joint correctness probabilities")

    def correlation(self) -> dict:
        joint = self.n_top1 - (1 - self.p_direct) * self.q_n
        denominator = math.sqrt(self.n_top1 * (1 - self.n_top1)
                                * self.p_direct * (1 - self.p_direct))
        return {"n_given_direct_correct": joint / self.p_direct if self.p_direct else None,
                "n_given_direct_wrong": self.q_n,
                "failure_lift": self.q_n / self.n_top1 if self.n_top1 else None,
                "correctness_pearson": (joint - self.n_top1 * self.p_direct) / denominator
                if denominator else None}


@dataclass(frozen=True)
class Dose:
    fast_hours: float = 2.3
    full_hours: float = 5.0
    fast_quality: float = 0.95
    early_exponent: float = 1.0
    early_quality_boost: float = 1.0
    overlap: float = 0.0

    def __post_init__(self):
        values = list(vars(self).values())
        if not all(math.isfinite(x) for x in values):
            raise ValueError("dose settings must be finite")
        if not 0 < self.fast_hours < self.full_hours or self.early_exponent <= 0:
            raise ValueError("invalid NVARC time curve")
        probability(self.fast_quality, "fast_quality")
        if self.early_quality_boost < 1 or not -1 <= self.overlap <= 1:
            raise ValueError("invalid early quality or coverage overlap")

    def at(self, hours: float) -> tuple[float, float]:
        if not math.isfinite(hours) or hours < 0:
            raise ValueError("NVARC hours must be finite and nonnegative")
        if hours >= self.full_hours:
            return 1.0, 1.0
        if hours >= self.fast_hours:
            weight = (hours - self.fast_hours) / (self.full_hours - self.fast_hours)
            return 1.0, self.fast_quality + weight * (1 - self.fast_quality)
        fraction = hours / self.fast_hours
        coverage = fraction ** self.early_exponent
        quality = self.fast_quality * (1 + (self.early_quality_boost - 1) * (1 - fraction))
        # Easy outputs may be better within an early bank, but the partial
        # bank cannot contain more total correct N answers than the fast bank.
        if coverage:
            quality = min(quality, self.fast_quality / coverage)
        return coverage, quality


def coverage_joint(a: float, c: float, overlap: float = 0) -> float:
    """Overlap of valid D and banked N: independence at 0, Frechet ends at +/-1."""
    probability(a, "direct coverage")
    probability(c, "NVARC coverage")
    if not math.isfinite(overlap) or not -1 <= overlap <= 1:
        raise ValueError("overlap must be in [-1, 1]")
    independent = a * c
    distance = min(a, c) - independent if overlap >= 0 else independent - max(0, a + c - 1)
    return independent + overlap * distance


def shifted_accuracy(p: float, offline: float, reference: float, slope: float) -> float:
    """Slope 0: constant hidden per-answer quality; 1: transfer offline odds drift."""
    if not math.isfinite(slope) or not 0 <= slope <= 1:
        raise ValueError("quality slope must be in [0, 1]")
    if slope == 0 or p in (0, 1):
        return p
    if not 0 < offline < 1 or not 0 < reference < 1:
        raise ValueError("odds transfer requires interior offline probabilities")
    odds = p / (1 - p) * ((offline / (1 - offline)) / (reference / (1 - reference))) ** slope
    return odds / (1 + odds)


def expected(exposure: Exposure, parameters: Parameters, hours: float,
             policy: str = "nvarc", dose: Dose = Dose(), quality_slope: float = 0,
             low_fraction: float = 0.30, low_ratio: float = 0.25,
             duplicate_wrong_rate: float = 0) -> dict:
    """Expected pass@2; F fills missing N and optionally wrong-grid duplicates.

    For 'choice', bottom low_fraction of KGMon is assigned F when available.
    Actual N correctness in that bin is low_ratio * q_n. This is an assumption
    about hidden calibration of confidence, never an oracle selector.
    """
    if policy not in ("nvarc", "followup", "choice"):
        raise ValueError("unknown slot policy")
    for value, name in [(low_fraction, "low_fraction"), (low_ratio, "low_ratio"),
                        (duplicate_wrong_rate, "duplicate_wrong_rate")]:
        probability(value, name)
    if low_fraction == 1:
        raise ValueError("choice requires a nonempty high-confidence bin")
    a, b = exposure.first, exposure.second
    c, quality = dose.at(hours)
    p = shifted_accuracy(parameters.p_direct, exposure.offline_first_accuracy,
                         parameters.reference_offline_accuracy, quality_slope)
    n1, n2, q = (parameters.n_top1 * quality, parameters.n_top2 * quality,
                 parameters.q_n * quality)
    for value, name in [(n1, "dose top1"), (n2, "dose top2"), (q, "dose q_n")]:
        probability(value, name)
    if c:
        parameters.check_joint(p, n1, q)
    z = coverage_joint(a, c, dose.overlap)
    r = b / a if a else 0
    f = parameters.q_followup
    first = a * p
    n_only = (c - z) * n2
    # Same availability rate for F inside/outside the N bank is assumed.
    unbanked_followup = (a - z) * (1 - p) * r * f
    n_no_followup = z * (1 - p) * (1 - r) * q
    if policy == "followup":
        selected = f
    elif policy == "choice":
        q_low = q * low_ratio
        q_high = (q - low_fraction * q_low) / (1 - low_fraction)
        probability(q_high, "high-bin NVARC correctness")
        selected = (1 - low_fraction) * q_high + low_fraction * f
    else:
        selected = q
    # Conservative default zero. Optional rescue assumes N/F correctness
    # independent conditional on D being wrong; correctness itself deduplicates.
    duplicate = duplicate_wrong_rate * (1 - q) * f
    if policy == "nvarc":
        selected += duplicate
    elif policy == "choice":
        selected += (1 - low_fraction) * duplicate_wrong_rate * (1 - q_high) * f
    banked_slot2 = z * (1 - p) * r * selected + n_no_followup
    score = first + n_only + unbanked_followup + banked_slot2
    probability(score, "expected score")
    return {"score": score, "direct_first": first, "nvarc_only": n_only,
            "followup_without_nvarc": unbanked_followup, "banked_slot2": banked_slot2,
            "p_direct": p, "n_coverage": c, "n_quality": quality,
            "coverage_joint": z, "q_n": q,
            "choice_q_low": q * low_ratio if policy == "choice" else None}


def calibrate(no_followup: Exposure, with_followup: Exposure,
              baseline_score: float = 0.37775, followup_score: float = 0.3403,
              n_top1: float = 0.27, n_top2: float = 0.29,
              q_followup: float = (8 / 97) / (133 / 161)) -> Parameters:
    """Solve two linear equations in p_D and v=(1-p_D)*q_n, given nuisance inputs.

    Historical baseline has one D candidate plus N; follow-up uses F before N
    but retains N when F is missing. The two pipelines have different coverage.
    The observed baseline replicates share one expectation, not two fitted rates.
    """
    for score in (baseline_score, followup_score):
        probability(score, "calibration score")
    a0, a1, b1 = no_followup.first, with_followup.first, with_followup.second
    if no_followup.second:
        raise ValueError("baseline must exclude follow-up costs/candidates")
    rhs0 = baseline_score - (1 - a0) * n_top2
    rhs1 = followup_score - (1 - a1) * n_top2 - b1 * q_followup
    determinant = a0 * ((a1 - b1) - (a1 - b1 * q_followup))
    if abs(determinant) < 1e-12:
        raise ValueError("calibration has no identifiable slot-displacement exposure")
    p = (rhs0 * (a1 - b1) - a0 * rhs1) / determinant
    v = (a0 * rhs1 - rhs0 * (a1 - b1 * q_followup)) / determinant
    if not 0 <= p < 1:
        raise ValueError("infeasible direct accuracy from calibration")
    return Parameters(p, n_top1, n_top2, v / (1 - p), q_followup,
                      no_followup.offline_first_accuracy)
