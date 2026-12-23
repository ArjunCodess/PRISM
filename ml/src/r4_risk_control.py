"""Round 4 WP5: choose a review threshold with a bound on missed high-risk events.

A *family* is a boolean matrix (rules x events) of nested review rules, ordered from the least to
the most burdensome, whose last row refers every event. A rule is chosen from calibration events
only. Its risk is the probability that a high-risk event is not reviewed.

* ``empirical``: least burdensome rule whose observed miss rate is at most the target. No bound.
* ``bonferroni``: one-sided Clopper-Pearson bound at level delta / m for all m rules short of
  referring everyone, valid simultaneously.
* ``sequential``: the same bound at level delta, testing from the most burdensome rule downwards
  and stopping at the first failure. Valid without a penalty because the rules are nested and
  their order is fixed before calibration.

The bounds assume that calibration and deployment high-risk events are exchangeable and that the
rule family does not depend on the calibration labels. Referring everyone never counts as success:
if nothing short of it qualifies, the state is ``infeasible``.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import cache

import numpy as np
import r4_utility as U
from scipy.stats import beta, binom

METHODS = ("empirical", "bonferroni", "sequential")
FEASIBLE, INFEASIBLE = "feasible", "infeasible"


@cache
def upper_bound(misses: int, positives: int, delta: float) -> float:
    """One-sided (1 - delta) Clopper-Pearson upper bound on the miss probability."""
    if not 0 <= misses <= positives or not 0 < delta < 1:
        raise ValueError("need 0 <= misses <= positives and delta in (0, 1)")
    if misses == positives:
        return 1.0
    return float(beta.ppf(1 - delta, misses + 1, positives - misses))


def exact_interval(k: int, n: int, level: float = 0.95) -> list[float] | None:
    """Two-sided Clopper-Pearson interval of a proportion."""
    if n == 0:
        return None
    tail = (1 - level) / 2
    low = 0.0 if k == 0 else float(beta.ppf(tail, k, n - k + 1))
    high = 1.0 if k == n else float(beta.ppf(1 - tail, k + 1, n - k))
    return [low, high]


def min_positives(alpha: float, delta: float, tests: int = 1) -> int:
    """Independent positives needed to certify ``alpha`` with zero observed misses."""
    return math.ceil(math.log(delta / tests) / math.log(1 - alpha))


def calibration_split(event_id, fraction: float, seed: int) -> np.ndarray:
    """A label-free split by SHA-256 of seed and event ID. True marks calibration events."""
    ids = np.asarray(event_id, dtype=np.int64)
    if not 0 < fraction < 1:
        raise ValueError("fraction must lie in (0, 1)")
    keys = [hashlib.sha256(f"{seed}|risk-control|{int(i)}".encode()).digest() for i in ids]
    order = sorted(range(ids.size), key=keys.__getitem__)
    mask = np.zeros(ids.size, dtype=bool)
    mask[order[: round(fraction * ids.size)]] = True
    return mask


# Families.


def score_family(score, thresholds: Sequence[float], floor: float) -> tuple[list[str], np.ndarray]:
    """Review every event at or above a fixed score; then above the floor; then everyone."""
    score = np.asarray(score, dtype=float)
    ordered = sorted(thresholds, reverse=True)
    rows = [score >= t for t in ordered] + [score > floor, np.ones(score.size, dtype=bool)]
    return [f">= {t:g}" for t in ordered] + [f"> {floor:g}", "everyone"], np.array(rows)


def fraction_family(
    score, fold, event_id, fractions: Sequence[float]
) -> tuple[list[str], np.ndarray]:
    """Review the top share of each block; then everyone. The queue uses no label."""
    rows = [U.queue_mask(score, fold, event_id, q) for q in sorted(fractions)]
    rows.append(np.ones(len(np.asarray(score)), dtype=bool))
    return [f"top {q:g}" for q in sorted(fractions)] + ["everyone"], np.array(rows)


def check_family(reviewed: np.ndarray) -> None:
    reviewed = np.asarray(reviewed, dtype=bool)
    if reviewed.ndim != 2 or len(reviewed) < 2:
        raise ValueError("a family needs at least one rule besides referring everyone")
    if (reviewed[:-1] & ~reviewed[1:]).any():
        raise ValueError("rules must be nested, from least to most burdensome")
    if not reviewed[-1].all():
        raise ValueError("the last rule must refer every event")


# Selection.


@dataclass(frozen=True)
class Selection:
    method: str
    state: str
    index: int | None  # None when infeasible
    reason: str | None
    calibration_positives: int
    calibration_misses: int | None
    bound: float | None  # None for empirical selection
    level: float | None  # per-test one-sided level of the bound

    def as_dict(self) -> dict:
        return asdict(self)


def choose(misses, positives: int, trivial, alpha: float, delta: float, method: str) -> Selection:
    """Apply a selection method to the miss counts of a family.

    ``trivial[i]`` marks a rule that reviews every calibration event. The last rule is one.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    if not 0 < alpha < 1 or not 0 < delta < 1:
        raise ValueError("alpha and delta must lie in (0, 1)")
    misses = [int(v) for v in misses]
    candidates = len(misses) - 1
    level = None
    if method != "empirical":
        level = delta / candidates if method == "bonferroni" else delta

    def bound(i):
        return None if level is None else upper_bound(misses[i], positives, level)

    chosen = None
    if positives and method == "sequential":
        for i in range(candidates - 1, -1, -1):
            if bound(i) > alpha:
                break
            chosen = i
    elif positives:
        for i in range(candidates):
            if (misses[i] / positives if level is None else bound(i)) <= alpha:
                chosen = i
                break
    if chosen is not None and not trivial[chosen]:
        return Selection(
            method, FEASIBLE, chosen, None, positives, misses[chosen], bound(chosen), level
        )
    if not positives:
        reason = "no high-risk event in the calibration partition"
    elif level is not None and upper_bound(0, positives, level) > alpha:
        needed = math.ceil(math.log(level) / math.log(1 - alpha))
        reason = f"{positives} calibration positives; even zero misses needs {needed} at this level"
    else:
        reason = "no rule short of referring every event meets the criterion"
    return Selection(method, INFEASIBLE, None, reason, positives, None, None, level)


def select(reviewed, positive, alpha: float, delta: float, method: str) -> Selection:
    """Choose a rule from calibration events. Pass calibration columns and labels only."""
    reviewed = np.asarray(reviewed, dtype=bool)
    positive = np.asarray(positive, dtype=bool)
    check_family(reviewed)
    if reviewed.shape[1] != positive.size:
        raise ValueError("one label per calibration event")
    misses = (~reviewed & positive).sum(axis=1)
    trivial = reviewed.all(axis=1)
    return choose(misses, int(positive.sum()), trivial, alpha, delta, method)


# Evaluation.


def evaluate_rule(reviewed, positive, baseline) -> dict:
    """One rule on evaluation events, against the baseline alert rule on the same events.

    Intervals of counts are those of an event bootstrap stratified by outcome (binomial).
    """
    reviewed = np.asarray(reviewed, dtype=bool)
    positive = np.asarray(positive, dtype=bool)
    baseline = np.asarray(baseline, dtype=bool)
    events, high = positive.size, int(positive.sum())
    found = int((reviewed & positive).sum())
    false = int((reviewed & ~positive).sum())
    gain = int((reviewed & ~baseline & positive).sum())
    lost = int((~reviewed & baseline & positive).sum())
    extra_reviews = int(reviewed.sum()) - int(baseline.sum())
    net = found - int((baseline & positive).sum())

    def count_interval(k, n):
        if n == 0:
            return None
        return [int(v) for v in binom.ppf([0.025, 0.975], n, k / n)]

    return {
        "events": events,
        "positives": high,
        "reviewed": int(reviewed.sum()),
        "workload_fraction": float(reviewed.mean()),
        "found": found,
        "misses": high - found,
        "miss_rate": (high - found) / high if high else None,
        "miss_rate_ci": exact_interval(high - found, high),
        "false_referrals": false,
        "false_referrals_ci": count_interval(false, events - high),
        "additional_found": gain,
        "additional_found_ci": count_interval(gain, high),
        "lost_against_baseline": lost,
        "additional_false_referrals": false - int((baseline & ~positive).sum()),
        "additional_reviews": extra_reviews,
        "reviews_per_additional_found": extra_reviews / net if net > 0 else None,
    }


def simulate(
    reviewed,
    positive,
    calibration_size: int,
    alpha: float,
    delta: float,
    draws: int,
    rng: np.random.Generator,
) -> dict:
    """Empirical coverage when the evaluated events are the whole population.

    Calibration samples are drawn with replacement, so exchangeability holds exactly and the true
    miss rate of every rule is its miss rate on all events. A violation is a selected rule whose
    true miss rate exceeds ``alpha``.
    """
    reviewed = np.asarray(reviewed, dtype=bool)
    positive = np.asarray(positive, dtype=bool)
    check_family(reviewed)
    events, high = positive.size, int(positive.sum())
    if not high:
        raise ValueError("the population needs a high-risk event")
    hits = reviewed[:, positive]
    true_miss = 1 - hits.mean(axis=1)
    workload = reviewed.mean(axis=1)
    trivial = reviewed.all(axis=1)
    first = np.argmax(hits, axis=0)  # least burdensome rule that reviews each positive
    share = np.bincount(first, minlength=len(reviewed)) / high
    sizes = rng.binomial(calibration_size, high / events, size=draws)
    counts = rng.multinomial(sizes, share)
    misses = sizes[:, None] - np.cumsum(counts, axis=1)
    result = {}
    for method in METHODS:
        chosen = []
        for row, n in zip(misses.tolist(), sizes.tolist(), strict=True):
            selection = choose(row, n, trivial, alpha, delta, method)
            if selection.state == FEASIBLE:
                chosen.append(selection.index)
        chosen = np.array(chosen, dtype=np.int64)
        violations = int((true_miss[chosen] > alpha).sum())
        result[method] = {
            "draws": draws,
            "feasible_fraction": chosen.size / draws,
            "violation_fraction": violations / draws,
            "violation_fraction_given_feasible": violations / chosen.size if chosen.size else None,
            "median_true_miss_rate": float(np.median(true_miss[chosen])) if chosen.size else None,
            "median_workload_fraction": float(np.median(workload[chosen])) if chosen.size else None,
        }
    return result
