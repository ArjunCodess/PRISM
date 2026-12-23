"""Round 4 WP5: fixed-workload review queues, cost curves and prevalence scenarios.

Everything here reads saved ranking scores; nothing is fitted (``docs/R4_UTILITY.md``). The study
is retrospective. A queue reviews ceil(budget x n) events of every outer block. Events tied at the
cut are counted in expectation over a random order, as in ``r4_metrics.review_found``; the queue
that would actually be issued breaks ties by ascending event ID.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import r4_metrics as M


def _blocks(fold) -> list[np.ndarray]:
    fold = np.asarray(fold)
    return [np.flatnonzero(fold == f) for f in np.unique(fold)]


def _quota(size: np.ndarray, budget: float, exact: bool) -> np.ndarray:
    """Reviews per weight row. ``exact`` is the protocol's ceil; otherwise a fractional share."""
    if budget == 0:
        return np.zeros_like(size)
    if not exact:
        return budget * size
    return M.review_count(np.rint(size).astype(np.int64), budget).astype(float)


def found_draws(score, positive, fold, weights, budgets, exact: bool = True) -> np.ndarray:
    """High events in the queue, per weight row and budget (rows x budgets), summed over blocks.

    ``weights`` holds event multiplicities (bootstrap) or prevalence weights (with
    ``exact=False``). Tied events share the slots left at the cut.
    """
    score = np.asarray(score, dtype=float)
    positive = np.asarray(positive, dtype=float)
    weights = np.atleast_2d(np.asarray(weights, dtype=float))
    result = np.zeros((weights.shape[0], len(budgets)))
    for where in _blocks(fold):
        order = where[np.argsort(-score[where], kind="stable")]
        ranked = score[order]
        starts = np.flatnonzero(np.r_[True, ranked[1:] != ranked[:-1]])
        chosen = weights[:, order]
        size = np.add.reduceat(chosen, starts, axis=1)
        hits = np.add.reduceat(chosen * positive[order], starts, axis=1)
        before = np.cumsum(size, axis=1) - size
        total = size.sum(axis=1)
        for column, budget in enumerate(budgets):
            quota = _quota(total, budget, exact)
            taken = np.clip(quota[:, None] - before, 0, size)
            share = np.divide(taken, size, out=np.zeros_like(size), where=size > 0)
            result[:, column] += (share * hits).sum(axis=1)
    return result


def reviewed_count(fold, budget: float) -> int:
    if budget == 0:
        return 0
    return int(sum(M.review_count(where.size, budget) for where in _blocks(fold)))


def queue_positions(score, fold, event_id) -> np.ndarray:
    """Zero-based place of each event in its block's queue: score first, then event ID."""
    score, event_id = np.asarray(score, dtype=float), np.asarray(event_id)
    position = np.empty(score.size, dtype=np.int64)
    for where in _blocks(fold):
        order = where[np.lexsort((event_id[where], -score[where]))]
        position[order] = np.arange(where.size)
    return position


def queue_mask(score, fold, event_id, budget: float) -> np.ndarray:
    """The queue that would be issued: exactly ceil(budget x n) events in every block."""
    fold = np.asarray(fold)
    position = queue_positions(score, fold, event_id)
    mask = np.zeros(position.size, dtype=bool)
    if budget == 0:
        return mask
    for where in _blocks(fold):
        mask[where] = position[where] < int(M.review_count(where.size, budget))
    return mask


def tie_summary(score, positive, fold, event_id, budget: float) -> dict:
    """High events captured over every way to break the ties at the cut."""
    score, positive = np.asarray(score, dtype=float), np.asarray(positive, dtype=bool)
    mask = queue_mask(score, fold, event_id, budget)
    low = high = expected = 0.0
    tied_events = slots_from_ties = 0
    for where in _blocks(fold):
        taken = int(mask[where].sum())
        if not taken:
            continue
        values, hit = score[where], positive[where]
        cut = np.sort(values)[::-1][taken - 1]
        above, tied = values > cut, values == cut
        slots, size = taken - int(above.sum()), int(tied.sum())
        tied_high, base = int((tied & hit).sum()), int((above & hit).sum())
        low += base + max(0, slots - (size - tied_high))
        high += base + min(tied_high, slots)
        expected += base + slots * tied_high / size
        if size > slots:  # an ordering choice exists
            tied_events += size
            slots_from_ties += slots
    return {
        "expected": float(expected),
        "event_id_order": int((mask & positive).sum()),
        "min": int(low),
        "max": int(high),
        "events_tied_at_cut": tied_events,
        "slots_filled_from_ties": slots_from_ties,
    }


# Costs.


def cost_per_1000(
    found: float,
    reviewed: int,
    positives: int,
    events: int,
    fn_ratio: float,
    review_cost: float,
    detect: float = 1.0,
    false_action: float = 1.0,
) -> float:
    """Cost per 1,000 events in units of one false-positive action.

    A high event is avoided as a miss only if it is queued and the reviewer confirms it (probability
    ``detect``). A queued low event leads to a needless action with probability ``false_action``.
    """
    missed = positives - detect * found
    needless = false_action * (reviewed - found)
    return 1000.0 * (fn_ratio * missed + needless + review_cost * reviewed) / events


def break_even_ratio(
    extra_reviews: float,
    extra_found: float,
    review_cost: float,
    detect: float = 1.0,
    false_action: float = 1.0,
) -> float | None:
    """Smallest false-negative/false-positive cost ratio at which a larger queue pays off.

    ``None`` if the extra reviews find nothing, so that no ratio justifies them.
    """
    gain = detect * extra_found
    if gain <= 0:
        return None
    cost = review_cost * extra_reviews + false_action * (extra_reviews - extra_found)
    return float(cost / gain)


def reviewer_modes(accuracies: Sequence[float]) -> dict[str, tuple[float, float]]:
    """(detect, false_action) per mode. ``referral_is_action`` makes every referral an action."""
    modes = {"referral_is_action": (1.0, 1.0)}
    for p in accuracies:
        modes[f"reviewer_{p:g}"] = (float(p), float(1.0 - p))
    return modes


# Queue analysis.


def _ci(estimate: float, values: np.ndarray) -> dict:
    summary = M.summarize_draws(float(estimate), np.round(values, 9))
    return {"ci": summary["ci"], "p_value": summary["p_value"]}


def _bootstrap_found(scores, positive, fold, budgets, draws, seed, stratified) -> dict:
    """Draws x budgets of high events found, per ranking, on common resamples."""
    parts: dict = {name: [] for name in scores}
    y = np.where(np.asarray(positive, dtype=bool), M.HIGH_RISK_THRESHOLD, -30.0)
    strata = M.bootstrap_strata(y, fold, stratified)
    for weights in M.event_weights(strata, draws, seed):
        for name, score in scores.items():
            parts[name].append(found_draws(score, positive, fold, weights, budgets))
    return {name: np.concatenate(value) for name, value in parts.items()}


def queue_analysis(
    scores: Mapping[str, np.ndarray],
    positive,
    fold,
    event_id,
    budgets: Sequence[float],
    contrasts: Sequence[Sequence[str]],
    draws: int,
    seed: int,
) -> dict:
    """Every ranking at every budget, with paired event-level bootstrap intervals."""
    positive = np.asarray(positive, dtype=bool)
    events, positives = positive.size, int(positive.sum())
    ones = np.ones((1, events))
    point = {n: found_draws(s, positive, fold, ones, budgets)[0] for n, s in scores.items()}
    strat = _bootstrap_found(scores, positive, fold, budgets, draws, seed, True)
    plain = _bootstrap_found(scores, positive, fold, budgets, draws, seed, False)
    result: dict = {"events": events, "positives": positives, "budgets": {}}
    for column, budget in enumerate(budgets):
        reviewed = reviewed_count(fold, budget)
        rankings = {}
        for name, score in scores.items():
            found = float(point[name][column])
            interval = _ci(found, strat[name][:, column])["ci"]
            rankings[name] = {
                "found": found,
                "found_ci": interval,
                "false_referrals": reviewed - found,
                "false_referrals_ci": [reviewed - interval[1], reviewed - interval[0]],
                "recall": found / positives if positives else None,
                "precision": found / reviewed if reviewed else None,
                "reviews_per_found": reviewed / found if found else None,
                "ties": tie_summary(score, positive, fold, event_id, budget),
            }
        differences = {}
        for challenger, comparator in contrasts:
            estimate = float(point[challenger][column] - point[comparator][column])
            entry = {"found_difference": estimate}
            for label, values in (("stratified", strat), ("unstratified", plain)):
                drawn = values[challenger][:, column] - values[comparator][:, column]
                entry[label] = _ci(estimate, drawn)
            differences[f"{challenger}_minus_{comparator}"] = entry
        result["budgets"][f"{budget:g}"] = {
            "reviewed": reviewed,
            "rankings": rankings,
            "contrasts": differences,
        }
    result["marginal"] = {}
    ordered = sorted(budgets)
    for name in scores:
        steps = []
        for small, large in zip(ordered[:-1], ordered[1:], strict=True):
            extra = reviewed_count(fold, large) - reviewed_count(fold, small)
            gain = float(point[name][budgets.index(large)] - point[name][budgets.index(small)])
            steps.append(
                {
                    "from": small,
                    "to": large,
                    "extra_reviews": extra,
                    "extra_found": gain,
                    "extra_reviews_per_extra_found": extra / gain if gain > 0 else None,
                }
            )
        result["marginal"][name] = steps
    return result


def reviewer_table(queue: dict, accuracies: Sequence[float]) -> dict:
    """Events confirmed by an imperfect reviewer. Linear in p, so intervals scale with p."""
    table: dict = {}
    for budget, entry in queue["budgets"].items():
        rows = {}
        for p in accuracies:
            rows[f"{p:g}"] = {
                "detected": {
                    name: {
                        "value": p * r["found"],
                        "ci": [p * v for v in r["found_ci"]],
                        "needless_actions": (1 - p) * r["false_referrals"],
                    }
                    for name, r in entry["rankings"].items()
                },
                "detected_difference": {
                    name: {
                        "value": p * c["found_difference"],
                        "ci": [p * v for v in c["stratified"]["ci"]],
                    }
                    for name, c in entry["contrasts"].items()
                },
            }
        table[budget] = rows
    return table


def cost_analysis(
    scores: Mapping[str, np.ndarray], positive, fold, queue: dict, costs: dict, primary: float
) -> dict:
    """Cost curves over the prespecified grid. Point estimates on the evaluated events.

    At equal workload a cost difference between two rankings is minus the difference in events
    found times ``detect x ratio + false_action``, so no positive cost can change its sign.
    """
    positive = np.asarray(positive, dtype=bool)
    events, positives = positive.size, int(positive.sum())
    budgets = costs["curve_budgets"]
    ratios = costs["false_negative_to_false_positive"]
    review = costs["review_to_false_positive"]
    modes = reviewer_modes(costs["reviewer_accuracy"])
    ones = np.ones((1, events))
    found = {n: found_draws(s, positive, fold, ones, budgets)[0] for n, s in scores.items()}
    reviewed = [reviewed_count(fold, b) for b in budgets]

    curves = {
        name: [
            {"budget": b, "reviewed": k, "found": float(f)}
            for b, k, f in zip(budgets, reviewed, values, strict=True)
        ]
        for name, values in found.items()
    }
    best: dict = {}
    for mode, (detect, false_action) in modes.items():
        best[mode] = {}
        for review_cost in review:
            rows = {}
            for name, values in found.items():
                chosen = []
                for ratio in ratios:
                    cost = [
                        cost_per_1000(
                            f, k, positives, events, ratio, review_cost, detect, false_action
                        )
                        for k, f in zip(reviewed, values, strict=True)
                    ]
                    i = int(np.argmin(cost))  # ties go to the smaller queue
                    chosen.append([budgets[i], cost[i]])
                rows[name] = chosen
            best[mode][f"{review_cost:g}"] = rows

    at_primary = queue["budgets"][f"{primary:g}"]
    differences: dict = {}
    for contrast, entry in at_primary["contrasts"].items():
        low, high = entry["stratified"]["ci"]
        differences[contrast] = {
            mode: [
                {
                    "ratio": ratio,
                    "cost_difference_per_1000": -1000.0
                    * entry["found_difference"]
                    * (detect * ratio + false_action)
                    / events,
                    "ci": [
                        -1000.0 * v * (detect * ratio + false_action) / events for v in (high, low)
                    ],
                }
                for ratio in ratios
            ]
            for mode, (detect, false_action) in modes.items()
        }

    k = budgets.index(primary)
    steps = {}
    for name, values in found.items():
        steps[name] = {
            f"{review_cost:g}": {
                "from_no_review": break_even_ratio(
                    reviewed[k], float(values[k]), review_cost, 1.0, 1.0
                ),
                "from_primary_to_next": break_even_ratio(
                    reviewed[k + 1] - reviewed[k],
                    float(values[k + 1] - values[k]),
                    review_cost,
                    1.0,
                    1.0,
                ),
            }
            for review_cost in review
        }
    return {
        "ratios": ratios,
        "curves": curves,
        "cheapest_budget": best,
        "difference_at_primary_budget": differences,
        "break_even_ratio_referral_is_action": steps,
    }


# Prevalence scenario.


def prevalence_factors(positive, target: float) -> np.ndarray:
    """Weights that give the positives a share ``target`` and leave the total unchanged."""
    positive = np.asarray(positive, dtype=bool)
    share = positive.mean()
    if not 0 < share < 1 or not 0 < target < 1:
        raise ValueError("both classes and a target prevalence inside (0, 1) are required")
    return np.where(positive, target / share, (1 - target) / (1 - share))


def prevalence_scenario(
    scores: Mapping[str, np.ndarray],
    positive,
    fold,
    budgets: Sequence[float],
    targets: Mapping[str, float],
    contrasts: Sequence[Sequence[str]],
    draws: int,
    seed: int,
) -> dict:
    """Label-shift scenario: class-conditional score distributions held, prevalence changed.

    Budgets are fractional shares of the reweighted block. Counts are per 1,000 events.
    """
    positive = np.asarray(positive, dtype=bool)
    y = np.where(positive, M.HIGH_RISK_THRESHOLD, -30.0)
    strata = M.bootstrap_strata(y, fold, True)
    factors = {label: prevalence_factors(positive, value) for label, value in targets.items()}
    point = {
        label: {
            name: found_draws(score, positive, fold, factor, budgets, exact=False)[0]
            for name, score in scores.items()
        }
        for label, factor in factors.items()
    }
    parts: dict = {label: {name: [] for name in scores} for label in targets}
    masses: dict = {label: [] for label in targets}
    for weights in M.event_weights(strata, draws, seed):
        for label, factor in factors.items():
            scaled = weights * factor
            masses[label].append(scaled @ positive.astype(float))
            for name, score in scores.items():
                parts[label][name].append(
                    found_draws(score, positive, fold, scaled, budgets, exact=False)
                )
    result = {"source_prevalence": float(positive.mean()), "targets": {}}
    for label, target in targets.items():
        total = float(factors[label][positive].sum())
        drawn = {name: np.concatenate(value) for name, value in parts[label].items()}
        mass = np.concatenate(masses[label])
        rows = {}
        for column, budget in enumerate(budgets):
            recall = {name: float(v[column] / total) for name, v in point[label].items()}
            differences = {}
            for challenger, comparator in contrasts:
                gain = recall[challenger] - recall[comparator]
                values = (drawn[challenger][:, column] - drawn[comparator][:, column]) / mass
                differences[f"{challenger}_minus_{comparator}"] = {
                    "recall_difference": gain,
                    "recall_difference_ci": _ci(gain, values)["ci"],
                    "found_difference_per_1000": 1000 * target * gain,
                    "found_difference_per_1000_ci": [
                        1000 * target * v for v in _ci(gain, values)["ci"]
                    ],
                }
            rows[f"{budget:g}"] = {"recall": recall, "contrasts": differences}
        result["targets"][label] = {"prevalence": float(target), "budgets": rows}
    return result
