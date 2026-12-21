"""Fixed-workload review benchmark for events the guarded policy calls low.

Reads tracked prediction arrays only. No model is refitted and no outcome enters a ranking.
"""

import argparse
import hashlib
import json
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np
from constants import HIGH_RISK_THRESHOLD

ROOT = Path(__file__).resolve().parents[2]
PREDICTIONS = ROOT / "ml/artifacts/fmts_review"
OUTPUT = ROOT / "experiments/review_budget.json"
REDRAW_SEEDS = (42, 43, 44, 45, 46)
SPLITS = {f"redraw_seed{seed}": f"esa_seed{seed}_test_predictions.npz" for seed in REDRAW_SEEDS}
SPLITS["official"] = "esa_seed42_official_predictions.npz"
BUDGET_PERCENTS = (1, 5, 10, 20)
FOCAL = ("official", 10)
RANKINGS = ("combined", "persistence", "direct")


def doubled_midranks(values):
    """Twice the ascending midrank. Integers keep tie comparisons exact."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    end = np.cumsum(counts)
    return (2 * end - counts + 1)[inverse]


def review_scores(persistence, direct):
    """Larger means reviewed earlier. Takes no outcome."""
    p, d = doubled_midranks(persistence), doubled_midranks(direct)
    return {"combined": p + d, "persistence": p, "direct": d}


def review_order(score, event_id):
    """Descending score, then ascending event_id inside ties."""
    return np.lexsort((event_id, -score))


def upper_tail(population, successes, draws, observed):
    """Exact P(X >= observed) for a uniform draw without replacement."""
    first = max(observed, 0, draws - (population - successes))
    ways = sum(
        comb(successes, k) * comb(population - successes, draws - k)
        for k in range(first, min(successes, draws) + 1)
    )
    return Fraction(ways, comb(population, draws))


def tie_sensitivity(score, miss, order, draws):
    """Captures over every way to break the tie that straddles the budget boundary."""
    if draws == 0:
        return {"tied_at_boundary": 0, "taken_from_tie": 0, "min": 0, "max": 0, "mean": 0.0}
    cut = score[order[draws - 1]]
    tied = score == cut
    above = score > cut
    size, tied_misses = int(tied.sum()), int(miss[tied].sum())
    taken = draws - int(above.sum())
    base = int(miss[above].sum())
    return {
        "tied_at_boundary": size,
        "taken_from_tie": taken,
        "min": base + max(0, taken - (size - tied_misses)),
        "max": base + min(taken, tied_misses),
        "mean": float(base + Fraction(taken * tied_misses, size)),
    }


def validate(data):
    event_id = data.get("event_id")
    if (
        not isinstance(event_id, np.ndarray)
        or event_id.ndim != 1
        or event_id.size == 0
        or event_id.dtype.kind not in "iuf"
        or not np.isfinite(event_id).all()
    ):
        raise ValueError("event_id must be a nonempty one-dimensional array of finite numbers")
    n = event_id.size
    if np.unique(event_id).size != n:
        raise ValueError("event_id must be unique")
    for name in ("y", "persistence", "direct", "guarded"):
        if data[name].shape != (n,) or not np.isfinite(data[name]).all():
            raise ValueError(f"{name} must be finite with one value per event")
    if np.any(
        (data["persistence"] >= HIGH_RISK_THRESHOLD) & (data["guarded"] < HIGH_RISK_THRESHOLD)
    ):
        raise ValueError("guard violated: persistence high call was lowered")


def evaluate(data):
    validate(data)
    n = len(data["event_id"])
    low = data["guarded"] < HIGH_RISK_THRESHOLD
    event_id = data["event_id"][low]
    scores = review_scores(data["persistence"][low], data["direct"][low])
    orders = {name: review_order(score, event_id) for name, score in scores.items()}
    miss = data["y"][low] >= HIGH_RISK_THRESHOLD
    population, misses = int(low.sum()), int(miss.sum())
    budgets = {}
    for percent in BUDGET_PERCENTS:
        requested = n * percent // 100
        draws = min(requested, population)
        expected = Fraction(draws * misses, population) if population else Fraction(0)
        row = {
            "requested_reviews": requested,
            "reviews": draws,
            "random": {
                "expected_captured": float(expected),
                "expected_residual_misses": float(misses - expected),
            },
            "rankings": {},
        }
        for name in RANKINGS:
            captured = int(miss[orders[name][:draws]].sum())
            ties = tie_sensitivity(scores[name], miss, orders[name], draws)
            row["rankings"][name] = {
                "captured": captured,
                "residual_misses": misses - captured,
                "capture_fraction": captured / misses if misses else None,
                "random_tail_probability": float(upper_tail(population, misses, draws, captured)),
                "tie_break_captures": ties,
                "tie_break_tail_probability_range": [
                    float(upper_tail(population, misses, draws, ties[end]))
                    for end in ("max", "min")
                ],
            }
        budgets[str(percent)] = row
    return {
        "events": n,
        "guarded_high_calls": n - population,
        "guarded_low_calls": population,
        "reported_high_events": int((data["y"] >= HIGH_RISK_THRESHOLD).sum()),
        "misses_before_review": misses,
        "budgets": budgets,
    }


def load(path):
    with np.load(path, allow_pickle=False) as arrays:
        return {
            "event_id": arrays.get("event_id"),
            "y": arrays["y"],
            "persistence": arrays["persistence"],
            "direct": arrays["direct"],
            "guarded": arrays["decision_hurdle"],
        }


def focal_contrast(splits):
    split, percent = FOCAL
    row = splits[split]["budgets"][str(percent)]
    captured = {name: row["rankings"][name]["captured"] for name in RANKINGS}
    return {
        "split": split,
        "budget_percent": percent,
        "combined_captured": captured["combined"],
        "combined_minus_persistence": captured["combined"] - captured["persistence"],
        "combined_minus_direct": captured["combined"] - captured["direct"],
        "combined_minus_random_expectation": captured["combined"]
        - row["random"]["expected_captured"],
    }


def build_report(directory=PREDICTIONS):
    splits = {}
    for name, filename in SPLITS.items():
        path = directory / filename
        splits[name] = {
            "input": filename,
            "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            **evaluate(load(path)),
        }
    return {
        "method": {
            "candidates": "events with decision_hurdle < -6; guarded high calls are not reviewed",
            "miss": "candidate whose last reported log10(Pc) is >= -6",
            "combined": "equal-weight sum of persistence and direct midranks among candidates",
            "budget": "floor(percent * all events / 100), capped at the candidate count",
            "ties": "ascending event_id; tie_break_captures spans every other boundary tie break",
            "random": "uniform draw without replacement from the same candidates, same budget",
            "tail": "exact hypergeometric P(random captures >= observed captures), one-sided",
        },
        "limits": [
            "Exploratory: official labels were examined before this analysis.",
            "Redraws overlap and are not independent replicates; tails must not be pooled.",
            "Tail probabilities are not adjusted for multiple budgets, rankings or splits.",
            "Tails compare with random allocation only, not one ranking with another.",
            "The target is the last reported risk, not collision truth.",
        ],
        "focal_descriptive_contrast": focal_contrast(splits),
        "splits": splits,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    text = json.dumps(build_report(), indent=2, allow_nan=False) + "\n"
    args.output.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
