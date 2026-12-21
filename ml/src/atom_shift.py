"""Replay the ESA atom-prevalence sensitivity analysis from frozen predictions."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from fmts_remedies import atom_mask

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "ml/artifacts/fmts_review"
OUTPUT = ROOT / "experiments/atom_shift.json"
SPLITS = (*(f"esa_seed{seed}_test" for seed in range(42, 47)), "esa_seed42_official")
MODELS = ("direct", "decision_hurdle", "persistence", "old_hurdle")
GUARDED = MODELS.index("decision_hurdle")
COMPARATORS = (0, 2, 3)
BOOTSTRAP_SEED = 42
BOOTSTRAP_DRAWS = 1000


def conditional_mae(errors, atom):
    return np.stack(
        [
            errors[mask].mean(axis=0) if mask.any() else np.full(errors.shape[1], np.nan)
            for mask in (atom, ~atom)
        ]
    )


def mixture_mae(conditional, masses):
    atom, non_atom = conditional
    weight = np.asarray(masses)[..., None]
    mixed = weight * atom + (1 - weight) * non_atom
    return np.where(weight == 0, non_atom, np.where(weight == 1, atom, mixed))


def crossover(atom_difference, non_atom_difference):
    """Classify roots of p * atom_difference + (1 - p) * non_atom_difference."""
    if not np.isfinite([atom_difference, non_atom_difference]).all():
        return "missing_stratum", None
    if atom_difference == non_atom_difference:
        status = "all_masses_tie" if atom_difference == 0 else "parallel"
        return status, None
    mass = non_atom_difference / (non_atom_difference - atom_difference)
    if mass < 0 or mass > 1:
        return "outside_unit_interval", None
    if mass in (0, 1):
        return "endpoint_tie", float(abs(mass))
    return "interior_crossover", float(mass)


def interval(values):
    valid = values[np.isfinite(values)]
    return {
        "percentile_95": np.quantile(valid, [0.025, 0.975]).tolist() if valid.size else None,
        "valid": int(valid.size),
        "undefined": int(values.size - valid.size),
    }


def analyze(y, predictions, draws=BOOTSTRAP_DRAWS):
    """Mix fixed conditional losses and resample paired forecast rows within a split."""
    if y.ndim != 1 or not y.size or predictions.shape != (y.size, len(MODELS)):
        raise ValueError("expected a nonempty target vector and one forecast per model per event")
    if not np.isfinite(predictions).all():
        raise ValueError("forecasts must be finite")
    atom = atom_mask(y)
    errors = np.abs(y[:, None] - predictions)
    observed_mass = float(atom.mean())
    masses = np.unique(np.append(np.arange(11) / 10, observed_mass))
    conditional = conditional_mae(errors, atom)
    mae = mixture_mae(conditional, masses)
    observed_mae = mixture_mae(conditional, observed_mass)
    empirical_mae = errors.mean(axis=0)
    np.testing.assert_allclose(observed_mae, empirical_mae, rtol=1e-12, atol=1e-12)

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrap_mae = np.empty((draws, masses.size, len(MODELS)))
    root_masses = np.full(draws, np.nan)
    statuses = Counter()
    for draw in range(draws):
        rows = rng.integers(y.size, size=y.size)
        means = conditional_mae(errors[rows], atom[rows])
        bootstrap_mae[draw] = mixture_mae(means, masses)
        status, mass = crossover(*(means[:, GUARDED] - means[:, 0]))
        statuses[status] += 1
        if mass is not None:
            root_masses[draw] = mass

    status, mass = crossover(*(conditional[:, GUARDED] - conditional[:, 0]))
    return {
        "events": int(y.size),
        "atom_events": int(atom.sum()),
        "observed_atom_mass": observed_mass,
        "empirical_mae": dict(zip(MODELS, empirical_mae.tolist(), strict=True)),
        "reconstructed_mae": dict(zip(MODELS, observed_mae.tolist(), strict=True)),
        "conditional_mae": {
            stratum: {
                model: float(value) if np.isfinite(value) else None
                for model, value in zip(MODELS, means, strict=True)
            }
            for stratum, means in zip(("atom", "non_atom"), conditional, strict=True)
        },
        "direct_vs_guarded_crossover": {
            "status": status,
            "atom_mass": mass,
            "bootstrap_status_counts": dict(statuses),
            "bootstrap_atom_mass": interval(root_masses),
        },
        "curve": [
            {
                "atom_mass": float(weight),
                "mae": {
                    model: float(value) if np.isfinite(value) else None
                    for model, value in zip(MODELS, mae[i], strict=True)
                },
                "guarded_minus": {
                    MODELS[j]: {
                        "difference": float(mae[i, GUARDED] - mae[i, j])
                        if np.isfinite(mae[i, GUARDED])
                        else None,
                        "bootstrap": interval(
                            bootstrap_mae[:, i, GUARDED] - bootstrap_mae[:, i, j]
                        ),
                    }
                    for j in COMPARATORS
                },
            }
            for i, weight in enumerate(masses)
        ],
    }


def build_report():
    report = {
        "interpretation": (
            "Exploratory sensitivity to the observed -30 atom. Conditional forecast errors "
            "are held fixed within each split as atom mass varies. Redraws overlap and are "
            "reported separately. The calculation gives no transport guarantee."
        ),
        "mae_formula": "p * atom_mae + (1 - p) * non_atom_mae",
        "crossover_formula": "non_atom_difference / (non_atom_difference - atom_difference)",
        "crossover_difference": "decision_hurdle minus direct",
        "bootstrap": {
            "seed_per_split": BOOTSTRAP_SEED,
            "draws_per_split": BOOTSTRAP_DRAWS,
            "method": (
                "Sample event rows with replacement within each split, using the same rows "
                "for all models. Recompute conditional MAEs and evaluate at fixed grid masses. "
                "Pointwise percentile intervals use defined draws only. Crossover intervals "
                "use draws with a unique root in [0, 1]."
            ),
        },
        "splits": {},
    }
    for split in SPLITS:
        path = ARTIFACTS / f"{split}_predictions.npz"
        with np.load(path, allow_pickle=False) as predictions:
            result = analyze(
                predictions["y"], np.column_stack([predictions[model] for model in MODELS])
            )
        report["splits"][split] = {"source": path.relative_to(ROOT).as_posix(), **result}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(build_report(), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
