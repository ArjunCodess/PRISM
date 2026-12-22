"""Audit seed ensembles of the frozen seed-42 ESA fit and replay the audit from saved arrays.

``fit`` refits the frozen ``fmts_review.fit_systems`` once per XGBoost seed (the 20 seeds of
``fit_sensitivity``), changing only ``random_state``, and saves each seed's calibrated floor
probability, conditional (non-floor) prediction and decision-hurdle output. Labels are passed to
the fitter for train and validation only; test and official labels are stripped before fitting.

``replay`` needs no model and no raw data. It averages probability and conditional predictions
over seed subsets *before* applying the hurdle policy, and reports how overall MAE, non-floor MAE,
the official ESA challenge loss and the selected policy vary with ensemble size.
Selection uses validation labels only; test and official labels are used for reporting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import fit_sensitivity as fs
import numpy as np
from fmts_remedies import point_report, selection_key

ROOT = fs.ROOT
ARCHIVE = ROOT / "ml/artifacts/ensemble/esa_seed42.npz"
REPORT = ROOT / "experiments/ensemble_audit.json"
SEEDS = tuple(seed for block in fs.SEED_GROUPS.values() for seed in block)
SPLITS = fs.SPLITS
MODELS = {"XGBRegressor": 3, "XGBClassifier": 1}
SIZES = (1, 5, 10, 20)
RANDOM_SUBSETS = 200
SUBSET_RNG_SEED = 20260101
ROUND_DIGITS = 12
SCHEMA = 1


# --------------------------------------------------------------------------- fit stage


def fit_inputs(parts):
    """Frames handed to the fitter: labels only for train and validation (no test leakage)."""
    inputs = {name: parts[name] for name in ("train", "validation")}
    inputs.update({name: parts[name].drop(columns="y") for name in ("test", "official")})
    return inputs


def fit_archive(cfg):
    m = fs.fmts_review
    provenance = json.loads((fs.REFERENCE / "input_provenance.json").read_text(encoding="utf-8"))
    input_hashes = {
        name: fs.verify_hash(ROOT / "data/raw" / name, digest)
        for name, digest in provenance.items()
    }
    parts = fs.load_esa_parts(cfg)
    fit_parts = fit_inputs(parts)
    arrays = {"seeds": np.asarray(SEEDS)}
    for split in SPLITS:
        for field in ("event_id", "y", "risk"):
            arrays[f"{split}_{field}"] = parts[split][field].to_numpy()
        for field in ("probability", "conditional", "selected"):
            arrays[f"{split}_{field}"] = np.empty((len(SEEDS), len(parts[split])))
    policies = []
    baseline = None
    for i, seed in enumerate(SEEDS):
        with fs.xgboost_override(m, seed, fs.BASELINE["n_jobs"]) as built:
            # Observe the fitted conditional regressor without changing the frozen fitter.
            regressors = []
            build_regressor = m.XGBRegressor

            def capture_regressor(build_regressor=build_regressor, regressors=regressors, **params):
                model = build_regressor(**params)
                regressors.append(model)
                return model

            m.XGBRegressor = capture_regressor
            predictions, raw, probability, selection = m.fit_systems(fit_parts, cfg)
        if built != MODELS:
            raise ValueError(f"unexpected frozen fit models: {built}")
        if seed == fs.BASELINE["xgboost_seed"]:
            baseline = fs.verify_baseline(parts, predictions, raw, probability)
            if not baseline["all_equal"]:
                raise ValueError(f"baseline prediction mismatch: {baseline}")

        policies.append(selection["decision_parameters"])
        for split in SPLITS:
            risk = arrays[f"{split}_risk"]
            features = fit_parts[split].reindex(columns=selection["features"])
            conditional = np.clip(risk + regressors[2].predict(features), -30, 0)
            np.testing.assert_array_equal(
                probability[split] * cfg["floor"] + (1 - probability[split]) * conditional,
                predictions[split]["mixture_mean"],
            )
            arrays[f"{split}_conditional"][i] = conditional
            arrays[f"{split}_probability"][i] = probability[split]
            arrays[f"{split}_selected"][i] = predictions[split]["decision_hurdle"]
        del regressors, predictions, raw, probability, selection
        print(f"fit seed={seed} n_jobs={fs.BASELINE['n_jobs']}", flush=True)

    arrays["policy"] = np.asarray(policies, dtype=float)
    hashes, hashes_lf = fs.source_hashes(
        {
            "config": fs.CONFIG,
            "split_manifest": fs.ARTIFACTS / "split_manifest.json",
            "fitter": ROOT / "ml/src/fmts_review.py",
            "metrics": ROOT / "ml/src/fmts_remedies.py",
            "fit_sensitivity": ROOT / "scripts/fit_sensitivity.py",
        }
    )
    arrays["fit_metadata"] = np.asarray(
        json.dumps(
            {
                "command": ["python", "scripts/ensemble_audit.py", *sys.argv[1:]],
                "environment": {
                    "OPENBLAS_NUM_THREADS": os.environ["OPENBLAS_NUM_THREADS"],
                    "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                    "python": sys.version,
                    "platform": platform.platform(),
                    "cpu": fs.cpu_model(),
                    "logical_cpus": os.cpu_count(),
                    "packages": {
                        name: version(name)
                        for name in ("xgboost", "numpy", "pandas", "scipy", "scikit-learn")
                    },
                },
                "n_jobs": fs.BASELINE["n_jobs"],
                "input_sha256": input_hashes,
                "source_sha256": hashes,
                "source_sha256_lf": hashes_lf,
                "split_counts": {name: len(frame) for name, frame in parts.items()},
                "baseline_verification": baseline,
            },
            sort_keys=True,
        )
    )
    return arrays


# ------------------------------------------------------------------------- replay stage


def load_archive(path):
    with np.load(path, allow_pickle=False) as handle:
        return {name: handle[name] for name in handle.files}


def content_sha256(arrays):
    """Hash array names, dtypes, shapes and bytes: stable across re-saves of equal arrays."""
    digest = hashlib.sha256()
    for name in sorted(arrays):
        array = np.ascontiguousarray(arrays[name])
        digest.update(f"{name}|{array.dtype.str}|{array.shape}|".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def policy_grid(cfg):
    """Candidate policies in the exact iteration order of ``fmts_review.fit_systems``."""
    return [
        (threshold, weight, guard)
        for threshold in cfg["hurdle_thresholds"]
        for weight in cfg["blend_weights"]
        for guard in (False, True)
    ]


def apply_policy(probability, conditional, risk, params, cfg):
    """Frozen decision-hurdle policy, identical to ``fmts_review.fit_systems``."""
    threshold, weight, guard = params
    point = np.where(probability >= threshold, cfg["floor"], conditional)
    point = weight * point + (1 - weight) * risk
    if guard:
        point = np.where(risk >= cfg["high_threshold"], risk, point)
    return point


def select_policy(probability, conditional, risk, y, cfg):
    """Validation-only selection by ``selection_key`` over the frozen candidate grid."""
    candidates = {
        params: apply_policy(probability, conditional, risk, params, cfg)
        for params in policy_grid(cfg)
    }
    return min(candidates, key=lambda params: selection_key(y, candidates[params], cfg))


def as_policy(params):
    return (float(params[0]), float(params[1]), bool(params[2]))


def policy_dict(params):
    return {"hurdle_threshold": params[0], "blend_weight": params[1], "high_risk_guard": params[2]}


def policy_label(params):
    return f"threshold={params[0]:g} weight={params[1]:g} guard={'on' if params[2] else 'off'}"


def metrics(y, pred, cfg):
    report = point_report(y, pred, cfg)
    return {
        "esa_loss": report["esa_loss"],
        "mae": report["mae"],
        "nonfloor_mae": report["nonfloor_mae"],
        "high_calls": report["tp"] + report["fp"],
    }


def persistence_table(arrays, cfg):
    return {split: metrics(arrays[f"{split}_y"], arrays[f"{split}_risk"], cfg) for split in SPLITS}


def ensemble_means(arrays, members):
    idx = list(members)
    return {
        split: (
            arrays[f"{split}_probability"][idx].mean(axis=0),
            arrays[f"{split}_conditional"][idx].mean(axis=0),
        )
        for split in SPLITS
    }


def evaluate_ensemble(arrays, members, cfg, fixed_policy):
    """Average over ``members`` before the policy; return reselected and fixed-policy rows."""
    means = ensemble_means(arrays, members)
    probability, conditional = means["validation"]
    chosen = select_policy(
        probability, conditional, arrays["validation_risk"], arrays["validation_y"], cfg
    )
    rows = {}
    for mode, params in (("reselected", chosen), ("fixed_policy", fixed_policy)):
        rows[mode] = {"policy": as_policy(params), "splits": {}}
        for split in SPLITS:
            prob, cond = means[split]
            pred = apply_policy(prob, cond, arrays[f"{split}_risk"], params, cfg)
            rows[mode]["splits"][split] = metrics(arrays[f"{split}_y"], pred, cfg)
    return rows


def subsets_for(size, n_seeds, rng):
    """Subsets of seed indices: all singletons, one full set, else sampled without replacement."""
    if size == 1:
        return [(i,) for i in range(n_seeds)]
    if size == n_seeds:
        return [tuple(range(n_seeds))]
    drawn = set()
    while len(drawn) < RANDOM_SUBSETS:
        drawn.add(tuple(sorted(rng.choice(n_seeds, size, replace=False).tolist())))
    return sorted(drawn)


def disjoint_blocks(size, n_seeds):
    return [tuple(range(i, i + size)) for i in range(0, n_seeds, size)]


def compare_to_persistence(value, reference):
    """-1 improved, 0 tied, 1 worsened; a missing (infinite) ESA loss is worse."""
    if value is None:
        return 1
    return (value > reference) - (value < reference)


def rounded(value):
    return None if value is None else round(float(value), ROUND_DIGITS)


def spread(values):
    values = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(values):
        return None
    q05, median, q95 = np.quantile(values, [0.05, 0.5, 0.95])
    return {
        "min": rounded(values.min()),
        "q05": rounded(q05),
        "median": rounded(median),
        "q95": rounded(q95),
        "max": rounded(values.max()),
    }


def summarize(rows, persistence, mode):
    """Distribution of one group of ensembles for one policy mode."""
    out = {"n_ensembles": len(rows)}
    for split in ("test", "official"):
        base = persistence[split]
        block = {"persistence": {k: rounded(v) for k, v in base.items()}}
        loss_cmp = Counter(
            compare_to_persistence(r[mode]["splits"][split]["esa_loss"], base["esa_loss"])
            for r in rows
        )
        block["esa_loss_vs_persistence"] = {
            "improved": loss_cmp[-1],
            "tied": loss_cmp[0],
            "worsened": loss_cmp[1],
        }
        for key in ("esa_loss", "mae", "nonfloor_mae"):
            values = [r[mode]["splits"][split][key] for r in rows]
            block[key] = spread(values)
            block[f"{key}_minus_persistence"] = spread(
                [None if v is None or base[key] is None else v - base[key] for v in values]
            )
        for key in ("mae", "nonfloor_mae"):
            block[f"{key}_beats_persistence"] = sum(
                r[mode]["splits"][split][key] < base[key] for r in rows
            )
        block["high_calls"] = spread([r[mode]["splits"][split]["high_calls"] for r in rows])
        out[split] = block
    policies = Counter(policy_label(r[mode]["policy"]) for r in rows)
    modal, count = sorted(policies.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    out["policy_selection"] = {
        "distinct_policies": len(policies),
        "modal_policy": modal,
        "modal_policy_share": rounded(count / len(rows)),
        "counts": dict(sorted(policies.items(), key=lambda kv: (-kv[1], kv[0]))),
    }
    return out


def per_seed_rows(arrays, rows):
    return [
        {
            "xgboost_seed": int(seed),
            "reselected_policy": policy_dict(row["reselected"]["policy"]),
            "official": {
                key: rounded(row["reselected"]["splits"]["official"][key])
                for key in ("esa_loss", "mae", "nonfloor_mae", "high_calls")
            },
        }
        for seed, row in zip(arrays["seeds"].tolist(), rows, strict=True)
    ]


def replay_checks(arrays, cfg, singles):
    """Recompute each seed's saved policy and decisions from the saved probability/conditional."""
    policy_equal, decisions_equal, mismatches = 0, 0, []
    for i, row in enumerate(singles):
        saved = as_policy(arrays["policy"][i])
        policy_equal += row["reselected"]["policy"] == saved
        same = True
        for split in SPLITS:
            pred = apply_policy(
                arrays[f"{split}_probability"][i],
                arrays[f"{split}_conditional"][i],
                arrays[f"{split}_risk"],
                saved,
                cfg,
            )
            same &= bool(np.array_equal(pred, arrays[f"{split}_selected"][i]))
        decisions_equal += same
        if not same or row["reselected"]["policy"] != saved:
            mismatches.append(int(arrays["seeds"][i]))
    return {
        "seeds": len(singles),
        "policy_recomputed_equal": int(policy_equal),
        "decisions_recomputed_equal": int(decisions_equal),
        "mismatched_seeds": mismatches,
        "all_equal": not mismatches,
    }


def cross_check_fit_sensitivity(arrays, singles, path):
    """Compare per-seed official ESA loss and policy with experiments/fit_sensitivity.json."""
    if not path.is_file():
        return {"available": False}
    tracked = json.loads(path.read_text(encoding="utf-8"))
    runs = {
        r["xgboost_seed"]: r
        for r in tracked["runs"]
        if r["n_jobs"] == fs.BASELINE["n_jobs"] and r["group"] != "threads_seed42"
    }
    diffs, policy_equal, compared = [], 0, 0
    for seed, row in zip(arrays["seeds"].tolist(), singles, strict=True):
        if seed not in runs:
            continue
        compared += 1
        ref = runs[seed]["splits"]["official"]["decision_hurdle"]
        diffs.append(abs(row["reselected"]["splits"]["official"]["esa_loss"] - ref["esa_loss"]))
        policy_equal += policy_dict(row["reselected"]["policy"]) == runs[seed]["selected_policy"]
    return {
        "available": True,
        "seeds_compared": compared,
        "policies_equal": policy_equal,
        "max_abs_official_esa_loss_diff": rounded(max(diffs)) if diffs else None,
    }


def replay(arrays, cfg, sensitivity_path=None):
    seeds = arrays["seeds"].tolist()
    n = len(seeds)
    fixed = as_policy(arrays["policy"][seeds.index(fs.BASELINE["xgboost_seed"])])
    persistence = persistence_table(arrays, cfg)
    rng = np.random.default_rng(SUBSET_RNG_SEED)
    groups = {}

    def run(members):
        return [evaluate_ensemble(arrays, m, cfg, fixed) for m in members]

    singles = run(subsets_for(1, n, rng))
    for size in SIZES:
        if size == 1:
            rows, members, label = singles, subsets_for(1, n, rng), "k=1_all_seeds"
        else:
            members = subsets_for(size, n, rng)
            rows, label = run(members), f"k={size}_{'full' if size == n else 'random_subsets'}"
        groups[label] = {
            "ensemble_size": size,
            "members": "every seed alone"
            if size == 1
            else "the full seed set"
            if size == n
            else f"{len(members)} distinct subsets drawn without replacement",
            **{mode: summarize(rows, persistence, mode) for mode in ("fixed_policy", "reselected")},
        }
    blocks = {}
    for size in (5, 10):
        members = disjoint_blocks(size, n)
        rows = run(members)
        blocks[f"k={size}_disjoint_blocks"] = {
            "ensemble_size": size,
            "blocks": [[seeds[i] for i in m] for m in members],
            **{mode: summarize(rows, persistence, mode) for mode in ("fixed_policy", "reselected")},
            "per_block": [
                {
                    "seeds": [seeds[i] for i in m],
                    "reselected_policy": policy_dict(row["reselected"]["policy"]),
                    "official": {
                        k: rounded(row["reselected"]["splits"]["official"][k])
                        for k in ("esa_loss", "mae", "nonfloor_mae", "high_calls")
                    },
                }
                for m, row in zip(members, rows, strict=True)
            ],
        }
    return {
        "schema": SCHEMA,
        "analysis": "exploratory seed-ensemble audit (not a primary result)",
        "design": {
            "split": "frozen ESA seed-42 split (ml/artifacts/split_manifest.json)",
            "seeds": seeds,
            "ensemble": "mean of calibrated floor probability and mean of conditional "
            "prediction over the seed subset, then the decision-hurdle policy",
            "fixed_policy": policy_dict(fixed),
            "fixed_policy_note": "the seed-42 single-model selection, applied unchanged",
            "reselected": "selection_key over the frozen candidate grid recomputed on validation "
            "labels from the ensemble-averaged validation predictions",
            "label_use": "fit and selection use train and validation labels only; test and "
            "official labels are used for reporting",
            "ensemble_sizes": list(SIZES),
            "random_subsets_per_size": RANDOM_SUBSETS,
            "subset_rng_seed": SUBSET_RNG_SEED,
            "tie_rule": "exact float equality with the persistence ESA loss",
            "missing_esa_loss": "F2 = 0 (infinite loss) counts as worsened",
            "caveat": "k=5 and k=10 random subsets overlap heavily, and k=10 subsets share half "
            "of the 20 seeds, so their spread understates seed-to-seed spread; the disjoint "
            "blocks are independent seed sets",
        },
        "persistence": {s: {k: rounded(v) for k, v in persistence[s].items()} for s in SPLITS},
        "per_seed_single_model": per_seed_rows(arrays, singles),
        "ensemble_size_groups": groups,
        "disjoint_blocks": blocks,
        "replay_checks": replay_checks(arrays, cfg, singles),
        "cross_check_fit_sensitivity": cross_check_fit_sensitivity(
            arrays, singles, sensitivity_path or fs.DEFAULT_REPORT
        ),
    }


def build_report(arrays, cfg, sensitivity_path=None):
    metadata = json.loads(str(arrays["fit_metadata"])) if "fit_metadata" in arrays else None
    report = replay(arrays, cfg, sensitivity_path)
    report["archive"] = {
        "path": ARCHIVE.relative_to(ROOT).as_posix(),
        "content_sha256": content_sha256(arrays),
        "arrays": sorted(arrays),
        "events": {s: int(len(arrays[f"{s}_y"])) for s in SPLITS},
        "fit_metadata": metadata,
    }
    return report


def write_json(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(fs.fmts_review.clean(report), indent=2, allow_nan=False) + "\n"
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(payload, encoding="utf-8", newline="\n")
        temporary.replace(path)


def headline(report):
    for label, group in report["ensemble_size_groups"].items():
        for mode in ("fixed_policy", "reselected"):
            summary = group[mode]
            official = summary["official"]
            stats = official["esa_loss_vs_persistence"]
            print(
                f"{label:<24}{mode:<14}official esa_loss improved/tied/worsened="
                f"{stats['improved']}/{stats['tied']}/{stats['worsened']} "
                f"distinct_policies={summary['policy_selection']['distinct_policies']}"
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "replay"))
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args(argv)
    cfg = json.loads(fs.CONFIG.read_text(encoding="utf-8"))
    if args.stage == "fit":
        if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
            parser.error("set OPENBLAS_NUM_THREADS=1 before starting Python")
        arrays = fit_archive(cfg)
        archive = args.archive.resolve()
        archive.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=archive.parent) as directory:
            temporary = Path(directory) / archive.name
            np.savez_compressed(temporary, **arrays)
            temporary.replace(archive)
        print(f"Saved {archive}", flush=True)
        return 0
    report = build_report(load_archive(args.archive), cfg)
    write_json(args.report.resolve(), report)
    headline(report)
    print(f"Report: {args.report.resolve()}")
    return 0 if report["replay_checks"]["all_equal"] else 1


if __name__ == "__main__":
    sys.exit(main())
