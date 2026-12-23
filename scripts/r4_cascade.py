"""Round 4 WP2: run the tuned cascades and report them (``docs/R4_CASCADE.md``).

    .venv/r2/Scripts/python.exe scripts/r4_cascade.py --local     # nested CV on development
    .venv/r2/Scripts/python.exe scripts/r4_cascade.py --official  # one transfer evaluation
    .venv/r2/Scripts/python.exe scripts/r4_cascade.py --check     # replay from the saved arrays

``--local`` and ``--official`` fit and save predictions under ``ml/artifacts/r4/cascade/``. The
report ``experiments/r4/cascade.json`` is then built from those arrays and the labels alone, so
``--check`` can rebuild it byte for byte. No label is copied into the prediction arrays.
``--local`` and ``--official`` save what a replay needs about each population (final and latest
risk, history digest) in ``labels.npz``, so ``--check`` reads no raw data. Official labels come
only from ``r4_data.load_official_labels(purpose="evaluation")``, after every fit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

import numpy as np  # noqa: E402
import r4_cascade as C  # noqa: E402
import r4_data  # noqa: E402
import r4_metrics as M  # noqa: E402
import r4_protocol as P  # noqa: E402

REPORT_PATH = ROOT / "experiments/r4/cascade.json"
LABELS_NAME = "labels.npz"
# Selection restricted to one severity kind, and one severity-only rule with no selection.
DIAGNOSTICS = ("promotion_fixed_values", "promotion_ridge_severity", "severity_only_no_selection")


def require(condition, message):
    if not condition:
        raise SystemExit(f"r4_cascade: FAILED: {message}")


def diagnostic_candidates(config: dict) -> list:
    promotion = C.candidate_rules(config, ("promote",))
    lam = config["contextual_cascade"]["ridge_all_lambdas"][0]
    severity_only = [
        r
        for r in C.candidate_rules(config, ("contextual",))
        if r.severity == "ridge_all"
        and r.lam == lam
        and not r.widths
        and r.cap is None
        and r.veto is None
    ]
    chosen = (
        [r for r in promotion if r.severity == "fixed"],
        [C.IDENTITY, *(r for r in promotion if r.severity == "ridge_promoted")],
        severity_only,
    )
    return [
        C.CascadeCandidate(name, config, rules)
        for name, rules in zip(DIAGNOSTICS, chosen, strict=True)
    ]


# Fitting.


def _severity_row(fitted) -> list[float]:
    s = getattr(fitted, "severity", None)
    if s is None:
        return [math.nan] * 5
    return [s.mean_y, s.mean_x, s.slope, s.input_floor, float(s.positives)]


def fit_arrays(run, config: dict, event_ids, horizon: float, population: str) -> dict:
    """``run(candidate, fitted_out)`` returns records; collect them as arrays in ID order."""
    order = {int(e): i for i, e in enumerate(event_ids)}
    n = len(order)
    result = {}
    for prefix, group in (("", C.candidates(config)), ("diag_", diagnostic_candidates(config))):
        raw, challenge, ranking = (np.empty((len(group), n)) for _ in range(3))
        fold = np.zeros(n, dtype=np.int64)
        configs, severities, fitted_by_name = [], [], {}
        for p, candidate in enumerate(group):
            fitted: list = []
            records = run(candidate, fitted)
            for record in records:
                i = order[record.event_id]
                raw[p, i] = record.raw_forecast
                challenge[p, i] = record.challenge_forecast
                ranking[p, i] = record.ranking_score
                fold[i] = record.outer_fold
            configs.append([f.selected_config_id for f in fitted])
            severities.append([_severity_row(f) for f in fitted])
            fitted_by_name[candidate.procedure] = fitted
        result |= {
            f"{prefix}procedures": np.array([c.procedure for c in group]),
            f"{prefix}raw": raw,
            f"{prefix}challenge": challenge,
            f"{prefix}ranking": ranking,
            f"{prefix}fold_config": np.array(configs),
            f"{prefix}fold_severity": np.array(severities),
        }
        if not prefix:
            traces = [f.trace for f in fitted_by_name[C.PRIMARY]]
            result |= {
                "trace_config_id": np.array(traces[0].config_ids),
                "trace_sums": np.stack([t.sums for t in traces]),
                "trace_inner_fold_sums": np.stack([t.fold_sums for t in traces]),
            }
    result |= {
        "event_id": np.array(event_ids, dtype=np.int64),
        "outer_fold": fold,
        "horizon": np.array(horizon),
        "population": np.array(population),
    }
    return result


def meta_array(config: dict, histories, labels) -> np.ndarray:
    meta = {
        "config_sha256": P.content_digest(config),
        "protocol_sha256": P.content_digest(P.load_protocol()),
        "history_sha256": r4_data.history_digest(histories),
        "labels_sha256": P.content_digest(np.asarray(labels.final_risk).tolist()),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
    return np.array(json.dumps(meta, sort_keys=True))


def local_arrays(development: P.Population, config: dict, repeats: int | None = None) -> dict:
    """Nested evaluation on the five ID blocks, then on the repeated partitions."""

    def run(candidate, fitted_out):
        return P.run_outer_cv(candidate, development, fitted_out=fitted_out)

    arrays = fit_arrays(run, config, development.event_ids, development.horizon_days, "development")
    labels = development.labels
    y = np.array(labels.final_risk)
    count = P.load_protocol()["repeated_partitions"]["count"] if repeats is None else repeats
    sums, chosen = [], []
    for repeat in range(count):
        folds = P.repeated_folds(labels.event_id, labels.high, repeat)
        row_sums, row_chosen = [], []
        for candidate in C.candidates(config):
            fitted: list = []
            records = P.run_outer_cv(
                candidate, development, folds, f"repeat{repeat:02d}", fitted_out=fitted
            )
            aligned = M.align_records(records, labels, candidate.procedure)
            pieces = M.loss_pieces(y, aligned["challenge"])
            row_sums.append([pieces[aligned["fold"] == f].sum(axis=0) for f in range(len(folds))])
            row_chosen.append([f.selected_config_id for f in fitted])
        sums.append(row_sums)
        chosen.append(row_chosen)
    arrays["repeat_sums"] = np.array(sums)  # repeat x procedure x fold x five
    arrays["repeat_config"] = np.array(chosen)
    arrays["meta"] = meta_array(config, development.histories, labels)
    return arrays


def official_arrays(development: P.Population, histories, config: dict) -> dict:
    """Fit every frozen procedure on all development events, predict the official histories."""

    def run(candidate, fitted_out):
        return P.run_official(candidate, development, histories, fitted_out=fitted_out)

    ids = sorted(h.event_id for h in histories)
    return fit_arrays(run, config, ids, development.horizon_days, "official")


# Report.


def _diag_view(arrays: dict) -> dict:
    keys = ("procedures", "raw", "challenge", "ranking", "fold_config")
    return arrays | {k: arrays[f"diag_{k}"] for k in keys}


def _loss_intervals(y, fold, challenge: dict[str, np.ndarray], draws: int) -> dict:
    """Percentile interval of each procedure's own pooled loss, on the common draws."""
    pieces = {name: M.loss_pieces(y, values) for name, values in challenge.items()}
    result: dict = {name: {} for name in challenge}
    for label, stratified in (("stratified", True), ("unstratified", False)):
        values: dict = {name: [] for name in challenge}
        for weights in M.event_weights(M.bootstrap_strata(y, fold, stratified), draws):
            for name in challenge:
                values[name].append(M.loss_from_sums(weights @ pieces[name]))
        for name in challenge:
            drawn = np.concatenate(values[name])
            summary = M.summarize_draws(float(M.loss_from_sums(pieces[name].sum(0))), drawn)
            result[name][label] = {
                "ci": summary["ci"],
                "infinite_draws": summary["positive_infinite_draws"],
                "undefined_draws": summary["undefined_draws"],
            }
    return result


def _counts(sums) -> dict:
    tp, fp, fn, sse, n = (float(v) for v in sums)
    return {"tp": int(tp), "fp": int(fp), "fn": int(fn), "sse": sse, "positives": int(n)}


def _difference(a: dict, b: dict) -> dict:
    return {k: a[k] - b[k] for k in ("tp", "fp", "fn", "sse")}


def _selection(arrays, rules, name, fold_index, test_pieces, base_pieces) -> dict:
    """What inner selection saw for one fit, and what the held-out block then did."""
    families = ("identity", *C.PROCEDURE_FAMILIES[name])
    ids = arrays["trace_config_id"].tolist()
    mask = np.array([rules[i].family in families for i in ids])
    sums = arrays["trace_sums"][fold_index]
    losses = np.where(mask, M.loss_from_sums(sums), np.inf)
    selected = str(arrays["fold_config"][arrays["procedures"].tolist().index(name), fold_index])
    chosen, identity = ids.index(selected), ids.index("identity")
    tolerance = 1e-12
    row = {
        "selected": selected,
        "candidates": int(mask.sum()),
        "tied_at_best": int((losses <= np.min(losses) + tolerance).sum()),
        "inner_loss_selected": float(M.loss_from_sums(sums[chosen])),
        "inner_loss_identity": float(M.loss_from_sums(sums[identity])),
        "inner_change_vs_identity": _difference(_counts(sums[chosen]), _counts(sums[identity])),
    }
    row["inner_gain"] = row["inner_loss_identity"] - row["inner_loss_selected"]
    if test_pieces is not None:
        new, old = test_pieces.sum(0), base_pieces.sum(0)
        row["held_out_loss_selected"] = float(M.loss_from_sums(new))
        row["held_out_loss_identity"] = float(M.loss_from_sums(old))
        row["held_out_gain"] = row["held_out_loss_identity"] - row["held_out_loss_selected"]
        row["held_out_change_vs_identity"] = _difference(_counts(new), _counts(old))
    return row


def section(arrays: dict, labels, config: dict, draws: int) -> dict:
    """Everything about one population, from its saved predictions and its labels."""
    records = C.records_from_arrays(arrays)
    scores = M.score_records(records, labels)
    names = arrays["procedures"].tolist()
    rules = {r.config_id: r for r in C.candidate_rules(config)}
    aligned = {name: M.align_records(records, labels, name) for name in names}
    base = aligned["persistence"]
    y, fold = base["y"], base["fold"]
    high = M.is_high(y)
    blocks = sorted(set(fold.tolist()))
    local = arrays["population"] == "development"
    pieces = {name: M.loss_pieces(y, a["challenge"]) for name, a in aligned.items()}
    intervals = _loss_intervals(y, fold, {n: a["challenge"] for n, a in aligned.items()}, draws)

    procedures = {}
    for p, name in enumerate(names):
        a = aligned[name]
        chosen = arrays["fold_config"][p].tolist()
        entry = dict(scores[name])
        entry["raw_mae_high_risk"] = float(np.mean(np.abs(y - a["raw"])[high]))
        entry["loss_interval"] = intervals[name]
        entry["selected_by_fit"] = chosen
        entry["fits_selecting_identity"] = chosen.count("identity")
        entry["selected_rules"] = {
            c: rules[c].describe() for c in sorted(set(chosen)) if c in rules
        }
        severity = arrays["fold_severity"][p]
        if np.isfinite(severity).any():
            entry["severity_by_fit"] = [
                None
                if not np.isfinite(row).all()
                else dict(zip(("mean_y", "mean_x", "slope", "input_floor", "positives"), row))
                for row in severity.tolist()
            ]
        if name != "persistence":
            entry["contrast_vs_persistence"] = M.compare_records(
                records, labels, name, "persistence", draws=draws
            )
            entry["decomposition"] = C.decompose(y, base["challenge"], a["challenge"])
            entry["selection"] = [
                _selection(
                    arrays,
                    rules,
                    name,
                    k,
                    pieces[name][fold == block] if local else None,
                    pieces["persistence"][fold == block] if local else None,
                )
                for k, block in enumerate(blocks)
            ]
        if local and name != "persistence":
            entry["leave_one_block_out_delta"] = {
                str(block): float(
                    M.loss_from_sums(pieces[name][fold != block].sum(0))
                    - M.loss_from_sums(pieces["persistence"][fold != block].sum(0))
                )
                for block in blocks
            }
        procedures[name] = entry

    primary = aligned[C.PRIMARY]
    changed = M.is_high(primary["challenge"]) != M.is_high(base["challenge"])
    called_new = M.is_high(primary["challenge"])
    result = {
        "events": int(y.size),
        "positives": int(high.sum()),
        "procedures": procedures,
        "tuned_cascade_changed_calls": {
            f"{'promoted' if up else 'demoted'}_{'high' if positive else 'low'}": int(
                (changed & (called_new == up) & (high == positive)).sum()
            )
            for up in (True, False)
            for positive in (True, False)
        },
    }
    if local:
        result["tuned_cascade_changed_call_events"] = [
            {
                "event_id": int(base["event_id"][i]),
                "block": int(fold[i]),
                "latest_risk": float(base["raw"][i]),
                "final_risk": float(y[i]),
                "forecast": float(primary["challenge"][i]),
            }
            for i in np.flatnonzero(changed)
        ]
    view = _diag_view(arrays)
    diag_records = C.records_from_arrays(view)
    diagnostics = {}
    for p, name in enumerate(view["procedures"].tolist()):
        a = M.align_records(diag_records, labels, name)
        diagnostics[name] = {
            **M.pooled_summary(y, a["challenge"], a["fold"]),
            "raw_mae_high_risk": float(np.mean(np.abs(y - a["raw"])[high])),
            "mae": float(np.mean(np.abs(y - a["raw"]))),
            "selected_by_fit": view["fold_config"][p].tolist(),
            "decomposition": C.decompose(y, base["challenge"], a["challenge"]),
        }
    result["diagnostics"] = diagnostics
    return result


def repeat_section(arrays: dict) -> dict:
    """Secondary partition sensitivity: pooled loss on each seeded class-stratified partition."""
    names = arrays["procedures"].tolist()
    sums = arrays["repeat_sums"]
    if not sums.size:
        return {"partitions": 0}
    losses = M.loss_from_sums(sums.sum(axis=2))  # repeat x procedure
    base = losses[:, names.index("persistence")]
    result = {"partitions": int(sums.shape[0]), "procedures": {}}
    for p, name in enumerate(names):
        chosen = arrays["repeat_config"][:, p].ravel().tolist()
        delta = losses[:, p] - base
        result["procedures"][name] = {
            "pooled_loss": losses[:, p].tolist(),
            "median_loss": float(np.median(losses[:, p])),
            "min_loss": float(losses[:, p].min()),
            "max_loss": float(losses[:, p].max()),
            "partitions_better_than_persistence": int((delta < 0).sum()),
            "partitions_worse_than_persistence": int((delta > 0).sum()),
            "fits": len(chosen),
            "fits_selecting_identity": chosen.count("identity"),
            "most_selected": [list(item) for item in sorted_counts(chosen)[:5]],
        }
    return result


def sorted_counts(values) -> list[tuple[str, int]]:
    return sorted(Counter(values).items(), key=lambda item: (-item[1], item[0]))


def trace_section(arrays: dict, config: dict, top: int = 10) -> list:
    """The best candidates of every fit; the arrays hold the full trace."""
    rules = {r.config_id: r for r in C.candidate_rules(config)}
    ids = arrays["trace_config_id"].tolist()
    result = []
    for sums in arrays["trace_sums"]:
        losses = M.loss_from_sums(sums)
        order = sorted(
            range(len(ids)),
            key=lambda i: (
                math.inf if math.isnan(losses[i]) else losses[i],
                rules[ids[i]].complexity,
                ids[i],
            ),
        )
        result.append(
            [{"config": ids[i], "loss": float(losses[i]), **_counts(sums[i])} for i in order[:top]]
        )
    return result


def h1_verdict(contrast: dict) -> dict:
    """The part of the protocol decision rule that this package can settle on its own."""
    protocol = P.load_protocol()
    estimate = contrast["estimate"]
    p = contrast["stratified"]["p_value"]
    alpha, family = protocol["multiplicity"]["alpha"], len(protocol["multiplicity"]["family"])
    favourable = estimate < 0
    if not favourable or p > alpha:
        verdict = "not supported: no demonstrated advantage"
    elif p * family <= alpha:
        verdict = "supported whatever the H2 and H3 p-values are"
    else:
        verdict = "depends on the Holm adjustment with H2 and H3"
    return {
        "estimate": estimate,
        "ci_stratified": contrast["stratified"]["ci"],
        "p_value": p,
        "p_value_unstratified": contrast["unstratified"]["p_value"],
        "favourable_direction": bool(favourable),
        "reaches_practical_effect": bool(
            favourable and -estimate >= protocol["practical_effects"]["esa_loss_absolute"]
        ),
        "verdict": verdict,
    }


def rounded(value, digits: int = 10):
    if isinstance(value, dict):
        return {k: rounded(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(v, digits) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and math.isfinite(value):
        return float(f"{value:.{digits}g}")
    return value


def build_report(dev, dev_labels, official, official_labels, config, draws=M.BOOTSTRAP_DRAWS):
    meta = json.loads(str(dev["meta"]))
    report = {
        "schema": 1,
        "status": "retrospective; every evaluation label was examined in earlier rounds",
        "note": "Threshold families are winner-inspired reconstructions, not the winning entry.",
        "meta": meta,
        "primary_procedure": C.PRIMARY,
        "bootstrap_draws": draws,
        "candidates_per_procedure": {
            name: len(C.candidate_rules(config, families))
            for name, families in C.PROCEDURE_FAMILIES.items()
        },
        "development": section(dev, dev_labels, config, draws),
        "repeated_partitions": repeat_section(dev),
        "selection_trace_top": {"development": trace_section(dev, config)},
    }
    contrast = report["development"]["procedures"][C.PRIMARY]["contrast_vs_persistence"]
    report["h1"] = h1_verdict(contrast)
    if official is not None:
        report["official"] = section(official, official_labels, config, draws)
        report["selection_trace_top"]["official"] = trace_section(official, config)
    return report


def render(report: dict) -> bytes:
    text = json.dumps(M.json_safe(rounded(report)), indent=1, sort_keys=True, allow_nan=False)
    return (text + "\n").encode("utf-8")


# Commands.


def population_inputs(histories, labels) -> dict[str, np.ndarray]:
    """What a replay needs about one population besides its saved predictions."""
    latest = {h.event_id: h.latest_risk for h in histories}
    return {
        "event_id": np.array(labels.event_id),
        "final_risk": np.array(labels.final_risk),
        "target_time_to_tca": np.array(labels.target_time_to_tca),
        "latest_risk": np.array([latest[e] for e in labels.event_id.tolist()]),
        "history_sha256": np.array(r4_data.history_digest(histories)),
    }


def saved_inputs(directory: Path, population: str) -> tuple[dict, object]:
    """The saved inputs of one population and the label object built from them."""
    path = directory / LABELS_NAME
    require(path.is_file(), f"{path} does not exist")
    saved = C.read_npz(path)
    prefix = f"{population}_"
    entry = {k.removeprefix(prefix): v for k, v in saved.items() if k.startswith(prefix)}
    require(bool(entry), f"{path.name} holds no {population} inputs")
    if population == "official":
        P.require_official_access("evaluation")
    kind = P.EvaluationLabels if population == "official" else P.DevelopmentLabels
    return entry, kind(entry["event_id"], entry["final_risk"], entry["target_time_to_tca"])


def load_saved(directory: Path, population: str, config: dict, entry: dict, labels) -> dict:
    """Saved arrays, checked against the current config, inputs and labels."""
    path = directory / f"{population}.npz"
    require(path.is_file(), f"{path} does not exist")
    arrays = C.read_npz(path)
    meta = json.loads(str(arrays["meta"]))
    expected = {
        "config_sha256": P.content_digest(config),
        "protocol_sha256": P.content_digest(P.load_protocol()),
        "history_sha256": str(entry["history_sha256"]),
        "labels_sha256": P.content_digest(np.asarray(labels.final_risk).tolist()),
    }
    for key, value in expected.items():
        require(meta[key] == value, f"{path.name}: {key} differs from the current one")
    latest = dict(zip(entry["event_id"].tolist(), entry["latest_risk"].tolist(), strict=True))
    persistence = arrays["raw"][arrays["procedures"].tolist().index("persistence")]
    require(
        np.array_equal(persistence, [latest[e] for e in arrays["event_id"].tolist()]),
        f"{path.name}: persistence is not the latest risk",
    )
    return arrays


def official_inputs(raw_dir):
    horizon = P.load_protocol()["horizon_days"]
    return r4_data.load_official_histories(horizon, raw_dir)


def official_evaluation_labels(raw_dir, histories):
    labels = r4_data.load_official_labels(purpose="evaluation", raw_dir=raw_dir)
    return r4_data.align_labels(labels, sorted(histories, key=lambda h: h.event_id))


def save_labels(directory: Path, development, raw_dir: Path) -> None:
    """Write ``labels.npz`` from the raw files. Call only after every fit."""
    populations = {"development": population_inputs(development.histories, development.labels)}
    if (directory / "official.npz").is_file():
        histories = official_inputs(raw_dir)
        labels = official_evaluation_labels(raw_dir, histories)
        populations["official"] = population_inputs(histories, labels)
    C.write_npz(
        directory / LABELS_NAME,
        {f"{p}_{k}": v for p, entry in populations.items() for k, v in entry.items()},
    )


def report_from_disk(args, config) -> bytes:
    entry, dev_labels = saved_inputs(args.artifacts, "development")
    dev = load_saved(args.artifacts, "development", config, entry, dev_labels)
    official, labels = None, None
    if (args.artifacts / "official.npz").is_file():
        entry, labels = saved_inputs(args.artifacts, "official")
        official = load_saved(args.artifacts, "official", config, entry, labels)
    report = build_report(dev, dev_labels, official, labels, config, args.draws)
    reference = P.load_protocol()["reference_checks"]
    for name in ("development", "official"):
        if name in report:
            loss = report[name]["procedures"]["persistence"]["esa_loss"]
            require(
                round(loss, 3) == reference[f"{name}_persistence_esa_loss_3dp"],
                f"{name}: persistence loss {loss:.6f} differs from the reference",
            )
    return render(report)


def summary_lines(content: bytes) -> list[str]:
    report = json.loads(content)
    lines = []
    for population in ("development", "official"):
        if population not in report:
            continue
        for name, row in report[population]["procedures"].items():
            ci = row["loss_interval"]["stratified"]["ci"]
            lines.append(
                f"{population:11s} {name:20s} loss={row['esa_loss']} ci={ci} "
                f"tp={row['tp']} fp={row['fp']} fn={row['fn']} f2={row['f2']:.4f} "
                f"mse_hr={row['mse_hr']:.4f} mae_hr={row['raw_mae_high_risk']:.4f} "
                f"mae={row['mae']:.4f}"
            )
    lines.append(f"H1 {json.dumps(report['h1'], sort_keys=True)}")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--local", action="store_true", help="fit and evaluate on development")
    mode.add_argument("--official", action="store_true", help="one official transfer evaluation")
    mode.add_argument("--check", action="store_true", help="rebuild the report, write nothing")
    parser.add_argument("--raw-dir", type=Path, default=r4_data.RAW_DIR)
    parser.add_argument("--artifacts", type=Path, default=C.ARTIFACT_DIR)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    parser.add_argument("--draws", type=int, default=M.BOOTSTRAP_DRAWS)
    args = parser.parse_args(argv)

    config = C.load_config()
    if not args.check:
        horizon = P.load_protocol()["horizon_days"]
        development = r4_data.load_development(horizon, args.raw_dir)
        if args.local:
            C.write_npz(args.artifacts / "development.npz", local_arrays(development, config))
        else:
            path = args.artifacts / "official.npz"
            require(
                not path.exists(),
                f"{path} exists: the official transfer is evaluated once per frozen config "
                "(use --check to replay it)",
            )
            entry = population_inputs(development.histories, development.labels)
            load_saved(args.artifacts, "development", config, entry, development.labels)
            histories = official_inputs(args.raw_dir)
            arrays = official_arrays(development, histories, config)
            # Labels are read only now, after every fit and prediction.
            labels = official_evaluation_labels(args.raw_dir, histories)
            arrays["meta"] = meta_array(config, histories, labels)
            C.write_npz(path, arrays)
        save_labels(args.artifacts, development, args.raw_dir)

    content = report_from_disk(args, config)
    if args.check:
        require(args.report.is_file(), f"{args.report} does not exist")
        require(args.report.read_bytes() == content, f"{args.report} differs from a replay")
    else:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_bytes(content)
    print("\n".join(summary_lines(content)))
    action = "checked" if args.check else "wrote"
    print(f"{action} {args.report} sha256={hashlib.sha256(content).hexdigest()}")
    for name in ("development.npz", "official.npz", LABELS_NAME):
        path = args.artifacts / name
        if path.is_file():
            print(f"{name} sha256={hashlib.sha256(path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
