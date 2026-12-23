"""Round 4 WP2: validation-tuned cascades on the latest message (``docs/R4_CASCADE.md``).

Every procedure is a WP1 ``Candidate`` that reads only the latest message before the horizon and
picks one rule from a frozen grid (``experiments/r4/cascade_config.json``) by pooled inner
out-of-fold challenge loss. Identity persistence is in every search. A rule has two separate
parts: which events are called high, and which number a called event gets.

``tuned_cascade`` searches the union of all families and is the H1 challenger. The other
procedures search one family each. The threshold families are winner-inspired reconstructions,
not a reproduction of the challenge winner.

Consumers: ``load_records("development")`` or ``load_records("official")`` returns the saved
``PredictionRecord`` list of every procedure.
"""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import r4_metrics as M
import r4_protocol as P

ROOT = P.ROOT
CONFIG_PATH = ROOT / "experiments/r4/cascade_config.json"
ARTIFACT_DIR = ROOT / "ml/artifacts/r4/cascade"

PRIMARY = "tuned_cascade"
FAMILIES = ("offset", "promote", "staircase", "contextual")
PROCEDURE_FAMILIES = {
    "offset_shift": ("offset",),
    "threshold_promotion": ("promote",),
    "staircase": ("staircase",),
    "contextual_cascade": ("contextual",),
    PRIMARY: FAMILIES,
}
PROCEDURES = ("persistence", *PROCEDURE_FAMILIES)
THRESHOLD = M.HIGH_RISK_THRESHOLD


def load_config(path: Path = CONFIG_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# Rules.


@dataclass(frozen=True)
class Veto:
    name: str
    column: str
    op: str
    value: float | str


@dataclass(frozen=True)
class Rule:
    """One inspectable transformation of the latest message.

    ``widths`` are distances below -6 of the promotion bands, nearest first, and ``values`` the
    number each band gets. ``severity`` is ``fixed``, ``ridge_promoted`` or ``ridge_all``.
    """

    family: str
    config_id: str
    complexity: tuple[float, ...]
    offset: float = 0.0
    widths: tuple[float, ...] = ()
    values: tuple[float, ...] = ()
    severity: str = "fixed"
    lam: float | None = None
    cap: float | None = None
    veto: Veto | None = None
    veto_scope: str = "promoted"

    @property
    def is_identity(self) -> bool:
        return self.family == "identity"

    def describe(self) -> list[str]:
        """The rule as plain steps, in the order they are applied."""
        if self.is_identity:
            return ["Forecast the latest risk unchanged."]
        if self.family == "offset":
            return [f"Add {self.offset:+.2f} to the latest risk (the -30 floor stays)."]
        steps = []
        upper = THRESHOLD
        for k, width in enumerate(self.widths):
            lower = THRESHOLD - width
            if self.severity == "fixed":
                to = f"with value {self.values[k]:.2f}"
            else:
                to = f"with the ridge severity value (lambda={self.lam:g}, at least -6)"
            steps.append(f"Call high when {lower:.2f} <= latest risk < {upper:.2f}, {to}.")
            upper = lower
        if self.severity == "ridge_all":
            steps.append(f"Give every called event the ridge severity value (lambda={self.lam:g}).")
        elif self.family == "staircase":
            steps.append(f"Raise a latest risk of -6 or more to at least {self.values[0]:.2f}.")
        else:
            steps.append("Keep a latest risk of -6 or more as it is.")
        if self.cap is not None:
            steps.append(f"Limit every called value to {self.cap:.2f}.")
        if self.veto is not None:
            scope = "promoted events" if self.veto_scope == "promoted" else "all called events"
            steps.append(
                f"Do not call {scope} whose latest {self.veto.column} {self.veto.op} "
                f"{self.veto.value}."
            )
        return steps


IDENTITY = Rule("identity", "identity", (0.0,))


def _cap_text(cap) -> str:
    return "none" if cap is None else f"{cap:g}"


def _offset_rules(config) -> list[Rule]:
    return [
        Rule("offset", f"offset({d:+.2f})", (1, abs(d), float(d < 0)), offset=float(d))
        for d in config["offset"]["deltas"]
        if d != 0
    ]


def _promotion_rules(config) -> list[Rule]:
    cfg = config["threshold_promotion"]
    rules = []
    for width, value in product(cfg["widths"], cfg["values"]):
        rules.append(
            Rule(
                "promote",
                f"promote(w={width:g},v={value:g})",
                (2, 0, width, value - THRESHOLD),
                widths=(width,),
                values=(value,),
            )
        )
    for width, lam in product(cfg["widths"], cfg["ridge_lambdas"]):
        rules.append(
            Rule(
                "promote",
                f"promote(w={width:g},ridge={lam:g})",
                (2, 1, width, -lam),
                widths=(width,),
                severity="ridge_promoted",
                lam=float(lam),
            )
        )
    return rules


def _staircase_rules(config) -> list[Rule]:
    cfg = config["staircase"]
    rules = []
    for shape in cfg["shapes"]:
        for widths, values, cap in product(shape["widths"], shape["values"], cfg["caps"]):
            if list(widths) != sorted(widths) or list(values) != sorted(values, reverse=True):
                raise ValueError("staircase widths must rise and values must not rise")
            if cap is not None and cap < values[0]:
                raise ValueError("a cap below a promoted value would break monotonicity")
            rules.append(
                Rule(
                    "staircase",
                    f"stair(w={'/'.join(f'{w:g}' for w in widths)},"
                    f"v={'/'.join(f'{v:g}' for v in values)},cap={_cap_text(cap)})",
                    (
                        3,
                        len(widths),
                        float(cap is not None),
                        widths[-1],
                        round(sum(v - THRESHOLD for v in values), 6),
                        0.0 if cap is None else -cap,
                    ),
                    widths=tuple(widths),
                    values=tuple(values),
                    cap=cap,
                )
            )
    return rules


def _contextual_rules(config) -> list[Rule]:
    cfg = config["contextual_cascade"]
    # (width, value, severity, lambda)
    bases = [(0.0, None, "fixed", None)]
    bases += [(w, v, "fixed", None) for w, v in product(cfg["widths"], cfg["values"])]
    bases += [
        (w, None, "ridge_promoted", lam)
        for w, lam in product(cfg["widths"], cfg["ridge_promoted_lambdas"])
    ]
    bases += [
        (w, None, "ridge_all", lam)
        for w, lam in product([0.0, *cfg["widths"]], cfg["ridge_all_lambdas"])
    ]
    vetoes = [(None, "promoted")]
    vetoes += [(Veto(**v), s) for v, s in product(cfg["vetoes"], cfg["veto_scopes"])]
    severity_rank = {"fixed": 0, "ridge_promoted": 1, "ridge_all": 2}
    rules = []
    for (width, value, severity, lam), cap, (veto, scope) in product(bases, cfg["caps"], vetoes):
        if width == 0 and veto is not None and scope == "promoted":
            continue  # nothing is promoted, so the veto cannot act
        if width == 0 and severity == "fixed" and cap is None and veto is None:
            continue  # identity
        promoted = "" if width == 0 or severity != "fixed" else f",v={value:g}"
        fitted = "" if severity == "fixed" else f",{severity}={lam:g}"
        veto_text = "none" if veto is None else f"{veto.name}:{scope}"
        parts = (width > 0) + (cap is not None) + (veto is not None) + (severity == "ridge_all")
        rules.append(
            Rule(
                "contextual",
                f"cascade(w={width:g}{promoted}{fitted},cap={_cap_text(cap)},veto={veto_text})",
                (
                    4,
                    float(parts),
                    severity_rank[severity],
                    float(scope == "called"),
                    width,
                    0.0 if value is None else value - THRESHOLD,
                    0.0 if cap is None else -cap,
                ),
                widths=() if width == 0 else (width,),
                values=() if width == 0 or value is None else (value,),
                severity=severity,
                lam=None if lam is None else float(lam),
                cap=cap,
                veto=veto,
                veto_scope=scope,
            )
        )
    return rules


_BUILDERS = {
    "offset": _offset_rules,
    "promote": _promotion_rules,
    "staircase": _staircase_rules,
    "contextual": _contextual_rules,
}


def candidate_rules(config: dict, families: Sequence[str] = FAMILIES) -> tuple[Rule, ...]:
    """Identity followed by every rule of the named families."""
    rules = [IDENTITY]
    for family in families:
        rules += _BUILDERS[family](config)
    if len({r.config_id for r in rules}) != len(rules):
        raise ValueError("config ids must be unique")
    return tuple(rules)


# Applying a rule.


@dataclass(frozen=True, eq=False)
class Context:
    """What a rule may read: the latest message of each event before the horizon."""

    latest: np.ndarray
    columns: dict[str, np.ndarray]

    @classmethod
    def from_histories(cls, histories: Sequence[P.EventHistory]) -> Context:
        def last(history, name):
            return float(history.column(name)[-1]) if name in history.columns else np.nan

        columns = {
            "miss_distance": np.array([last(h, "miss_distance") for h in histories]),
            "t_span": np.array([last(h, "t_span") for h in histories]),
            "c_object_type": np.array([h.c_object_type[-1] for h in histories], dtype=str),
        }
        return cls(np.array([h.latest_risk for h in histories], dtype=float), columns)

    def take(self, index) -> Context:
        return Context(self.latest[index], {k: v[index] for k, v in self.columns.items()})


@dataclass(frozen=True)
class Severity:
    """The fitted ridge line of one training population."""

    mean_y: float
    mean_x: float
    slope: float
    input_floor: float
    positives: int

    def predict(self, latest: np.ndarray) -> np.ndarray:
        x = np.maximum(latest, self.input_floor)
        return np.maximum(self.mean_y + self.slope * (x - self.mean_x), THRESHOLD)


def fit_severity(latest, final_risk, lam: float, input_floor: float) -> Severity:
    """Fit on the events that ended high. Without any, every called event gets -6."""
    latest, final_risk = np.asarray(latest, dtype=float), np.asarray(final_risk, dtype=float)
    positive = M.is_high(final_risk)
    if not positive.any():
        return Severity(THRESHOLD, THRESHOLD, 0.0, input_floor, 0)
    x, y = np.maximum(latest[positive], input_floor), final_risk[positive]
    dx = x - x.mean()
    slope = float(dx @ (y - y.mean()) / (dx @ dx + lam))
    return Severity(float(y.mean()), float(x.mean()), slope, input_floor, int(positive.sum()))


def _vetoed(veto: Veto, context: Context) -> np.ndarray:
    values = context.columns[veto.column]
    if veto.op == "==":
        return values == veto.value
    with np.errstate(invalid="ignore"):
        return values > veto.value if veto.op == ">" else values < veto.value


def apply_rule(
    rule: Rule, context: Context, severity: Severity | None = None, floor: float = -30.0
) -> np.ndarray:
    """Raw forecast per event. An event is called high exactly when the result is at least -6."""
    x = context.latest
    if rule.is_identity:
        return x.copy()
    if rule.family == "offset":
        return np.where(x <= floor, x, x + rule.offset)
    already = x >= THRESHOLD
    promoted = np.zeros(x.size, dtype=bool)
    value = x.copy()
    upper = THRESHOLD
    for k, width in enumerate(rule.widths):
        lower = THRESHOLD - width
        band = (x >= lower) & (x < upper)
        promoted |= band
        if rule.severity == "fixed":
            value[band] = rule.values[k]
        upper = lower
    if rule.severity != "fixed":
        if severity is None:
            raise ValueError(f"{rule.config_id} needs a fitted severity mapping")
        replace = promoted if rule.severity == "ridge_promoted" else promoted | already
        value = np.where(replace, severity.predict(x), value)
    elif rule.family == "staircase":
        value = np.where(already, np.maximum(x, rule.values[0]), value)
    called = already | promoted
    if rule.cap is not None:
        value = np.where(called, np.minimum(value, rule.cap), value)
    raw = np.where(called, value, x)
    if rule.veto is not None:
        hit = _vetoed(rule.veto, context)
        scope = promoted if rule.veto_scope == "promoted" else called
        # A stopped promotion keeps its low latest risk; a demoted high one gets -6.001.
        raw = np.where(hit & scope, np.where(already, M.CLIP_VALUE, x), raw)
    return raw


# Selection.


def select_index(rules: Sequence[Rule], losses, tolerance: float = 1e-12) -> int:
    """Lowest loss; ties go to the smallest complexity key, then the smallest config id.

    NaN (no validation positive) counts as infinite, so such a population selects identity.
    """
    losses = np.where(np.isnan(losses), np.inf, np.asarray(losses, dtype=float))
    best = losses.min()
    tied = np.flatnonzero(np.isinf(losses) if np.isinf(best) else losses <= best + tolerance)
    return int(min(tied, key=lambda i: (rules[i].complexity, rules[i].config_id)))


@dataclass(frozen=True, eq=False)
class Trace:
    """Inner out-of-fold results of every candidate of one fit."""

    config_ids: tuple[str, ...]
    sums: np.ndarray  # candidates x (tp, fp, fn, squared error, positives), pooled
    fold_sums: np.ndarray  # candidates x inner folds x the same five

    @property
    def losses(self) -> np.ndarray:
        return M.loss_from_sums(self.sums)


def inner_trace(rules: Sequence[Rule], train: P.TrainingPartition, config: dict) -> Trace:
    """Out-of-fold forecasts on the WP1 inner folds, pooled into the challenge statistics."""
    context = Context.from_histories(train.histories)
    y = np.array(train.targets)
    floor = config["offset"]["reporting_floor"]
    input_floor = config["severity"]["input_floor"]
    splits = [(fit, valid, context.take(valid)) for fit, valid in train.inner_splits()]
    lambdas = sorted({r.lam for r in rules if r.lam is not None})
    models = {
        lam: [fit_severity(context.latest[fit], y[fit], lam, input_floor) for fit, _, _ in splits]
        for lam in lambdas
    }
    sums = np.empty((len(rules), 5))
    fold_sums = np.empty((len(rules), len(splits), 5))
    for i, rule in enumerate(rules):
        if rule.severity == "fixed":
            raw = apply_rule(rule, context, floor=floor)
        else:
            raw = np.empty(y.size)
            for k, (_, valid, held) in enumerate(splits):
                raw[valid] = apply_rule(rule, held, models[rule.lam][k], floor)
        pieces = M.loss_pieces(y, raw)
        sums[i] = pieces.sum(axis=0)
        for k, (_, valid, _) in enumerate(splits):
            fold_sums[i, k] = pieces[valid].sum(axis=0)
    return Trace(tuple(r.config_id for r in rules), sums, fold_sums)


@dataclass(frozen=True, eq=False)
class FittedCascade:
    rule: Rule
    severity: Severity | None
    reporting_floor: float
    trace: Trace

    @property
    def selected_config_id(self) -> str:
        return self.rule.config_id

    def describe(self) -> list[str]:
        steps = self.rule.describe()
        if self.severity is not None:
            s = self.severity
            steps.append(
                f"Ridge severity value = max(-6, {s.mean_y:.4f} + {s.slope:.4f} * "
                f"(max(latest, {s.input_floor:g}) - ({s.mean_x:.4f}))), "
                f"fitted on {s.positives} training events that ended high."
            )
        return steps

    def predict(self, histories: Sequence[P.EventHistory]) -> P.Forecast:
        context = Context.from_histories(histories)
        return P.Forecast(apply_rule(self.rule, context, self.severity, self.reporting_floor))


class CascadeCandidate:
    """A WP1 candidate that selects one rule from the grids of its families."""

    def __init__(self, procedure: str = PRIMARY, config: dict | None = None, rules=None):
        """``rules`` replaces the procedure's grid; the diagnostics use it."""
        self.procedure = procedure
        self.config = load_config() if config is None else config
        if rules is None:
            rules = candidate_rules(self.config, PROCEDURE_FAMILIES[procedure])
        self.rules = tuple(rules)

    def fit(self, train: P.TrainingPartition, seed: int) -> FittedCascade:
        """Deterministic: ``seed`` is part of the contract but nothing here is random."""
        trace = inner_trace(self.rules, train, self.config)
        rule = self.rules[
            select_index(self.rules, trace.losses, self.config["selection"]["tie_tolerance"])
        ]
        severity = None
        if rule.severity != "fixed":
            latest = [h.latest_risk for h in train.histories]
            floor = self.config["severity"]["input_floor"]
            severity = fit_severity(latest, train.targets, rule.lam, floor)
        return FittedCascade(rule, severity, self.config["offset"]["reporting_floor"], trace)


def candidates(config: dict | None = None) -> list:
    """All procedures of this package, ``persistence`` first."""
    config = load_config() if config is None else config
    return [P.Persistence(), *(CascadeCandidate(name, config) for name in PROCEDURE_FAMILIES)]


# Explaining a difference.


def decompose(y, baseline, challenger) -> dict[str, object]:
    """Exact account of a loss difference between two challenge forecasts.

    ``calls_only`` uses the challenger's calls with the baseline's values (-6 for an event the
    baseline did not call). ``severity_only`` uses the baseline's calls with the challenger's
    values where both call. ``identity`` splits the difference into the part from the change of
    positive-case MSE at the challenger's F2 and the part from the change of F2.
    """
    y = np.asarray(y, dtype=float)
    a = M.clip_challenge(baseline)
    b = M.clip_challenge(challenger)
    called_a, called_b, positive = M.is_high(a), M.is_high(b), M.is_high(y)
    calls_only = np.where(called_b, np.where(called_a, a, THRESHOLD), M.CLIP_VALUE)
    severity_only = np.where(called_a, np.where(called_b, b, a), M.CLIP_VALUE)
    losses = {
        "baseline": M.esa_loss(y, a),
        "challenger": M.esa_loss(y, b),
        "calls_only": M.esa_loss(y, calls_only),
        "severity_only": M.esa_loss(y, severity_only),
    }
    parts = {}
    for name, values in (("baseline", a), ("challenger", b)):
        tp, fp, fn, sse, n = M.loss_pieces(y, values).sum(axis=0)
        parts[name] = (sse / n, 5 * tp / (5 * tp + 4 * fn + fp) if tp else 0.0)
    (mse_a, f2_a), (mse_b, f2_b) = parts["baseline"], parts["challenger"]
    identity = None
    if f2_a > 0 and f2_b > 0:
        identity = {
            "from_mse": float((mse_b - mse_a) / f2_b),
            "from_f2": float(mse_a * (1 / f2_b - 1 / f2_a)),
        }
    change = (y - b) ** 2 - (y - a) ** 2
    groups = {
        "newly_called": positive & called_b & ~called_a,
        "demoted": positive & called_a & ~called_b,
        "called_by_both_new_value": positive & called_a & called_b & (a != b),
    }
    return {
        "losses": losses,
        "delta": {k: losses[k] - losses["baseline"] for k in ("calls_only", "severity_only")}
        | {"total": losses["challenger"] - losses["baseline"]},
        "identity": identity,
        "calls_changed": {
            "true_positives_added": int((called_b & ~called_a & positive).sum()),
            "false_positives_added": int((called_b & ~called_a & ~positive).sum()),
            "true_positives_removed": int((called_a & ~called_b & positive).sum()),
            "false_positives_removed": int((called_a & ~called_b & ~positive).sum()),
        },
        "squared_error_change_on_positives": {
            name: {"events": int(mask.sum()), "sum": float(change[mask].sum())}
            for name, mask in groups.items()
        }
        | {"total": float(change[positive].sum())},
    }


# Saved arrays.


def write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """A compressed ``.npz`` whose bytes depend only on the arrays (fixed zip timestamps)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as bundle:
        for name in sorted(arrays):
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, np.asarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 0
            bundle.writestr(info, buffer.getvalue())


def read_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def records_from_arrays(arrays: dict[str, np.ndarray]) -> list[P.PredictionRecord]:
    population = str(arrays["population"])
    partition = P.ID_PARTITION if population == "development" else "official"
    folds = arrays["outer_fold"].tolist()
    events = arrays["event_id"].tolist()
    fold_ids = sorted(set(folds))
    records = []
    for p, procedure in enumerate(arrays["procedures"].tolist()):
        chosen = dict(zip(fold_ids, arrays["fold_config"][p].tolist(), strict=True))
        raw = arrays["raw"][p].tolist()
        challenge = arrays["challenge"][p].tolist()
        ranking = arrays["ranking"][p].tolist()
        records += [
            P.PredictionRecord(
                event_id=event,
                outer_fold=fold,
                procedure=procedure,
                horizon=float(arrays["horizon"]),
                raw_forecast=raw[i],
                challenge_forecast=challenge[i],
                ranking_score=ranking[i],
                selected_config_id=chosen[fold],
                partition=partition,
                population=population,
            )
            for i, (event, fold) in enumerate(zip(events, folds, strict=True))
        ]
    return records


def load_records(
    population: str = "development", directory: Path = ARTIFACT_DIR
) -> list[P.PredictionRecord]:
    """The saved predictions of every procedure, for consumers of this package."""
    return records_from_arrays(read_npz(Path(directory) / f"{population}.npz"))
