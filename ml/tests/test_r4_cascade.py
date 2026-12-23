import importlib.util

import numpy as np
import pytest
import r4_cascade as C
import r4_data
import r4_metrics as M
import r4_protocol as P

spec = importlib.util.spec_from_file_location("r4_cascade_script", P.ROOT / "scripts/r4_cascade.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


@pytest.fixture(scope="module")
def config():
    return C.load_config()


@pytest.fixture(scope="module")
def population():
    return r4_data.synthetic_population(600, seed=1)


def history(event_id, risk, miss=100.0, span=10.0, kind="DEBRIS"):
    columns = ("time_to_tca", "risk", "miss_distance", "t_span")
    return P.EventHistory(
        event_id, "development", 2.0, columns, np.array([[2.5, risk, miss, span]]), (kind,)
    )


def relabel(population, event_ids, values):
    final = np.array(population.labels.final_risk)
    final[population.positions(event_ids)] = values
    labels = P.DevelopmentLabels(population.event_ids, final, population.labels.target_time_to_tca)
    return P.Population(population.histories, labels)


def rule_of(config, config_id):
    return {r.config_id: r for r in C.candidate_rules(config)}[config_id]


def test_every_search_holds_identity_and_the_primary_is_the_union(config):
    union = {r.config_id for r in C.candidate_rules(config)}
    separate = set()
    for name, families in C.PROCEDURE_FAMILIES.items():
        rules = C.candidate_rules(config, families)
        assert rules[0].is_identity, name
        assert len({r.config_id for r in rules}) == len(rules)
        separate |= {r.config_id for r in rules}
    assert separate == union
    assert C.PRIMARY == "tuned_cascade"
    assert min(C.candidate_rules(config), key=lambda r: r.complexity).is_identity


def test_rules_are_inspectable(config):
    steps = rule_of(config, "promote(w=0.3,v=-5.6)").describe()
    assert steps == [
        "Call high when -6.30 <= latest risk < -6.00, with value -5.60.",
        "Keep a latest risk of -6 or more as it is.",
    ]
    for rule in C.candidate_rules(config):
        assert rule.describe() and all(isinstance(line, str) for line in rule.describe())


def test_promotion_offset_cap_and_veto_do_what_they_say(config):
    events = [
        history(0, -30.0),
        history(1, -6.31),
        history(2, -6.3),
        history(3, -6.0),
        history(4, -3.0),
        history(5, -6.1, miss=30000.0),
        history(6, -5.0, miss=30000.0),
    ]
    context = C.Context.from_histories(events)
    latest = context.latest
    promoted = C.apply_rule(rule_of(config, "promote(w=0.3,v=-5.6)"), context)
    np.testing.assert_allclose(promoted, [-30, -6.31, -5.6, -6.0, -3.0, -5.6, -5.0])
    shifted = C.apply_rule(rule_of(config, "offset(+0.10)"), context)
    np.testing.assert_allclose(shifted, np.where(latest == -30, -30, latest + 0.1))
    capped = C.apply_rule(rule_of(config, "stair(w=0.1/0.3,v=-5.6/-5.8,cap=-4)"), context)
    np.testing.assert_allclose(capped, [-30, -6.31, -5.8, -5.6, -4.0, -5.6, -5.0])
    name = "cascade(w=0.2,v=-5.6,cap=none,veto=miss>20000:{})"
    only_promoted = C.apply_rule(rule_of(config, name.format("promoted")), context)
    np.testing.assert_allclose(only_promoted, [-30, -6.31, -6.3, -6.0, -3.0, -6.1, -5.0])
    all_called = C.apply_rule(rule_of(config, name.format("called")), context)
    np.testing.assert_allclose(all_called, [-30, -6.31, -6.3, -6.0, -3.0, -6.1, M.CLIP_VALUE])
    assert np.array_equal(C.apply_rule(C.IDENTITY, context), latest)


def test_staircases_are_monotone(config):
    events = [history(i, r) for i, r in enumerate(np.linspace(-8.0, -2.0, 1201))]
    context = C.Context.from_histories(events)
    for rule in C.candidate_rules(config, ("staircase",)):
        forecast = M.clip_challenge(C.apply_rule(rule, context))
        assert (np.diff(forecast) >= -1e-12).all(), rule.config_id


def test_severity_changes_values_and_never_calls(config):
    events = [history(i, r) for i, r in enumerate([-30.0, -6.2, -6.05, -6.0, -4.0, -3.0])]
    context = C.Context.from_histories(events)
    models = [
        C.fit_severity([-5.0, -4.0, -30.0], [-5.5, -5.0, -5.9], 1.0, -8.0),
        C.fit_severity([-5.0, -4.0], [-30.0, -30.0], 1.0, -8.0),  # no positive
        C.Severity(-9.0, -5.0, 3.0, -8.0, 3),
    ]
    assert models[1].positives == 0
    fixed = C.apply_rule(rule_of(config, "promote(w=0.3,v=-5.6)"), context)
    for model in models:
        fitted = C.apply_rule(rule_of(config, "promote(w=0.3,ridge=1)"), context, model)
        assert np.array_equal(M.is_high(fitted), M.is_high(fixed))
        every = C.apply_rule(
            rule_of(config, "cascade(w=0,ridge_all=10,cap=none,veto=none)"), context, model
        )
        assert np.array_equal(M.is_high(every), M.is_high(context.latest))


def test_tie_rule_is_deterministic_and_prefers_the_simpler_rule(config):
    rules = C.candidate_rules(config)
    losses = np.full(len(rules), 0.5)
    assert rules[C.select_index(rules, losses)].is_identity
    assert rules[C.select_index(rules, np.full(len(rules), np.inf))].is_identity
    assert rules[C.select_index(rules, np.full(len(rules), np.nan))].is_identity
    losses[0] = 0.6
    chosen = rules[C.select_index(rules, losses)].config_id
    assert chosen == "offset(+0.05)"
    order = np.random.default_rng(0).permutation(len(rules))
    shuffled = [rules[i] for i in order]
    assert shuffled[C.select_index(shuffled, losses[order])].config_id == chosen


def test_permuting_held_out_labels_cannot_change_selection_or_predictions(config, population):
    folds = P.id_block_folds(population.event_ids)
    rng = np.random.default_rng(3)
    for candidate in C.candidates(config):
        before, after = [], []
        first = P.run_outer_cv(candidate, population, folds, fitted_out=before)
        held = folds[2]
        values = np.array(population.labels.final_risk)[population.positions(held)]
        changed = relabel(population, held, rng.permutation(values))
        second = P.run_outer_cv(candidate, changed, folds, fitted_out=after)
        assert before[2].selected_config_id == after[2].selected_config_id
        assert [r for r in first if r.outer_fold == 2] == [r for r in second if r.outer_fold == 2]


def test_inner_validation_labels_do_not_reach_the_severity_used_on_them(config, population):
    rules = [C.IDENTITY, rule_of(config, "cascade(w=0,ridge_all=10,cap=none,veto=none)")]
    train = P.make_partition(population, population.event_ids, -1, "official")
    valid = next(iter(train.inner_splits()))[1]
    held = train.event_ids[valid]
    values = np.array(train.targets)[valid]
    # Lower the held-out positives a little: they stay positive, only their squared error moves.
    changed = relabel(population, held, np.where(M.is_high(values), values - 1e-3, values))
    other = P.make_partition(changed, changed.event_ids, -1, "official")
    first = C.inner_trace(rules, train, config)
    second = C.inner_trace(rules, other, config)
    model_free = [0, 1, 2, 4]
    np.testing.assert_array_equal(
        first.fold_sums[1, 0, model_free], second.fold_sums[1, 0, model_free]
    )
    # The severity used on a held-out fold is fitted without it, so its predictions are the same
    # and only the squared errors against the edited labels move.
    fit = next(iter(train.inner_splits()))[0]
    latest = [h.latest_risk for h in train.histories]
    model = C.fit_severity([latest[i] for i in fit], train.targets[fit], 10.0, -8.0)
    context = C.Context.from_histories([train.histories[i] for i in valid])
    predicted = C.apply_rule(rules[1], context, model)
    expected = M.loss_pieces(np.array(other.targets)[valid], predicted).sum(axis=0)
    np.testing.assert_allclose(second.fold_sums[1, 0], expected)


def test_fits_never_touch_official_labels(config, population):
    class Probe(C.CascadeCandidate):
        def fit(self, train, seed):
            with pytest.raises(P.OfficialLabelError):
                r4_data.load_official_labels(purpose="evaluation")
            return super().fit(train, seed)

    official = [
        P.EventHistory(h.event_id, "official", h.horizon_days, h.columns, h.values, h.c_object_type)
        for h in population.histories[:20]
    ]
    records = P.run_official(Probe("threshold_promotion", config), population, official)
    assert len(records) == 20 and {r.outer_fold for r in records} == {-1}
    with pytest.raises(P.OfficialLabelError):
        P.make_partition(P.Population(tuple(official), population.labels), [], 0)


def test_decomposition_is_exact(config):
    y = np.array([-5.0, -5.5, -5.8, -7.0, -30.0, -4.0])
    base = np.array([-5.2, -6.2, -5.9, -5.9, -30.0, -3.0])
    new = np.array([-5.2, -5.6, -6.1, -5.6, -30.0, -4.0])
    result = C.decompose(y, base, new)
    assert result["calls_changed"] == {
        "true_positives_added": 1,
        "false_positives_added": 0,
        "true_positives_removed": 1,
        "false_positives_removed": 0,
    }
    total = result["delta"]["total"]
    assert total == pytest.approx(M.esa_loss(y, new) - M.esa_loss(y, base))
    assert result["identity"]["from_mse"] + result["identity"]["from_f2"] == pytest.approx(total)
    groups = result["squared_error_change_on_positives"]
    parts = ("newly_called", "demoted", "called_by_both_new_value")
    assert sum(groups[name]["sum"] for name in parts) == pytest.approx(groups["total"])
    assert result["losses"]["calls_only"] == pytest.approx(
        M.esa_loss(y, np.array([-5.2, -6.0, -6.001, -5.9, -30.0, -3.0]))
    )
    assert result["losses"]["severity_only"] == pytest.approx(
        M.esa_loss(y, np.array([-5.2, -6.001, -5.9, -5.6, -30.0, -4.0]))
    )


def test_arrays_and_report_replay_byte_for_byte(config, population, tmp_path):
    arrays = [S.local_arrays(population, config, repeats=2) for _ in range(2)]
    paths = [tmp_path / f"run{i}" / "development.npz" for i in range(2)]
    for path, data in zip(paths, arrays, strict=True):
        C.write_npz(path, data)
    assert paths[0].read_bytes() == paths[1].read_bytes()
    saved = C.read_npz(paths[0])
    records = C.load_records("development", paths[0].parent)
    assert records == C.records_from_arrays(arrays[0])
    summary = M.score_records(records, population.labels)
    assert set(summary) == set(C.PROCEDURES)
    reports = [
        S.render(S.build_report(saved, population.labels, None, None, config, draws=200))
        for _ in range(2)
    ]
    assert reports[0] == reports[1]
    # Persistence records are the latest risk, and the trace reproduces every selection.
    latest = np.array([h.latest_risk for h in population.histories])
    assert np.array_equal(saved["raw"][0], latest)
    rules = C.candidate_rules(config)
    for k, sums in enumerate(saved["trace_sums"]):
        chosen = rules[C.select_index(rules, M.loss_from_sums(sums))].config_id
        assert chosen == saved["fold_config"][saved["procedures"].tolist().index(C.PRIMARY), k]


def test_saved_labels_replace_the_raw_files_and_refuse_altered_ones(config, population, tmp_path):
    C.write_npz(tmp_path / "development.npz", S.local_arrays(population, config, repeats=2))
    S.save_labels(tmp_path, population, tmp_path / "no-raw-files")
    entry, labels = S.saved_inputs(tmp_path, "development")
    assert np.array_equal(labels.final_risk, population.labels.final_risk)
    S.load_saved(tmp_path, "development", config, entry, labels)

    altered = np.array(labels.final_risk)
    altered[0] -= 1.0
    other = P.DevelopmentLabels(labels.event_id, altered, labels.target_time_to_tca)
    with pytest.raises(SystemExit, match="labels_sha256"):
        S.load_saved(tmp_path, "development", config, entry, other)
    shifted = entry | {"latest_risk": entry["latest_risk"] + 1.0}
    with pytest.raises(SystemExit, match="latest risk"):
        S.load_saved(tmp_path, "development", config, shifted, labels)
