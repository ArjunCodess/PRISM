# High-risk alert audit

Can a calibrated or conformal alert layer flag the ESA high-risk class (final reported
log10 risk ≥ −6) better than alerting on persistence at −6? **No: on the pooled event-ID test
blocks no rule beats persistence.** The pre-specified primary rule (calibrated logistic,
cost-derived threshold) is worse than persistence. Its decision-cost interval lies above zero. The
calibrated probabilities are well calibrated locally. They do not transfer to the official set,
where high-risk events are about nine times as common.

Every number below comes from `experiments/alert_audit.json`, written by
`.venv/Scripts/python scripts/alert_audit.py` (bootstrap seed 42, 2000 resamples). The report and
the two tables in `ml/artifacts/alert_audit/` reproduce byte for byte (`--check`). The audit fits
no base model. It reads only the saved selector forecasts in `ml/artifacts/selector/`.

## Data and splits

| Run | Fit parts (labels used) | Scored part | High-risk events |
| --- | --- | --- | --- |
| `id_rotation0`–`4` | selector + calibration (2071–2075 events) | test block (1656–1660 events) | 66 of 8293 pooled |
| `redraw_seed42` | selector + calibration (2903 events) | official set (2167 events) | 150 |

* The base models never saw the fit-part labels in the ID rotations. `selector.fit_run` passes
  only training and guard-validation labels to `fmts_review.fit_systems`.
* The five test blocks are disjoint and cover all 8293 eligible events once.
* High-risk share is 0.80% on the pooled test blocks and 0.63–1.25% in the fit parts. On the
  official set it is 6.92%, against 0.79% in its fit parts.
* On `redraw_seed42` the selector part is the guard-validation set that the base models already
  used, so the official layers are not out of sample for the base models.
* `test_alert_audit.py` relabels the test and official events at random. The test checks that
  every fitted number (Platt and logistic coefficients, isotonic steps, conformal and budget
  thresholds) and every alert stays exactly unchanged. A second test checks that relabelling a fit
  part does move them.

## Scores and rules

**Scores.** The alert layers rank events by one of four scores:

* `persistence`, the last report before the cutoff;
* `guarded`, the shipped decision-hurdle forecast;
* `direct`, the direct regression forecast;
* `logistic`, an L2 logistic regression with C = 1 on standardised persistence, guarded, direct,
  logit(atom probability) and log10(max_risk_scaling).

The logistic is fitted on the selector part only, then calibrated and thresholded on the
calibration part. The native scores use both parts.

**Rules.** Each rule is applied per rotation with that rotation's fit parts:

* `*_at_-6`: alert when the forecast itself is ≥ −6.
* `*_platt_cost` / `*_isotonic_cost`: alert when the Platt or isotonic probability is
  ≥ 1/21 = c_fp / (c_fn + c_fp), with a cost of 20 per miss and 1 per false alarm.
* `*_conformal_recallXX`: split-conformal recall guarantee. The rule alerts when the score is ≥ the
  k-th smallest high-risk fit score, with k = ⌊(n+1)(1 − target)⌋. When k = 0 it alerts every event.
* `*_false_alarmX pct`: the lowest threshold that alerts at most 1%, 2% or 5% of the fit
  non-high events.
* `*_platt_review`: a Bayes rule with a review option. It dismisses at p ≤ 0.0125, alerts at
  p ≥ 0.75 and reviews in between at 0.25 per review. Only its decision cost is reported.

**Scoring.**

* Decision cost per event is 20 per miss, 1 per false alarm and 0.25 per review.
* Challenge loss is `fmts_remedies.exact_esa` on a forecast of max(persistence, −6) where a rule
  alerts and −6.001 where it does not. Rules therefore differ only in their alert sets, and
  `persistence_at_-6` is the persistence forecast itself.
* Intervals are 95% percentile intervals from 2000 paired resamples, stratified by rotation, seed
  42. They are conditional on the fits.

**Decision rule.** It was fixed in `CONFIG` before any rule was scored. A rule beats persistence
only if the decision-cost interval against `persistence_at_-6` lies below zero. The primary rule
is `logistic_platt_cost`, and the other rules are screened the same way, unadjusted.

**One change after the first run.** The first run filled alerted events with max(guarded, −6).
That made the baseline's ESA loss 1.087, not the 0.804 of the persistence forecast it is meant to
be, so the fill was switched to persistence. The guarded-fill loss is still reported as
`esa_loss_sensitivity_value` (last column below). Alert sets, decision cost and the verdict do not
depend on the fill.

## Pooled event-ID test blocks (8293 events, 66 high-risk)

Δ columns give the rule minus `persistence_at_-6`. Negative Δcost and negative ΔESA are better.

| Rule | Alerts | TP | FP | FN | Recall | Precision | Cost/event | Δcost 95% CI | Δrecall 95% CI | ESA loss | ΔESA 95% CI | ESA, guarded fill |
| --- | --: | --: | --: | --: | --: | --: | --: | --- | --- | --: | --- | --: |
| `persistence_at_-6` | 308 | 47 | 261 | 19 | 0.712 | 0.153 | 0.0773 | – | – | 0.804 | – | 1.087 |
| `guarded_at_-6` | 231 | 39 | 192 | 27 | 0.591 | 0.169 | 0.0883 | [−0.0012, +0.0260] | [−0.207, −0.048] | 1.135 | [+0.016, +0.819] | 1.135 |
| `direct_at_-6` | 2 | 0 | 2 | 66 | 0.000 | 0.000 | 0.1594 | [+0.0519, +0.1149] | [−0.821, −0.600] | undefined (F2 = 0) | – | – |
| `persistence_platt_cost` | 450 | 53 | 397 | 13 | 0.803 | 0.118 | 0.0792 | [−0.0109, +0.0122] | [+0.029, +0.164] | 0.890 | [+0.000, +0.193] | 1.203 |
| `persistence_isotonic_cost` | 335 | 48 | 287 | 18 | 0.727 | 0.143 | 0.0780 | [−0.0048, +0.0043] | [+0.000, +0.049] | 0.824 | [−0.019, +0.063] | 1.115 |
| `persistence_conformal_recall80` | 568 | 56 | 512 | 10 | 0.848 | 0.099 | 0.0859 | [−0.0061, +0.0223] | [+0.058, +0.222] | 0.981 | [+0.064, +0.334] | 1.327 |
| `persistence_conformal_recall90` | 1658 | 63 | 1595 | 3 | 0.955 | 0.038 | 0.1996 | [+0.1012, +0.1425] | [+0.137, +0.345] | 2.013 | [+0.684, +1.938] | 2.724 |
| `persistence_conformal_recall95` | 5977 | 65 | 5912 | 1 | 0.985 | 0.011 | 0.7153 | [+0.6162, +0.6594] | [+0.167, +0.386] | 6.336 | [+3.176, +8.926] | 8.573 |
| `persistence_false_alarm1pct` | 98 | 20 | 78 | 46 | 0.303 | 0.204 | 0.1203 | [+0.0195, +0.0697] | [−0.532, −0.293] | 1.882 | [+0.393, +2.344] | 2.066 |
| `persistence_false_alarm2pct` | 202 | 37 | 165 | 29 | 0.561 | 0.183 | 0.0898 | [−0.0015, +0.0295] | [−0.242, −0.068] | 0.889 | [−0.062, +0.297] | 1.154 |
| `persistence_false_alarm5pct` | 446 | 54 | 392 | 12 | 0.818 | 0.121 | 0.0762 | [−0.0147, +0.0101] | [+0.040, +0.186] | 0.868 | [−0.030, +0.158] | 1.174 |
| `guarded_platt_cost` | 386 | 48 | 338 | 18 | 0.727 | 0.124 | 0.0842 | [+0.0013, +0.0110] | [+0.000, +0.049] | 0.894 | [+0.044, +0.164] | 1.210 |
| `guarded_isotonic_cost` | 302 | 44 | 258 | 22 | 0.667 | 0.146 | 0.0842 | [+0.0001, +0.0164] | [−0.100, +0.000] | 0.858 | [−0.003, +0.154] | 1.157 |
| `guarded_conformal_recall80` | 915 | 55 | 860 | 11 | 0.833 | 0.060 | 0.1302 | [+0.0377, +0.0666] | [+0.049, +0.205] | 1.415 | [+0.344, +0.990] | 1.915 |
| `guarded_conformal_recall90` | 2061 | 63 | 1998 | 3 | 0.955 | 0.031 | 0.2482 | [+0.1496, +0.1910] | [+0.143, +0.346] | 2.436 | [+0.925, +2.659] | 3.295 |
| `guarded_conformal_recall95` | 6180 | 66 | 6114 | 0 | 1.000 | 0.011 | 0.7372 | [+0.6368, +0.6818] | [+0.179, +0.400] | 6.442 | [+3.255, +9.170] | 8.717 |
| `guarded_false_alarm1pct` | 100 | 20 | 80 | 46 | 0.303 | 0.200 | 0.1206 | [+0.0199, +0.0701] | [−0.532, −0.293] | 1.893 | [+0.401, +2.372] | 2.077 |
| `guarded_false_alarm2pct` | 201 | 37 | 164 | 29 | 0.561 | 0.184 | 0.0897 | [−0.0015, +0.0294] | [−0.242, −0.068] | 0.887 | [−0.063, +0.295] | 1.151 |
| `guarded_false_alarm5pct` | 441 | 49 | 392 | 17 | 0.742 | 0.111 | 0.0883 | [+0.0030, +0.0172] | [+0.000, +0.077] | 0.950 | [+0.074, +0.257] | 1.285 |
| `direct_platt_cost` | 316 | 14 | 302 | 52 | 0.212 | 0.044 | 0.1618 | [+0.0568, +0.1162] | [−0.635, −0.366] | 8.596 | [+3.665, +17.146] | 8.854 |
| `direct_isotonic_cost` | 395 | 20 | 375 | 46 | 0.303 | 0.051 | 0.1562 | [+0.0520, +0.1089] | [−0.552, −0.265] | 5.817 | [+2.269, +10.217] | 6.021 |
| `direct_conformal_recall80` | 1245 | 54 | 1191 | 12 | 0.818 | 0.043 | 0.1726 | [+0.0743, +0.1166] | [−0.015, +0.226] | 2.326 | [+0.724, +2.787] | 2.977 |
| `direct_conformal_recall90` | 1881 | 60 | 1821 | 6 | 0.909 | 0.032 | 0.2341 | [+0.1353, +0.1777] | [+0.081, +0.309] | 2.429 | [+0.917, +2.673] | 3.262 |
| `direct_conformal_recall95` | 5885 | 66 | 5819 | 0 | 1.000 | 0.011 | 0.7017 | [+0.6007, +0.6458] | [+0.179, +0.400] | 6.147 | [+3.090, +8.702] | 8.318 |
| `direct_false_alarm1pct` | 67 | 5 | 62 | 61 | 0.076 | 0.075 | 0.1546 | [+0.0486, +0.1099] | [−0.750, −0.522] | 15.623 | [+6.060, +59.801] | 15.902 |
| `direct_false_alarm2pct` | 181 | 11 | 170 | 55 | 0.167 | 0.061 | 0.1531 | [+0.0475, +0.1074] | [−0.680, −0.409] | 8.265 | [+3.400, +18.615] | 8.435 |
| `direct_false_alarm5pct` | 430 | 21 | 409 | 45 | 0.318 | 0.049 | 0.1578 | [+0.0539, +0.1100] | [−0.537, −0.250] | 6.055 | [+2.503, +10.903] | 6.261 |
| **`logistic_platt_cost`** (primary) | 426 | 47 | 379 | 19 | 0.712 | 0.110 | 0.0915 | [+0.0005, +0.0285] | [−0.082, +0.079] | 1.075 | [+0.074, +0.595] | 1.316 |
| `logistic_isotonic_cost` | 507 | 46 | 461 | 20 | 0.697 | 0.091 | 0.1038 | [+0.0130, +0.0398] | [−0.094, +0.062] | 1.238 | [+0.196, +0.810] | 1.629 |
| `logistic_conformal_recall80` | 884 | 57 | 827 | 9 | 0.864 | 0.064 | 0.1214 | [+0.0275, +0.0592] | [+0.070, +0.241] | 1.329 | [+0.286, +0.863] | 1.799 |
| `logistic_conformal_recall90` | 3012 | 61 | 2951 | 5 | 0.924 | 0.020 | 0.3679 | [+0.2705, +0.3088] | [+0.119, +0.317] | 3.545 | [+1.544, +4.513] | 4.796 |
| `logistic_conformal_recall95` | 8293 | 66 | 8227 | 0 | 1.000 | 0.008 | 0.9920 | [+0.8921, +0.9358] | [+0.179, +0.400] | 8.555 | [+4.458, +12.603] | 11.575 |
| `logistic_false_alarm1pct` | 104 | 22 | 82 | 44 | 0.333 | 0.212 | 0.1160 | [+0.0175, +0.0639] | [−0.500, −0.267] | 1.982 | [+0.409, +2.577] | 2.086 |
| `logistic_false_alarm2pct` | 207 | 34 | 173 | 32 | 0.515 | 0.164 | 0.0980 | [+0.0049, +0.0399] | [−0.297, −0.106] | 1.255 | [+0.079, +1.063] | 1.341 |
| `logistic_false_alarm5pct` | 450 | 49 | 401 | 17 | 0.742 | 0.109 | 0.0894 | [−0.0040, +0.0268] | [−0.062, +0.123] | 1.066 | [+0.066, +0.564] | 1.306 |

**Verdict.** No rule's decision-cost interval lies below zero (`rules_with_interval_below_zero` is
empty).

* **Primary rule.** `logistic_platt_cost` costs 0.0915 per event against 0.0773, interval
  [+0.0005, +0.0285]: worse than persistence. Its ESA loss is also worse, 1.075 against 0.804.
* **Ties with persistence.** The closest rules re-threshold persistence: `persistence_false_alarm5pct`
  (0.0762), `persistence_isotonic_cost` (0.0780) and `persistence_platt_cost` (0.0792). Their
  intervals straddle zero. They buy recall (up to +0.09) with more false alarms and are not better
  on ESA loss.
* **Oracle headroom.** Even the best single threshold on persistence, chosen on the test blocks
  themselves (−6.354 in `operating_points.tsv`), costs 0.0698. That is a test-tuned bound, not a
  result.

**Conformal recall.** The guarantees hold on the pooled blocks, but with little information.
Pooled recall is 0.848, 0.955 and 0.985 for persistence at targets 0.8, 0.9 and 0.95. With 5–26
high-risk fit events per rotation, the 95% target gives k = 0 in most rotations, so the rule
alerts on everything. The logistic rule alerts on all 8293 events. At 90% recall, 1658–3012
alerts are needed, at a precision of 2–4%.

**Ranking.** These figures are from `ranking`, pooled. ROC AUC is 0.958 for persistence, 0.944 for
guarded, 0.913 for direct and 0.949 for logistic. Every score is below persistence:

* guarded, interval [−0.027, −0.001];
* direct, interval [−0.062, −0.030];
* logistic, interval [−0.016, −0.001].

Average precision is 0.180 for persistence, 0.184 for guarded, 0.060 for direct and 0.163 for
logistic.

**Calibration within the release.** Expected over observed high-risk count is 1.04 for Platt on
persistence and 1.06 for the logistic. Brier is 0.00729 and 0.00719, against 0.00791 for the
constant fit-part rate.

**Review rule.** It is descriptive only, because a rule that may defer is not comparable to one
that must decide. No calibrated probability reaches 0.75, so this rule never alerts. On
persistence it sends 1098 events (13%) to review, still misses 6 and costs 0.0476 per event. That
assumes a review that costs 0.25 and is always right.

## Official set (descriptive transfer, 2167 events, 150 high-risk)

**Calibration does not transfer.** The share of high-risk events is 6.92% against 0.79% in the fit
parts. Platt probabilities predict 0.21 times the observed high-risk count on persistence and 0.26
times on the logistic. In the top band (p ≥ 1/21), persistence predicts 25.6 high-risk events
against 128 observed. Under this prevalence shift, lower thresholds pay off:

| Rule | Alerts | TP | FP | FN | Recall | Cost/event | ESA loss |
| --- | --: | --: | --: | --: | --: | --: | --: |
| `persistence_at_-6` | 178 | 115 | 63 | 35 | 0.767 | 0.3521 | 0.694 |
| `persistence_platt_cost` | 258 | 128 | 130 | 22 | 0.853 | 0.2630 | 0.687 |
| `persistence_isotonic_cost` | 215 | 124 | 91 | 26 | 0.827 | 0.2820 | 0.674 |
| `persistence_conformal_recall80` | 309 | 134 | 175 | 16 | 0.893 | 0.2284 | 0.696 |
| `persistence_false_alarm5pct` | 253 | 128 | 125 | 22 | 0.853 | 0.2607 | 0.683 |
| `logistic_platt_cost` (primary) | 211 | 115 | 96 | 35 | 0.767 | 0.3673 | 0.755 |
| `logistic_conformal_recall90` | 544 | 141 | 403 | 9 | 0.940 | 0.2690 | 0.832 |

On the official set, persistence and guarded make identical calls. The full table is under
`official_transfer.rules`. These rows have no intervals. The redraw's layers reuse the guard
validation set, and the official labels have been seen before. The lower cost of the re-thresholded
persistence rules here comes from a ninefold higher base rate. The layers were not calibrated for
that rate, so this is not evidence that the alert layer helps. Conformal recall also held only
partly: direct (0.773) and logistic (0.793) fall below the 0.8 target.

## Limits

* All local and official labels were examined in earlier rounds. The base forecasts, features and
  splits come from those rounds.
* There are 66 high-risk test events in total, so recall moves in steps of 1.5 points and every
  interval is wide.
* The five fits share training events. Intervals resample test events with the fits held fixed.
* The conformal guarantee is marginal and assumes that high-risk events are exchangeable between
  the fit and test parts. It holds on average over fit sets, not in each block.
* The logistic has only 5–15 high-risk events to fit on and 6–17 to be thresholded on, per
  rotation. A richer model would need more positive events than the held-out parts contain.
* Secondary contrasts are not adjusted for multiple comparisons.

## Reproduce

```
.venv/Scripts/python scripts/alert_audit.py            # writes the report and the two tables
.venv/Scripts/python scripts/alert_audit.py --check    # rebuilds in memory; fails on any byte difference
.venv/Scripts/python -m pytest ml/tests/test_alert_audit.py
```

**Files.**

* `ml/src/alert_audit.py` holds the audit logic.
* `scripts/alert_audit.py` is the command-line entry point. It sets one BLAS thread.
* `experiments/alert_audit.json` is the report: config, decision, pooled results, per-rotation
  thresholds and counts, official transfer and input SHA-256 hashes.
* `ml/artifacts/alert_audit/operating_points.tsv` lists recall, false alarms and cost at every
  high-risk score threshold on the pooled blocks.
* `ml/artifacts/alert_audit/thresholds.tsv` lists the fitted conformal and false-alarm thresholds
  per run.
