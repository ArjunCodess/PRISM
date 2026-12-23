# Round 4, WP6: inference, influence, transport and prevalence

Protocol: [R4_PROTOCOL.md](R4_PROTOCOL.md). Numbers: [`inference.json`](../experiments/r4/inference.json) (tests, variation, calibration, earlier rounds, claim table), [`influence.json`](../experiments/r4/influence.json), [`shift.json`](../experiments/r4/shift.json). **The study is retrospective**: every evaluation label was examined in earlier rounds, so nothing here is confirmatory. No forecasting model is fitted by this package.

## Verdicts on H1 to H3

Development, 8,293 events, 66 high. Intervals are the paired outcome-by-block bootstrap (10,000 draws, fits held fixed).

| | Contrast | Estimate (95% CI) | p | Holm p | Status |
|---|---|---|---|---|---|
| H1 | ESA loss, tuned cascade − persistence (0.839 vs 0.804) | +0.035 (−0.054, +0.130) | 0.47 | 1.0 | inconclusive |
| H2 | ESA loss, ordered history − tuned cascade (0.874 vs 0.839) | +0.035 (−0.179, +0.250) | 0.74 | 1.0 | inconclusive |
| H3 | high events found at 5% review, history ranking − latest risk (51 vs 53) | −2 (−6, +3) | 0.63 | 1.0 | inconclusive |

All three point the wrong way. No demonstrated advantage is not equivalence: every interval is wider than the practical effect.

- **Recomputation.** The loss was recomputed from per-event contributions with separately written arithmetic. All 138 comparisons with the cascade, history, protocol and README figures match (`reconciliation` in `inference.json`); there is no mismatch.
- **Robustness of the test.** The unstratified bootstrap gives p = 0.44, 0.74 and 0.66. A second random stream gives p = 0.46, 0.73 and 0.63.
- No draw was infinite or undefined on these contrasts. Rare-positive cases that produce them are covered by the simulation tests.

## Conditional uncertainty and fitting variation

| | Conditional SD (events resampled, fits fixed) | Across 20 repeated partitions |
|---|---|---|
| H1 | 0.047 | delta mean +0.087, SD 0.074, range −0.005 to +0.230; favourable in 2 of 20; 17 distinct rules in 100 fits |
| H2 | 0.108 | not available |
| H3 | 2.14 events | not available |

For H1 the partition SD is 1.6 times the conditional SD. The two are not added: partitions reuse the same events, and neither covers a new draw of training data.

**Missing.** The history package recorded no repeated-partition fits, so fitting variation of H2 and H3 is not estimated. The cascade saved only sufficient statistics for its repeats, so no paired interval per partition exists. No run resamples the training data.

Two partial views for H2, neither a refit of the contrast: holding ordered history fixed, the cascade's 20 partition losses alone move the estimate between −0.159 and +0.075. The logistic-only and boosting-only choices of ordered history give +0.023 and +0.039 (H3: −1 and −2).

## Influence

| Contrast | Estimate | Positives that differ | Leave-one-positive-out range | Fewest removals that end the sign |
|---|---|---|---|---|
| H1 | +0.035 | 5 of 66 | −0.001 to +0.057 | **1** (event 8767) |
| H2 | +0.035 | 23 of 66 | −0.010 to +0.096 | **1** (event 6552) |
| H3 | −2 | 4 of 66 | −3 to −1 | 2 |
| Narrow promotion − persistence | −0.034 | 3 of 66 | −0.036 to −0.019 | 3 |
| Official tuned cascade − persistence | −0.012 | 3 of 150 | −0.013 to −0.007 | 3 |
| Official ordered history − cascade, loss | +0.001 | 11 of 150 | −0.011 to +0.006 | 1 |
| Official history ranking − latest risk | +14 | 62 of 150 | +14 to +15 | at most 50 (greedy) |

- **H1 rests on one event.** Event 8767 ends at −2.69 with latest risk −3.57; the block-3 rule caps its forecast at −4. Without it the estimate is −0.001, essentially zero.
- **The narrow promotion's gain is three events.** It calls three more high events, and removing all three removes the gain.
- Removals are exhaustive up to 3 events (loss) or 2 (counts) over positives and, for the loss, events whose call differs. Beyond that the figure is a greedy upper bound.

## Transport to the official test

**Predictors are close.** A cross-fitted classifier on 234 pre-cutoff predictors (no event ID, mission ID or label) separates the populations only weakly: AUC 0.521 (0.508–0.535) logistic, 0.524 (0.510–0.538) boosted trees. Seven predictors have a rank standardised difference above 0.1 and none above 0.25. Common support is above 99.9%.

**Outcomes are not.**

| | Development | Official |
|---|---|---|
| Share ending high | 66/8,293 = 0.8% (0.6–1.0) | 150/2,167 = 6.9% (5.9–8.1) |
| Ending high, given latest risk ≥ −6 | 47/308 = 15% (11–20) | 115/178 = 65% (57–72) |
| Ending high, given latest risk < −6 | 19/7,985 = 0.24% | 35/1,989 = 1.8% |
| Latest risk ≥ −6, given ending high | 47/66 = 71% (59–82) | 115/150 = 77% (69–83) |
| Latest risk ≥ −6, given ending low | 261/8,227 = 3.2% | 63/2,017 = 3.1% |

Within each outcome class the latest risk behaves alike, while the share ending high differs about ninefold. That looks closer to a shift in the outcome mix (label shift) than to a shift in predictors (covariate shift). One predictor cannot establish either.

**Predictor weighting.** Density-ratio weights from the classifier (primary: logistic, cap 20; both models and caps 10, 20, 50 and none in the file). This assumes the outcome given the predictors is unchanged, which the table above does not support, so read it as a sensitivity check only.

| Contrast | Development as observed | Reweighted to official | Official as observed | Reweighted to development |
|---|---|---|---|---|
| H1, loss | +0.035 | +0.049 (−0.110, +0.239) | −0.012 | −0.018 (−0.050, +0.003) |
| H2, loss | +0.035 | +0.080 (−0.208, +0.373) | +0.001 | −0.010 (−0.082, +0.054) |
| H3, recall | −0.030 | −0.024 (−0.158, +0.121) | **+0.093** | **+0.010** (−0.039, +0.068) |

- Weighting moves the share ending high only from 0.8% to 1.4–1.8% (official: 6.9%), so it does not reproduce the difference.
- **The official ranking advantage does not survive reweighting**: +0.093 in recall becomes −0.015 to +0.010 across models and caps.
- Effective sample size for the development positives is about 51 to 53 of 66.

## Prevalence scenario

**This is a scenario, not an estimate for any population.** Classes are reweighted, behaviour within each class is as observed, and no rule is re-tuned. Frozen prevalences: 0.2% to 10%.

| Share ending high | Persistence loss | Persistence recall at 5% | H1 | H2 | H3 recall difference |
|---|---|---|---|---|---|
| Development events: | | | | | |
| 0.2% | 1.91 | 0.82 | +0.147 | +0.007 | −0.030 |
| 0.8% (observed) | 0.80 | 0.80 | +0.035 | +0.035 | −0.030 |
| 2% | 0.58 | 0.77 | +0.012 | +0.041 | −0.008 |
| 7% | 0.48 | 0.48 | +0.002 | +0.044 | +0.010 |
| Official events: | | | | | |
| 0.8% | 1.16 | 0.83 | −0.003 | +0.058 | +0.020 |
| 2% | 0.84 | 0.79 | −0.009 | +0.019 | +0.007 |
| 6.9% (observed) | 0.69 | 0.47 | −0.012 | +0.001 | +0.093 |

- The loss of one unchanged procedure depends strongly on the prevalence, so losses from the two populations are not comparable.
- At the official prevalence, 5% of the events is fewer than the positives, so recall at that budget has a low ceiling.
- Development intervals for H1 to H3 include zero at every prevalence. The official H3 interval excludes zero only near the observed prevalence.

## Calibration evidence

Two kinds of evidence are kept apart.

- **Split conformal** (round 1) has a finite-sample guarantee, averaged over calibration draws, for test events exchangeable with calibration events that no fit used.
  - Local test: the guarantee applies under exchangeability, with 11 high calibration events and 9 high test events. Direct regression's class-conditional sets cover 8 of 9.
  - Official test: no marginal guarantee, because the share of high events differs. A class-conditional guarantee would need exchangeability within class, which is not established. The 140 of 150 (93.3%) is an observation.
- **Pooled out-of-fold calibration** (round 4) and **cross-conformal pooling** (round 3) carry no split-conformal guarantee.
  - Ordered-history probabilities expect 59.8 high events on development (observed 66), but 35.1 on official (observed 150). Calibration does not transfer.
  - The round 3 cross-conformal figure (138 of 150) is quoted from its report; its arrays are not tracked.

## Claim table

23 claims in `inference.json` under `claims`: 7 supported, 4 inconclusive, 1 contradicted, 11 exploratory. "Supported" for an earlier round means the statement reproduces from its saved arrays, not that it generalises.

| ID | Claim (short) | Status |
|---|---|---|
| H1, H2, H3 | the three prespecified advantages | inconclusive |
| R4-chronology | message order adds over order-free summaries (−0.086) | inconclusive |
| R4-block | leaving out any block still leaves the cascade worse | supported |
| R4-stability | narrow promotion chosen in 95 of 100 repeat fits | supported |
| E-tie | guarded hurdle ties persistence on official loss with identical calls | supported |
| E-seeds | 20 seeds: better 2, tied 7, worse 11 | supported |
| E-ensemble | 20-seed ensemble ties persistence | supported |
| E-blocks | guarded worse on pooled ID blocks, 1.135 vs 0.804 (difference +0.331, CI +0.086 to +0.645) | supported |
| E-coverage | category sets raise official high-risk coverage from 24.0% to 93.3% | supported |
| E-exchangeable | development and official are exchangeable (premise check, claimed nowhere earlier) | contradicted |
| R4-promotion | narrow promotion lowers development loss | exploratory |
| R4-shuffle (3) | shuffling earlier messages raises loss | exploratory |
| R4-official (4) | official cascade, history loss, history ranking, snapshot ranking | exploratory |
| E-mae (2) | guarded hurdle lowers non-floor MAE: local −0.764 (−1.393, −0.175), official −1.095 (−1.578, −0.635) | exploratory |
| E-cross | cross-conformal covers 138 of 150 | exploratory, not re-checked |

## Limits

- Intervals hold every fit, the domain model and the weights fixed.
- The analysis settings here (domain models, caps, prevalences, removal limits) were fixed in code during this retrospective study, after the H1 to H3 results were known. They are not preregistered.
- Secondary contrasts are not adjusted for multiplicity.
- Repeated predictions of an event (partitions, seeds, redraws) are summarised side by side and never pooled as further events.

## Commands

```
.venv/r2/Scripts/python scripts/r4_inference.py --local   # needs data/raw; saves arrays, writes reports
.venv/r2/Scripts/python scripts/r4_inference.py --check   # replay byte for byte, no raw data
.venv/Scripts/python -m pytest ml/tests/test_r4_inference.py ml/tests/test_r4_shift.py
```

`ml/artifacts/r4/inference/labels.npz` holds event IDs and final risks. `transport.npz` holds the cross-fitted domain scores, latest risks, message counts and predictor differences. Byte-identical replay was checked on one Windows machine only.
