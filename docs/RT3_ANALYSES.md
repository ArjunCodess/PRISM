# Red-team round 3: analyses with existing data

This record answers the points of `docs/RED_TEAM_R3.md` that the existing ESA data and CPU compute can address: #3 (risk bands), #5 (refit uncertainty), #9 (selector on the decision metric), #6 (tail calibration), #4 (censored model) and #10 (multiplicity). Every number below comes from `experiments/rt3_analyses.json` (sha256 `1a880fc998ba0659f31edd285b460080b419a69626f08c1b23f2e0c31a336b5b`), written by `ml/src/rt3_analyses.py`. All of these analyses are **exploratory and post hoc**: they reuse labels that earlier rounds had already examined.

## What was run

- **Refit grid.** There are 100 refits of the frozen round-1 systems (`selector.fit_run`): 20 XGBoost seeds (42–51 and 1042–1051, the seeds of `fit_sensitivity`) × 5 event-ID rotations (20 blocks, 4 test blocks per rotation, as in `selector_config.json`). The five test sets partition the 8,293 eligible events. Every refit also predicts the 2,167 official events, which are never used in training.
- **Censored fits.** Six Tobit-type fits at seed 42: one on the frozen split, and one on each of the five rotations.
- **Bootstrap.** 2,000 draws with `numpy.random.default_rng([42, k])`. Each analysis uses a fixed stream `k`, and the streams are listed in the JSON under `seeds.bootstrap.streams`.
- **Pre-specification.** The design and the smallest effects of interest were written into the module docstring before any of these numbers were computed. The only evidence of that order is the file history. It is not an independent registration.

### Verification

All of these checks were run and passed.

- The seed-42 refits of rotations 0–4 equal the saved `ml/artifacts/selector/id_rotation{r}.npz` arrays bit for bit.
- A seed-43 refit of the frozen split equals the seed-43 arrays in `ml/artifacts/ensemble/esa_seed42.npz` on both the test and the official events. Passing the seed through the config is therefore the same as the `fit_sensitivity` XGBoost override.
- Recomputed from the saved ensemble arrays, the frozen-split 20-seed tally of guarded minus persistence official loss is 2 better, 7 tied and 11 worse. This is the count already reported by `fit_sensitivity.json`.
- The pipeline is byte-reproducible.
  - A second, independent `--stage all` run into a separate cache gave an identical fit manifest: the content digests of all 106 arrays and the 7 verification flags matched.
  - The report built from either cache is byte-identical.
  - Two report runs from the same cache are byte-identical.
  - `test_recorded_report_replays_byte_for_byte` replays the recorded JSON.

## 1. Error by risk band (red team #3)

The bands are bands of the final risk y. The top band is [−6, 0] because the challenge's high-risk class is y ≥ −6; no event has y exactly −6. All differences below are guarded minus persistence MAE.

| Band | Official, seed-42 frozen fit | Pooled ID, seed-42 | Official, 100 refits (nested) | Pooled ID, 20 seeds (nested) |
|---|---|---|---|---|
| floor (−30) | −0.787 [−0.953, −0.637], n = 1,673 | −0.674 [−0.744, −0.602], n = 6,838 | −0.790 [−1.105, −0.506] | −0.655 [−1.036, −0.327] |
| (−30, −10] | −2.878 [−3.732, −2.041], n = 246 | −1.621 [−1.947, −1.294], n = 962 | −2.326 [−3.252, −1.430] | −1.699 [−2.376, −1.006] |
| (−10, −6) | **+1.295** [+0.814, +1.721], n = 98 | **+1.943** [+1.698, +2.182], n = 427 | **+1.925** [+1.053, +3.067] | **+1.931** [+1.085, +2.876] |
| [−6, 0] (high risk) | +0.267 [−0.281, +0.760], n = 150 | **+1.616** [+0.981, +2.282], n = 66 | **+1.293** [+0.040, +3.238] | **+1.568** [+0.323, +3.931] |

Absolute official MAE in the high band (seed 42) is 1.747 for persistence, 2.013 for guarded and 13.140 for direct. Guarded is biased low near and above the threshold: its bias is −2.118 in (−10, −6) and −1.756 in [−6, 0], against −0.511 and −1.490 for persistence. Over the 100 refits, guarded is worse than persistence in both upper bands in 96 refits and tied in 4.

**Verdict.** The red-team concern is confirmed and sharpened. The guarded policy's MAE gain lies entirely below −10. In the band just below the threshold, and in the high-risk band, it is *worse* than persistence. That holds across the refits, and in the high band on the pooled ID blocks. On the official events, the seed-42 interval for the high band includes zero, and that band's nested contrast does not survive Holm (see §6).

## 2. Nested uncertainty with the refit as the unit (red team #5)

| Contrast (guarded − persistence) | Estimate | Nested 95% | Fits only 95% | Events only 95% | Refits better / tied / worse |
|---|---|---|---|---|---|
| Official challenge loss (mean over the grid, as planned) | +∞ | [−0.0005, +∞] | [−0.0004, +∞] | [+∞, +∞] | 3 / 53 / 44 of 100 |
| Official challenge loss, refit median (post hoc) | 0.0 | [0.0, 27.30] | | | |
| Official MAE | −0.698 | [−0.886, −0.536] | [−0.832, −0.595] | [−0.819, −0.577] | 96 / 4 / 0 |
| Pooled ID challenge loss (mean over seeds) | +0.333 | [+0.0008, +2.333] | [+0.0016, +1.962] | [+0.024, +0.853] | 0 / 0 / 20 seeds |
| Pooled ID MAE | −0.626 | [−0.827, −0.442] | [−0.819, −0.462] | [−0.693, −0.553] | 20 / 0 / 0 seeds |

- **Infinite loss.** One refit, seed 1043 on rotation 4, has infinite official loss: F2 = 0, with one high call. That makes the planned grid mean infinite. As a deviation added *after* seeing this, the report adds the refit median, resampled exactly like the nested mean.
- **The guard is not always selected.** The validation search dropped the persistence guard in 24 of the 100 refits: all 20 seeds on rotation 4 and 4 refits on rotation 3. So "ties persistence by construction" holds only where the guard is selected, and rotation 4 never selects it. 56 refits chose the seed-42 setting (threshold 0.95, weight 1.0, guard on).
- **Where the variance comes from.** For official MAE, the rotation mean square is 0.338, against 0.057 for seeds (residual 0.052). The estimated variance components are 0.0143 for rotation and 0.0008 for seed. Changing the training partition moves the result far more than changing the XGBoost seed. Five rotations are few, so the rotation component is poorly estimated.

**Verdict.** The MAE improvement survives refit-level uncertainty. On the challenge loss, the guarded policy is not better than persistence anywhere: never on the pooled ID blocks (worse in 20 of 20 seeds), and better in only 3 of the 100 official refits. On the official events the median contrast is 0 and the upper tail is unbounded.

## 3. Decision-metric selector (red team #9)

The family of 17 candidates may add or drop high calls; see the module docstring. A candidate is chosen on each refit's selector rows by challenge loss, then MAE. The smallest effect of interest was set before computing: **0.05** challenge-loss units, and 0.03 for MAE.

- **Choices over the 100 refits.** `call_drop_0.5` 48, `call_drop_0.7` 32, `call_add_-6.25` 17, blend of direct and persistence at weight 0.25 2, persistence 1.
- **Primary contrast** (selector − guarded, challenge loss, pooled ID test blocks): **+0.443**, nested 95% [−0.256, +1.546], 90% [−0.170, +1.339]. It is worse in 18 of 20 seeds (range −0.061 to +0.831). **Verdict: inconclusive at δ = 0.05.** The selector is not shown superior, not non-inferior, not equivalent, and not shown worse. The interval is about 36 times wider than the margin, so this design cannot resolve a 0.05 effect.
- **Against persistence.**
  - Pooled ID challenge loss: +0.776 [−0.055, +3.264], worse in 20 of 20 seeds. Inconclusive.
  - Official challenge loss: +3.00 [+0.108, +11.28], worse in 98 of 100 refits. **Shown worse.**
- **MAE.** Pooled ID MAE against guarded is +0.0084 [−0.0127, +0.0644], which is inconclusive at 0.03. On the official events, the refit-median MAE contrast against guarded is −0.0027, 90% [−0.0074, +0.0029], which is equivalent within ±0.03. That reading is post hoc, because it uses the median.

**Verdict.** The selector was given the freedom to change high calls and was scored on the decision metric, as the red team asked. It did not beat the guarded policy or persistence. Its calls are selected on two blocks (828–830 events, of which 5–15 are high risk at seed 42), and they make the challenge loss worse on average.

## 4. Tail calibration with cross-conformal sets (red team #6)

Label-conditional cross-conformal (CV+) sets were built over the 5 rotations at seed 42, with α = 0.1. Each event's residual is out-of-fold: it comes from the one rotation whose test blocks hold it. The high-risk class therefore uses all 66 local high-risk events, and inclusion needs at least 6 of them. A finite radius needs n ≥ 9; this was recomputed in the report.

| Official events (n = 2,167, 150 high risk) | Guarded, CV+ | Persistence, CV+ |
|---|---|---|
| High-risk coverage | 138/150 = **92.0%**, Clopper–Pearson 95% [86.4, 95.8] | 139/150 = 92.7% [87.3, 96.3] |
| All events | 90.8% [89.5, 92.0] | 89.5% [88.1, 90.7] |
| Review rate | 24.8% | 24.5% |
| Mean high-set width on high events (maximum 6) | 5.17 | 5.08 |
| High coverage over 20 seeds | 0.900–0.940, mean 0.919 | 0.927 |

For comparison, split conformal at seed 42 uses each rotation's own calibration blocks, which hold 6, 11, 17, 9 and 11 high-risk events. Rotation 0 has 6 < 9 high-risk calibration events. Its radius is infinite, so it covers 150 of 150 by reviewing 100% of events. The other four rotations cover 143, 148, 140 and **118** of 150; rotation 4 reaches only 78.7%, with review rates of 15–43%.

**Verdict.** The fix works as the red team expected. Cross-conformal removes the dependence on a single calibration split and gives high-risk coverage near nominal: 92.0%, with a lower Clopper–Pearson bound of 86.4%. Two caveats apply:

- High sets span about 5.2 of the 6 log-units available, so a set says little more than "could be high risk".
- The finite-sample guarantee of CV+ is 1 − 2α. Label-conditional validity under the enriched official prevalence (6.9% high risk against 0.8% locally) assumes the class-conditional feature distributions are unchanged. That assumption is not tested here.

## 5. Censored (Tobit-type) likelihood on the real data (red team #4)

The censored model has a Gaussian latent, left-censored at −30.

- **Candidates.** A linear Tobit with an analytic-gradient L-BFGS fit (`fmts_remedies.GaussianTobit` stops at its evaluation limit with 233 features), and a boosted Tobit (XGBoost `survival:aft` on t = exp(y + 30), with and without a persistence offset, scale 0.5, 1, 2 or 4). Each comes with and without the persistence guard.
- **Forecast and selection.** The forecast is the censored median. One candidate is chosen on guard-validation rows by the guarded policy's own key.
- **What was chosen.** A boosted Tobit was chosen in all 6 fits: guarded in 5, and unguarded on rotation 4. The linear Tobit was never chosen. On rotation 4 its σ reached the optimiser's upper bound e^5, which makes that fit degenerate; the report flags it.

| | Challenge loss | MAE | Floor-band MAE | Non-floor bands (−30,−10] / (−10,−6) / [−6,0] |
|---|---|---|---|---|
| Official, censored (selected) | 0.694 | **2.870** | 1.775 | 6.92 / 9.81 / 3.91 |
| Official, guarded | 0.694 | 4.352 | 4.694 | 4.07 / 2.80 / 2.01 |
| Official, persistence | 0.694 | 5.209 | 5.481 | 6.94 / 1.51 / 1.75 |
| Pooled ID, censored | 1.132 | 2.656 | 1.600 | 6.85 / 9.68 / 5.47 |
| Pooled ID, guarded | 1.135 | 4.536 | 4.662 | 4.33 / 3.26 / 2.82 |
| Pooled ID, persistence | **0.804** | 5.167 | 5.335 | 5.95 / 1.32 / 1.21 |

The contrasts below hold the fits fixed (seed 42 only) and resample events:

- **Official MAE.** Censored − guarded −1.481 [−1.741, −1.246]; censored − persistence −2.339 [−2.658, −2.035].
- **Official challenge loss.** Exactly 0 against both, because the guard copies persistence's high calls.
- **Pooled ID challenge loss.** Censored − guarded −0.0023 [−0.009, 0.0]; censored − persistence +0.329 [+0.012, +0.827].

**Verdict.** This negative result is reported as it stands. Fitting the censored likelihood that the floor audit points to does not give a better decision rule. On the challenge loss it ties persistence on the official events, only through the guard, and it is worse than persistence on the pooled ID blocks. Its large MAE gain comes entirely from the floor band: it predicts −30 well. In every non-floor band it is worse than the guarded policy, and in the two upper bands it is much worse than persistence. This repeats the atom-mass pattern of `atom_shift.json`; it is not a new route past persistence. These results come from one seed and do not include refit uncertainty.

## 6. Multiplicity (red team #10)

The report lists the analyses already run on these labels: the 13 rows of supplement Table S17, with the workload and prevalence audits, and the Windows and Linux refits, each listed separately. This record is the 16th.

As a rough lower bound on earlier comparisons, the JSON records hold 4,184 keys ending in `ci95` and 8 p-value keys. Most of these keys sit in `refit_linux.json` (2,922) and `selector.json` (806). Several records report only counts or point values, so they contribute none.

The family added here has **24 contrasts**: 8 band contrasts, 4 nested, 4 selector challenge-loss and 8 censored. Each has a two-sided percentile-bootstrap p-value with the add-one rule. The smallest attainable value at 2,000 draws is 0.001.

- 17 contrasts have raw p < 0.05.
- **14** survive Holm: 7 band contrasts, guarded − persistence MAE on both the official events and the pooled ID blocks, selector − persistence official loss, and 4 censored MAE contrasts.
- **15** survive Benjamini–Hochberg. These are the 14 above plus guarded − persistence pooled ID loss (BH 0.026, Holm 0.160).
- Do not survive Holm: the official high-band contrast (Holm 0.369), the official guarded − persistence loss (Holm 1.0), the primary selector contrast (Holm 1.0), and censored − persistence pooled ID loss (Holm 0.384).

Every surviving MAE contrast points the same way as the pattern above. MAE gains appear only where the floor band dominates. No contrast shows any method beating persistence on the challenge loss.

## Deviations and limits

- **Refit median.** It was added after the pre-set mean turned out infinite. It is labelled `median_over_refits_post_hoc` in the JSON.
- **Linear Tobit.** It replaces the repository's `GaussianTobit` fit, which does not converge with 233 features. Its rotation-4 fit is degenerate (σ at the bound) and was not selected.
- **Refits overlap.** Rotations share training events. Block resampling over 5 clusters is crude, and the ratio-valued challenge loss gives heavy upper tails (for example, pooled ID fits-only [+0.0016, +1.962]).
- **One seed for some results.** The censored-model contrasts and the CV+ sets with widths are seed 42 only. CV+ high-risk coverage is also reported for all 20 seeds.
- **No new labels.** Nothing here is confirmatory, and a second archive remains the only cure (red team #10).

## Commands

```
.venv/r2/Scripts/python.exe scripts/rt3_analyses.py --stage fit      # about 6 min here (second run), needs data/raw and XGBoost 3.4.0
.venv/r2/Scripts/python.exe scripts/rt3_analyses.py --stage report   # about 42 s, saved arrays only
.venv/r2/Scripts/python.exe -m pytest ml/tests/test_rt3_analyses.py
```

Environment: Windows 10, Python 3.14.0, NumPy 2.4.6, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.8.0, XGBoost 3.4.0, `OPENBLAS_NUM_THREADS=1`.

## Files

- `ml/src/rt3_analyses.py`: the analyses, with the pre-specification in the docstring.
- `scripts/rt3_analyses.py`: the CLI.
- `ml/tests/test_rt3_analyses.py`: 22 tests. They include leakage tests: withheld outcomes cannot change the censored fits; the selector applies to rows with no outcome; each event gets one out-of-fold residual; rotation test blocks partition the events and never train their own model. They also include the byte-for-byte replay.
- `experiments/rt3_analyses.json`: the report.
- `ml/artifacts/rt3_analyses/`: the fit cache, 106 `.npz` files and `manifest.json`, about 20 MB. The report stage reads it.
