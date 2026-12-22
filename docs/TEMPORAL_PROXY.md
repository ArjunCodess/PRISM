# Temporal proxy validation

Status: exploratory, written 22 December 2026. All labels were examined in earlier rounds. Evidence: [temporal_proxy.json](../experiments/temporal_proxy.json) (sha256 `75e462a7954f2786bf2d626777c7ddfe567f03261d55b018c067a847dc5cd223`), from `scripts/temporal_proxy.py`.

## Question and answer

True chronological validation is impossible with the released ESA data. No CDM carries a calendar date, and event IDs are not shown to be chronological. This record builds the best time-ordered proxies the released fields allow, trains each only on the earlier part of its ordering, tests on the later part, and says what each proxy can and cannot show. The policy is the validation-selected guarded decision hurdle of `fmts_review.fit_systems`, used unchanged.

- **Event IDs carry no calendar order that the solar-flux fields can detect.** F3M is almost constant inside one event (within-event SD is 1.2% of the between-event SD) yet varies as much between ID-adjacent events as between randomly paired ones (ratio 1.007, one-sided p = 0.833). ID-ordered splits therefore behave like random splits with respect to solar activity. They are not chronological, and they are labelled so.
- **The only genuine clock is `time_to_tca` inside one event.** The primary proxy fits and selects on rows built from messages at or before T−2 only (snapshot at T−4, label the last message at or before T−2) and scores the real task on held-out events (snapshot at T−2, label the final message). Policy MAE is **higher** than persistence by 0.544 (95% interval 0.378 to 0.719). In five random splits the policy is lower by 0.559 to 0.893.
- **A same-task control shows the failure is not simply forward training.** On held-out events, scored on the same pre-cutoff task, the policy beats persistence at the 4-day and 5-day origins (−0.366 and −0.549) and loses at the 3-day origin (+0.185). The pre-cutoff label is at −30 for 0.591 of training events at the 4-day origin, against 0.822 for final labels. The data do not establish why the policy fails to transfer, only that it does.
- **Challenge loss shows no advantage over persistence anywhere.** The policy loss is never below persistence in any of the 15 rows and is equal to it in 10. The real-task test sets have 10 to 19 high-risk events (50 to 59 in the same-task controls), so every interval is wide.

## What ordering information exists

| Field | Ordering it gives | Used here as |
|---|---|---|
| `time_to_tca` | A real clock inside each event. Messages are strictly ordered by it, and the cutoff (T−2 days) is defined on it. It does not align events with each other. | Lead-time runs (genuine within event) |
| `event_id` | Unknown. Not shown to be chronological. | Forward and reverse ID splits, labelled **not chronological**, plus the diagnostic below |
| `F3M` | A slow covariate: SD inside an event is 1.2% of SD between events. Coarse (84 distinct values among 7,977 events) and missing for 316 events. | Pseudo-time coordinate, labelled **not chronological**, both directions |
| `F10`, `SSN` | Faster than F3M (within/between SD 0.145 and 0.287). | Diagnostic only |
| `AP` | Not slow (within/between SD 1.040). | Diagnostic only |

The diagnostic asks whether ID order is calendar order. It compares the mean absolute difference of a flux covariate between events with adjacent IDs against 2,000 random orderings (seed 42). If IDs followed the calendar, F3M would be far smoother along ID order than along a random order, and the ratio would be well below one.

| Covariate | Within-event SD / between-event SD | Adjacent-ID mean abs. difference | Random-order mean | Ratio | One-sided p (smoother than random) | Spearman with ID |
|---|---|---|---|---|---|---|
| F3M | 0.012 | 16.662 | 16.543 | 1.007 | 0.833 | -0.0106 |
| F10 | 0.145 | 16.872 | 16.750 | 1.007 | 0.848 | -0.0085 |
| SSN | 0.287 | 30.720 | 30.599 | 1.004 | 0.719 | -0.0046 |
| AP | 1.040 | 7.380 | 7.431 | 0.993 | 0.131 | -0.0063 |

None is smoother than random. This is evidence against an ID order that follows the calendar locally. It does not recover a date, and it does not exclude other structure in the IDs. The existing [selector report](../experiments/selector.json) already uses rotated contiguous ID blocks and F10 blocks. This record adds a single forward cut with its reverse, the F3M coordinate, and the lead-time design.

## Designs

All runs use the 8,293-event cohort of the round 1 pipeline (233 features) and the same code path: `fit_systems` fits on `train`, selects the policy on `validation`, and never sees `test`. Parts are 60%, 20% and 20% of events. Direct regression is also in the JSON and is not discussed here.

| Run | Train / validation / test | Label of the fitted rows | Chronological? |
|---|---|---|---|
| Random reference (seeds 42 to 46) | Random events | Final message | No ordering |
| Event ID ascending, descending | Lowest 60%, next 20%, highest 20% by ID (descending reverses it) | Final message | **No** |
| F3M descending, ascending | Same cut on F3M. Equal values stay together, so the parts are uneven. Events without F3M go to training | Final message | **No** |
| Lead time, T−4 (primary), T−3, T−5 | The seed 42 random event split. Train and validation rows use only messages at or before T−2: snapshot at the origin, label the last message at or before T−2. Test rows are the real task | Pre-cutoff message (fit), final message (test) | Genuine inside each event only |
| Same-task control | Same fits as lead time, scored on the held-out events' pre-cutoff rows | Pre-cutoff message | Same |

The 4-day origin was fixed in the configuration before any model was fit. Its median snapshot-to-label horizon is 2.002 days, against 2.009 for the real task. The 3-day and 5-day origins are sensitivity runs (0.998 and 3.001 days) and none was selected. At the 4-day origin 798 training and 271 validation events lack a message at or before T−4 followed by a later pre-cutoff message, and are dropped from fitting. All 1,658 test events are scored on the real task.

**No-leakage checks.** `forward_split` raises unless every training key is below every validation key, which is below every test key (ties kept together), and the recorded key ranges are in the JSON. The lead-time rows are built from `pre_cutoff_visible`, which raises if any message after T−2 is present, and the latest message used has `time_to_tca` = 2.000014. A test changes every numeric field after the cutoff and shows the lead-time table is unchanged while the real-task labels move. Test events never enter fitting or selection in the lead-time design (checked at run time).

## Results

Metrics are on test events only. MAE is on log10(Pc). Challenge loss is the ESA loss (high-risk MSE divided by F2, with forecasts below −6 clipped). Intervals are 95% percentile intervals from 1,000 paired resamples of test events (seed 42), where every forecast is scored on the same resampled events. A difference below zero favours the policy.

### MAE

| Run | Test events (high risk) | Persistence MAE | Policy MAE | Policy − persistence, 95% interval |
|---|---|---|---|---|
| Random split, seed 42 (same test events as the lead-time rows) | 1,658 (13) | 5.048 | 4.246 | -0.802 [-0.988, -0.620] |
| Random split, seed 43 | 1,658 (19) | 5.179 | 4.287 | -0.893 [-0.999, -0.790] |
| Random split, seed 44 | 1,658 (12) | 5.381 | 4.706 | -0.676 [-0.886, -0.481] |
| Random split, seed 45 | 1,658 (13) | 5.264 | 4.705 | -0.559 [-0.695, -0.420] |
| Random split, seed 46 | 1,658 (11) | 5.083 | 4.454 | -0.629 [-0.809, -0.442] |
| Event ID ascending (not chronological) | 1,659 (11) | 5.532 | 5.325 | -0.208 [-0.252, -0.164] |
| Event ID descending (not chronological) | 1,659 (14) | 5.293 | 4.636 | -0.657 [-0.808, -0.520] |
| F3M descending (not chronological) | 1,806 (11) | 4.841 | 4.852 | +0.011 [-0.123, +0.147] |
| F3M ascending (not chronological) | 1,592 (10) | 6.544 | 6.544 | +0.000 [+0.000, +0.000] |
| **Lead time, fit on T−4 to T−2 (primary)** | 1,658 (13) | 5.048 | 5.593 | +0.544 [+0.378, +0.719] |
| Lead time, fit on T−3 to T−2 | 1,658 (13) | 5.048 | 5.289 | +0.241 [+0.148, +0.339] |
| Lead time, fit on T−5 to T−2 | 1,658 (13) | 5.048 | 5.600 | +0.552 [+0.482, +0.629] |
| Same-task control, 4-day origin | 1,376 (57) | 7.176 | 6.810 | -0.366 [-0.558, -0.187] |
| Same-task control, 3-day origin | 1,467 (59) | 4.052 | 4.237 | +0.185 [+0.081, +0.285] |
| Same-task control, 5-day origin | 1,260 (50) | 10.340 | 9.791 | -0.549 [-0.625, -0.471] |

### Challenge loss

| Run | Persistence loss | Policy loss | Policy − persistence, 95% interval |
|---|---|---|---|
| Random split, seed 42 (same test events as the lead-time rows) | 1.387 | 1.387 | +0.000 [+0.000, +0.000] |
| Random split, seed 43 | 0.453 | 3.464 | +3.011 [+1.013, +9.415] |
| Random split, seed 44 | 0.817 | 0.817 | +0.000 [+0.000, +0.000] |
| Random split, seed 45 | 0.713 | 0.713 | +0.000 [+0.000, +0.000] |
| Random split, seed 46 | 0.361 | 0.365 | +0.004 [+0.000, +0.028] |
| Event ID ascending (not chronological) | 0.868 | 0.875 | +0.007 [+0.000, +0.042] |
| Event ID descending (not chronological) | 0.834 | 0.842 | +0.007 [+0.000, +0.059] |
| F3M descending (not chronological) | 0.393 | 0.393 | +0.000 [+0.000, +0.000] |
| F3M ascending (not chronological) | 3.420 | 3.420 | +0.000 [+0.000, +0.000] |
| **Lead time, fit on T−4 to T−2 (primary)** | 1.387 | 1.387 | +0.000 [+0.000, +0.000] |
| Lead time, fit on T−3 to T−2 | 1.387 | 1.387 | +0.000 [+0.000, +0.000] |
| Lead time, fit on T−5 to T−2 | 1.387 | 1.387 | +0.000 [+0.000, +0.000] |
| Same-task control, 4-day origin | 0.710 | 0.710 | +0.000 [+0.000, +0.000] |
| Same-task control, 3-day origin | 0.521 | 0.523 | +0.002 [+0.000, +0.006] |
| Same-task control, 5-day origin | 1.385 | 1.385 | +0.000 [+0.000, +0.000] |

Where the difference reads +0.000 with an interval of +0.000 to +0.000, the two losses are identical on the test set and on nearly all resamples. Ten of the 12 fits keep persistence's forecast wherever the last report is already at or above −6 (the guard), so the loss can then differ only through events whose last report is below −6. The other two fits are seed 43 and F3M ascending. In the second, validation chose blend weight 0, which is persistence itself. Direct regression, not shown, found none of the high-risk events on any of the 12 real-task test sets (true positives 0, F2 = 0, infinite loss).

## Reading the results

- **Forward ordering does not change the conclusion for ID and F3M orderings, but these are not time tests.** Under ID order the policy beats persistence by 0.208 (ascending) and 0.657 (descending). The ascending gain is smaller than in any of the five random splits, and the validation-selected blend weight was 0.25, where three of the five random splits chose 1.0. One split cannot separate a drift effect from selection variability, and the diagnostic gives no reason to expect drift. Under F3M order the policy is within noise of persistence (+0.011) when the test set is the low-flux tail, and equal to it (the validation rule chose weight 0) when the test set is the high-flux tail. That is a covariate-shift result, since F3M order is not a time order.
- **The lead-time result is the strongest negative.** Without any post-cutoff label the policy is worse than persistence at all three origins (+0.544, +0.241, +0.552), with intervals above zero. The same-task control separates part of the cause: the policy beats persistence by 0.366 and 0.549 on the pre-cutoff task at the 4-day and 5-day origins, so the policy is not broken under pre-cutoff-only training. It does not carry across to the final message, where 0.822 of labels are −30 against 0.591 for pre-cutoff labels. This is consistent with the advantage in random splits depending on learning what happens after T−2 from other events' final labels. It is not shown.
- **This is not a deployment estimate.** A deployed system would have the final labels of earlier events, which the lead-time design withholds on purpose. The lead-time runs test whether the policy can be learned without post-cutoff information. The answer here is no, and the random-split gains rely on final labels from other events.
- **Fit and selection variability is as large as the effects.** The five random splits move the policy gain from −0.559 to −0.893. In seed 43 the validation selected a policy without the persistence guard and its loss was 3.464 against 0.453 (+3.011, interval +1.013 to +9.415). The intervals above condition on each fit and ignore this variability.

## Limits

- No calendar date is released, so no run is a calendar-time evaluation. Calendar order across events remains unrecoverable from these fields.
- Event-ID and F3M orderings are not chronological. The F3M direction for "earlier" depends on outside knowledge of the solar cycle, so both directions are reported and neither is preferred.
- The lead-time clock is real only inside one event. Events from different dates are mixed, so leakage across events in calendar time is not controlled.
- The lead-time runs change the task (an earlier origin and a pre-cutoff label). A gap to the random reference mixes the effect of this shift with any effect of strict forward training, and the same-task control removes only the first of these.
- Each real-task test set has 10 to 19 high-risk events, so challenge-loss intervals are wide and a loss difference of zero is not evidence of equal quality.
- The 316 events without F3M are placed in training in the F3M orderings. Ties make the F3M parts uneven (1,806 and 1,592 test events).
- The bootstrap resamples test events only. Everything is exploratory.

## Reproduce

Needs `data/raw/train_data.zip` (sha256 `68362fe5629cc80f17291f2d73f733bf4e922675e37b91a8ee79afadb46f3edc`, matching `data/PROVENANCE.md`). Run from the repository root:

```powershell
.venv/Scripts/python scripts/temporal_proxy.py
.venv/Scripts/python scripts/temporal_proxy.py --output <temporary path> --compare experiments/temporal_proxy.json
.venv/Scripts/python -m pytest ml/tests/test_temporal_proxy.py
.venv/Scripts/python -m ruff check .
```

The run takes about two minutes. Seeds: split seed 42 (random reference and lead-time test events), fit seeds 42 to 46 for the five random splits, bootstrap seed 42 with 1,000 paired draws, permutation seed 42 with 2,000 orderings. The report holds no timestamps or absolute paths and is written with LF line endings. Two independent runs produced identical bytes (sha256 above). Recorded runtime: CPython 3.14.0, Windows 10, NumPy 2.4.0, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.8.0, XGBoost 3.4.0. The report also records SHA-256 hashes of the module, `fmts_review.py` and the base configuration, and a test fails if the module changes without a regenerated report. Bytes can differ on another platform or package set.

One earlier attempt of the final run stopped with a pandas out-of-memory error while other processes held memory. It wrote nothing, and the reruns above succeeded.

## Files

- `ml/src/temporal_proxy.py`: splits, pre-cutoff task, diagnostic, scoring, report.
- `scripts/temporal_proxy.py`: command line entry.
- `ml/tests/test_temporal_proxy.py`: no-leakage, determinism and report-consistency tests.
- `experiments/temporal_proxy.json`: the report.
