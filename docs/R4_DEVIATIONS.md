# Round 4: deviations, later choices and failed experiments

The frozen contract is [`R4_PROTOCOL.md`](R4_PROTOCOL.md) with [`protocol.json`](../experiments/r4/protocol.json), dated 23 December 2026. **Round 4 is retrospective.** Every evaluation label had been examined before the protocol was written, so freezing it limited further choices and did not restore an untouched test set. The order of events below rests on the notes inside the config files and reports. There is no external registration or timestamp.

Numbers are quoted from the package records ([cascade](R4_CASCADE.md), [history](R4_HISTORY.md), [horizons](R4_HORIZONS.md), [utility](R4_UTILITY.md), [inference](R4_INFERENCE.md)) and their reports.

## Departures from the protocol

| Item | What happened | Consequence |
|---|---|---|
| Repeated partitions | The protocol defines 20 partitions for secondary sensitivity. The original history package recorded no fits on them. The revision reruns H2 and H3 with full selection on all 20 partitions. | The spread in [history_refits.json](../experiments/r4/history_refits.json) describes sensitivity on the same events. |
| Repeated partitions, cascade | The original cascade package saved sufficient statistics. The revision refit also saves comparator forecasts locally. | The frozen inference report uses the original records. |

H1 to H3, their comparators, metrics, populations, outer blocks, review budget, bootstrap and Holm family were not changed.

## Changes to package settings after they were first written

| Package | Change | When, and on what evidence |
|---|---|---|
| History | The call-rate grid was widened from a maximum of 0.03 to 0.08, and the latest risk was added as a severity option. | Once, before any outer test prediction of the package was scored. Every family had chosen the old upper edge on the inner folds. Evidence: inner-fold losses of one training population. |
| Landmarks | A private threshold rule was replaced by the cascade package's `tuned_cascade`, and `ordered_history` was added. | Before any landmark result was written or read, after two runs of the first version stopped (a time limit and a server restart) without output. Descriptive counts had been read before the settings were frozen. |
| Landmarks | A held-out check of the observation model, the verdict summary and report wording were added. | After the first complete run. No forecast, grid or decision rule changed. |
| Utility | A breakdown of reviews into already-alerted events and events below −6 was added. | After the first run, to explain the official result. It is post hoc. |

## Choices that were not blind

- **Cascade grids** were written before the first cascade run on ESA data, but after all evaluation labels had been examined in earlier rounds.
- **Utility settings** were written before any queue, cost or threshold result was computed. The cascade and history reports, and a few latest-risk miss rates on development, had been seen.
- **Inference settings** (domain classifiers, weight caps, prevalences, removal limits) were fixed in code after the H1 to H3 results were known.
- **Narrow promotion** (`threshold_promotion`: call [−6.05, −6) high) was singled out after all cascade families had been seen. It is not the H1 procedure, its interval includes zero (−0.034, −0.104 to +0.010), and its band and value sit at the edge of the frozen grid. The grid was not extended.
- **The official history ranking result** (+14 at 5% review) is a secondary, unadjusted contrast. It does not carry H3.
- **Landmarks, queues, risk control, transfer and prevalence analyses** are exploratory and outside the Holm family.

## Experiments that did not work

**Cascades (H1).**

- The tuned cascade has pooled development loss 0.839 against 0.804 for persistence. The inner-fold gain was positive in all five blocks and the held-out gain in two.
- The offset (0.804), staircase (0.901) and contextual cascade (0.842) did not show an improvement either.
- A fitted ridge severity on persistence's own calls raised the loss from 0.804 to 1.024 (official 0.694 to 0.847). A promotion search restricted to it chose identity in all five blocks and on the official fit.
- The miss-distance veto removed only false alarms on development and cost 3 true positives on the official events.

**History (H2, H3).**

- The latest-risk model (0.880), snapshot (1.044), order-free (0.960), ordered (0.874) and sequence (1.248) models all have a higher development loss than persistence (0.804). Message count and age alone give 21.3.
- Shuffling earlier messages raised the loss in three seeds. This does not show that order helps: the shuffled models show no consistent advantage over the order-free model (seed 12 is slightly lower, 0.949 against 0.960).
- The sequence model was run with logistic regression only, on one fixed encoder.

**Landmarks and hazard.**

- Compact history has a higher loss than persistence at 72, 48 and 24 hours.
- At no landmark does the interval for 5% review yield against latest-risk ranking lie above zero.
- The hazard model is not fitted at 48 hours (76% of first crossings localised within one bin, 80% required) or at 36 and 24 hours (too few crossings per parameter). Where fitted, its ranking is worse than a latest-risk model's (AUC −0.022 and −0.028).
- The time of a physical or latent crossing cannot be inferred from this archive.

**Risk control.**

- The primary Bonferroni rule is infeasible with half the development events for calibration: 35 positives, 49 to 54 needed.
- At a 5% miss target every certified choice is infeasible on that split.
- Uncorrected empirical selection missed its target far more often than the nominal level in resampling.

**Transfer.** Density-ratio weighting moves the development share ending high only from 0.8% to 1.4–1.8% (official 6.9%), so it does not explain the difference between the populations.

## Not done

- No prospective or external evaluation, and no second archive.
- No run that resamples the training data.
- The round 4 replay is not fully offline. The landmark check refits from the development archive, so an offline `r4_reproduce.py --check` lists it as not replayed; it needs `--allow-raw`.
- The challenge winner's cascade was not reproduced. The threshold families are reconstructions.
- Byte-identical replay of the round 4 reports was checked on one Windows machine. Hosted runs of `r4-research.yml` replay the history and utility reports within 1e-9, not byte for byte ([R4_REPRODUCTION.md](R4_REPRODUCTION.md)); `r4-refit.yml` has no recorded hosted run.
- The cross-conformal figure of round 3 (138 of 150) is quoted from its report. Its arrays are not tracked, so round 4 did not recheck it.
