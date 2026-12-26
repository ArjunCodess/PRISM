# Round 4, WP3: does CDM history add to the latest risk?

Protocol: [R4_PROTOCOL.md](R4_PROTOCOL.md). Grid: [`history_config.json`](../experiments/r4/history_config.json). Numbers: [`history.json`](../experiments/r4/history.json). **The study is retrospective**: every evaluation label was examined in earlier rounds, so nothing here is confirmatory.

## Verdicts

| | Contrast (development, 8,293 events, 66 high) | Estimate (95% CI) | p (unadjusted) | Verdict |
|---|---|---|---|---|
| H2 | pooled ESA loss, ordered history − tuned cascade | +0.035 (−0.179, +0.250) | 0.74 | **Not supported** |
| H3 | high events found at 5% review, history ranking − latest risk | −2 (−6, +3) | 0.63 | **Not supported** |

Both estimates point the wrong way, so no Holm adjustment with H1 can change either verdict. This is no demonstrated advantage, not evidence of equivalence: both intervals are wider than the practical effects (0.03 loss, 3 events).

**Chronology:** no demonstrated contribution beyond the latest message, order-free history summaries, or message count and age.

## What was compared

All families share the learners (L2 logistic regression, shallow histogram boosting), four severity options, twelve call rates and the inner-fold selection. Each family adds features to the one above it; the sequence model adds its encoding to the snapshot.

| Family | Features | Count |
|---|---|---|
| `latest_risk_model` | transforms of the latest risk | 5 |
| `snapshot_model` | plus the latest message's numeric fields except the mission number, and the object type | 112 |
| `unordered_history` | plus order-free summaries of earlier messages and the count | 191 |
| `ordered_history` | plus time-aware changes, slopes and update intervals | 303 |
| `sequence_model` | snapshot plus 100 fixed random causal kernels over the last 8 messages (logistic only) | 413 |
| `cadence_only` | message count, age of the latest and first message | 3 |
| `latest_cadence` | latest-risk features plus cadence | 8 |

The forecast is chosen by pooled inner out-of-fold ESA loss and the ranking by inner log loss. A called event gets a severity of at least −6; any other gets min(latest risk, −6.001). `history_ranking` is the ranking score of `ordered_history`. The sequence model gives logistic regression only.

**One amendment.** The first call-rate grid stopped at 0.03 and every family chose that edge, although about 3.8% of the first block's training events already have latest risk ≥ −6. The grid was widened to 0.08 and the latest risk itself was added as a severity option. This used inner-fold losses of one training population, before any outer test prediction was scored.

## Development results (pooled outer predictions)

| Procedure | ESA loss | TP / FP | MSE+ | AP | Found at 1 / 5 / 10 / 20% | Median rank of a high event |
|---|---|---|---|---|---|---|
| latest risk (identity) | 0.804 | 47 / 261 | 0.330 | 0.180 | 16 / 53 / 60 / 61 | 35.5 |
| stand-in threshold | 0.770 | 50 / 269 | 0.330 | 0.180 | 16 / 53 / 60 / 61 | 35.5 |
| tuned cascade (WP2) | 0.839 | 49 / 291 | 0.340 | 0.178 | 17 / 52 / 60 / 61 | 34.5 |
| latest-risk model | 0.880 | 49 / 305 | 0.349 | 0.139 | 16.2 / 53 / 60.1 / 60.5 | 35.5 |
| snapshot | 1.044 | 45 / 263 | 0.411 | 0.255 | 25 / 50 / 57 / 61 | 34.5 |
| unordered history | 0.960 | 42 / 244 | 0.367 | 0.245 | 23 / 54 / 57 / 62 | 34.0 |
| **ordered history** | **0.874** | 47 / 256 | 0.362 | 0.270 | 24 / 51 / 58 / 62 | 32.5 |
| sequence | 1.248 | 44 / 254 | 0.489 | 0.267 | 24 / 48 / 59 / 61 | 26.5 |
| cadence only | 21.3 | 8 / 416 | 1.239 | 0.010 | 1 / 8 / 12 / 20 | 710 |
| latest risk + cadence | 0.876 | 52 / 337 | 0.349 | 0.138 | 15 / 52 / 57 / 60 | 38.0 |

Fractional counts are ties at the cut. Average precision (AP) pools scores from five different fits and has no interval; read it as descriptive. PR curves and the rank of each high event are in `ml/artifacts/r4/history/`.

## Does chronology contribute?

Differences are `ordered_history` (or `history_ranking`) minus the comparator, so negative loss and positive counts favour history.

| Comparator | Δ ESA loss (CI), p | Δ found at 5% (CI), p |
|---|---|---|
| snapshot | −0.170 (−0.524, +0.093), 0.25 | +1 (−4, +6), 0.80 |
| unordered history | −0.086 (−0.479, +0.221), 0.60 | −3 (−6, +2), 0.42 |
| latest risk + cadence | −0.002 (−0.117, +0.138), 0.95 | −1 (−6, +4), 0.86 |
| cadence only | −20.4 (−52.6, −10.0), 0.0002 | +43 (+35, +51), 0.0002 |
| shuffled earlier messages, seed 11 | −0.277 (−0.656, −0.037), 0.012 | −3 (−7, +1), 0.24 |
| shuffled, seed 12 | −0.075 (−0.135, −0.010), 0.030 | −2 (−5, +2), 0.52 |
| shuffled, seed 13 | −0.211 (−0.525, −0.021), 0.019 | −2 (−6, +2), 0.53 |

- **Shuffle control.** Permuting the earlier messages and refitting raised the loss in all three seeds (1.151, 0.949, 1.085 against 0.874; unadjusted p 0.01 to 0.03). It did not lower the review yield (54, 53, 53 against 51). The loss result does not show that order helps: the shuffled models show no consistent advantage over the order-free model (0.960, which shuffling cannot touch; seed 12 is slightly lower at 0.949), so scrambled trajectory features may simply act as harmful noise.
- **Fixed learner.** Ordered minus unordered is −0.027 (−0.245, +0.133) with logistic regression and −0.049 (−0.422, +0.274) with boosting. With boosting, adding the latest message's other fields made the loss worse than latest risk alone (+0.480, 0.078 to 1.081, p = 0.012).
- **Ordering versus forecasting.** Models with more fields put more high events near the very top (23 to 25 at 1% against 16). The snapshot model does this as well as history does, and the gain is gone at the 5% budget. History − latest risk at 1% is +8 (−1, +15), p = 0.12.
- **Why the loss does not improve.** Ordered history finds as many high events as identity persistence (47) with 5 fewer false alarms, but its squared error on high events is larger (0.362 against 0.330).

## Official test (secondary transfer check, 2,167 events, 150 high)

| Procedure | ESA loss | Found at 5% (109 reviewed) |
|---|---|---|
| latest risk (identity) | 0.694 | 70 |
| tuned cascade | 0.682 | 70 |
| snapshot | 0.683 | 80 |
| unordered history | 0.752 | 80 |
| ordered history | 0.682 | 84 |
| sequence | 0.674 | 79 |

- Ordered history − tuned cascade: +0.001 (−0.040, +0.043).
- History ranking − latest risk: **+14 (+2, +21), p = 0.021**. This does not carry H3, which is defined on development, and it was not corrected for multiplicity.
- Most of that gap is already in the latest message (snapshot 80). History − snapshot is +4 (−4, +12), p = 0.41.

## Limits

- 66 high events in development. Intervals hold the fits fixed and leave out refit and partition variation.
- One fixed feature set and one fixed encoder. A negative result here does not rule out other representations.
- 405 of 8,293 events have one message; their history features are missing and the message count says so.
- Exactly tied message times are rejected by the evaluation contract. Nearly tied ones are bounded by a 1 hour floor on the rate divisor.
- The boosting and logistic grids are small. Several fits chose the strongest logistic penalty.

## Prediction files

In `ml/artifacts/r4/history/`:

| File | Content |
|---|---|
| `predictions.csv.gz` | one row per event and procedure, columns of `r4_protocol.PredictionRecord` |
| `variants.csv.gz` | the same for `<family>__logistic` and `<family>__hgb` (four nested families) |
| `selections.json` | chosen learner, severity, call rate, threshold and ranking learner per fit |
| `positive_ranks.csv` | rank of every high development event within its outer block |
| `pr_curves.csv`, `pr_curves.png` | precision and recall points |
| `runtime.json` | timings, not part of the reproducibility check |
| `labels.npz` | event IDs, final risks, target times and history digests, so `--check` needs no raw data |

Procedures: `persistence`, `standin_threshold`, `tuned_cascade` (copied from WP2's arrays), `latest_risk_model`, `snapshot_model`, `unordered_history`, `ordered_history`, `history_ranking`, `sequence_model`, `cadence_only`, `latest_cadence`, `ordered_shuffled_s11`, `_s12`, `_s13`.

`population` is `development` (`outer_fold` 0 to 4) or `official` (`outer_fold` −1). `ranking_score` is the predicted probability of a high final risk; for persistence and the stand-in it is the latest risk, and for the cascade whatever WP2 saved. Scores from different outer folds come from different fits, so rank within a fold.

```python
frame = pd.read_csv("ml/artifacts/r4/history/predictions.csv.gz", float_precision="round_trip")
records = r4_protocol.records_from_frame(frame)
```

## Commands

```
.venv/r2/Scripts/python scripts/r4_history.py --benchmark   # one outer fold per family
.venv/r2/Scripts/python scripts/r4_history.py --local       # fit, save, score
.venv/r2/Scripts/python scripts/r4_history.py --check       # replay the report, no raw data
.venv/r2/Scripts/python scripts/r4_history.py --score       # rescore after the cascade changes
.venv/Scripts/python -m pytest ml/tests/test_r4_history.py ml/tests/test_r4_sequence.py
```

On this machine, with 2 processes of 4 threads, the fits took 217 s and the whole `--local` run 774 s; the rest is the 10,000-draw bootstrap. Byte-identical replay was verified on this Windows machine only.
