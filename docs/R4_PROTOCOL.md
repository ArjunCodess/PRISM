# Round 4 evaluation protocol

Frozen on 23 December 2026. The machine-readable version is [`experiments/r4/protocol.json`](../experiments/r4/protocol.json); where the two differ, the JSON wins.

**This study is retrospective.** Every evaluation population below, inputs and labels, was examined in earlier rounds. Nothing in round 4 is prospective or confirmatory. Freezing the protocol limits further researcher freedom; it does not restore an untouched test set.

## Question and hypotheses

Does conjunction data message (CDM) history add predictive value beyond a properly optimised latest-risk (persistence) forecast?

| ID | Challenger | Comparator | Metric | Favourable | Practical effect (provisional) |
|---|---|---|---|---|---|
| H1 | `tuned_cascade`: validation-tuned low-dimensional transformation of latest risk | `persistence` | pooled ESA loss | lower | 0.03 absolute |
| H2 | `ordered_history`: ordered-history model | `tuned_cascade` | pooled ESA loss | lower | 0.03 absolute |
| H3 | `history_ranking`: history-aware ranking | `persistence` (latest-risk ranking) | high-risk events found at a 5% review budget | higher | 3 events at the same workload |

H1 to H3 form one Holm family at 0.05. A hypothesis is **supported** if the estimate is in the favourable direction and the Holm-adjusted p-value is at most 0.05. It is **practically relevant** if the estimate also reaches the practical effect. Otherwise report no demonstrated advantage, which is not evidence of equivalence.

## Populations

| Population | Events | High risk (final risk ≥ −6) | Role |
|---|---|---|---|
| Development | 8,293 | 66 | Primary: pooled outer-test predictions |
| Official test | 2,167 | 150 | Secondary transfer check: evaluation only, reported separately |

The primary horizon is 2 days before closest approach. A model sees the messages with `time_to_tca >= 2` and nothing else. The target is the risk of the event's final message. Cohort membership (`realistic_training_events`) depends on a later message existing, as in the challenge; feature values never do.

## Partitions

- **Outer folds.** The five test sets of `selector.id_blocks` (rotations 0 to 4). They are disjoint and cover all development events. Each outer fit trains on every event outside its test set.
- **Inner folds.** Four per outer training population, class stratified on the training labels only, ordered by SHA-256 of the seed, partition, fold and event ID.
- **Repeated partitions.** Twenty class-stratified 5-fold partitions from seed 4200, for secondary partition sensitivity. Their stratification reads all development labels, so they are not interchangeable with the ID blocks.
- [`experiments/r4/splits.json`](../experiments/r4/splits.json) records the memberships, counts, raw-file hashes and the protocol digest. It holds no label.

## Scoring

- A forecast below −6 is replaced by −6.001. A final risk or clipped forecast is high when it is at least −6.
- ESA loss is the mean squared error on truly high events divided by F2.
- **Pooling:** tp, fp, fn, squared error and positives are summed over all outer predictions, then the loss is computed once. The mean of the five fold losses is a secondary diagnostic.
- Without a positive the loss is undefined. With positives but no true positive it is infinite. The legacy `evaluate.esa_loss` instead divides by max(F2, 1e-6) and returns 0 without positives. Round 4 does not use it, and historical evidence is left as recorded.
- Exactly one outer prediction per event and procedure.
- **Review budget:** ceil(0.05 × block size) events per outer block, highest ranking score first. Events tied at the cut count in expectation over a random order, so a found count can be fractional.

## Uncertainty

Paired event-level bootstrap, 10,000 draws, seed 42, with the fits held fixed. The primary strata are outer block by outcome; the unstratified bootstrap is a sensitivity analysis. Undefined draws (no positives, or both losses infinite) and infinite draws are counted and reported separately. Undefined draws leave the interval and count against both signs in the p-value. The intervals do not include refit variation.

## Official labels

Official labels are loaded only with `r4_data.load_official_labels(purpose="evaluation")`. The call raises while any fit or selection step is running. Training populations accept development events and development labels only. The guard protects the round 4 interfaces; it cannot stop code that reads the raw files by another route, so round 4 packages must not do that.

## Reference values

Identity persistence, computed by `scripts/r4_prepare.py`:

| Population | Pooled ESA loss | High-risk events found at the 5% budget | Reviewed |
|---|---|---|---|
| Development (five ID blocks) | 0.804 | 53 of 66 | 415 |
| Official | 0.694 | 70 of 150 | 109 |

## Using the contract

```python
import r4_data, r4_protocol as P, r4_metrics as M

development = r4_data.load_development()            # or r4_data.synthetic_population()
records = P.run_outer_cv(P.Persistence(), development) + P.run_outer_cv(MyCandidate(), development)
summary = M.score_records(records, development.labels)
contrast = M.compare_records(records, development.labels, "mine", "persistence")
```

A candidate has a `procedure` name and `fit(train, seed)`. The fitted object has a `selected_config_id` and `predict(histories)`, which returns a `Forecast(raw, ranking_score, challenge)`. `fit` receives a `TrainingPartition` with histories, labels and `inner_splits()`. Features of the earlier rounds come from `r4_data.feature_table(histories)`; do not use `build_events.build_event_histories`, whose event dicts keep the full history and the target beside the inputs.

## Commands

```
.venv/r2/Scripts/python.exe scripts/r4_prepare.py           # write splits.json
.venv/r2/Scripts/python.exe scripts/r4_prepare.py --check   # verify it byte for byte
.venv/Scripts/python -m pytest ml/tests/test_r4_protocol.py ml/tests/test_r4_metrics.py ml/tests/test_r4_data.py
```
