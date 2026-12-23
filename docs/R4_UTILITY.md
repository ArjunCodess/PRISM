# Round 4, WP5: what the rankings are worth in a review queue

Protocol: [R4_PROTOCOL.md](R4_PROTOCOL.md). Settings: [`utility_config.json`](../experiments/r4/utility_config.json). Numbers: [`utility.json`](../experiments/r4/utility.json). **The study is retrospective**: every label was examined in earlier rounds, so nothing here is confirmatory. No model was refitted; the three rankings are the saved scores of WP2 and WP3.

- **Latest risk**: the last reported risk (`persistence`).
- **Cascade**: `tuned_cascade`.
- **History**: `history_ranking`.

The settings were written before any queue, cost or threshold result was computed, but not blind: the WP2 and WP3 reports and a few latest-risk miss rates on development had been seen. One breakdown (already alerted against below −6) was added after the first run, to explain the official result.

## Verdicts

| Question | Answer |
|---|---|
| H3: does history find more high events than latest risk at 5% review? (frozen score and budget, development) | **Not supported**: −2 events (95% CI −6 to +3), p = 0.63 |
| Does the cascade find more? | No: −1 (−3 to +0.7) |
| Official test at 5% (secondary) | History +14 (+2 to +21), p = 0.021 unadjusted. Mostly a reordering of events already alerted; reweighted to development prevalence it shrinks to near zero |
| A queue for events below −6 | History does not help on development: 9 against 11 of 19 |
| A certified threshold for "miss at most 10% of high events" at the primary settings | **Infeasible** for every ranking: 35 calibration positives, 49 to 54 needed |

## Queue over all eligible events

ceil(5% × block size) events per outer block. Intervals are the paired outcome-by-block bootstrap (10,000 draws, fits held fixed).

| Population | Ranking | Reviewed | High found (95% CI) | False referrals | Δ against latest risk (CI), p |
|---|---|---|---|---|---|
| Development (66 high) | latest risk | 415 | 53 (46–59) | 362 | |
| | cascade | 415 | 52 (46–58) | 363 | −1 (−3, +0.7), 1.0 |
| | history | 415 | 51 (45–58) | 364 | −2 (−6, +3), 0.63 |
| Official (150 high) | latest risk | 109 | 70 (62–80) | 39 | |
| | cascade | 109 | 70 (62–80) | 39 | 0 |
| | history | 109 | 84 (75–91) | 25 | +14 (+2, +21), 0.021 |

Secondary budgets, history minus latest risk (exploratory, unadjusted):

| Budget | Development: found, history / latest | Δ (CI), p | Official: history / latest | Δ (CI), p |
|---|---|---|---|---|
| 1% | 24 / 16 | +8 (−1, +15), 0.12 | 17 / 19 | −2 (−6, +4), 0.78 |
| 10% | 58 / 60 | −2 (−5, 0), 0.34 | 127 / 124 | +3 (−3, +5), 0.56 |
| 20% | 62 / 61 | +1 (−3, +5), 0.84 | 140 / 137 | +3 (−1, +9), 0.18 |

The development advantage at 1% is not seen on the official test.

**Ties.** At 5% no ranking has a tie at the cut, so every tie order gives the same count. Ties matter only in a few places (at most one event of difference at the four budgets), and at the 50% point of the cost curves, where the floor value −30 is tied. Expected, event-ID-order, minimum and maximum counts are all in the report.

### Where the official gain comes from

| Official, 5% | Already at or above −6: reviewed / high | Below −6: reviewed / high |
|---|---|---|
| latest risk | 109 / 70 | 0 / 0 |
| history | 104 / 81 | 5 / 3 |

The official test has 178 events at or above −6, more than the 109 reviews. Eleven of the 14 extra events are a better choice *among events already alerted*; three come from below −6. On development all 308 alerts fit into the 415 reviews, so this kind of gain cannot appear there.

Workload per additional detected event between budgets (extra reviews / extra high events):

| | 1% → 5% | 5% → 10% | 10% → 20% |
|---|---|---|---|
| Development, latest risk | 8.9 | 59 | 830 |
| Development, history | 12.2 | 59 | 208 |
| Official, latest risk | 1.7 | 2.0 | 17 |
| Official, history | 1.3 | 2.5 | 17 |

## Escalation queue: events below −6 at the cutoff

A separate queue on top of the alerts at −6 (development: 308 alerts find 47 and miss 19; official: 178 find 115 and miss 35). Budgets are shares of the events below −6.

| Population (high below −6) | Budget | Reviewed | Latest | Cascade | History | History − latest (CI) |
|---|---|---|---|---|---|---|
| Development (19) | 1% | 83 | 5 | 4.6 | 4 | −1 (−4, +2) |
| | **5%** | 402 | 11 | 11 | 9 | −2 (−4, 0) |
| | 10% | 800 | 13 | 13 | 12 | −1 (−4, +1) |
| | 20% | 1599 | 16 | 16 | 16 | 0 (−2, +2) |
| Official (35) | 1% | 20 | 5 | 5 | 8 | +3 (−1, +7) |
| | **5%** | 100 | 16 | 16 | 14 | −2 (−6, +4) |
| | 10% | 199 | 21 | 21 | 24 | +3 (−1, +7) |
| | 20% | 398 | 26 | 26 | 27 | +1 (−3, +5) |

At 5% on development, latest-risk escalation needs 36.5 reviews per additional detected event (391 false referrals for 11 events), history 44.7. On the official test the figures are 6.3 and 7.1.

## Costs and an imperfect reviewer

Unit: one needless action on a low event. `C_FN` is the cost of a missed high event and `C_R` the cost of one review. Grid: `C_FN` 1 to 1000, `C_R` 0 to 5, reviewer correct with probability p from 1.0 to 0.5 (a high event is confirmed with p, a low one wrongly acted on with 1 − p). `referral_is_action` treats every low referral as a false positive. The report has the cheapest budget on {0, 1, 5, 10, 20, 50, 100%} for every combination. No single ratio such as 20:1 is assumed.

- **At equal workload costs cannot change the winner.** The cost difference is −Δfound × (p·C_FN + false-action cost), so its sign is the sign of −Δfound for every positive cost. Costs decide only how much to review. On development at 5%, history costs +5.1 per 1,000 events (CI −7.6 to +15.2) at `C_FN` = 20 and +24 (−37 to +73) at 100, with referral as action. On the official test it costs −136 (−204 to −19) and −653 (−979 to −93).
- **Imperfect review scales the yield.** Confirmed events are p × found, for every ranking, so the difference is p × Δ (development 5%: −1.6 at p = 0.8). A needless-action rate 1 − p is added.
- **Break-even `C_FN` for latest risk**, referral as action (the other rankings are in the report):

| `C_R` | Development: 5% queue against none | 10% against 5% | Official: 5% against none | 10% against 5% |
|---|---|---|---|---|
| 0 | 6.8 | 58 | 0.6 | 1.0 |
| 0.25 | 8.8 | 73 | 0.9 | 1.5 |
| 1 | 14.7 | 118 | 2.1 | 3.0 |
| 5 | 46 | 355 | 8.3 | 11 |

The cheapest budgets are read off the evaluated events themselves, so they describe these data and are not a validated choice. Reviewing an event is not the same as preventing a collision: no effect of intervention is assumed or estimated.

## Risk control: a threshold with a bound on missed high events

Target: at most 10% of high events not reviewed, one-sided 95% confidence (5% and 20% are also reported). Four nested families: fixed latest-risk thresholds (−6 down to −25, then "above the floor"), and "review the top share" (1% to 50%) for each of the three rankings. The last member refers every event and never counts as success.

| Rule choice | How | Guarantee |
|---|---|---|
| `empirical` | least burdensome rule with observed miss rate ≤ target | none |
| `bonferroni` (**primary**) | Clopper-Pearson bound at 0.05 / (number of rules) | simultaneous over all rules |
| `sequential` | the same bound at 0.05, from the most burdensome rule down, stop at the first failure | valid because the rules are nested and ordered in advance; less conservative |

**Positives needed even with zero observed misses**, at the 10% target: 29 without multiplicity, 49 (share families) or 54 (threshold family) with Bonferroni. At 5%: 59, 99 and 110.

### Finite-sample bounds on a calibration partition

Development is split by a hash of the event ID, which uses no label. Selection sees calibration labels only.

Half for calibration (4,146 events, 35 high), evaluated on the other half (4,147 events, 31 high), target 10%:

| Family | Method | Rule | Calibration misses (bound) | Held-out misses | Share reviewed | High found beyond −6 alerts (CI) | Extra reviews per extra event |
|---|---|---|---|---|---|---|---|
| any | bonferroni | **infeasible** | | | | | |
| latest-risk threshold | empirical | ≥ −12 | 2/35 (none) | 2/31 | 21% | 5 (1–9) | 140 |
| latest-risk threshold | sequential | ≥ −15 | 0/35 (0.082) | 2/31 | 30% | 5 (1–9) | 214 |
| latest-risk share | sequential | top 30% | 0/35 (0.082) | 2/31 | 30% | 5 (1–9) | 213 |
| cascade share | sequential | top 30% | 0/35 (0.082) | 2/31 | 30% | 5 (1–9) | 213 |
| history share | sequential | top 50% | 0/35 (0.082) | 0/31 | 49% | 7 (3–12) | 269 |

The −6 alert rule misses 7 of the 31 held-out high events. At the 5% target every certified choice is infeasible.

With 80% for calibration (56 high) Bonferroni becomes feasible: latest-risk ≥ −20 (34% reviewed), latest-risk and cascade top 40%, history top 50%. Only 10 high events are then left to evaluate on (0 missed, 95% CI up to 31%), so this says little.

History needs as much review as latest risk, or more, to be certified: finding more events near the top does not help if the last few high events rank low.

### Empirical coverage

A simulation in which the development events *are* the population, calibration samples are drawn with replacement (5,000 draws) and each rule's true miss rate is known. Share of draws whose chosen rule truly misses more than 10%:

| Calibration size | Family | empirical | sequential (share of draws feasible) | bonferroni (feasible) |
|---|---|---|---|---|
| 4,146 | latest-risk threshold | 29% | 0.3% (78%) | 0% (0.1%) |
| 4,146 | latest-risk share | 8% | 0.1% (78%) | 0% (0.4%) |
| 4,146 | history share | 39% | 1.1% (77%) | 0% (0.6%) |
| 8,293 | latest-risk threshold | 20% | 0.4% (100%) | 0% (94%) |
| 8,293 | history share | 32% | 1.1% (100%) | 0.1% (99%) |

Ordinary empirical selection breaks the target far more often than 5% of the time. The certified choices stay below it, at the price of more reviews.

### Exchangeability, and what happens without it

- **Fixed latest-risk thresholds** do not depend on any label, so the bound covers new events *exchangeable with the calibration events*.
- **Share rules** rank within a block, and the cascade and history scores are cross-fitted across blocks. The bound then covers only a random subset of these scored events. It is not a guarantee for newly scored events.
- **Development to official is not exchangeable** (prevalence 0.80% against 6.92%). Calibrated on all 66 development positives and applied to the official events at the 10% target:

| Family and method | Rule | Official misses | Share reviewed |
|---|---|---|---|
| latest-risk threshold, bonferroni | ≥ −20 | 6/150 (4%) | 40% |
| latest-risk threshold, empirical | ≥ −7.5 | 15/150 (10.0%) | 15% |
| latest-risk share, bonferroni | top 40% | 6/150 (4%) | 40% |
| latest-risk share, empirical | top 10% | 26/150 (17%) | 10% |
| history share, bonferroni | top 50% | 1/150 (0.7%) | 50% |
| history share, empirical | top 20% | 10/150 (7%) | 20% |

Share rules are sensitive to prevalence. At the 20% target, the empirical latest-risk rule "top 5%" missed 20% on development calibration and **53%** on the official events, because there the high events alone exceed the queue.

## Prevalence shift (scenario, not an observation)

Each population's high and low score distributions are held fixed and the prevalence is changed (label-shift assumption). History minus latest risk at 5%:

| Scores from | Prevalence | Recall difference (CI) | High events per 1,000 (CI) |
|---|---|---|---|
| Official | 6.92% (observed) | +0.093 (+0.016, +0.140) | +6.5 (+1.1, +9.7) |
| Official | 3.5% | +0.068 (−0.026, +0.124) | +2.4 (−0.9, +4.3) |
| Official | 2% | +0.007 (−0.040, +0.063) | +0.13 (−0.8, +1.3) |
| Official | 0.80% (development) | +0.020 (−0.033, +0.047) | +0.16 (−0.27, +0.37) |
| Development | 0.80% (observed) | −0.030 (−0.091, +0.040) | −0.24 (−0.72, +0.32) |
| Development | 6.92% (official) | +0.009 (−0.051, +0.085) | +0.6 (−3.6, +5.9) |

- At development prevalence the official gain **disappears**: the recall difference falls from +0.093 to +0.020, with an interval that includes zero.
- Raising development's prevalence to 6.92% does **not** recreate it. Prevalence alone therefore does not explain the difference: either the score distributions differ between the two sets, or the official gain is partly chance.
- So the official +14 should not be carried over to a population with development-like prevalence.

## Limits

- 66 high events in development, 19 of them below −6. Effects of a few events cannot be resolved.
- Intervals hold fits fixed and leave out refit and partition variation. Secondary budgets, contrasts and official results are not adjusted for multiplicity.
- Scores from different outer folds come from different fits, so queues are formed within a fold.
- The reviewer model assumes the same accuracy for every event and ranking.
- Risk control bounds the share of high events that no one looks at. It says nothing about whether a review ends in the right action.
- Event-level independence is assumed. Events from one object or one conjunction campaign may be dependent, which would make all bounds too narrow.

## Files and commands

| File | Content |
|---|---|
| `experiments/r4/utility.json` | queues, ties, costs, reviewer table, scenarios, risk control with the full calibration frontier |
| `ml/artifacts/r4/utility/labels.npz` | event ID and high-risk indicator of both populations (the only thing read from raw data) |
| `ml/src/r4_utility.py`, `ml/src/r4_risk_control.py` | queue, cost and scenario functions; families, bounds and selection |

```
.venv/r2/Scripts/python scripts/r4_utility.py --local   # labels from data/raw, then the report (about 4 minutes)
.venv/r2/Scripts/python scripts/r4_utility.py --check   # replay byte for byte, no raw data
.venv/r2/Scripts/python scripts/r4_utility.py --smoke   # synthetic data, writes nothing
.venv/Scripts/python -m pytest ml/tests/test_r4_utility.py ml/tests/test_r4_risk_control.py
```

`--check` reads the saved predictions of WP2 and WP3, the labels above and `history.json` (its H3 entry must match). Byte-identical replay was tried on this Windows machine only.
