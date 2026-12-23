# Round 4, WP2: tuned cascades on the latest message

Protocol: [R4_PROTOCOL.md](R4_PROTOCOL.md). Grids: [`cascade_config.json`](../experiments/r4/cascade_config.json), written before the first run on ESA data. Numbers: [`cascade.json`](../experiments/r4/cascade.json). **The study is retrospective**: every evaluation label was examined in earlier rounds, so nothing here is confirmatory.

## Verdict on H1

**Not supported.** The tuned cascade did not reduce pooled ESA loss against identity persistence on the development events: 0.839 against 0.804, difference +0.035 (95% interval −0.054 to +0.130, p = 0.47). The estimate points the wrong way, so no Holm adjustment can change the verdict. This is no demonstrated advantage, not evidence of equivalence.

On the official test the rule chosen on all development events scored 0.682 against 0.694, difference −0.012 (−0.035 to +0.002, p = 0.12). That is below the 0.03 practical effect, and it is a secondary transfer check that cannot rescue H1.

## What was searched

Each procedure picks one rule per training population by pooled inner out-of-fold ESA loss. Identity is in every search, and ties go to the simpler rule.

| Procedure | Rules besides identity | Candidates |
|---|---|---|
| `persistence` | none | 1 |
| `offset_shift` | add a constant from −1 to +1 | 21 |
| `threshold_promotion` | call a band just below −6 high, with a fixed value or a fitted severity | 57 |
| `staircase` | two or three promotion bands and a cap | 91 |
| `contextual_cascade` | promotion, cap, fitted severity and at most one veto (miss distance, chaser type, target span) | 288 |
| `tuned_cascade` | union of all of the above (**H1 challenger**) | 454 |

The three threshold families are winner-inspired reconstructions. They are not the challenge winner's entry and do not reproduce its score of 0.556.

A rule without a fitted parameter has the same inner out-of-fold and in-sample forecasts, so its inner loss is its training loss. Only the outer blocks estimate what selection is worth.

## Results

Intervals are the outcome-by-block stratified bootstrap (10,000 draws, fits held fixed). MSE+ is the squared error on truly high events after clipping. MAE+ and MAE use the raw forecast.

### Development (8,293 events, 66 high), five outer ID blocks pooled

| Procedure | Loss (95% CI) | Δ vs persistence (CI), p | TP / FP / FN | F2 | MSE+ | MAE+ | MAE | Mean fold loss |
|---|---|---|---|---|---|---|---|---|
| persistence | 0.804 (0.456–1.283) | | 47 / 261 / 19 | 0.411 | 0.330 | 1.209 | 5.167 | 0.986 |
| offset_shift | 0.804 (0.457–1.280) | +0.001 (−0.067, 0.058), 0.97 | 48 / 264 / 18 | 0.417 | 0.335 | 1.216 | 5.176 | 1.133 |
| threshold_promotion | 0.770 (0.434–1.227) | −0.034 (−0.104, 0.010), 0.14 | 50 / 269 / 16 | 0.429 | 0.330 | 1.207 | 5.167 | 0.876 |
| staircase | 0.901 (0.509–1.427) | +0.098 (−0.111, 0.356), 0.44 | 49 / 315 / 17 | 0.390 | 0.352 | 1.213 | 5.170 | 1.046 |
| contextual_cascade | 0.842 (0.475–1.340) | +0.038 (−0.052, 0.134), 0.43 | 49 / 293 / 17 | 0.404 | 0.340 | 1.217 | 5.169 | 0.998 |
| **tuned_cascade** | **0.839 (0.474–1.335)** | **+0.035 (−0.054, 0.130), 0.47** | 49 / 291 / 17 | 0.406 | 0.340 | 1.217 | 5.169 | 0.996 |

### Official test (2,167 events, 150 high), evaluated once per frozen procedure

| Procedure | Selected rule | Loss (95% CI) | Δ (CI), p | TP / FP / FN | F2 | MSE+ | MAE+ | MAE |
|---|---|---|---|---|---|---|---|---|
| persistence | identity | 0.694 (0.461–0.966) | | 115 / 63 / 35 | 0.739 | 0.513 | 1.747 | 5.209 |
| offset_shift | +0.05 | 0.685 (0.455–0.950) | −0.009 (−0.033, 0.010), 0.40 | 118 / 66 / 32 | 0.753 | 0.515 | 1.749 | 5.226 |
| threshold_promotion | [−6.05, −6) → −6 | 0.682 (0.454–0.945) | −0.012 (−0.035, 0.002), 0.12 | 118 / 66 / 32 | 0.753 | 0.513 | 1.746 | 5.209 |
| staircase | identity | 0.694 (0.461–0.966) | 0 | 115 / 63 / 35 | 0.739 | 0.513 | 1.747 | 5.209 |
| contextual_cascade | [−6.2, −6) → −5.8, veto miss > 20 km | 0.690 (0.459–0.953) | −0.004 (−0.043, 0.032), 0.83 | 117 / 74 / 33 | 0.740 | 0.510 | 1.747 | 5.210 |
| **tuned_cascade** | [−6.05, −6) → −6 | **0.682 (0.454–0.945)** | **−0.012 (−0.035, 0.002), 0.12** | 118 / 66 / 32 | 0.753 | 0.513 | 1.746 | 5.209 |

## Why each score moved

`decompose` splits every difference two ways. *Calls only* keeps persistence's values and takes the challenger's calls (a newly called event gets −6). *Severity only* keeps persistence's calls and takes the challenger's values. The two do not add exactly, because the loss is a ratio. The other split, MSE change over F2 change, is exact and is in the JSON.

| Development | Calls changed | Calls only | Severity only | Total | Squared error on high events |
|---|---|---|---|---|---|
| offset_shift | +2 TP, −1 TP, +7 FP, −4 FP | −0.010 | +0.011 | +0.001 | +0.33, almost all from shifting events already called |
| threshold_promotion | +3 TP, +8 FP | −0.034 | 0 | −0.034 | −0.0003 |
| staircase | +2 TP, +54 FP | +0.043 | +0.053 | +0.098 | +1.42, from raising values of events already called |
| contextual_cascade | +2 TP, +53 FP, −21 FP | +0.013 | +0.018 | +0.038 | +0.66 |
| tuned_cascade | +2 TP, +47 FP, −17 FP | +0.010 | +0.018 | +0.035 | +0.66: +0.49 from 3 events already called, +0.17 from 2 newly called |

- **Promotion gains come from calls alone.** Every outer fit chose the same rule, [−6.05, −6) → −6. It finds 3 more high events for 8 more false alarms and leaves all other values untouched.
- **The tuned cascade loses on both counts.** Wider bands add 47 false alarms for 2 high events. The −4 cap chosen for block 3 moves values of truly high events away from their final risk.
- **The miss-distance veto did not transfer.** On development it removed only false alarms. On the official test the contextual cascade lost 3 true positives to demotion (squared error +0.29), offset by 5 gained through promotion.

### Severity

The fitted severity is a ridge line through the training events that ended high (mean −5.0 to −5.2, slope 0.24 to 0.30). It pulls every called value towards that mean, and the latest risk is the better estimate.

- Ridge values on persistence's own calls, with no selection, raise the loss from 0.804 to 1.024 (official 0.694 to 0.847). MSE+ rises from 0.330 to 0.421.
- A promotion search restricted to ridge severity chose identity in all five blocks and on the official fit.
- A search restricted to fixed values gave the same result as the full promotion family.

The ridge shrinks towards a constant. A mapping that shrinks towards identity was not tried.

## Which blocks, and why the cascade failed

Loss reduction against persistence (positive is better). *Inner* is what selection saw on the training population; *held out* is what the outer block then did.

| Block | tuned_cascade rule | Inner | Held out | threshold_promotion held out |
|---|---|---|---|---|
| 0 | [−6.2, −6) → −5.8, veto miss > 20 km | +0.028 | +0.046 | +0.070 |
| 1 | veto miss > 20 km only | +0.027 | +0.073 | +0.468 |
| 2 | [−6.2, −6) → −5.8, veto miss > 20 km | +0.069 | −0.026 | −0.003 |
| 3 | [−6.5, −6) → −5.6, cap −4, veto miss > 20 km | +0.071 | −0.120 | +0.037 |
| 4 | [−6.05, −6) → −6 | +0.043 | −0.021 | −0.021 |

- **Cause: too few validation positives for the size of the search.** The inner gain was positive in all five blocks and the held-out gain in two. The margins rest on 0 to 6 extra true positives among about 53 training positives, chosen from 454 candidates.
- **Not a development-to-official transfer failure** for the primary procedure, which did slightly better there. The veto is the exception noted above.
- **Not one block.** Leaving out any one block still leaves the tuned cascade worse (+0.001 to +0.056), though block 3 carries most of the deficit.
- **The official result is fragile.** On the full development fit the narrow promotion beat the best veto cascade by 0.0024 in inner loss (0.7700 against 0.7724). That veto cascade is what `contextual_cascade` scored at 0.690.

## Identity selection and partition sensitivity

Twenty class-stratified 5-fold partitions of the same development events (secondary; they are not new data):

| Procedure | Identity chosen (ID blocks) | Identity chosen (100 repeat fits) | Median pooled loss (range) | Partitions better than persistence |
|---|---|---|---|---|
| offset_shift | 0 of 5 | 3 | 0.812 (0.784–0.913) | 3 of 20 |
| threshold_promotion | 0 of 5 | 0 | 0.770 (0.770–0.828) | 18 of 20 |
| staircase | 3 of 5 | 70 | 0.936 (0.804–0.998) | 0 of 20 |
| contextual_cascade | 0 of 5 | 0 | 0.846 (0.799–1.012) | 1 of 20 |
| tuned_cascade | 0 of 5 | 0 | 0.860 (0.799–1.033) | 2 of 20 |

The narrow promotion was chosen in 95 of the 100 repeat fits of its own family. It is the steadiest rule here, but it was picked out after seeing all families, it is not the H1 procedure, and its interval still includes zero. Its band (0.05) and value (−6) both sit at the edge of the frozen grid. The grid was not extended.

## Using the predictions

```python
import r4_cascade, r4_data, r4_metrics as M

records = r4_cascade.load_records("development")  # or "official": all six procedures
development = r4_data.load_development()
M.compare_records(records + mine, development.labels, "ordered_history", "tuned_cascade")
```

`ml/artifacts/r4/cascade/development.npz` and `official.npz`, rows in ascending event ID, no labels (the labels a replay needs are in `labels.npz` beside them):

| Key | Shape | Content |
|---|---|---|
| `event_id`, `outer_fold` | n | `outer_fold` is −1 on official |
| `procedures` | 6 | the names above |
| `raw`, `challenge`, `ranking` | 6 × n | forecasts |
| `fold_config`, `fold_severity` | 6 × fits (× 5) | selected rule; ridge mean_y, mean_x, slope, floor, positives |
| `diag_*` | 3 × … | severity diagnostics |
| `trace_config_id`, `trace_sums`, `trace_inner_fold_sums` | 454; fits × 454 × 5; fits × 454 × 4 × 5 | full inner selection trace: tp, fp, fn, squared error, positives |
| `repeat_sums`, `repeat_config` (development) | 20 × 6 × 5 × 5; 20 × 6 × 5 | partition sensitivity |
| `meta` | JSON | config, protocol, input and label digests; versions |

Rule text for any config id: `{r.config_id: r.describe() for r in r4_cascade.candidate_rules(r4_cascade.load_config())}`.

## Commands

```
.venv/r2/Scripts/python.exe scripts/r4_cascade.py --local     # nested CV on development
.venv/r2/Scripts/python.exe scripts/r4_cascade.py --official  # refuses to run a second time
.venv/r2/Scripts/python.exe scripts/r4_cascade.py --check     # replay and compare byte for byte
.venv/Scripts/python -m pytest ml/tests/test_r4_cascade.py
```

`--check` replays the report from the saved arrays and `labels.npz`; it does not refit and reads no raw data. `--local` and `--official` write `labels.npz` from the raw files through the WP1 loaders, after every fit. On 23 December 2026 a second `--local` run on the same machine reproduced `development.npz` and `cascade.json` byte for byte. Other platforms were not tried.

## Limits

- Fits are held fixed in the intervals, so they leave out selection variability, which is the main problem found here.
- The grids are one prespecified choice. A different or smaller search could give a different H1 result.
- Sixty-six development positives give wide intervals; effects of the size of the practical threshold cannot be resolved.
