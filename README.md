# PRISM

PRISM forecasts later reported conjunction risk from information available 48 hours before closest approach. The target is a reported `log10(Pc)` estimate, not a collision outcome. This is a research prototype, not flight software.

The current manuscript is [paper/main.tex](paper/main.tex), with the rebuilt [main PDF](paper/main.pdf), [supplement PDF](paper/supplement.pdf) and a four-page [workshop version](paper/workshop4.pdf) ([source](paper/workshop4.tex)). The exact FMTS submission is commit `091d7c49fa74d28405c4cb1c9cfff4b9ab793712`, preserved by annotated tag `fmts-2026-submitted` and the package in `submissions/fmts_2026`.

| Material | Status | Where |
|---|---|---|
| FMTS submission | Historical, unchanged | `submissions/fmts_2026` |
| Exhibit model, API and website | Historical, frozen August 2026 | `ml/artifacts/*.json`, `apps/`, [model card](docs/model-card.md) |
| Remedy revision | Current, saved October 2026. Refitted byte-identically on one Windows machine on 21 December 2026 (historical NumPy 2.4.0) and 22 December 2026 (NumPy 2.4.6). A hosted Linux refit on 22 December 2026 reproduced none of the 66 archives | [ml/artifacts/fmts_review](ml/artifacts/fmts_review), [Windows refit](experiments/refit_windows.json), [Linux refit](experiments/refit_linux.json) |
| Workload and prevalence audits | Current, exploratory, 21 December 2026 | [review budget](experiments/review_budget.json), [atom sensitivity](experiments/atom_shift.json) |
| Round 2 audits: −30 bound and blocked selector | Current, exploratory, 22 December 2026. Committed at `c0438af` and replayed offline by hosted run 51012690577 (not a refit) | [floor audit](experiments/floor_audit.json), [selector](experiments/selector.json) |
| Round 3 audits: alert layer, seed ensembles, temporal proxy, platform diagnosis | Current, exploratory, 22 December 2026. Not yet run by a hosted workflow | [alert audit](experiments/alert_audit.json), [ensembles](experiments/ensemble_audit.json), [temporal proxy](experiments/temporal_proxy.json), [platform probe](experiments/platform_probe.json), [WSL Linux refit](experiments/refit_linux_wsl.json) |
| Red-team round 3 analyses: risk bands, nested refit intervals, decision-metric selector, cross-conformal sets, censored fit, multiplicity | Current, exploratory, 22 December 2026, Windows | [rt3 analyses](experiments/rt3_analyses.json), [record](docs/RT3_ANALYSES.md) |
| Cross-platform deterministic variant (separately labelled; the frozen fit is unchanged) | Current, 22 December 2026. Byte-identical on Windows and on hosted Linux CI ([run 51134971406](https://github.com/ArjunCodess/PRISM/actions/runs/51134971406)) | [Windows report](experiments/xplat_windows.json), [Linux CI report](experiments/xplat_linux_ci.json), [record](docs/XPLAT_DETERMINISM.md) |

## Quickstart

Requires CPython 3.14 (the reference run used 3.14.0 on Windows) and, for the paper, a TeX installation with `pdflatex` or `latexmk`. Run from the repository root; PowerShell syntax shown. Nothing below needs the raw ESA files or a network connection once the dependencies are installed.

```powershell
# 1. Install the pinned environment (use a fresh virtual environment)
python -m pip install -r experiments/release-requirements.txt

# 2. Run the research tests (the API tests also need requirements.txt)
python -m pytest -p no:cacheprovider ml/tests

# 3. Verify every recorded evidence, figure and PDF hash (offline)
python scripts/verify_release.py --strict

# 4. Replay the audits offline from saved predictions
python scripts/reproduce.py

# 5. Rebuild the three paper PDFs and refresh paper/build_manifest.json
./scripts/compile-paper.ps1
```

Step 3 prints `release verification passed` and exits 0 when every hash matches. Step 4 replays the atom-shift, review-budget, selector, alert and ensemble reports. Step 5 overwrites `paper/main.pdf`, `paper/supplement.pdf` and `paper/workshop4.pdf`; rebuilt PDFs may no longer match the recorded hashes, so rerun step 3 afterwards. `python scripts/verify_release.py --help` lists the gate's options. Refitting from the raw data is a separate procedure (see [Raw-data refit](#raw-data-refit)). To cite this software, see [CITATION.cff](CITATION.cff).

## Findings

"Guarded" means the validation-selected guarded hurdle, named `decision_hurdle` in the files. The refitted prior hurdle is `old_hurdle`. Its scores differ from the frozen exhibit hurdle's (local MAE 2.188 against 2.109) because it is a refit.

**Main message.** On ESA's Collision Avoidance Challenge archive, the released fields are consistent with the dominant value −30 being a hard lower bound on the computed risk. No tested learned remedy beats the last-known-risk (persistence) baseline on the challenge loss across refits, ensembles, platforms and alert layers, and the MAE gains that do appear depend on the atom mass and on post-cutoff labels. The [novelty statement](docs/NOVELTY.md) separates what is new, what is standard and what is not claimed.

**What improved, and how far it holds.** On point accuracy, only MAE improves, and only conditionally. With the historical seed-42 fit, on the original 1,659-event local test, the guarded hurdle reduces non-floor MAE from 4.073 to 3.309 and ties persistence at ESA loss 0.167. On 2,167 official events, non-floor MAE falls from 4.287 to 3.192, a paired difference of −1.095 with 95% paired bootstrap interval [−1.550,−0.640], and ESA loss ties at 0.694. That tie is mechanical: the guard copies persistence's high calls and clipping equalises the rest, so it shows no decision value. These ties belong to the seed-42 fit as shipped. The round 2 blocked refit does not keep them, and neither does the Linux refit: on the official events the guarded hurdle has one more false high call (64 against 63), so its ESA loss is 0.695 against persistence's 0.694, while its non-floor MAE is 3.218 (persistence 4.287). In that Linux refit, direct regression's category-set high-risk coverage is 97.3% instead of 93.3%, with marginal sets at 21.3% instead of 24.0%. Over 20 XGBoost seeds the guarded hurdle is better on official ESA loss in 2, tied in 7 and worse in 11, and seed ensembles never beat persistence (better/tied/worse 0/110/90 for 200 five-seed subsets, 0/101/99 for ten-seed subsets, an exact tie for the 20-seed ensemble). In a lead-time proxy without post-cutoff labels, the guarded policy's MAE is worse than persistence's by +0.544 [+0.378, +0.719], against −0.802 [−0.988, −0.620] for a random split on the same test events. Non-floor MAE lies below the high-risk threshold and is a diagnostic with no demonstrated decision value.

**Coverage.** Outcome-category conformal sets raise direct regression's official high-risk coverage from 24.0% to 93.3%. They use the category of each candidate outcome, not the unseen true category.

**What did not.**

- The seed-42 numbers are specific to the recorded fit. A hosted Linux refit of the same frozen protocol differed in all 66 archives (2,698 of 4,424 arrays), changed the validation-selected policy in 42, including 4 of the 6 ESA archives, and in redraw 44 moved the guarded hurdle's non-floor MAE from 3.661 to 10.665. No Linux ESA archive has the guarded hurdle below persistence in ESA loss. No cause is identified ([refit evidence](#raw-data-refit)).
- ESA loss never improves in the five shipped redraws. Across 20 XGBoost seeds on the official events it improves in 2 (see the fit sensitivity below). The official tie equals the published last-known-risk baseline, and the winning challenge entry scored 0.556. In redraws 44 and 45 the guarded hurdle adds one false high call and is slightly worse than persistence (0.574 against 0.569, and 1.886 against 1.869).
- Refitted on the round 2 event-ID blocks, the guarded policy is worse than persistence on pooled high-risk recall (39 of 66 against 47) and ESA loss (1.135 against 0.804). The whole recall gap is rotation 4, where the search dropped the persistence guard (0 of 11 against 8). In the other four rotations both find 39 of 55.
- ESA loss did not select the policy. On validation the selected candidate ties persistence on ESA loss and decision cost in all five redraws, so non-floor MAE decided.
- Raw high-risk forecasts are not shown to improve. The official paired difference is +0.267 [−0.295,0.781].
- With category sets, the guarded hurdle reviews 30.0% of official events, accepts nine falsely reassuring forecasts, and has proxy cost 0.158. The same sets around persistence review 26.8%, also accept nine, and cost 0.150. Around direct regression they cost 0.134.
- Category calibration rests on 9 to 15 high-risk events. Direct regression's high-risk coverage ranges from 50% to 100% across redraws. Both redraws at 100% send about 90% of events to review.
- The mixture mean, direct, residual and prior hurdle have zero local high-risk recall. Category sets around the prior hurdle send every event to review.
- A cheap alert layer aimed at the decision metric does not help. No alert rule out of 34 has a decision-cost interval below zero against persistence; the primary rule costs 0.0915 against 0.0773, interval [+0.0005, +0.0285] ([alert audit](docs/ALERT_AUDIT.md)).
- The frozen fit is not reproducible across platforms. The Linux refits differ as models, not as float noise, and the WSL refit, the only Linux refit whose archives exist, fails the opt-in tolerance check (0 of 66 archives within 1e-6, or within 0.05). The probable cause, the XGBoost row subsampler, is inferred and not verified ([platform diagnosis](docs/PLATFORM_DETERMINISM.md)).
- A separately labelled deterministic variant removes the platform dependence but does not improve the results ([record](docs/XPLAT_DETERMINISM.md)). It replaces XGBoost's row subsampler by NumPy PCG64 row masks, uses custom objectives built from basic IEEE operations, computes the trend slopes in closed form instead of by LAPACK least squares, and passes canonical float32 inputs. All 66 archives have the same array hashes on Windows and on a hosted Linux runner with an AMD EPYC 9V74 (0 of 5,222 hash fields differ; combined hash `01dda5b9…71b9`). On the official events its challenge loss is 0.686 (one more true high call) against 0.694 for the frozen fit and persistence, and its MAE 4.589 against 4.352. Over the five rotations its mean loss is 0.975, equal to persistence's; the variant without row sampling has 0.983 and the frozen fit 0.980.
- By final-risk band the guarded policy's MAE gain lies entirely below −10. In (−10, −6) it is worse than persistence (+1.295 [+0.814, +1.721] official, seed 42), and in the high-risk band it is not better (+0.267 [−0.281, +0.760] official; +1.616 [+0.981, +2.282] on the pooled ID blocks) ([round 3 analyses](docs/RT3_ANALYSES.md)).
- Over 100 refits (20 seeds × 5 rotations) with nested intervals, the official MAE gain survives (−0.698 [−0.886, −0.536]) but the challenge loss does not: 3 refits better, 53 tied, 44 worse, and worse for all 20 seeds on the pooled ID blocks. A selector chosen by challenge loss is inconclusive against the guarded policy at the pre-set margin 0.05 (+0.443 [−0.256, +1.546]) and worse than persistence on the official events in 98 of 100 refits. A censored (Tobit-type) fit predicts −30 well but ties persistence on the official events only through the guard and is worse on the pooled ID blocks (1.132 against 0.804). Cross-conformal sets pooling all 66 local high-risk events cover 138 of 150 official high-risk events (92.0%) but span 5.17 of 6 log units. Of the 24 contrasts of that round, 14 survive Holm; none shows a method beating persistence on the challenge loss.
- Against the published challenge scores (Uriot et al.), a tie with persistence would rank about 13th of 97; 12 teams beat the 0.694 baseline and the winner scored 0.556 with a cascade of hand-set thresholds. Those scores had leaderboard feedback, so they are not directly comparable ([literature check](docs/LITERATURE_R3.md)).

**Exploratory audits.** At the official 10% review budget (216 events), the combined rank surfaces 20 of 35 guarded misses and leaves 15. Persistence alone surfaces 21, direct alone surfaces 18, and random review of guarded low calls would surface 3.80 in expectation. Holding conditional errors fixed, the guarded forecast has lower official MAE than direct below a −30 atom mass of 68.0% (paired bootstrap 95% interval 64.6–70.8%), and direct has lower MAE above it. At the observed 77.2% mass, guarded minus direct MAE is +0.841. Official labels had already been examined, the redraws overlap, and the crossover depends on the fixed-error assumption. No test compares one ranking with another.

**Round 2: the −30 value (exploratory, 22 December 2026).** The check compares each reported risk with a value implied by two released fields, the maximum risk and its scaling factor, assuming one factor scales the whole combined covariance (algebra and assumptions in [floor_audit.json](experiments/floor_audit.json)). On the 95,394 non-atom training messages the implied value is within 0.5 of the report for 98.0%, median error −0.002. The 67,240 atom messages come from 8,843 events (82,484 from 10,612 in the raw table), so they are dependent. None implies a risk above −30 by more than the 0.1 tolerance, and one exceeds −30 at tolerance 0 (−29.9997). The Zenodo raw table gives the same pattern (0 of 82,484; one at tolerance 0), and so do one final message per event and one random message per event. So the fields are **compatible with a hard lower bound on the self-computed risk**. The counts are descriptive: the audit assigns no confidence levels and no statistical rejections. The other readings fit worse. An additive floor would bend reports upward near −30, but 79.1% of messages implied within 1 of −30 fit the hard bound better (1,219 of 1,542; 47 of 66 with one final message per event and 81 of 107 with one random message). A higher cutoff recoded to −30 would leave a gap above it, but the smallest non-atom report is −29.9996. If a sentinel ignored geometry, it would be flagged about as often as a message implies a risk above −30 + 0.1: 58.5% of all training messages, 36.4% of final messages and 62.3% of random messages per event. None is flagged. That is an assumption scenario, not a bound. Compatibility does not identify the producer's rule, and the true collision probability remains unknown.

What weakens this:

- The 0.1 tolerance came from the same table (99.9% point of the non-atom error in the scaling band that holds every atom, 0.0195, rounded up to the grid of 0, 0.1, 0.5 and 1.0). The rule for choosing it was written after the first results were seen. A split by event, with the tolerance fitted on one half and atoms counted in the other, gave zero flagged atoms in both directions.
- Reconstruction is worst exactly where the atom sits. In the training table's band with scaling factor 54 or more (all 67,240 atom messages, plus 2,374 non-atom), 64.4% of non-atom errors are within 0.1 and 84.1% within 0.5, and the 0.1% quantile is −6.42. The manuscript quotes the raw table, where the same band holds 2,956 non-atom messages and 63.8% are within 0.1. A sentinel that ignored everything but the band would be flagged for only 3.1% of its messages (1.1% of final messages), but that share is nearly circular: the band is defined by the atom, 96.6% of its 69,614 messages are atoms, and every detection comes from its 2,374 other messages (2,148 of them, 90.5%, imply a risk above −29.9). A different scenario assumes that atoms have the reconstruction errors of those 2,374 messages. An atom whose computed risk lay 0.5, 1 or 5 above −30 would then be flagged 81.3%, 88.9% or 99.5% of the time. The two scenarios rest on different assumptions, and neither is a bound: the error on atom messages is unobservable. Atom messages imply risks far below −30 (median −237.6), so the data cannot say how far below the bound they sit.
- A sentinel applied only to rows already at or below the bound predicts the same data. No released field separates the two.
- 137 non-atom training messages (114 events; 171 in 139 events in the raw table) imply a risk at or below −30. They are unexplained and kept in.
- A direct geometry version, which avoids the maximum fields, agrees less well (68.1% within 0.5 in the training table, 68.8% raw), and the maximum fields were probably produced beside the reported risk, so the agreement is internal consistency, not independent validation.
- The two tables overlap and are not independent replications.

**Round 2: a conditional selector (exploratory).** A predicted atom probability chooses between the direct forecast and the guarded one. Event IDs have no documented order, so the ID blocks are arbitrary partitions of the release. They are not chronological, and an arbitrary partition does not make blocks independent: events that share an object can fall in different blocks. In ID order the final report and F10 have Spearman correlations of 0.015 and −0.009 with ID rank, and lag-1 rank correlations of −0.007 and −0.016 (`event_id_order` in the report). These describe two variables only. The F10 flux blocks shift a covariate but are not chronological. Over five disjoint ID blocks covering all 8,293 events (66 high-risk), the hard selector's pooled MAE is 2.980 and safeguarded direct's is 2.986. The paired difference is −0.006 [−0.029,0.016]. The constant blend and global selection picked safeguarded direct in every rotation, so the three required baselines are one policy. By the pre-fixed rule the result is **no demonstrated advantage**, including over using no gate (the constant blend fitted to safeguarded direct). Flux blocks give −0.014 [−0.033,0.002] (low to high) and −0.006 [−0.053,0.039] (high to low), against the same baseline. Absolute errors are higher for every policy on the high-flux test block: hard selector 4.581 and persistence 6.565, against 2.980 and 5.167 pooled over the ID blocks, with ESA loss 2.417 for persistence and 2.496 for guarded. The two flux test blocks hold only 12 and 14 high-risk events, of which persistence and guarded each call 8 and 11. Official transfer, descriptive, gives −0.021 [−0.063,0.018].

- The selector sends 92.7% of pooled events to direct, so its gain over the guarded policy (MAE 4.536) mostly reflects that direct has lower MAE at this atom mass. Its non-atom MAE is 7.20, against 3.95 for guarded.
- Safeguarded policies keep guarded's high calls by construction, so their ESA loss and recall equal the guarded policy's. That is a design rule, not a result.
- Pooled over the ID blocks, the guarded policy has worse recall (39 of 66 against 47) and ESA loss (1.135 against 0.804) than persistence. The recall gap is all rotation 4, where the validation-selected policy dropped persistence's high calls (0 of 11 against 8), unlike every other split. Its no-review proxy cost (20 FN + FP)/n, an analyst weighting unlike the review-inclusive costs above, is 0.088 against 0.077.
- Adding implied-risk features did not help (hard-selector MAE change −0.008 [−0.030,0.015]). With the true atom label the hard selector's MAE would fall by 0.63, but that cannot be deployed. Calibration did not lower MAE: uncalibrated probabilities gave 2.960, though calibrated Brier is lower (0.086 against 0.111). A copy of the probability shuffled within each test block gives a higher MAE in all 200 repeats (mean 3.053, range 3.017–3.085). That shows the probability ranks events better than a random score at the same threshold, not that gating beats no gate.
- Two cheap selectors, one on whether the last report is −30 and one on the scaling factor, were added to the plan. They fitted "always direct" in nearly every split, so they equal safeguarded direct. The unfitted rule "direct only if the last report is −30" is worse (MAE 4.492).

**Simulations.** Sixty controlled runs test known recording mechanisms and drift. The structural-atom and missing-update runs use identical data under two interpretations. The guarded hurdle fails in some settings, including stationary clipping at mass 0.2, where its mean MAE is 4.825 against 1.375 for direct regression.

## What is new and what is standard

Boosted trees, two-part and mixture models, Tobit regression, sigmoid calibration, split and category-conditional conformal sets, paired bootstrap intervals, hypergeometric tails, prevalence reweighting, exact binomial limits, and choosing between two predictors with a classifier are all established methods. The relation between a maximum collision probability and covariance scaling is also earlier work (Alfano 2005, cited in the audit file; only its metadata was checked, not the full text). PRISM introduces no estimator, metric or theorem.

The contributions are specific to this benchmark ([novelty statement](docs/NOVELTY.md)):

1. a message-level audit of the released archive's −30 value. It compares four explanations with released fields, reports counts of atom messages above the bound under stated tolerances, and gives the arithmetic a geometry-independent sentinel would imply. It assigns no statistical rejections and leaves the generation rule unidentified
2. a negative result on the decision metric that survives refitting: across seeds, seed ensembles, the Linux refit, event-ID blocks, the temporal proxy, an alert layer, a censored likelihood and a selector chosen by the challenge loss, no remedy beats persistence on the challenge loss
3. an account of why MAE rankings mislead here: the ordering reverses with the atom mass, the MAE gain lies below −10 and reverses near the high-risk threshold, and it reverses without post-cutoff labels

A platform diagnosis is secondary. The per-event prediction archives, hash checks, archive comparator and offline replay are an artifact, not a contribution. The earlier workload and prevalence audits and the blocked selector stress test (no demonstrated advantage) support these points.

No systematic search for earlier uses of the two audits was made, so no priority is claimed.

## Limits

There is one empirical archive. ESA's public release has no calendar timestamps or object-pair IDs, so chronological and pair-grouped validation are not possible. The selector's ID blocks are arbitrary partitions, neither a time split nor independent samples, and its flux blocks are a covariate shift. Every local and official label was examined before the round 2 analyses, and their decision rules were fixed before the selector ran but not before the earlier model choices. The ID-order diagnostic is computed by `ml/src/selector.py` from the saved arrays (`event_id_order` in [selector.json](experiments/selector.json)). The plan's earlier probe, from throwaway code, is not cited. No second empirical domain or pretrained temporal foundation model is tested. The intended paper positioning is aerospace.

## Documentation

- [Novelty statement](docs/NOVELTY.md): the message, what is new, what is standard, what is not claimed, and open limitations
- [Red team, round 3](docs/RED_TEAM_R3.md) and [bibliography check](docs/BIBLIOGRAPHY_CHECK.md): the referee-style critique this round answers, and which references were verified
- Round 3 audits: [alert layer](docs/ALERT_AUDIT.md), [seed ensembles](docs/ENSEMBLE_AUDIT.md), [temporal proxy](docs/TEMPORAL_PROXY.md) and [platform determinism](docs/PLATFORM_DETERMINISM.md)
- Red-team round 3: [analyses with existing data](docs/RT3_ANALYSES.md), [cross-platform deterministic variant](docs/XPLAT_DETERMINISM.md) and [literature check](docs/LITERATURE_R3.md)
- [Validation record](docs/FMTS_VALIDATION.md): commands, seeds, exit statuses, artifacts, intervals and known gaps
- [Response matrix](docs/FMTS_REVIEW_RESPONSE_MATRIX.md): reviewer concerns, old and revised claims, and claim-to-evidence links
- [Improvement plan](docs/IMPROVEMENT_PLAN.md): status of both rounds, with the [round 2 plan](docs/IMPROVEMENT_PLAN_R2.md)
- [Figure index](docs/figures/README.md): which figures are current and which are historical
- [Data guide](docs/data-guide.md) and [provenance](data/PROVENANCE.md)
- [Model card](docs/model-card.md), [deployment guide](docs/deploy.md) and [product requirements](prd.md): the historical exhibit

## Tools

| Command | Purpose |
|---|---|
| `python scripts/reproduce.py` | Verify hashes, then replay the audits offline (atom shift, review budget, selector, alert, ensembles) |
| `python scripts/verify_release.py --strict` | Check every recorded evidence, document, figure and PDF hash |
| `python scripts/verify_release.py --strict --tolerance-refit <refit dir>` | Also compare a kept cross-platform refit with the shipped archives within tolerances (opt-in; never replaces byte identity) |
| `python scripts/alert_audit.py --check` | Rebuild the alert audit from the saved selector arrays and fail on any byte difference |
| `python scripts/ensemble_audit.py replay --report <path>` | Replay the seed-ensemble audit from `ml/artifacts/ensemble` (no model, no raw data). `fit` refits the 20 seeds and needs the raw files |
| `python scripts/temporal_proxy.py --output <path> --compare experiments/temporal_proxy.json` | Rerun the time-ordered proxy validation (needs `data/raw/train_data.zip`) |
| `python scripts/rt3_analyses.py --stage fit`, then `--stage report` | Refit the round 3 grid (needs `data/raw`; writes the uncommitted cache `ml/artifacts/rt3_analyses/`), then rebuild `experiments/rt3_analyses.json` from that cache |
| `python scripts/xplat_refit.py run --dataset both --report <path>` | Refit the cross-platform deterministic variant; `compare --left experiments/xplat_windows.json --right <path>` diffs every hash |
| `python scripts/platform_probe.py analyze` | Grade the recorded refit differences offline; `probe` and `compare` refit diagnostic variants |
| `python ml/src/review_budget.py` | Write the workload audit (exact counts, no random draws) |
| `python ml/src/atom_shift.py` | Write the prevalence audit (seed 42, 1,000 resamples per split) |
| `python ml/src/floor_audit.py --output experiments/floor_audit.json` | Write the −30 audit (needs the raw Zenodo ZIP and `train_data.zip` in `data/raw`; seed 42 for the random-message sample) |
| `python ml/src/selector.py --config experiments/selector_config.json --stage report --output experiments/selector.json` | Recompute the selector report from the saved arrays in `ml/artifacts/selector` (seed 42, 2,000 resamples, 200 shuffles). `--stage fit` first needs the raw files |
| `python scripts/refit_compare.py --zenodo-zip data/raw/zenodo_4463683.zip --report <path>` | Refit and compare all 66 archives (add `--require-identical` for the Windows check). The Linux report comes from `gh workflow run refit.yml` and is never written by hand |
| `python scripts/fit_sensitivity.py --report <path>` (with `OPENBLAS_NUM_THREADS=1`) | Refit the frozen seed-42 ESA split with other XGBoost seeds and thread counts and compare with persistence (needs the raw files; refuses output inside `ml/artifacts` or `submissions`) |
| `python scripts/render_audits.py` | Render [paper/audit_results.tex](paper/audit_results.tex) and [the audit figure](docs/figures/review-sensitivity.png) from saved reports |
| `python scripts/render_round2.py` | Draw the two round 2 figures and `paper/round2_results.tex` from the saved reports (no random draws). `paper/build_manifest.json` hashes its TeX and both figures, and the research workflow re-renders it and compares the TeX |
| `./scripts/compile-paper.ps1` | Build the main, supplement and workshop PDFs, then refresh `paper/build_manifest.json` through `write_build_manifest.py` |
| `python -m pytest -p no:cacheprovider ml/tests` | Run the research tests (add `apps/api/tests`, or no path, with `requirements.txt` installed) |

## Offline replay

From the repository root, install the [pinned dependencies](experiments/release-requirements.txt) in a CPython 3.14 environment, then run the replay. The reference run used CPython 3.14.0 on Windows.

```powershell
python -m pip install -r experiments/release-requirements.txt
python scripts/reproduce.py
```

Once dependencies are installed, the replay runs offline. It verifies the release hashes first, then regenerates the analyses from saved predictions in a temporary directory and compares them with the shipped JSON. The prediction arrays, reports, and figures stay untouched. Rendering is a separate step that reads saved reports and draws no random numbers.

GitHub rejected the workflow at commit `0f09786` before any job started. After the fix, [hosted run 50827746315](https://github.com/ArjunCodess/PRISM/actions/runs/50827746315) passed every step at `934cb6b` on 21 December 2026: pinned install, release verification, lint, tests, replay, and the TeX comparison. That run used the pins of that commit (`numpy==2.4.0`), covers the committed code only, and is not a refit. [Hosted run 51012690577](https://github.com/ArjunCodess/PRISM/actions/runs/51012690577) passed every step at `c0438af` on 22 December 2026, with the round 2 files and the `numpy==2.4.6` pins: release verification, offline replay from the saved arrays, lint, tests and both TeX comparisons. It refits nothing, so it says nothing about the Linux refit below. See the [validation record](docs/FMTS_VALIDATION.md).

## Raw-data refit

Use a separate copy of the repository because the refit and output commands write to paths within that copy. Use CPython 3.14.0 and one of two pin sets. [The recorded refit pins](experiments/requirements-fmts-review.txt) are historical (`numpy==2.4.0`, which PyPI has since yanked for a backward compatibility bug). [The release pins](experiments/release-requirements.txt) are active and use `numpy==2.4.6` with every other version unchanged. Place `train_data.zip`, `test_data.csv`, and `zenodo_4463683.zip` in `data/raw` and check their SHA-256 hashes against [input provenance](ml/artifacts/fmts_review/input_provenance.json). [Data provenance](data/PROVENANCE.md) describes acquisition. `python ml/src/download.py` acquires the original Kelvins files, and `python scripts/audit_fmts_sources.py` audits metadata and can download the Zenodo archive if missing. Both acquisition steps require internet access.

```powershell
python -m pip install -r experiments/requirements-fmts-review.txt
python ml/src/fmts_review.py --config experiments/fmts_review.json --dataset esa
python ml/src/fmts_review.py --config experiments/fmts_review.json --dataset simulation
python ml/src/fmts_review.py --config experiments/fmts_review.json --dataset outputs
python scripts/summarize_fmts_revision.py
```

The config uses CPU models and seeds 42–46. The runner checks that seed 42 reproduces the frozen split IDs and uses its fit for official transfer. On 21 December 2026 a full refit on the recorded Windows runtime reproduced all 66 shipped prediction archives (6 ESA, 60 simulation) byte for byte and matched all three raw input hashes. That shows determinism on one machine, not independent replication.

On 22 December 2026 `scripts/refit_compare.py` repeated the comparison in a new environment built from the release pins (NumPy 2.4.6, CPython 3.14.0, Windows, i7-14700K): 66 of 66 archives and 4,424 arrays were byte-identical, so the selected policies, high calls and metrics matched (report: [refit_windows.json](experiments/refit_windows.json)). It extracts the inputs from the Zenodo ZIP after checking all three hashes and refuses output inside `ml/artifacts` or `submissions`. That claim covers one Windows machine, not other platforms.

**Linux refit (22 December 2026).** The manual workflow [refit.yml](.github/workflows/refit.yml) ran as [GitHub Actions run 51012691381](https://github.com/ArjunCodess/PRISM/actions/runs/51012691381) at `c0438af`, in the digest-pinned [Dockerfile.research](Dockerfile.research) image on an AMD EPYC 9V74 with CPython 3.14.0 and NumPy 2.4.6, without `--require-identical`. [experiments/refit_linux.json](experiments/refit_linux.json) is the unmodified uploaded report (SHA-256 `402b9a21d52baa5ffb529bb3efb31b69687fc3de81de697d69cf6d254e3d85c5`). It is required release evidence: strict verification fails if the file is missing or altered. Seeds 42–46 and 1,000 paired draws, as in the Windows report.

- **The job succeeded; the fits did not agree.** The job passed because the comparison finished and uploaded its report. The comparison graded all 66 archives *different*, none byte-identical or array-equal.
- 2,698 of 4,424 arrays differ (248 of 384 for the 6 ESA archives, 2,450 of 4,040 for the 60 simulation archives). Names, shapes and dtypes match, and event IDs, targets and persistence forecasts are identical.
- The selected policy changed in 42 of 66 archives (4 of 6 ESA, 38 of 60 simulation). A model's high-call set (forecast at or above −6) matches the shipped one in 212 of 416 model checks (24 of 36 for ESA), and every model of an archive matches in only 18 archives (1 of 6 ESA).
- ESA, seed 42 official: guarded non-floor MAE 3.192 → 3.218, false high calls 63 → 64, ESA loss 0.694 → 0.695, so the tie with persistence is gone. Direct regression loses its one true high call. In redraw 44 the selected policy changed and the guarded non-floor MAE is 10.665, not 3.661. On the local seed-42 test the guarded hurdle's non-floor MAE is 3.266, not 3.309.
- The report identifies no cause. The CPU (i7-14700K, 28 logical CPUs, against EPYC 9V74, 4), the operating system, the Linux-only `nvidia-nccl-cu13` and the pip version differ together, and one Linux run cannot separate them. The fit source and configuration are identical after line-ending normalization, and the input hashes match. Whether Linux reproduces itself is untested.
- **Scope.** This is the frozen FMTS refit only (6 ESA and 60 simulation archives). The selector fit stage, the floor audit and the exhibit model were not run on Linux. The offline replay that passed on Linux (run 51012690577) recomputes the audits and the selector report from saved Windows-fitted arrays and is a different check.

Counts are recomputed from the per-archive records by `scripts/render_round2.py` and pinned in `ml/tests/test_render_round2.py`. Supplementary Tables S13 and S14 give them.

**XGBoost seed and thread sensitivity (exploratory, 22 December 2026, Windows).** [experiments/fit_sensitivity.json](experiments/fit_sensitivity.json), written by [scripts/fit_sensitivity.py](scripts/fit_sensitivity.py), keeps the frozen seed-42 split, labels, features, grid and validation-only selection, and changes only `random_state` and `n_jobs` of the four XGBoost models. It fitted seeds 42–51 and 1042–1051 at 4 threads (1042–1044 are flagged reviewer-probed) and seed 42 at 1 and 2 threads: 22 runs. The recorded fit (seed 42, 4 threads) reproduces the shipped arrays exactly.

- Official events, guarded hurdle against persistence (ESA loss 0.694), over the 20 seeds: 7 ties, 11 worse, 2 better (seeds 47 and 1044), range 0.686–0.696. On the local test all 20 tie.
- Overall MAE is lower than persistence's in all 20. Non-floor MAE is lower in all but seed 1044, which selected another policy (threshold 0.3, blend 0.75) and is +4.266 above persistence on the official events.
- Four of the 20 select a policy different from the recorded one. At seed 42, 1 thread ties and 2 threads do not (one more false high call, loss 0.695). The Linux refit's official loss (0.695) lies inside the range, which says nothing about what differed on Linux.
- No cause is identified. The runs vary two settings of one library on one machine, share one dataset and split, and are not independent samples. Official labels had been examined. Supplementary Tables S15 and S16 give the counts, recomputed from the per-run records by `scripts/render_round2.py` and tested in `ml/tests/test_fit_sensitivity.py` and `ml/tests/test_render_round2.py`.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
python scripts/fit_sensitivity.py --report experiments/fit_sensitivity.json
```

```powershell
python -m pip install --only-binary :all: -r experiments/release-requirements.txt
python scripts/refit_compare.py --zenodo-zip data/raw/zenodo_4463683.zip --require-identical --report experiments/refit_windows.json
```

The selector refit and its tests needed `OPENBLAS_NUM_THREADS=1` on the reference host (`$env:OPENBLAS_NUM_THREADS = "1"`). The saved selector arrays were refitted under NumPy 2.4.6 and the report recomputes from them without refitting.

## Historical exhibit

The FastAPI and Next.js exhibit still serves the frozen pre-revision model bundle in `ml/artifacts`. The new remedies are research outputs and are not deployed. `python main.py` runs the original pipeline and exhibit. It is not the revision command, and without `--skip-train` it can regenerate the legacy artifact bundle. See the [data guide](docs/data-guide.md) for its options.

## License and authorship

The evaluated ESA Zenodo release is CC BY 4.0. PRISM code and generated simulations use the repository's MIT license. Arjun Vijay Prakash is the sole listed author and reports no funding or conflicts. Codex assisted with research, code, execution, artifacts, and writing. Claude Code assisted with the audits' rendering, tests and description, with the Linux refit and fit-sensitivity descriptions, with the cross-platform variant, the round 3 analyses and literature check and their description, and with documentation consistency. Independent author verification and prior AI-use history remain pending.
