# Novelty statement and open limitations

Written 22 December 2026, rewritten on 23 December 2026 after round 4, and updated on 24 December 2026 for the submission versions. It describes `paper/main.tex` (11 pages with references), `paper/supplement.tex` (33 pages), `paper/workshop4.tex` (4 pages in total), `paper/conference.tex` (4 pages in total) and `paper/tmlr.tex` (17 pages with appendix). It answers `docs/RED_TEAM_R3.md` and applies `docs/BIBLIOGRAPHY_CHECK.md` and `docs/LITERATURE_R3.md`. Round 4 numbers are quoted from `experiments/r4/*.json` and the `docs/R4_*.md` records, with sources per value in `docs/R4_RESULTS.md`.

## One-sentence message

On ESA's Collision Avoidance Challenge archive, conjunction message history shows no demonstrated predictive value beyond a properly optimised latest-risk forecast: neither a tuned cascade nor the history models and ranking improve on their comparators on the development events, no history model improves on persistence at any lead time from four days to one, and the one positive official signal is no longer distinguishable from zero when reweighted to development prevalence.

## What is new (empirical, specific to this benchmark)

1. **A test of history against optimised persistence, not persistence as released.** A nested search over 454 low-dimensional rules on the latest message gives pooled loss 0.839 against 0.804 (+0.035, −0.054 to +0.130). An ordered-history model adds nothing on top (+0.035, −0.179 to +0.250), and a history ranking finds 51 against 53 of 66 high events at 5% review.
2. **How little the contrasts rest on.** H1 changes sign without one event (8767). The narrow promotion's gain is three events. Over 20 repeated partitions the H1 difference varies more (SD 0.074) than under event resampling with fixed fits (SD 0.047).
3. **Lead time, review and transfer.** No history model has a lower loss than persistence at any landmark from 96 to 24 hours. The official ranking gain (+14) is mostly a reordering of events already alerted. The two populations have nearly indistinguishable predictors (domain AUC 0.521) but very different shares ending high (0.8% and 6.9%). A certified limit on unreviewed high events is infeasible under the primary Bonferroni rule with half the development events for calibration.

No systematic search for earlier uses of these analyses was made, so no priority is claimed.

## Earlier rounds (in the supplement)

The released fields are consistent with the dominant value −30 being a hard lower bound on the computed risk (message-level floor audit, `experiments/floor_audit.json`). No tested learned remedy beat persistence on the challenge loss across seeds, seed ensembles, a Linux refit, event-ID blocks, a lead-time proxy, an alert layer, a censored likelihood and a loss-chosen selector. MAE rankings depend on the atom mass and on post-cutoff labels. A separately labelled deterministic variant is byte-identical on Windows and hosted Linux; the frozen fit is not.

## What is standard (not claimed as new)

Boosted trees, logistic regression, two-part, mixture and hurdle models, Tobit, calibration methods, random causal convolution features, nested cross-validation, paired bootstrap intervals, Holm adjustment, split and category-conditional conformal prediction, Clopper-Pearson bounds with Bonferroni or ordered sequential testing, discrete-time hazard models, density-ratio and prevalence reweighting, blocked validation, seed ensembling, and the maximum of collision probability over covariance scale (Alfano 2005). No estimator, metric or theorem is new. Prediction archives, hashes and offline replay are artifacts, not contributions.

## Not claimed

- No improvement over persistence, and no equivalence: every H1 to H3 interval is wider than its practical effect.
- Nothing confirmatory or prospective: every label had been examined.
- No reproduction of the challenge winner. The threshold families are reconstructions inspired by it.
- No comparison with post-challenge methods. The external comparison is limited to the published challenge scores, which had leaderboard feedback (persistence 0.694, winner 0.556, 12 of 97 teams beat persistence).
- No statement about physical collision risk or operational benefit. Reviewing an event is not preventing a collision.
- No cross-platform reproducibility of the frozen fit or of round 4. Round 4 byte replay was checked on one Windows machine.

## Red-team round 3: what changed in round 4

| Point | Status now |
|---|---|
| No threshold cascade or sequence model was run (#1) | Cascade reconstructions and a fixed-kernel sequence model were run. Post-challenge methods from the literature are still not run. |
| Unclear contribution; too long (#7) | One question, three experiments. The full version is 11 pages; earlier rounds moved to the supplement, and the prose-guard tests were adapted to match. |
| Intervals ignore refit variance (#5) | Partition variation is reported for H1 only. It is not estimated for H2 and H3. |
| No multiplicity control, one archive (#10) | H1 to H3 form a Holm family. Other contrasts are unadjusted, and a second archive is still missing. |

## Open limitations

1. **Retrospective, one archive, 66 development positives.** No untouched or external test is available to us.
2. **Fitting variation.** No run resamples the training data, and the history models have no repeated-partition fits.
3. **No post-challenge method** was run.
4. **Producer not asked** whether −30 is a numerical floor.
5. **Platforms.** Hosted runs replay the round 4 history and utility reports within 1e-9, not byte for byte. `r4-refit.yml` has no recorded hosted run. A native `refit.yml` run on 23 December 2026 ([run 51303430896](https://github.com/ArjunCodess/PRISM/actions/runs/51303430896)) differed on all 66 archives; its report is not tracked.
6. **Author-side blockers.** Author approval and independent verification are pending. `paper/main.tex` keeps author details; `workshop4.tex`, `conference.tex` and `tmlr.tex` are anonymised, but the public repository carries the same title. The anonymised versions carry no AI-use statement; the author must add whatever each venue requires. TMLR does not accept expanded versions of the authors' conference papers, so an archival conference paper and a TMLR submission on this content conflict. The existing AI-use statements in the main text, supplement and README do not describe round 4.

## TODO-VERIFY: candidate citations not checked and not cited

The candidates listed on 22 December 2026 were checked in `docs/LITERATURE_R3.md` and, where verified, merged into `paper/references.bib`. "Hejduk and Johnson, AMOS 2016" is `newman2016` (three authors, Newman first). No single Caldas and Soares paper on learning from conjunction data was found; `caldas2021` and `caldas2024` are cited instead. ESA's reaction thresholds are cited as a range (10⁻⁵ to 10⁻⁴, per mission), not as a single value. Still open:

- TODO-VERIFY: Tüylek Tok et al. 2026, arXiv:2609.13191 (`tuylek2026` in `paper/refs_r3.bib`, not merged): metadata verified, contents not read.
- TODO-VERIFY: whether Vovk, Gammerman and Shafer 2005 is where the term "Mondrian" originates (not checked from the book). The paper attributes the word only to Boström et al. 2021.
- TODO-VERIFY: the page number `19` of `olson2026` (Crossref gives none).
- TODO-VERIFY: candidates seen only as search snippets (Catulo et al., arXiv:2311.10633; Caldas et al., arXiv:2303.15074; NASA CARA AMOS 2025 compendium; Sanchez et al., arXiv:2402.00060). Not cited.
- TODO-VERIFY: page limit, style file and double-blind policy of the target workshop (ML4PS or other), and the review policy of *Advances in Space Research*.
