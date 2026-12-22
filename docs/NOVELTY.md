# Novelty statement and open limitations

Written 22 December 2026 for the manuscript in `paper/main.tex` (full version, 14 pages with references), `paper/supplement.tex` (10 pages) and `paper/workshop4.tex` (4 pages in total; main text ends on page 3). It answers `docs/RED_TEAM_R3.md` and applies `docs/BIBLIOGRAPHY_CHECK.md`. Every number below is quoted from a report in `experiments/*.json` or a record in `docs/*.md`. Nothing here was recomputed.

## One-sentence message

On ESA's Collision Avoidance Challenge archive, the released fields are consistent with the dominant value −30 being a hard lower bound on the computed risk; no tested learned remedy beats the last-known-risk (persistence) baseline on the challenge loss across refits, ensembles, platforms and alert layers; and the MAE gains that do appear depend on the atom mass and on post-cutoff labels.

## What is new (empirical, specific to this benchmark)

1. **Floor audit of the −30 atom.** Under a short-encounter Gaussian model, the released maximum-risk fields imply an unscaled risk. Of 82,484 messages at −30 (from 10,612 events), 1 has implied risk above −30, by less than 0.001, and 0 exceed the 0.1 tolerance. No message implied above −29.9 is reported at −30. Against this, 171 messages in 139 events are reported above −30 with implied risk at or below it, and only 63.8% of reports in the atom's scaling band are reconstructed within 0.1. Source: `experiments/floor_audit.json` via `paper/round2_results.tex`. We know of no prior message-level audit of this kind, but we did not search systematically.
2. **A negative result on the decision metric that survives refitting.** The guarded hurdle ties persistence (official loss 0.694) for the recorded seed only because its guard copies persistence's high calls and clipping equalises the rest. Over 20 XGBoost seeds it is better in 2, tied in 7 and worse in 11 (`fit_sensitivity.json`). Seed ensembles never beat persistence: 0/110/90 (better/tied/worse) for 200 five-seed subsets, 0/101/99 for ten-seed subsets, and an exact tie for the 20-seed ensemble (`ensemble_audit.json`). In a Linux refit, no ESA archive is better (`refit_linux.json`). On rotated event-ID blocks the loss is 1.135 against 0.804 (`selector.json`). Across 15 temporal-proxy runs the loss is never below persistence's (`temporal_proxy.json`). No alert rule out of 34 has a decision-cost interval below zero; the primary rule costs 0.0915 against 0.0773, with interval [+0.0005, +0.0285] (`alert_audit.json`).
3. **Why MAE rankings mislead on this benchmark.** The guarded-versus-direct MAE ordering reverses at atom mass 0.680 [0.646, 0.708] on the official events (`atom_shift.json`). In a lead-time proxy without post-cutoff labels, the guarded policy's MAE is worse than persistence's by +0.544 [+0.378, +0.719], against −0.802 [−0.988, −0.620] for a random split on the same test events (`temporal_proxy.json`).
4. **A platform diagnosis (secondary).** The Linux refit differs from the Windows fit as a model, not as float noise (0 of 1,833 differing float arrays within 1e-6). The thread dependence of the Windows fit disappears with row subsampling off. The probable cause is a different random-number use by the XGBoost row subsampler under the two C++ standard libraries. That cause is inferred and was not verified (`platform_probe.json`, `docs/PLATFORM_DETERMINISM.md`).

## What is standard (not claimed as new)

Boosted trees, two-part, mixture and hurdle models, Tobit, sigmoid, Platt and isotonic calibration, split and category-conditional (Mondrian) conformal prediction, paired bootstrap intervals, hypergeometric tail probabilities, prevalence reweighting, blocked cross-validation, seed ensembling, gating by a predicted class probability, cost-derived alert thresholds, and the maximum of collision probability over covariance scale (Alfano 2005). No estimator, metric or theorem is new. The per-event prediction archives, hashes and offline replay are an artifact, not a contribution.

## Not claimed

No improvement over persistence on the challenge loss, and no comparison with post-challenge methods. No decision value for the non-floor MAE gain, which lies below the high-risk threshold. No chronological validation: event IDs show no calendar order (F3M adjacent/random ratio 1.007, p = 0.833). No identification of the producer's −30 rule. No cross-platform reproducibility: byte reproducibility holds on the pinned Windows stack, and the Linux refit fails the tolerance check (0 of 66 archives within 1e-6 or 0.05). No second empirical archive.

## Claims softened in this pass

| Before | After |
|---|---|
| Abstract: "ties persistence at challenge loss 0.694" stated as an outcome | The tie is described as a mechanical consequence of the guard. The abstract gives "worse in 11 of 20 seeds". |
| Abstract: "lowers non-floor MAE from 4.287 to 3.192" as the headline gain | Overall MAE is the single accuracy metric. Non-floor MAE is a diagnostic with no demonstrated decision value. The abstract reports that the MAE gain reverses in the lead-time proxy. |
| "The contribution is a reproducible extension of one benchmark" | "Byte-reproducible only on the pinned Windows stack; a Linux refit gives different models." The data-and-code paragraph says that determinism does not extend to Linux. |
| Seven numbered additions without hierarchy | Three contributions. Artifacts are explicitly not a contribution. |
| Seed-42 results presented as the result | Section retitled "One recorded fit, as an illustration". Refit counts lead (Table 2). |
| Challenge loss "primary", while non-floor MAE decided selection | Stated explicitly: non-floor MAE is the search's third key and decided the selection. The decision metric did not choose the policy. |
| "Linux report does not identify a cause" | Kept for that report. Added: a later probe shows a model difference and an inferred, unverified cause. |
| Selector presented on a par with other results | Labelled MAE-only by construction, and "no demonstrated gain, not evidence of no gain" (no smallest effect of interest was set). |

## Red-team points: what was done

| # | Point | Status |
|---|---|---|
| 1 | No baseline beats persistence; challenge entries not compared | **Partly fixed.** The alert-layer audit is the cheap metric-targeting baseline the referee asked for (fix 2). It does not beat persistence. The negative result is reported as a finding. A post-challenge literature table and a sequence model are open. |
| 2 | Tie created by the guard; 7 of 20 seeds | **Fixed (text).** Abstract, Section 6 and Table 2 lead with the distribution over refits. |
| 3 | Gain in an irrelevant stratum; metrics inconsistent | **Partly fixed.** One decision metric and one accuracy metric are declared. Non-floor MAE is demoted. The risk-band figure is open. |
| 4 | Floor audit weak and not acted on | **Partly fixed.** The conclusion now states that no censored model was fitted and the producer was not asked. Fixes 1 and 2 are open. |
| 5 | Intervals ignore refit variance | **Partly fixed.** The refit is declared the unit of replication, and refit counts are reported (seeds, ensembles, platforms). Nested seed × rotation intervals are open. |
| 6 | Tail calibration on 9–15 events | **Partly fixed.** The minimum n ≥ 9 for a finite 90% radius is stated, and "eight of nine" is written out. Cross-conformal is open. |
| 7 | Unclear contribution; too long | **Partly fixed.** There are three contributions, a ~200-word abstract and a 4-page variant. Provenance (run IDs, commits, dates) moved to the supplement. The full version is longer (14 pages against 11), because it now carries the robustness section and related work and because repository tests pin many main-text sentences. |
| 8 | Missing related work; bib unused | **Partly fixed.** `main.tex` and `workshop4.tex` now use `references.bib` through BibTeX. A related-work paragraph cites only verified works. Unverified suggestions are listed below and not cited. |
| 9 | Selector cannot change the decision metric | **Partly fixed (text).** Labelled MAE-only, with no smallest effect of interest. A decision-metric selector is open. |
| 10 | Post-hoc analysis, no multiplicity control, one archive | **Partly fixed.** The supplement lists every analysis (Table S17). Random review is called a weak comparator. The simulation is stated to be uncalibrated to ESA. Holm/BH adjustment and a second archive are open. |
| B1–B6 | Pre-submission blockers | B3 and B5 fixed, B6 fixed (reproducibility wording). B4 fixed by `workshop4.tex`, subject to the venue style. B1 and B2 remain with the author (below). |

Bibliography corrections applied (`docs/BIBLIOGRAPHY_CHECK.md`): `esaKelvins` authors; `stauch2026` → `olson2026` with nine authors and issue 2; `hejduk2016` → `hejduk2019` (Hejduk, Snow, Newman, Space Traffic Management Conference 2019); Lambert DOI 10.2307/1269547. Alfano: the text relies on the 2005 journal article (`alfano2005`, J. Astronaut. Sci. 53(2):193–205). The 2003 AAS conference record was verified only through a secondary source and has been removed.

## Open limitations

These cannot be fixed with text or existing numbers.

1. **No state-of-the-art comparison.** No post-challenge method or sequence model was run, and the scores of the challenge's top entries on the same official set were not tabulated (red team #1). This needs a literature table, checked against Uriot et al., and new fits.
2. **No risk-band analysis.** Error by final-risk band with operational thresholds marked needs a re-stratification script and a new report (#3). Operational thresholds must come from a checked source.
3. **Floor audit not acted on.** No censored-likelihood (Tobit or AFT) model has been fitted on the ESA data. The dataset producers were not asked whether −30 is a numerical floor (#4).
4. **No nested refit intervals.** Seed × rotation intervals are not reported. Only counts over refits are (#5).
5. **One-shot conformal calibration.** Cross-conformal or jackknife+ over the 20-block design was not run (#6).
6. **Selector on the decision metric.** A selector allowed to change high calls, scored by challenge loss under the blocked design, with a stated equivalence margin, was not run (#9).
7. **No multiplicity control or second archive.** Secondary contrasts are unadjusted, and the number of contrasts was not tallied. No untouched archive is available to us (#10).
8. **Platform unknowns.** The cause of the Linux difference is inferred, not verified. Which ESA feature columns differ across platforms, and whether `subsample=1` makes the platforms agree, are unknown. The hosted Linux run's self-reproduction is untested. See `docs/PLATFORM_DETERMINISM.md` §7.
9. **Lead-time explanation unproven.** The label mismatch (59.1% versus 82.2% of labels at −30) is a candidate explanation, not a demonstrated one. The lead-time design changes the task and is not a deployment estimate.
10. **Author-side blockers.** Author approval and independent verification are stated as pending in the main text and the supplement. The author must resolve them (B1). The manuscript is not anonymised (B2). File names such as `docs/FMTS_REVIEW_RESPONSE_MATRIX.md` and `submissions/fmts_2026` still reveal a prior venue. Renaming them is a release decision.
11. **Length of the full version.** The full version cannot be cut much further without editing the repository's prose-guard tests (`ml/tests/test_render_round2.py`, `test_render_audits.py`), which pin sentences in `paper/main.tex`. Those tests also forbid the string "TODO" in `main.tex` and `supplement.tex`. The double-blind note in `main.tex` is therefore a comment that avoids that word, and the TODO markers live in `workshop4.tex` and here.

## TODO-VERIFY: candidate citations not checked and not cited

None of these appears in `references.bib` or in any `.tex` file. Each must be checked against its primary source before it is cited.

- TODO-VERIFY: G. Acciarini et al., "Spacecraft collision risk assessment with probabilistic programming", NeurIPS 2020 ML4PS workshop, arXiv:2012.10260.
- TODO-VERIFY: F. Pinto et al., "Towards automated satellite conjunction management with Bayesian deep learning", NeurIPS 2020 workshop, arXiv:2012.12450.
- TODO-VERIFY: work by F. Caldas and C. Soares on learning from conjunction data (no reference identified).
- TODO-VERIFY: the challenge's top team names and method descriptions, and their official-set scores, from Uriot et al. 2022.
- TODO-VERIFY: V. Vovk, "Conditional validity of inductive conformal predictors", ACML 2012 (PMLR 25). This is the origin citation for label-conditional (Mondrian) conformal prediction; the paper currently cites Boström et al. 2021 only as an example.
- TODO-VERIFY: V. Vovk, A. Gammerman, G. Shafer, *Algorithmic Learning in a Random World*, Springer, 2005.
- TODO-VERIFY: R. J. Tibshirani, R. F. Barber, E. Candès, A. Ramdas, "Conformal prediction under covariate shift", NeurIPS 2019.
- TODO-VERIFY: R. F. Barber, E. Candès, A. Ramdas, R. J. Tibshirani, "Predictive inference with the jackknife+", *Annals of Statistics* 2021.
- TODO-VERIFY: D. Madras, T. Pitassi, R. Zemel, "Predict responsibly", NeurIPS 2018.
- TODO-VERIFY: H. Mozannar, D. Sontag, "Consistent estimators for learning to defer to an expert", ICML 2020.
- TODO-VERIFY: Y. Yang et al., "Delving into deep imbalanced regression", ICML 2021.
- TODO-VERIFY: Hejduk and Johnson, AMOS 2016, "Operational Implementation of a Pc Uncertainty Construct…" (search-result claim only; a different paper from `hejduk2019`).
- TODO-VERIFY: ESA Space Debris Office manoeuvre thresholds (for example a Pc of 1e-4), before quoting any operational threshold.
- TODO-VERIFY: page limit, style file and double-blind policy of the target workshop (ML4PS or other), and the review policy of *Advances in Space Research*.
