# Red team, round 3

Reviewer stance: skeptical referee for an ML-for-physical-sciences workshop (NeurIPS ML4PS style) and for *Advances in Space Research* (ASR). Scope: `paper/main.tex` and `paper/main.pdf` (11 pages), `paper/supplement.tex` and `paper/supplement.pdf` (8 pages), the generated macro files `paper/audit_results.tex` and `paper/round2_results.tex`, `README.md`, and `docs/FMTS_VALIDATION.md`, all at HEAD `4910f23`. No code was run and no number was recomputed. Line numbers refer to `paper/main.tex` unless stated otherwise.

Citation policy: the only references named as existing are ones I am confident of. Anything I could not check is marked **VERIFY**. No reference below has been checked against its full text in this pass.

## Verdict in one paragraph

The work is careful, honest about its failures, and unusually well documented. As a paper it does not yet have a result. No learned policy beats the 0.694 last-known-risk baseline on the challenge metric. That is the metric the paper calls primary (l. 87), and 12 of 97 challenge teams beat it (l. 60). The headline "tie" holds in only 7 of 20 XGBoost seeds (`\RoundSensTie`=7, worse in 11), and the guard creates it by construction. The paper's "improvement" is non-floor MAE in a stratum that does not trigger operator action. The floor audit is the most original part. Even so, it ends with "consistent with a hard lower bound", and the paper never acts on that finding with a censored-likelihood model on the real data. A workshop referee would probably score this as a careful negative-results or benchmark note that is too long and has an unclear message. An ASR referee would ask for comparisons with the challenge entries and with the post-challenge literature, and for an operational framing.

## The 10 weakest points

Points are ranked by how likely each one is to sink the paper. Severity scale: **Critical** means likely rejection on its own, **High** means a referee will insist on it, and **Medium** means it weakens the paper but is survivable.

---

### 1. No learned baseline that beats persistence on the challenge metric; the challenge entries are not compared

- **Severity:** Critical (both venues)
- **Location:** §1 l. 60 (0.694 baseline, 0.556 winner, 12 of 97 teams); §Measured remedy behavior l. 173 ("equals the published last-known-risk baseline and is worse than the winning entry"); Table 1 (l. 151–167); abstract l. 56.
- **Problem:** Every model in Table 1 is either persistence, a persistence copy above −6 (guarded), or has zero local high-risk recall (direct, residual, mixture, old hurdle). The paper states the primary metric is challenge loss (l. 87). On that metric the best result is a tie with the trivial baseline, which at least 12 published entries beat. An ML referee will read this as "the proposed pipeline is below the published state of the art and no SOTA method was run." The text says "we use established methods and report what they do and do not achieve on this benchmark" (l. 56). That framing does not excuse leaving out the methods that are known to do better.
- **Approaches to compare against:**
  - Uriot et al. 2022 (`\cite{uriot}`, already cited). It describes the challenge and the top-ranked teams' approaches. Quote those approaches in a related-work table, together with their scores on the same official test set. **VERIFY** the team names and the exact method descriptions against the paper's results section before naming them. I recall a winning team called "sesc" and other top teams such as "dietmarw" and "Magpies", but I am not confident enough to cite these names unverified.
  - G. Acciarini et al., "Spacecraft collision risk assessment with probabilistic programming", NeurIPS 2020 ML4PS workshop, arXiv:2012.10260. It introduces the Kessler library and uses the Kelvins data. I am fairly confident of this one; **VERIFY** the arXiv ID.
  - F. Pinto et al., "Towards automated satellite conjunction management with Bayesian deep learning", NeurIPS 2020 workshop (AI for Earth Sciences), arXiv:2012.12450. It uses LSTM / Bayesian deep learning on CDM sequences from the Kelvins data. I am fairly confident of this one; **VERIFY** the venue and arXiv ID.
- **Fix:**
  1. Add a "challenge context" table that lists the persistence baseline, the winning score, and the published post-challenge results on the same official set (read off the papers; no rerun needed).
  2. Implement at least one baseline that targets the challenge metric directly. Examples: a calibrated classifier for "final ≥ −6", followed by persistence or regression only on the predicted-high events; or a validation-tuned constant offset or threshold on persistence. Both are cheap, and the guard grid already approximates the second.
  3. Optionally add a sequence model (LSTM over the CDM time series) as a representative of the post-challenge deep-learning line.
  4. If none of these beats 0.694 under this cohort definition, that is itself a reportable finding about the cohort. The paper must then explain why the 12 challenge entries could beat it, for example different cohort filtering or tuning on the leaderboard.
- **Fixability:** Fixable with existing data and modest compute (CPU-scale XGBoost and a small LSTM). The literature table needs no compute.

---

### 2. The headline "tie with persistence" is created by the guard and survives a minority of refits

- **Severity:** Critical (overclaim in the abstract)
- **Location:** Abstract l. 56 ("ties persistence at challenge loss 0.694"); l. 147–149; l. 171; l. 233 ("ties challenge loss through retained threshold calls and scoring clipping"); Fit sensitivity l. 245; supplement l. 188; `round2_results.tex` (`\RoundSensTie`=7, `\RoundSensWorse`=11, `\RoundSensBetter`=2 of 20).
- **Problem:** The guard copies persistence whenever r ≥ −6. Challenge scoring clips forecasts below −6 to −6.001. So any guarded policy that adds no new high call has the same challenge loss as persistence by construction. The paper admits this (l. 149: "It did not find a better decision rule"). The abstract still presents the tie as an outcome, and so do the README's "What improved" paragraph and l. 173. Across 20 seeds the guarded policy is *worse* than persistence in 11 and ties in only 7. On the blocked event-ID refit it is worse: 39 of 66 high-risk events against 47, and loss 1.135 against 0.804. On Linux, no ESA archive is better than persistence. The seed-42 tie is therefore the most favourable reading of an unstable procedure, not its typical behaviour.
- **Fix:** Rewrite the abstract and §5 so that the primary statement is the *distribution* over seeds and blocks: "the guarded policy matches persistence's challenge loss in 7 of 20 seeds and is worse in 11; on blocked refits it loses recall". Describe the tie as a mechanical consequence of the guard, not as a result. Move the seed-42 numbers to an "illustrative fit" role.
- **Fixability:** Fixable with existing results; text only.

---

### 3. The claimed improvement is in an operationally irrelevant stratum, measured by a metric the paper itself says misleads

- **Severity:** High (decisive for ASR)
- **Location:** Abstract l. 56 ("lowers non-floor MAE from 4.287 to 3.192"); l. 169, l. 173; l. 175 ("total MAE misleads here"); §3.1 l. 87 (challenge loss is primary); README "What improved".
- **Problem:** "Non-floor MAE" covers events with final reports in (−30, −6). Those events are below the challenge's high-risk threshold and far below the manoeuvre thresholds operators typically use. A typical example is a Pc of 1e-4 (log −4), and I mean that only as an indicative value; **VERIFY** ESA SDO practice before quoting a number. Improving the forecast of a 1e-12 versus 1e-15 report has no stated decision value. The paper also changes primary metric between sections. It declares challenge loss primary (l. 87), uses non-floor MAE as the tie-breaker that actually decides selection (l. 149), and uses pooled MAE for the selector (l. 126, 204) and the prevalence audit (l. 107–112). Meanwhile it states that total MAE misleads (l. 175) and that the MAE ordering flips with atom mass (l. 201).
- **Fix:** Declare one primary decision metric, either challenge loss or recall at fixed false-alarm rate on y ≥ −6, and one primary accuracy metric, and keep both throughout. Justify non-floor MAE operationally or demote it to secondary. A good option is a figure of error by final-risk band with operationally meaningful thresholds marked, for example −6, −5 and −4, so that a reader can see where the gain sits. For ASR, add a paragraph on what forecasting the *last reported* Pc buys an operator at 48 h before TCA.
- **Fixability:** Fixable with existing predictions (re-stratify and replot).

---

### 4. The floor audit's conclusion is weak, partly circular, and never acted on

- **Severity:** High
- **Location:** Abstract l. 56; §3.5 l. 115–121; §4 l. 129–144, in particular l. 119 ("agreement shows internal consistency, not independent validation"), l. 121 (tolerance and bands chosen after inspection), l. 138 (63.8% within 0.1 in the atom band, one-sided errors), l. 144 (selective sentinel cannot be excluded); §6 l. 224 (Tobit tested only in simulation).
- **Problem:** This is the most novel section. Its own caveats leave it close to uninformative:
  - The implied risk uses fields probably computed in the same pipeline as the report.
  - Reconstruction is worst exactly in the band that holds every atom.
  - The tolerance was tuned post hoc.
  - The chief alternative, a sentinel applied only to already-negligible risks, "would produce the same table".
  - The audit also ignores what the challenge organisers say about −30. The paper notes a caption saying "−30 or lower" (l. 71). A referee will ask whether the organisers or the ESA tool (**VERIFY**: the CORAM / CAESAR-type tooling used by ESA SDO) document a Pc floor. A one-line answer from the dataset authors would supersede §4.
  - Most importantly, if the conclusion is "hard lower bound, i.e. left-censoring", the natural remedy is a censored-likelihood model *on the real data*. Gaussian Tobit is fitted only in simulation (l. 224).
- **Fix:**
  1. Fit a censored-likelihood model on the ESA data: a Tobit head on the existing features, or a gradient-boosted censored objective. For example, XGBoost's `survival:aft` accepts interval-censored labels; it needs a monotone transform because AFT expects positive times. **VERIFY** the implementation details before relying on it. Compare this model with the two-part and guarded models on challenge loss and calibration. That turns the audit from description into a modelling consequence.
  2. Ask the dataset maintainers (ESA ACT / SDO) whether −30 is a numerical floor. Cite the answer as a personal communication, or state that no answer was received.
  3. Shorten §4 to the clean result, the step at −30 in Fig. 1a, plus one paragraph of caveats. Move the band and scenario arithmetic to the supplement.
- **Fixability:** Item 1 is fixable with existing data and compute. Item 2 needs new evidence (external correspondence). Item 3 is text only.

---

### 5. Uncertainty quantification understates the dominant source of variance

- **Severity:** High
- **Location:** §3.1 l. 93 (paired bootstrap conditional on the fit); l. 112, l. 126 (intervals "conditional on the fits"); l. 169–173 (seed-42 intervals quoted as the result); Linux refit l. 243; Fit sensitivity l. 245; supplement l. 161–190.
- **Problem:** Every interval in the paper resamples events with the fitted models held fixed. The paper's own sensitivity analyses show that *refitting* is what moves the conclusions. Changing the XGBoost seed, the thread count or the platform changes the selected policy (4 of 20 seeds; 42 of 66 Linux archives). It also flips the challenge-loss comparison and, in Linux redraw 44, moves non-floor MAE from 3.661 to 10.665 (README). A bootstrap interval of [−1.550, −0.640] on one fit is therefore not a confidence statement about the method. Smaller problems in the same area:
  - Percentile intervals on a ratio metric (MSE/F2) silently drop draws with undefined loss (l. 93, 169).
  - Events that share an object pair cannot be grouped, so the intervals are likely anti-conservative. The paper says so, but it does not bound the effect.
  - The five "redraws" overlap (l. 171) and cannot be pooled.
- **Fix:** Make the unit of replication the *refit*. Report mean and spread, or a nested interval combining fit and event uncertainty, over the 20 seeds × the 5 blocked rotations, which the pipeline already supports. Report the share of refits in which each claim holds. Optionally add a sensitivity analysis that clusters events by a proxy for object identity, for example identical object-type plus orbit features, to gauge dependence. This is **VERIFY**-level speculative: the release may not support any usable proxy.
- **Fixability:** Fixable with existing data and compute (CPU XGBoost refits are already scripted in `scripts/fit_sensitivity.py`).

---

### 6. Tail calibration rests on 9 to 15 high-risk events; the conformal design wastes data

- **Severity:** High
- **Location:** §3.3 l. 96–102 ("Only nine local test events and eleven calibration events are high risk"); §5.1 l. 185–189 (88.9% = 8/9; seed 46 gives 50%; review rates of 89–94%); supplement l. 28.
- **Problem:** The category radius for the high-risk class is always the largest calibration error (l. 189), so tail coverage is set by a single event. The local "11.1% → 88.9%" headline is 1/9 → 8/9. The official coverage of 93.3% [88.1, 96.8] is better powered, but it transfers to an enriched population. A one-shot split with 1,244 calibration events, of which only about 11 are high risk, is the least data-efficient conformal design available.
- **Fix:**
  - Use cross-conformal / CV+ or jackknife+ (Barber, Candès, Ramdas & Tibshirani, "Predictive inference with the jackknife+", *Annals of Statistics* 2021; confident) over the existing 20-block design. This raises the high-risk calibration count roughly to all 66 events.
  - Report Clopper–Pearson intervals *in the abstract-level claims*, not only in tables.
  - State the minimum calibration count needed for a finite radius at 90%: n ≥ 9 for α = 0.1. That makes the fragility explicit.
  - Pair coverage with review rate in one figure.
- **Fixability:** Fixable with existing data and compute.

---

### 7. The contribution is unclear and over-long for either venue

- **Severity:** High for the workshop, Medium for ASR
- **Location:** Abstract l. 56, about 380 words with 30 or more numbers; §1 l. 62–66 (seven numbered additions, each disclaimed); page count (11-page main, 8-page supplement); Limitations l. 233–251, which hold provenance material (run IDs, commit hashes, platform comparisons, AI-use history).
- **Problem:** The paper's self-description is "a reproducible extension of one benchmark, including its negative results" (l. 56), with "no estimator, metric, or theorem" (l. 62) and "no priority" (l. 64). A referee has to dig out what the reader should *learn*. The seven contributions have no hierarchy. Items 4 to 6 are exploratory audits on frozen predictions, and the paper says they "add no independent evidence" (l. 237). ML4PS papers are short. I believe the limit is 4 pages plus references; **VERIFY** the current call. ASR expects a conventional journal structure: introduction with operational motivation, related work, method, results, discussion, conclusions. Neither format matches the current layout, which reads like an audit log. Commit hashes, CI run IDs, and the "Windows versus Linux" narrative belong in an artifact appendix.
- **Fix:** Pick one message. Suggested message: *"On the ESA CAC archive, the −30 mass is consistent with a hard lower bound. MAE-based gains are artifacts of the atom prevalence, and no tested remedy beats persistence on the challenge metric across refits."* Support it with three contributions: the floor audit, the atom-prevalence crossover, and the refit-robust negative result. Make the abstract at most 200 words with at most 6 numbers. Move the workload audit, the selector, the simulation, and all provenance to the supplement. For ML4PS, cut to 4 pages.
- **Fixability:** Fixable; text and restructuring only.

---

### 8. Missing related work beyond the challenge itself

- **Severity:** High for ASR, Medium for the workshop
- **Location:** §2 l. 69–71 (12 references in total, l. 253–266); `paper/references.bib` is **not used** by `main.tex`, which has an inline `thebibliography`. The bib file holds entries that the text never cites: `duncan2014`, `hejduk2016`, `stauch2026`, `ccsdsCdm`, `esaSerr2024`, `boley2021`.
- **Problem:** The background cites statistics classics (Currie, Tobin, Cragg, Lambert) but almost nothing from conjunction assessment or from ML on CDMs. Referees will expect:
  - **ML on the Kelvins / CDM data:** Acciarini et al. 2020 and Pinto et al. 2020 (see point 1; **VERIFY** IDs); Stauch et al. 2026, *J. Astronaut. Sci.* (in the bib; **VERIFY**, because I cannot confirm this entry exists); and any later ML-on-CDM work, for example transformer or temporal-fusion models applied to conjunction sequences. **VERIFY**: I recall work by F. Caldas and C. Soares in this area but cannot cite it reliably.
  - **Operational conjunction assessment and Pc behaviour:** Alfano 2005 (cited; note that the bib says `alfano2003`, AAS 03-548, while the text cites the 2005 *J. Astronaut. Sci.* paper; **VERIFY** which one the derivation relies on and make them consistent); Hejduk & Johnson 2016 on dilution-region events (in the bib; **VERIFY**). Pc dilution is directly relevant to why maximum Pc and covariance scaling matter for §3.5. Duncan, Wysack & Frisbee 2014 on Pc forecasting (in the bib; **VERIFY**) is the closest operational analogue of "forecasting the later Pc". The CCSDS CDM standard 508.0-B-1 (in the bib) defines the message the features come from.
  - **Conformal methods:** "category-conditional on the candidate outcome" is label-conditional (class-conditional) conformal prediction. Cite Vovk, "Conditional validity of inductive conformal predictors", ACML 2012 (PMLR 25), and Vovk, Gammerman & Shafer, *Algorithmic Learning in a Random World* (Springer, 2005); both confident. Currently `\cite{mondrian}` points to Boström et al. 2021, which is about Mondrian conformal *predictive distributions* and is not the origin of Mondrian CP. Under shift: Tibshirani, Barber, Candès & Ramdas, "Conformal prediction under covariate shift", NeurIPS 2019 (confident), which is relevant to the official-transfer coverage claims.
  - **Review and abstention:** the workload audit and review-rate cost are learning-to-defer / selective prediction. Candidates: Madras, Pitassi & Zemel, "Predict responsibly", NeurIPS 2018, and Mozannar & Sontag, "Consistent estimators for learning to defer to an expert", ICML 2020; I am fairly confident of both, **VERIFY** titles.
  - **Imbalanced or extreme-target regression:** Torgo & Ribeiro 2009 is cited. Yang et al., "Delving into deep imbalanced regression", ICML 2021 (confident) is the standard modern reference for rare-target regression.
- **Fix:** Add a related-work section of about 0.5 pages for ML4PS or 1 to 1.5 pages for ASR, in three paragraphs: ML on CDMs, operational Pc behaviour, and conformal / deferral. Switch to BibTeX so `references.bib` is the single source, and delete uncited entries or cite them.
- **Fixability:** Fixable; literature work only. Every **VERIFY** item must be checked before submission.

---

### 9. The selector test cannot affect the metric that matters, and the negative result is underpowered by design

- **Severity:** Medium-High
- **Location:** §3.7 l. 124–126 ("High calls, challenge loss, recall, and unreviewed cost then equal the guarded policy's by construction"); §5.3 l. 204–221; abstract l. 56.
- **Problem:** Because every selector keeps the guarded forecast wherever any component reaches −6, the selector can change only MAE on low-risk events. At 77% atom mass, MAE is dominated by atom events that direct regression already handles. Under the paper's own prevalence analysis, "always direct" is hard to beat on MAE (l. 206), so the null result is predictable. The three baselines collapse into one (l. 206), which leaves a single contrast whose interval, [−0.029, 0.016], is narrow but uninformative about anything operational. The test also has no stated effect size of interest, so "no demonstrated gain" cannot be read as evidence of no gain.
- **Fix:** Either drop the selector to the supplement as a short negative note, or re-pose it on the decision metric. A selector that may *change* high calls, scored by challenge loss and recall under the blocked design, tests something the guard does not fix. State a smallest effect of interest and report an equivalence-style conclusion, for example "MAE gain < 0.03 with 95% confidence".
- **Fixability:** Fixable with existing data and compute.

---

### 10. Post-hoc analysis without multiplicity control, and only one archive

- **Severity:** Medium-High (Medium on its own, but it compounds points 2 to 9)
- **Location:** l. 74 ("retrospective revision on previously inspected outcomes"); l. 105, 121, 126 (audits specified after labels were examined; tolerance and bands chosen after inspection; selector rules "added to the plan later"); l. 237 (tail probabilities unadjusted); supplement l. 186 (seeds 1042–1044 "reviewer-probed"); §6 l. 224–230 (simulation built so that persistence fails "by construction" under clipping; five seeds per cell).
- **Problem:** The paper has gone through several revision rounds on the same labels: the original split, five redraws, the official set, blocked rotations, flux blocks, 20 seeds, and two platforms. Each round adds analyses chosen with knowledge of earlier outcomes. The paper discloses this honestly, but disclosure does not restore inferential validity. The random-review baseline, with an exact p of about 1.7e-11, is a straw man that any persistence ranking beats. The simulation is not calibrated to the ESA marginal distributions. Its "structural-atom" and "missing-update" arms are identical by construction (l. 230), so they add no evidence. "One empirical archive plus simulation" (l. 66) remains the core limitation for any general claim.
- **Fix:**
  - With existing data: count and list every analysis and contrast run across rounds, in a table in the supplement. Apply a Holm or BH adjustment to the secondary contrasts. Replace the random-review baseline with a persistence-rank baseline as the comparator. Either calibrate the simulation's atom mass, tail share and noise to the ESA archive, or cut it to one paragraph.
  - With new evidence: a second, untouched evaluation set is the only real cure. Options are a later ESA CDM release, if one exists (**VERIFY**), or operator-held CDMs under agreement.
- **Fixability:** The adjustments and the analysis count are fixable with existing data. A genuinely confirmatory test needs new evidence (a fresh archive).

---

## Pre-submission blockers (not ranked; quick fixes)

1. **Authorship statements say approval is pending.** l. 249 ("Detailed contribution roles and independent verification of this revision remain unconfirmed"), l. 251 ("Author approval, verification, and any earlier AI-use history remain pending"), and supplement l. 208. No venue will accept a manuscript whose sole author has not approved it. The author must resolve these statements before any submission.
2. **Anonymity.** The main text names the author, the school affiliation, the GitHub URL with the username, commit hashes, a prior-venue tag (`fmts-2026-submitted`), and review-response documents. If the target track is double-blind (**VERIFY** the ML4PS and ASR policies; ASR is typically single-blind), all of these must be anonymised.
3. **Prior-venue leakage.** The supplement (l. 15–17) and the README describe the paper as a revision responding to FMTS reviewers. A new venue expects a standalone paper. Remove "revision", "review responses", and "Revision draft" (l. 52).
4. **Length.** The main PDF is 11 pages. A 4-page workshop format (**VERIFY**) needs roughly a 60% cut; see point 7.
5. **Reference hygiene.** Make `main.tex` use `references.bib`. Reconcile the Alfano year and venue (bib 2003 AAS 03-548 against text 2005 *J. Astronaut. Sci.* 53:193–205). Check every **VERIFY** entry against the primary source.
6. **Self-contradiction on reproducibility.** The abstract calls the work "reproducible" (l. 56), while 0 of 66 archives reproduced on Linux (l. 243). Use "replayable from saved predictions and deterministic on one machine" instead.

## What a referee would likely praise

These are worth keeping in the revision:
- Failures are kept and reported. The paired, stratified reporting is careful.
- Fig. 1a, the step in the share of messages at −30 around implied risk −30, is a clean, novel, data-level observation about a widely used benchmark.
- The atom-prevalence crossover (direct beats guarded above about 68% atom mass) explains *why* MAE rankings on this benchmark are unstable. That is useful to anyone reporting MAE on the Kelvins data.
- Per-event predictions, hashes and offline replay are unusually complete for this literature.

## Fixability summary

| # | Point | Severity | Existing data and compute? |
|---|---|---|---|
| 1 | No baseline that beats persistence; challenge entries not compared | Critical | Yes (new baselines plus a literature table) |
| 2 | Tie created by the guard; holds in 7 of 20 seeds | Critical | Yes (text) |
| 3 | Gain sits in an operationally irrelevant stratum; primary metric inconsistent | High | Yes (re-stratify) |
| 4 | Floor audit circular and never acted on | High | Mostly (Tobit or censored fit); the producer's confirmation needs new evidence |
| 5 | Intervals ignore refit variance | High | Yes (seeds × rotations) |
| 6 | Tail calibration on 9 to 15 events | High | Yes (CV+ / jackknife+) |
| 7 | Unclear contribution; too long | High / Medium | Yes (text) |
| 8 | Missing related work; bib unused | High / Medium | Yes (literature; VERIFY items) |
| 9 | Selector cannot change the decision metric | Medium-High | Yes |
| 10 | Post-hoc analysis, no multiplicity control, one archive | Medium-High | Partly; a confirmatory test needs a new archive |
