# Literature check, round 3

Date of check: 2026-12-22. Repo HEAD at start: 153ea99. Scope: the citations that `docs/NOVELTY.md` (TODO-VERIFY list) and `docs/RED_TEAM_R3.md` (point 8) left uncited, plus related work I judged needed.

Companion file: `paper/refs_r3.bib` (18 entries, ready to paste; it parses cleanly under BibTeX and none of its keys collide with `paper/references.bib`). No `.tex` file and neither of the two docs above was edited.

How verification was done: arXiv API (title, authors, journal reference, date), Crossref (DOI, journal, volume, pages, date), PMLR and NeurIPS proceedings pages (pages), NASA NTRS (authors), ESA Space Debris Conference proceedings PDFs, and the Kelvins website. Full texts were opened for the challenge paper, Abay et al., Merz et al., Vovk 2012 and the jackknife+ paper. Search-engine snippets were used only to find the primary source, never as the source itself. Where a fact rests on a snippet only, that is said below.

## 1. Status per item

| # | Item (as listed in the docs) | Status | What was found |
|---|---|---|---|
| 1 | Acciarini et al. 2020, arXiv:2012.10260 | VERIFIED | Title and arXiv ID correct. 10 authors (Acciarini, Pinto, Metz, Boufelja, Kaczmarek, Merz, Martinez-Heras, Letizia, Bridges, Baydin). Venue per the arXiv journal reference: Third Workshop on Machine Learning and the Physical Sciences, NeurIPS 2020. Workshop paper. Key `acciarini2020`. |
| 2 | Pinto et al. 2020, arXiv:2012.12450 | VERIFIED | Title and ID correct. Same 10 authors with Pinto first. Venue: AI for Earth Sciences Workshop at NeurIPS 2020. Key `pinto2020`. |
| 3 | Challenge top-team results and names | VERIFIED (scores) | Two sources agree on the ranking and the baseline. Details in section 2. Team names are Kelvins handles; the real names of team members were not found and are not needed. |
| 4 | Vovk 2012, ACML (PMLR 25) | VERIFIED | PMLR 25:475-490, editors Hoi and Buntine. The arXiv full text (1209.2673) treats label-conditional validity explicitly. The paper does not use the word "Mondrian". A journal version exists (Machine Learning 92(2-3):349-376, 2013, DOI 10.1007/s10994-013-5355-6, Crossref). Keys `vovk2012`, `vovk2013`. |
| 5 | Vovk, Gammerman, Shafer 2005 book | VERIFIED (metadata) | Springer 2005, DOI 10.1007/b106715, ISBN 978-0-387-00152-4. Three authors confirmed through Open Library and the Springer page. Not checked: whether the book is where the term "Mondrian" originates (not verified from the book in this session). Key `vovk2005`. |
| 6 | Tibshirani et al. 2019 | VERIFIED | NeurIPS 32, pp. 2530-2540 (NeurIPS metadata), arXiv:1904.06019. Key `tibshirani2019`. |
| 7 | Barber et al., jackknife+ | VERIFIED | Annals of Statistics 49(1):486-507, 2021, DOI 10.1214/20-AOS1965 (Crossref), arXiv:1905.02928. **Key collision:** `references.bib` already has `barber2021` for a different Barber et al. paper ("The limits of distribution-free conditional predictive inference"). The new entry is `barber2021jackknife`. |
| 8 | Madras et al. | VERIFIED | The title is longer than the docs say: "Predict Responsibly: Improving Fairness and Accuracy by Learning to Defer". NeurIPS 31, pp. 6147-6157, arXiv:1711.06664. Key `madras2018`. |
| 9 | Mozannar and Sontag | VERIFIED | ICML 2020, PMLR 119:7076-7087, arXiv:2006.01862. Key `mozannar2020`. |
| 10 | Yang et al. 2021 | VERIFIED | ICML 2021, PMLR 139:11842-11851, arXiv:2102.09554. The PMLR page spells the third author "Yingcong Chen"; arXiv has "Ying-Cong Chen". Key `yang2021`. |
| 11 | Hejduk and Johnson, AMOS 2016 | **MISMATCH** | The paper exists with the quoted title, but NASA NTRS 20160011334 lists **three** authors: Newman, Hejduk, Johnson (Newman first). Entry corrected to `newman2016`. Pages not given by NTRS. |
| 12 | Caldas and Soares, "learning from conjunction data" | UNVERIFIABLE as stated; replaced | No single paper matching the recalled description was found. Real, verified works by these authors: (a) Caldas, Soares et al., "Conjunction Data Messages behave as a Poisson Process" (arXiv:2105.08509, IJCAI 2021 AI4Spacecraft workshop; models CDM arrival, not risk); (b) Caldas and Soares, "Machine learning in orbit estimation: A survey", Acta Astronautica 220:97-107, 2024 (Crossref). Both are in the bib (`caldas2021`, `caldas2024`). The related Neuraspace paper below has Caldas but not Soares. |
| 13 | ESA operational collision-risk thresholds | PARTIAL: range VERIFIED; no single official value | See section 3. |
| 14 | Tobit / censored regression | VERIFIED | Amemiya 1984 (J. Econometrics 24(1-2):3-61, Crossref), Barnwal, Cho, Hocking 2022 (JCGS 31(4):1292-1302, Crossref, arXiv:2006.04920). Tobin 1958 is already in `references.bib` (Crossref confirms Econometrica 26(1)). Keys `amemiya1984`, `barnwal2022`. |
| 15 | Abay et al. 2021, ESA SDC8 paper 123 (found in the search) | VERIFIED | "Benchmarking Machine Learning Models for Collision Risk Prediction in Low Earth Orbit", Neuraspace, 8th European Conference on Space Debris, 2021. Four authors. Key `abay2021`. |
| 16 | Merz et al. 2021, ESA SDC8 paper 296 (found in the search) | VERIFIED | "ESA's Collision Avoidance Service: Current Status and Special Cases", 13 authors. Key `merz2021`. |
| 17 | Olson et al. 2026 (`olson2026`, already in `references.bib`) | Existence VERIFIED | Crossref: J. Astronaut. Sci. 73(2), issued 2026-02-24, DOI 10.1007/s40295-025-00549-9, nine authors, title "Contextual Predictive Model for Early Identification of High-Covariance Conjunctions". Crossref returns no page or article number, so the `pages = {19}` already in `references.bib` was **not** confirmed here. |
| 18 | Tüylek Tok et al. 2026, arXiv:2609.13191 | VERIFIED (arXiv only) | Metadata from the arXiv API (submitted 2026-08-11; comment: accepted at the 2026 AAS/AIAA Astrodynamics Specialist Conference). Preprint; contents not read. Key `tuylek2026`. Cite as a preprint or drop it. |

Seen but **not** added (only a search snippet, no primary check): Catulo, Soares, Guimarães, arXiv:2311.10633 ("Predicting the Probability of Collision of a Satellite with Space Debris: A Bayesian Machine Learning Approach"); Caldas et al. arXiv:2303.15074 (a later Poisson-process version); the NASA CARA AMOS 2025 compendium (NTRS 20250008251); Sanchez et al., arXiv:2402.00060 (title and authors confirmed by the arXiv API; its statement about the 1e-4 threshold was a snippet and was not read).

## 2. Published challenge scores, and how they compare with PRISM persistence

Metric (Kelvins scoring page and Uriot et al. eq. 1): `L = MSE_HR / F2`, with the high-risk class defined by log10 risk >= -6. I checked every Table 3 row: `MSE_HR / F2` reproduces the printed score (for example 0.407/0.733 = 0.555; 0.513/0.739 = 0.694).

Sources read:
- Uriot et al., arXiv:2008.03069v2 (preprint dated 2020-10-13), and the open-access published version, Astrodynamics 6(2):121-140, DOI 10.1007/s42064-021-0101-5. The numbers below are identical in both: 0.694, 0.556, 0.571, 0.585, 12 of 97, 38 of 97, 150 positive and 2017 negative test events.
- Kelvins website, `https://kelvins.esa.int/collision-avoidance-challenge/results/` (final ranks) and `.../leaderboard/` (public leaderboard), fetched 2026-12-22.

| Entry | Final score (paper Table 3, clipped) | MSE_HR | F2 | Kelvins final-ranks page (as submitted) |
|---|---|---|---|---|
| LRP baseline (latest-risk persistence, clipped at -6.001) | **0.694** | 0.513 | 0.739 | not listed |
| sesc (1st) | 0.556 | 0.407 | 0.733 | 0.5553 |
| dietmarw (2nd) | 0.571 | 0.437 | 0.765 | 0.5745 |
| Magpies (3rd) | 0.585 | 0.441 | 0.753 | 0.5849 |
| Vidente (4th) | 0.610 | 0.436 | 0.714 | 0.6098 |
| DeCRA | 0.615 | 0.457 | 0.743 | 0.6149 |
| Valis | 0.628 | 0.467 | 0.744 | 0.6274 |
| DunderMifflin | 0.628 | 0.451 | 0.718 | 0.6276 |
| madks | 0.634 | 0.476 | 0.750 | 14.596 (unclipped; see caveat 3) |
| vhrique | 0.649 | 0.496 | 0.764 | 0.7214 |
| Spacemeister | 0.649 | 0.479 | 0.738 | 0.6516 |
| Constant prediction r = -5 (CRP baseline) | 2.5 | not given | not given | 38 of 97 teams beat it |

Reading against PRISM:
- The paper states that the LRP baseline scores 0.694 on the complete test set and that **12 of 97 teams beat it**. The best entry (sesc, 0.556) improves on it by 0.138, which is 19.9% of 0.694 (my arithmetic). The tenth-ranked entry is 0.649. Counting the final-ranks table on the Kelvins page, 12 teams are below 0.694; the twelfth (ANTwork) is at 0.69396, so that count depends on the unrounded baseline value, and I am not claiming it independently confirms the paper.
- PRISM's persistence number (0.694 on the official split, per the repo docs) equals the published LRP value to three decimals. That is a good sign that the cohort and metric are the same. I did **not** inspect the repo code to confirm this, so it remains an inference from the equal number.
- A tie with persistence therefore places PRISM at about rank 13 of 97 on the published scale, behind the 12 entries above. It would be well behind the winner (0.556). Whether PRISM's guarded model is "worse than the winning entry" is supported by the published numbers. Whether it is *comparable* is subject to the caveats below.
- The winning team states its method: a "step-by-step approach informed by statistical analysis and taking advantage of the metric and the constitution of the test set" (Uriot et al., Sec. 5.3.1). It is a cascade of hand-set thresholds that raise borderline latest-risk values (the step labels in Table 4 read "raise to -5.95", "-5.60", "-5.00"), plus three rules that force events to low risk (chaser type, target size, miss distance) and a clip on high risks. This matches the RED_TEAM_R3 suggestion of a validation-tuned threshold or offset on persistence as a cheap baseline. The published paper supports that such a baseline was the winning idea. It does not give a number for a threshold-only variant that I could read cleanly (the PDF table text extracts with misaligned rows).

Comparability caveats (the numbers above are not a clean benchmark for PRISM):
1. **Test-set exposure.** The challenge test labels were scored on a public leaderboard during the competition. 30% of surveyed participants, including the winner, reported trial-and-error use of the leaderboard, and the paper says the winning approach used the test set's composition. The public leaderboard also reordered at the end: on the visible subset Vidente led (0.5467) over sesc (0.5555), while on the full set sesc won (0.5553 vs 0.6098). Challenge scores are therefore optimistic estimates of out-of-sample performance, and any PRISM number obtained without leaderboard feedback is not on the same footing.
2. **Team count.** The paper says "96 teams" in some places and "97 teams" in others (both the arXiv and the published version). The Kelvins final-ranks page lists 97 rows. Use 97 where the baseline comparison is made, as the paper does ("12 of 97"), or say "about 96-97".
3. **Clipping.** Table 3 scores are reported after clipping predictions below -6 to -6.001 (Table 4 caption: -6.00001 for the teams, -6.001 for the LRP). The Kelvins page shows scores as submitted. The two differ a lot for some teams (madks 14.596 on the page vs 0.634 in the paper; vhrique 0.7214 vs 0.649). Use the paper's table when comparing with a clipped PRISM score and say so.
4. **Metric sensitivity.** F2 uses a hard cut at -6, so scores on this metric are sensitive to events near the cut (the winner exploited exactly this).
5. **Test-set size and class balance.** The test set has 150 high-risk and 2017 low-risk events (Fig. 10 caption). The paper itself notes that the visible-subset score can differ from the full-set score by 3.5-10% for the LRP depending on how the subset is drawn.
6. **Other benchmarks are not comparable.** Abay et al. (SDC8) report F1, F2, precision, recall and RMSE for their own splits, not the Kelvins loss. As extracted from the PDF text (table layout is garbled, so treat as approximate), their naive baseline has F2 about 0.638, a Siamese embedding model about 0.631 and LDA about 0.640. The abstract calls Bayesian neural networks, Siamese embeddings, boosted trees and LDA "promising", while their introduction notes that in the challenge Siamese networks and gradient boosting beat the naive forecast only marginally. No number from that paper belongs next to 0.694.
7. I found no published Kelvins-loss scores for Acciarini et al. or Pinto et al.; they are not benchmark entries on this metric as far as the text I could read shows.

## 3. ESA operational thresholds

What a source states:
- Uriot et al. (Sec. 4.1, text): ESA missions in LEO adopt reaction thresholds "ranging between 10^-5 and 10^-4"; the notification threshold is "typically set one order of magnitude lower than the reaction threshold"; "for the purpose of the competition, a single notification threshold was used for all the missions and its value was set at 10^-6", chosen to get more high-risk events while staying "close to the more frequently used operational value of 10^-5". Their reference for threshold choice is their [20].
- Merz et al. 2021 (ESA Space Debris Office, SDC8): "the typical 1e-4 reaction threshold" (Fig. 8 caption) and "the typical decision threshold of 10^-4" (Sec. 4.1). The paper also says the right reaction threshold is mission-dependent and set by trading ignored against avoided risk with ESA's ARES tool.
- ESA public page "Reentry and collision avoidance": a mission-specific "tolerable probability threshold"; no numeric collision threshold. The "1-in-10 000" figure on that page is the casualty-risk limit for **uncontrolled re-entry**, not a conjunction threshold. Do not cite it for collision avoidance.

Status: a **range** (1e-5 to 1e-4, with 1e-4 typical) is verified from ESA-authored sources. A single official ESA threshold is **UNVERIFIABLE**, and the sources say there is not one (it is per mission). Suggested wording in the paper: "ESA reports reaction thresholds between 1e-5 and 1e-4 for its LEO missions [uriot2021, merz2021]". The challenge's own 1e-6 cut (log10 r >= -6) is a notification-level threshold chosen by the organisers.

## 4. Related-work paragraph draft

Uses only works marked VERIFIED above. Keys refer to `paper/refs_r3.bib` and `paper/references.bib`.

> **Related work.** ESA's Spacecraft Collision Avoidance Challenge released a curated set of conjunction data messages (CDMs) collected from 2015 to 2019 and asked participants to predict the final collision risk from CDMs issued at least two days before closest approach \cite{uriot2021,esaKelvins}. The organisers report that the latest-known-risk forecast scores 0.694 on their loss and was beaten by only 12 of 97 teams, the best entry reaching 0.556; the winning pipeline was a cascade of hand-set thresholds on the latest risk that, in the organisers' words, took advantage of the metric and the composition of the test set \cite{uriot2021}. Other work on the same data has modelled the evolution of CDM sequences with a physics-based probabilistic generative model calibrated on real CDMs \cite{acciarini2020} and with LSTM networks with Monte Carlo dropout \cite{pinto2020}. A benchmark of regression, Bayesian, Siamese and boosted-tree models against the same naive forecast reported mixed results across metrics on its own splits \cite{abay2021}. Related studies model when CDMs arrive \cite{caldas2021}, survey machine learning for orbit estimation \cite{caldas2024}, and predict which conjunctions will need extra tracking data \cite{olson2026}. We differ in treating the floor in the risk target as a measurement-process question and in reporting the effect of a guard on the persistence baseline with seed-level uncertainty. Operationally, ESA reports reaction thresholds between 1e-5 and 1e-4 for its LEO missions, with 1e-4 typical \cite{uriot2021,merz2021}, while NASA's conjunction assessment programme has studied how to fold input uncertainties into the collision probability itself \cite{newman2016}. For uncertainty quantification we use label-conditional (class-conditional) conformal prediction, whose conditional-validity properties were studied for inductive conformal predictors by Vovk \cite{vovk2012,vovk2013} within the framework of \cite{vovk2005}; weighted conformal prediction extends coverage to covariate shift \cite{tibshirani2019}, and the jackknife+ and its K-fold variant give coverage guarantees under exchangeability without a held-out calibration split \cite{barber2021jackknife}. Routing uncertain events to human review is an instance of learning to defer \cite{madras2018,mozannar2020}. Because a large share of final risks sit at a lower bound, we also relate our floor audit to censored regression (Tobit) \cite{tobin1958,amemiya1984} and to accelerated-failure-time objectives available in gradient-boosted trees \cite{barnwal2022}, and to imbalanced regression with rare targets \cite{torgo2009,yang2021}.

Review notes for whoever edits this into the paper:
- **Correction, 24 December 2026.** "Other work on the same data" is wrong for two works in the draft above. Abay et al. (SDC8 paper 123) used a JSpOC message set of 119,852 events, not the Kelvins release, and Acciarini et al. generate synthetic messages from a model calibrated on it. The papers in `paper/` say so.
- "We differ in treating the floor ... as a measurement-process question and in reporting ... with seed-level uncertainty" is the only claim here that is about PRISM, not about the literature. It paraphrases `docs/NOVELTY.md` and was not re-checked against the paper. Edit or delete it to match the final contribution list.
- "with a physics-based probabilistic generative model" and "LSTM networks with Monte Carlo dropout" come from the arXiv abstract and search-result summaries of the two NeurIPS workshop papers; the full texts were not read. The sentence on newman2016 follows the NTRS abstract only.
- The Olson et al. clause follows the article title ("Early Identification of High-Covariance Conjunctions"); the abstract was not read here. Re-read the abstract before keeping "which conjunctions will need extra tracking data".
- The `torgo2009` and `tobin1958` entries are in `references.bib` and were not re-verified in this round (Crossref did confirm Tobin 1958 exists). `hejduk2019` (dilution-region events) is deliberately not cited in the paragraph above; cite it where Pc dilution is discussed.
- "Mondrian" is not claimed for Vovk 2012; if the paper keeps the word "Mondrian", keep `bostrom2021` or add a source that uses the word, after checking the book. Label-conditional (class-conditional) is the term Vovk 2012 itself uses.
- The jackknife+ guarantee assumes exchangeability. The PRISM 20-block design is a temporal or blocked split, so whether jackknife+ or CV+ applies without modification is a modelling question, not something the citation settles.
- Barnwal et al. implement AFT losses in XGBoost. Whether a left-bounded risk label fits that interface (RED_TEAM_R3 notes AFT expects positive times and needs a monotone transform) was not tested.

## 5. Process note

The system drive had no free space when this task ran, so downloads and scratch files went to `D:\prism_lit_scratch` (outside the repo; the folder is still there because the automatic removal was refused, and it can be deleted by hand). Only `docs/LITERATURE_R3.md` and `paper/refs_r3.bib` were written inside the repo. Nothing was committed or pushed.
