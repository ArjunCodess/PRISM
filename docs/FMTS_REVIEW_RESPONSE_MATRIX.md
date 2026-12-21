# FMTS review response matrix

This matrix covers every chair and reviewer concern in the user's rejection summary. Individual review text and reviewer IDs were not supplied; we do not invent quotations or assign concerns to a named reviewer. The original submission remains at `091d7c49fa74d28405c4cb1c9cfff4b9ab793712`, annotated tag `fmts-2026-submitted`.

| Concern | Revision action | Evidence | Remaining boundary |
|---|---|---|---|
| Empirical diagnosis was careful and internally consistent | Preserve the submitted package and frozen model bundle. Rebuild the same event cohort from raw inputs for remedy comparisons. | Tag, split assertions, input hashes, per-event prediction artifacts. | New revision has already seen historical test results; it is not a fresh confirmatory test. |
| Reporting floors and censoring are known | Attribute established detection, censoring, hurdle, zero-inflation, tail-evaluation, decision-focused and conformal methods in the paper. | Paper section 2; DOI and publisher verification artifacts. | No claim of a new estimator or general evaluation framework. |
| One dataset is insufficient for an ML contribution | Choose aerospace positioning and add controlled known-mechanism experiments. | 60 fixed-seed simulation runs with ordered event splits. | No second empirical domain; cross-domain generality is not established. |
| No effective remedy | Compare calibrated mixture means, a decision-selected guarded hurdle, and outcome-category conformal sets against persistence, direct, residual, and the prior hurdle. | `experiments/fmts_review.json`, `fmts_review.py`, machine-readable results and paper sections 4 and 5. | The guarded hurdle lowers non-floor MAE but never improves ESA loss, and it loses slightly in redraws 44 and 45. With category sets it costs more than persistence under the same review rule. The manuscript reports both. |
| Overstated temporal foundation-model connection | Remove active manuscript foundation-model motivation and all scaling claims. | Claim audit and revised paper. | No pretrained TSFM evidence and no foundation-model conclusion. |
| −30 lacks operational meaning | Inspect official documentation, complete release, raw values, metadata and absence of processing code. | Paper section 2; `archive_audit.json`. | Generation rule is unresolved. Model the observed atom, not proven latent censoring. |
| Need credible standard comparators | Attribute mixture, hurdle, decision selection and Mondrian calibration; test Gaussian Tobit only under known clipping. Compare with the challenge's published last-known-risk baseline (0.694) and winning entry (0.556). | Paper sections 1, 2, 4 and 5; known-clipping simulation results. | ESA Tobit omitted because censoring semantics are unverified. |
| Metrics should reflect the decision problem | Lead with exact ESA loss; report strata, recall, precision, Brier score, explicit cost proxy, coverage and review rate. | Per-model evaluation JSON, manuscript Table 1 and supplementary Tables S1–S2. | Cost proxy is analyst-defined and does not model manoeuvre decisions or reviewer errors. |
| Uncertainty and grouping | Add paired event bootstrap intervals, exact binomial coverage intervals, strict split checks, five event redraws, and time-ordered simulation groups. | Tests, split manifests, supplementary Tables S3–S5. | ESA calendar and repeated object-pair validation remain impossible with released identifiers. |
| Main figure hides composition and tail | Generate an additive floor/non-floor total-error decomposition with a separate high-risk MSE panel. | `docs/figures/fmts-remedy-decomposition.png`, table manifest. | The figure uses nine local high-risk events. Official values are in supplementary Table S1. |
| Scaling cannot solve the issue is unsupported | Remove the assertion instead of drawing a scaling conclusion from a fixed tree model. | Claim audit below; paper section 1. | No scaling study is claimed. |
| Abstract must state prior background, specific issue, remedy, measured outcome | Rewrite from generated remedy and uncertainty artifacts. | Revised `paper/main.tex`. | The abstract states that no redraw improves challenge loss and that guarded sets cost more than persistence sets. |
| Declarations and reproducibility | Add limitations, CC BY data availability, ethics, confirmed author/funding/conflicts, explicit AI assistance, seeds and command ledger. | Paper declarations, source hashes, validation document. | Author verification and prior AI-use history cannot be asserted by the assistant. |

The workload and prevalence audits were added after the reviews on the project's own initiative. They answer no specific reviewer request.

These actions strengthen the benchmark and calibration evidence. They do not make the paper a cross-domain ML method paper or establish a manoeuvre-ready forecasting system.

## Old claim versus revised claim

| Submitted or legacy claim | Revised claim | Reason and artifact |
|---|---|---|
| −30 is a database reporting floor rather than a precise probability. | −30 is a recorded lower-bound atom in both released raw and competition data; its generation rule remains unresolved. | Documentation and released code do not establish censoring semantics. `archive_audit.json`. |
| Models learn which records will be censored. | Models predict membership in the observed atom; latent censoring is an unverified explanation. | A structural atom, clipping and a missing-update convention can have different semantics. |
| The diagnostic has direct implications for temporal foundation models. | The revision concerns event-level conjunction reports and known modeling/calibration remedies. | No compatible pretrained TSFM is evaluated. |
| Scaling the temporal model does not resolve the mismatch. | Removed. No scaling experiment supports the assertion. | A fixed conventional tree model cannot establish a scaling law or impossibility. |
| The main contribution is decomposing aggregate error and recommending better evaluation. | These are established practices. The benchmark extension implements and compares concrete known remedies with calibrated prediction sets. | Paper section 2 credits statistical and decision-focused prior work. |
| The hurdle is a validation-selected improvement. | The prior hurdle improves MAE but has zero local high-risk recall. The guarded policy retains every persistence high-risk call. ESA loss was its first selection criterion, but it ties persistence on that criterion in every redraw, so non-floor MAE decided. | `selection` in `esa_seed42.json` to `esa_seed46.json`; supplementary Table S3. The refitted prior architecture is distinct from the preserved frozen model. |
| Off the floor the learned model never beats persistence. | True for the submitted unguarded horizon experiment, not a general model claim. The new guarded policy improves non-floor MAE locally and on official transfer. | Local difference −0.764, 95% CI [−1.397,−0.193]; official −1.095 [−1.550,−0.640]. `paired_strata.json`. |
| Matching persistence on ESA loss demonstrates preserved tail forecast quality. | It demonstrates identical clipped challenge score and class calls on this evaluation. Raw tail error can differ and does not improve conclusively. | Local raw high-risk MAE difference +0.933 [0,2.195], official +0.267 [−0.295,0.781]. |
| A 90% conformal interval provides useful uncertainty. | Marginal coverage can mask tail undercoverage. Category inversion improves direct-model tail coverage, but it lowers the guarded policy's, some policies require universal review, and official misses remain. | Official high-risk coverage: direct 24.0% to 93.3%, guarded 98.0% to 92.0%. The guarded policy accepts nine falsely reassuring forecasts. Supplementary Tables S2 and S4. |
| Zero high-risk accepted misses would establish safety. | It would be a finite-sample diagnostic only. Nine local positives cannot establish deployment safety. | Exact binomial intervals are wide; official evaluation still has misses. |
| Additional grouped redraws establish generality. | They are overlapping split sensitivities, not independent replications, chronology, or cross-domain validation. | Five event manifests, no released timestamps or object-pair IDs. |
| A second dataset validates transfer across domains. | No such claim is made. Sixty simulated runs test mechanisms and ordered validation. | The bounded public-data audit did not establish a second empirical forecasting dataset. |
| All infinite ESA scores are large finite numbers. | Infinite and undefined cases remain explicit. | New exact evaluator uses null with a reason; no F2 epsilon. Legacy artifacts retain their original convention. |
| Data are under unspecified ESA terms. | The evaluated Zenodo release specifies CC BY 4.0; code and generated simulations are MIT. | Retrieved `zenodo_metadata.json`. |
| The author verified all revision analyses and used AI only for editing. | Codex performed research, code implementation, execution, figures, tables, and writing. Claude Code assisted with the audits and the consistency pass. Author verification and earlier AI-use history remain pending. | Current session actions; do not invent human verification. |

## Claims and evidence in the current manuscript

Evidence types: **test** is a held-out or transfer score on previously inspected outcomes, **exploratory** was designed after the official labels were seen, and **simulated** holds only under stated assumptions.

| Claim | Type | Evidence | Condition or counter-evidence |
|---|---|---|---|
| The −30 value was in the release before PRISM processed it | Archive audit | `archive_audit.json`: 57,439 matched rows unchanged, none lower | Its generation rule is unresolved. The challenge paper's "−30 or lower" caption does not settle it. |
| Guarded non-floor MAE is lower than persistence | Test | Local −0.764 [−1.397,−0.193], official −1.095 [−1.550,−0.640]; `paired_strata.json` | The redraw-44 interval [−1.140,0.028] includes zero. |
| Guarded ESA loss ties persistence | Test | 0.167 local, 0.694 official | It is worse in redraws 44 and 45 and better in none. |
| High-risk forecasts improve | Not established | Official raw difference +0.267 [−0.295,0.781] | The local difference is +0.933 [0,2.195]. |
| Category sets repair direct regression's tail coverage | Test | Official 140/150, 93.3% [88.1%,96.8%] | Redraw coverage is 50–100% on 10 to 14 test events, or 88.9% on nine. The radius is always the largest of 9–15 calibration errors. |
| Category sets make the guarded policy more useful | Not supported | Proxy cost 0.158, against 0.150 for persistence and 0.134 for direct | Costs assume perfect review. |
| Ranked review finds more misses than random review | Exploratory | 18–21 of 35 against 3.80 expected; `experiments/review_budget.json` | Unadjusted, and only against random allocation. |
| Combining ranks beats a single rank | Not supported | 20 against 21 for persistence at 10%, 28 against 27 for direct at 20% | No ranking-to-ranking test was run (TODO). |
| Direct MAE is lower above 68.0% atom mass | Exploratory | [64.6%,70.8%]; `experiments/atom_shift.json` | Holds conditional errors fixed. Local crossovers are 57.1–61.5%. |
| Tobit has the lowest error under stationary clipping | Simulated | MAE 0.338 at mass 0.8 and 1.309 at mass 0.2; `simulation_aggregate.json` | Known clipping only. No high-risk cases. |
| The guarded policy generalizes across mechanisms | Not supported | MAE 4.825 against 1.375 for direct under stationary clipping at mass 0.2 | Persistence has lower cost under structural-atom drift. |
| Saved results reproduce | Verified on one machine | 66 of 66 archives byte-identical | No second platform and no independent replication (TODO). |
