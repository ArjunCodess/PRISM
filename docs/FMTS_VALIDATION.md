# Validation and reproducibility record

The FMTS review revision is on `main`. The exact FMTS submission is `091d7c49fa74d28405c4cb1c9cfff4b9ab793712`, preserved by annotated tag `fmts-2026-submitted` and the submitted package.

**Reading this record.** Sections are labelled by date and state. *Historical* sections describe a commit or runtime as it was and are not edited. The round 2 sections below were written in the working tree before commit `c0438af`, which contains those files. Where one of them says "not committed", "not run" or "TODO" about Linux, it is superseded by the Linux section after the final build verification. Pins: `experiments/requirements-fmts-review.txt` (`numpy==2.4.0`) is the historical recorded runtime. `experiments/release-requirements.txt` is active and now pins `numpy==2.4.6`, with every other pin unchanged. The exhibit model, API and website remain the frozen August 2026 bundle.

## Offline replay and exploratory analyses

Install `experiments/release-requirements.txt` in a CPython 3.14 environment, then run `python scripts/reproduce.py` from the repository root. The 21 December reference environment (historical pins) was CPython 3.14.0 on Windows, with NumPy 2.4.0, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.8.0, XGBoost 3.4.0, and Matplotlib 3.10.8. The replay first runs `python scripts/verify_release.py --strict`. It then runs `python ml/src/atom_shift.py --output <temporary-path>` and `python ml/src/review_budget.py --output <temporary-path>` against the frozen ESA prediction arrays. It compares every JSON field, including split identifiers, counts, undefined values, and bootstrap summaries. Review budget values compare exactly. Atom sensitivity floats use a relative and absolute tolerance of `1e-12` for numerical rounding. A failed verification, analysis, or comparison produces a nonzero exit status. The replay matched both reports in that environment. On 22 December 2026 it was rerun under the `numpy==2.4.6` pin and matched all three reports, including the selector (final build verification below).

| Analysis | Settings and observed result |
|---|---|
| [Fixed review budget](../experiments/review_budget.json) | Within guarded low calls (`log10(Pc) < -6`), the combined rule sums persistence and direct midranks. It breaks ties by ascending event ID and records boundary-tie sensitivity. The budgets are 1%, 5%, 10%, and 20% of all events, rounded down and capped at the candidate count. Five local redraws (42–46) and the official transfer use the same deterministic rule. At the official 10% budget, 216 reviews capture 20 of 35 guarded misses (15 remain), versus 21 with persistence, 18 with direct, and 3.80 expected under uniform allocation. The exact probability that uniform allocation captures at least 20 is approximately `1.68e-11`. |
| [Atom prevalence sensitivity](../experiments/atom_shift.json) | For each of the same six splits, the analysis varies the weight on the observed −30 atom while holding the atom and non-atom MAEs fixed for direct, guarded, persistence, and the old hurdle. The official guarded-versus-direct crossover is 68.0% atom mass, with guarded MAE lower below that point and direct MAE lower above it. The paired 95% bootstrap percentile interval is 64.6–70.8%, based on 1,000 resamples with seed 42 reset per split. The observed official atom mass is 77.2%, where guarded minus direct MAE is +0.841. The five local crossover point estimates range from 57.1% to 61.5%. The report retains undefined draws and crossover status counts. |

The official labels had already been examined, so both analyses are exploratory. Random-allocation tails are unadjusted comparisons against random selection within the same guarded low calls. They do not test one ranking against another, and the overlapping redraws cannot be pooled as independent replicates. The prevalence curves describe how changing mixture weights affects MAE with fixed conditional errors. Conditional errors could change under deployment shift. Both analyses use the last reported risk as their target, and the data do not establish collision truth, the mechanism behind the −30 atom, or calendar and object-pair generalization.

To render the manuscript macros, tables, and figure, run `python scripts/render_audits.py` from the repository root. It reads the two JSON reports plus `esa_seed42.json` to `esa_seed46.json`, `paired_strata.json` and `simulation_aggregate.json`. It writes `paper/audit_results.tex` and `docs/figures/review-sensitivity.png`. The renderer uses no sampling and runs separately from offline replay. Its `--tex` and `--figure` options direct output elsewhere.

## Documentation and manuscript consistency pass, 21 December 2026

These are the current figures. This pass started from commit `0f09786`, changed no model, prediction, report or analysis setting, and ran no refit. It checked every active document and manuscript claim against the saved outputs and the code that made them. The manuscript now has seven pages and the supplement four.

Commands ran in the working tree with the `.venv` interpreter, CPython 3.14.0 on Windows.

| Command | Exit status and result |
|---|---|
| `python scripts/render_audits.py` | 0. A second render to a temporary path matched the shipped TeX and PNG byte for byte. The PNG is unchanged from `0f09786`. |
| `./scripts/compile-paper.ps1` | 0. No overfull boxes or undefined references. The final pages were rendered and inspected. |
| `python scripts/verify_release.py --write-manifest --strict` | 0. 235 hashes matched. The regenerated `release_manifest.json` was unchanged, because no evidence file changed. |
| `python scripts/reproduce.py` | 0. Both analyses matched (seed 42 for the prevalence bootstrap, no random draws for the workload audit). |
| `python -m pytest -p no:cacheprovider` | 0. 272 passed in two parallel parts (83 in `test_fmts_review.py`, 189 in the rest), with the same two dependency warnings as before. |
| `python -m ruff check .` | 0. |
| `git diff --check` | 0. |

Not rerun in this pass: the raw-data refit, the clean export, `mypy`, and the web checks. No code they cover changed, except that `mypy` was not repeated on the extended `render_audits.py`.

### Findings added or corrected

The findings use the saved revision reports and prediction arrays. Tests in `ml/tests/test_render_audits.py` check the manuscript wording against the reports and recompute the redraw tables from the saved predictions. The tests also recompute the redraw-44 non-floor MAE interval from those predictions using 1,000 paired bootstrap resamples with seed 42.

- **Selection.** In all five redraws the guarded candidate ties persistence on validation ESA loss and decision cost, and 37 to 42 of the 70 candidates tie on ESA loss. Non-floor MAE decided. Earlier text said validation ESA loss selected the policy.
- **Redraw losses.** In redraws 44 and 45 the guarded hurdle adds one false high call, so test ESA loss rises from 0.569 to 0.574 and from 1.869 to 1.886. Earlier text said only that every redraw selects a guard. The redraw-44 non-floor interval, [−1.140,0.028], includes zero.
- **Review cost.** Earlier text compared the guarded policy with review (0.158) to persistence without review (0.352). Under the same official category-set rule persistence costs 0.150 and direct regression 0.134, so the guarded policy has no advantage on this proxy.
- **Tail coverage.** Category sets lower the guarded policy's official high-risk coverage from 98.0% to 92.0%. In redraw 46, coverage is 50.0% for direct and 70.0% for guarded. Every high-risk radius equals the largest of 9 to 15 calibration errors.
- **Simulations.** The guarded policy's failures under stationary clipping at mass 0.2 and under structural-atom drift are now reported, as is universal review in all 20 clipping runs.
- **Challenge context.** The 0.694 baseline, the 0.556 winning score, the 12-of-97 count, the residual target and the "−30 or lower" caption were checked against the authors' preprint, [arXiv:2008.03069](https://arxiv.org/abs/2008.03069). The journal version was not compared.
- **Model card.** The 90.4% figure is the share of events accepted. Interval coverage is 90.1%. The 50% bootstrap band covers 26.0% of outcomes, not 25.8%.
- **This record.** The refit section said seed 42 was used for every bootstrap. The paired intervals inside each ESA and simulation report use that run's own seed (42–46). Paired strata and the prevalence audit use seed 42.

### Open items

- **GitHub-hosted run: passed at `934cb6b` (corrected 22 December).** GitHub rejected `.github/workflows/research.yml` at `0f09786` before any job started, because the unquoted install command on line 20 contained `:all: -r`, which YAML read as mapping syntax. The corrected workflow then ran as [run 50827746315](https://github.com/ArjunCodess/PRISM/actions/runs/50827746315) on 21 December 2026 at `934cb6bd77c043c71a61a85c528f90a3546542e4`. Every step succeeded: pinned install, `verify_release.py --strict`, `ruff check .`, `pytest ml/tests`, `reproduce.py`, and the audit render with a TeX diff. It ran the pins committed at that point (`numpy==2.4.0`). It covers verification, lint, tests and replay, not a refit, and it predates every round 2 file. The earlier text here and in the README called this run pending. That was out of date.
- Open: author verification and any test that compares one ranking with another. (A refit on Linux was listed here as not run. It ran on 22 December and differed in all 66 archives; see the Linux section.)
- The first full test run of this pass had 7 failures, all `OSError`, in tests that write temporary files. The system drive had 1.3 GB free of 586 GB. Low disk space is the likely cause, not a confirmed one. The affected files passed when rerun without code changes, and the complete rerun is the one in the table.

## Round 2 evidence, 22 December 2026 (working tree, not committed)

Plan: [IMPROVEMENT_PLAN_R2.md](IMPROVEMENT_PLAN_R2.md). Parts A, B and C wrote the files below. Environment for B and C: `.venv/r2`, built from the release pins (NumPy 2.4.6, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.8.0, XGBoost 3.4.0), CPython 3.14.0, Windows 10, i7-14700K with 28 logical CPUs. The selector refit and its tests needed `OPENBLAS_NUM_THREADS=1` on this host. `floor_audit.json` records `.venv/r2` with NumPy 2.4.6, pandas 2.3.3 and SciPy 1.16.3. Everything here is exploratory: all labels were examined in round 1.

| Part | Command | Seeds | Output |
|---|---|---|---|
| A. −30 audit | `python ml/src/floor_audit.py --output experiments/floor_audit.json` | 42 (random message per event; tolerance split by event) | [floor_audit.json](../experiments/floor_audit.json) |
| B. Selector fit, then report | `python ml/src/selector.py --config experiments/selector_config.json --stage fit`, then `--stage report --output experiments/selector.json` | Block fits 42; redraws 42–46; bootstrap 42 (2,000 resamples); shuffles 42 (200) | [selector.json](../experiments/selector.json), 20 archives in `ml/artifacts/selector` (19 fits plus `events.npz`, 231 arrays) |
| C. Cross-platform refit | `python scripts/refit_compare.py --zenodo-zip data/raw/zenodo_4463683.zip --require-identical --report experiments/refit_windows.json` | 42–46, 1,000 paired draws | [refit_windows.json](../experiments/refit_windows.json) |

The commands above write to the repository paths shown, so run them in a separate copy. `--stage report` needs only the saved arrays. The fit stage and the audit need the raw files. B and C check their raw hashes against the recorded ones, and A records them.

### A. What the released fields say about −30

Question: which explanations of −30 do the released fields conflict with? The implied risk is `max_risk_estimate + log10(k) + (1 − k)/ln(10)` with `k = max_risk_scaling`. It assumes a short encounter, Gaussian errors, one factor scaling the whole combined covariance, constant density over the body, and a released factor that is the unconstrained maximiser. The README lists the caveats. Counts below are atom messages whose implied risk exceeds −30 by more than the tolerance (the decision tolerance is 0.1). The JSON assigns no confidence levels and no statistical rejections, so every statement here is a count or a share.

| Table | Messages (atom) | Tolerance 0 | 0.1 | 0.5 | 1.0 |
|---|---|---|---|---|---|
| Kelvins training, all messages | 162,634 (67,240) | 1 | 0 | 0 | 0 |
| Kelvins training, one final message per event | 13,154 (8,349) | 0 | 0 | 0 | 0 |
| Zenodo raw, all messages | 199,082 (82,484) | 1 | 0 | 0 | 0 |
| Zenodo raw, one final message per event | 15,321 (10,022) | 0 | 0 | 0 | 0 |

The one row at tolerance 0 is event 1428 in the training table (−29.9997). One random message per event, and the raw subset not uniquely matched to a training row, also give no atom message above the bound at tolerance 0.1.

What the other readings predicted, in the training table (all messages):

- **Additive floor.** Reports would bend upward near −30. Instead, 1,219 of 1,542 messages implied within 1 of −30 (79.1%) fit the hard bound better. With one message per event the counts are 47 of 66 (final) and 81 of 107 (random). No report lies below −30.
- **Higher cutoff recoded to −30.** It would leave an empty gap above −30. The smallest non-atom report is −29.9996, and none of the 0.1-wide bins from −30 to −28 is empty.
- **Sentinel unrelated to geometry.** Under that assumption it would be flagged about as often as a message implies a risk above −30 + 0.1: 58.5% of all finite-report messages (95,166 of 162,634), 36.4% of final messages and 62.3% of random messages per event. None is flagged. This is an assumption scenario, not a bound.
- **Where the atom lives.** Within the scaling band of 54 or more, which holds every atom message, only 3.1% of messages (1.1% of final messages) imply a risk above −29.9. That share is nearly circular: the band is defined by the atom, 67,240 of its 69,614 messages (96.6%) are atoms, and every detection comes from the 2,374 non-atom messages, of which 2,148 (90.5%) are above −29.9. A different scenario (`residual_sensitivity`) assumes atoms have the reconstruction errors of those 2,374 messages: an atom whose computed risk lay 0.5, 1 or 5 above −30 would be flagged 81.3%, 88.9% or 99.5% of the time. The two scenarios rest on different assumptions, neither is a bound, and the error on atom messages is unobservable. The JSON's ratio fields are 0.0 because no atom is flagged.

Negative and uncertain results kept:

- The tolerance rule was written after the first results were seen. A split by event, fitting the tolerance on one half and counting atoms above the bound in the other, gave zero in both directions (one at tolerance 0 in one direction).
- Reconstruction error is largest in the band that holds the atom. In the training table 64.4% of its 2,374 non-atom errors fall within 0.1 (raw table, which the manuscript quotes: 63.8% of 2,956) and 84.1% within 0.5, 35.6% are underestimated by more than 0.1, and the 0.1% quantile is −6.42. Across all non-atom training messages, 93.1% fall within 0.1 and 98.0% within 0.5.
- The reading in which `k` scales sigma, not covariance, gives only 4.9% within 0.1 in the training table (5.2% raw).
- The direct geometry version agrees less well: 44.5% within 0.1 and 68.1% within 0.5 in the training table (45.6% and 68.8% raw). Its atom messages exceed the bound more often (1.5% at tolerance 0.1), and it shares the covariance and span.
- 137 non-atom training messages (114 events, 8 final messages) imply risks at or below −30. They are unexplained, and 33 have relative speed below 1,000 m/s. They stay in every count.
- Non-atom reports exceed the released maximum on 564 training messages at tolerance 0 and on 2 at tolerance 0.1.
- A sentinel applied only to rows already at or below the bound predicts the same data, and no released field separates it.
- The maximum fields were probably produced beside the reported risk, and the two tables overlap. The release is a curated extract.

Allowed conclusion: the released fields are consistent with a hard lower bound on the self-computed risk, with the counts above and no statistical rejection of any alternative. Not concluded: the producer's code, the true collision probability, or exclusion of a selective sentinel.

### B. Blocked stress tests and a selector

The structure: 20 contiguous event-ID blocks, five rotations of 4 test, 3 calibration, 4 validation (two for the guarded policy and sigmoid, two for the selector) and 9 training blocks. The five test sets are disjoint and cover all 8,293 events and 66 high-risk events. Secondary flux blocks order events by the last F10 before the cutoff, in both directions. Flux blocks are not chronological, and no calendar date was recovered. The decision rule is fixed in `selector_config.json`. Where persistence, guarded or direct is at least −6, every safeguarded policy keeps the guarded forecast, so ESA loss and recall equal the guarded policy's by construction.

Pooled over the five ID test blocks (MAE; atom mass 0.825):

| Policy | MAE | Atom MAE | Non-atom MAE |
|---|---|---|---|
| Persistence | 5.167 | 5.335 | 4.376 |
| Guarded | 4.536 | 4.662 | 3.947 |
| Direct, unsafeguarded | 2.748 | 1.637 | 7.970 |
| Safeguarded direct (= constant blend = global selection in every rotation) | 2.986 | 2.015 | 7.549 |
| Hard selector | 2.980 | 2.082 | 7.201 |
| Plug-in selector | 3.120 | 2.548 | 5.806 |
| Propensity blend | 3.151 | 2.440 | 6.490 |
| Direct only if the last report is −30 (unfitted) | 4.492 | 4.647 | 3.763 |

Hard selector minus safeguarded direct (the three required baselines are the same policy), with 95% intervals from 2,000 paired resamples, conditional on the fits:

| Set | MAE difference | Non-atom MAE difference |
|---|---|---|
| ID blocks, pooled (primary) | −0.006 [−0.029,0.016] | −0.348 [−0.449,−0.251] |
| By rotation 0 to 4 | +0.003, −0.060, −0.021, 0.000, +0.048 | |
| Flux, low to high | −0.014 [−0.033,0.002] | −0.089 [−0.179,−0.018] |
| Flux, high to low | −0.006 [−0.053,0.039] | −0.351 [−0.583,−0.124] |
| Redraws 42, 44, 45 | −0.044 [−0.092,0.005], −0.013 [−0.108,0.081], −0.008 [−0.089,0.072] | |
| Redraws 43, 46 | 0 (the selector chose always direct) | |
| Official transfer (descriptive) | −0.021 [−0.063,0.018] | −0.290 [−0.432,−0.155] |

The decision rule needs a pooled interval below zero against all three baselines. None is, so the result is **no demonstrated advantage**. The non-atom gains come with atom losses: atom MAE is +0.067 [0.049,0.084] higher than safeguarded direct's. The selector picks direct for 92.7% of pooled events, so most of its gain over the guarded policy (−1.557 [−1.676,−1.434]) comes from direct's lower MAE at this atom mass, not from the selection.

Other results:

- Pooled over the ID blocks, the guarded policy has worse recall (39 of 66 against 47) and ESA loss (1.135 against 0.804) than persistence, with fewer false high calls (192 against 261). The recall gap is all rotation 4: there the validation search chose hurdle threshold 0.15 and blend weight 0.25 without the persistence guard, and it calls 0 of 11 high-risk events high against 8 for persistence. In rotations 0 to 3 both call 39 of 55. The safeguard then holds every policy to that choice. The seed-42 ESA-loss ties do not survive this refit.
- The selector table's proxy cost is (20 FN + FP)/n, an analyst weighting with no review term: 0.088 guarded, 0.077 persistence. The category-set costs elsewhere charge 0.25 per review and assume review resolves the case.
- Flux blocks, absolute errors. Low to high: MAE persistence 6.565, guarded 6.415, safeguarded direct 4.595, hard selector 4.581; ESA loss 2.417 (persistence) and 2.496 (guarded); 12 high-risk events, 8 called by both. High to low: 4.536, 4.356, 3.057, 3.051; ESA loss 0.216 for both; 14 high-risk events, 11 called. The ID-block pooled values are 5.167, 4.536, 2.986 and 2.980. Each flux block is a different population, so the change mixes covariate shift with composition.
- Ablations on the pooled test set. Implied-risk features: hard-selector MAE change −0.008 [−0.030,0.015], and guarded MAE worsens by +0.080 [0.053,0.110]. Uncalibrated probability: MAE 2.960, a difference of +0.020 [0.007,0.033], so calibration did not lower MAE, although atom Brier is 0.086 calibrated against 0.111 uncalibrated and 0.145 for the constant base rate. Shuffled probability: MAE 3.063 for the first draw, hard selector −0.083 [−0.118,−0.051] relative to it. Over all 200 within-block shuffles (`pooled_shuffle`), pooled MAE has mean 3.053 and range 3.017–3.085, and hard minus shuffled has mean −0.073 and range −0.105 to −0.038, with no interval. This shows only that the probability ranks events better than a random score at the same threshold. It does not show an advantage over no gate. True atom label (not deployable): MAE 2.354.
- Flux ranges separate by construction: for low to high, training F10 spans 66–71 and the test blocks 89–182. Calibration coverage assumes exchangeability, which flux blocks break on purpose.
- Redraws and the official transfer reuse one validation set for the sigmoid, guarded policy and selector, and they overlap.

Limits: no chronological or object-pair validation, and intervals are not adjusted for multiplicity. ID blocks are arbitrary partitions. They are not chronological, and an arbitrary partition does not imply independence, because events sharing an object can fall in different blocks. The ID-order diagnostic is now in `selector.json` (`event_id_order`, computed from the saved arrays): over 8,293 events, Spearman correlation with ID rank is 0.015 for the final report and −0.009 for F10 (316 missing), lag-1 rank correlations are −0.007 and −0.016, and 63.2% of neighbouring IDs are consecutive. It describes two variables only. The plan's earlier probe, which also covered F3M, SSN, AP, mission and miss distance, used throwaway code and is not cited.

### C. Pins and the cross-platform refit

`numpy==2.4.6` replaced the yanked `numpy==2.4.0` in `release-requirements.txt` on 22 December 2026, with no other pin changed. A check against the PyPI JSON interface on that date found none of the 31 pinned versions yanked, and confirmed that `numpy==2.4.0` is, for a backward compatibility bug. The result was not saved to a file, and `pip install --dry-run` was not run by this pass.

The new environment refitted the frozen protocol and compared every archive with the shipped file: **66 of 66 archives and 4,424 arrays byte-identical** (6 ESA, 60 simulation), with `--require-identical`. The selected policies, high calls and metrics match in every archive. All three input hashes matched. This supports determinism on one machine under NumPy 2.4.6, as the 21 December run did under 2.4.0. It is not independent replication.

**Linux (when this section was written, superseded).** `Dockerfile.research` (a digest-pinned Python 3.14.0 slim image, no data inside) and `.github/workflows/refit.yml` (manual trigger, read-only permissions) existed in the working tree and had not been triggered. `experiments/refit_linux.json` had to be the downloaded workflow output, never written by hand, with differences published as measured. The result is in the Linux section below.

### Not run in the documentation pass (historical; see the review-correction pass below)

- The Linux refit, and any hosted run of the round 2 files or the `numpy==2.4.6` pin. (Both have since run; see the Linux section.)
- The test files for A, B and C (25, 23 and 8 test functions), the full suite, `ruff`, `verify_release.py --strict`, `reproduce.py` and the manifest refresh. The lead owns those.
- The replay and the render under the new pin. The two round 2 figures (`docs/figures/round2-floor.png`, `round2-selector.png`, from `scripts/render_round2.py`) were viewed but not re-rendered here, and their manifest coverage was not checked.
- A committed check that event IDs carry no order, a ranking-to-ranking test, chronological or object-pair validation, and independent author verification.

## Review-correction pass, 22 December 2026 (working tree, not committed)

Scope: wording and rendering only. No model was refitted and no analysis setting changed. `scripts/render_round2.py` gained macros for the event-level floor checks, the band composition, the residual scenarios, the rotation-4 decomposition, the flux-block absolute errors, the 200-repeat shuffle summary and the ID-order diagnostic, and panel (a) of the floor figure was retitled. The manuscript, supplement, README and these documents were corrected to match. The parallel selector and floor-audit passes regenerated `selector.json` and `floor_audit.json` during this pass. Interpreter: `.venv/r2` with `OPENBLAS_NUM_THREADS=1`.

| Command | Exit status and result |
|---|---|
| `python scripts/render_round2.py` | 0. Input digest `5e760756…`. A second render to a scratch path matched the TeX and both PNGs byte for byte. |
| `python ml/src/selector.py --config experiments/selector_config.json --stage report --output <scratch>` | 0. Byte-identical to the final `experiments/selector.json`, which includes `pooled_shuffle` and `event_id_order`. |
| `python ml/src/floor_audit.py --output <scratch>` | 0. Byte-identical to the final `experiments/floor_audit.json`. |
| `./scripts/compile-paper.ps1` | 0. Manuscript 11 pages, supplement 7. No overfull boxes or undefined references, and `write_build_manifest.py` refreshed `paper/build_manifest.json`. Manuscript pages 1, 4, 5, 8 and 9 and supplement page 2 were rendered and inspected; the other pages were not. |
| `python -m pytest -p no:cacheprovider ml/tests/test_render_round2.py` | 0. 22 passed. New tests tie the abstract's dependence, exception and reconstruction statements, the band and residual scenarios, the event-level checks, the rotation-4 recall decomposition, the proxy definition, the flux-block absolute errors, the 200-repeat shuffle summary and the ID-order diagnostic to the JSON, and fail if the withdrawn wording, which described ID blocks as folds or the probability as carrying a signal, returns to the paper, README or `docs/`. |
| `python -m pytest -p no:cacheprovider ml/tests` | 1. 407 passed, 1 failed: `test_real_repository_passes`, because `experiments/release_manifest.json` still records the hashes of `selector.json` and `floor_audit.json` from before the parallel passes regenerated them. |
| `python scripts/verify_release.py --strict`, `python scripts/reproduce.py` | 1. Both stop on the same two altered hashes. The release manifest refresh is left to the build verifier. |
| `python -m ruff check .` | 0. |
| `.venv` (not `.venv/r2`, which lacks FastAPI): `python -m pytest -p no:cacheprovider apps/api/tests` | 0. 4 passed. |

Not run in this pass: the release manifest refresh, a hosted run, the Linux refit, and any refit. (The hosted run and the Linux refit are in the Linux section.)

## Final build verification, 22 December 2026 (working tree, not committed)

Scope: integration checks after parts A to D finished. No analysis setting, model or result changed. Interpreter `.venv/r2` (CPython 3.14.0 on Windows 10, i7-14700K; 31 release pins installed exactly, NumPy 2.4.6, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.8.0, XGBoost 3.4.0) with `OPENBLAS_NUM_THREADS=1`, run one command at a time. `.venv` was used only for the API tests, Ruff and mypy, because `.venv/r2` lacks FastAPI and mypy. Reruns that need raw data wrote to a scratch directory outside the repository and were compared with the shipped files. Nothing in `ml/artifacts/fmts_review`, `submissions/` or the other frozen FMTS files changed (`git diff --stat 934cb6b` on them is empty).

| Command | Exit status and result |
|---|---|
| `python ml/src/selector.py --config experiments/selector_config.json --stage report --output <scratch>` | 0. Byte-identical to `experiments/selector.json` (seed 42, 2,000 resamples, 200 shuffles). |
| `python ml/src/floor_audit.py --output <scratch>` | 0. Byte-identical to `experiments/floor_audit.json` (seed 42 for the random message per event). About 9 s. |
| Selector fit stage with `selector.ARRAYS` pointed at a scratch directory, then the report from those arrays | 0. 67 s. All 20 archives (231 arrays) byte-identical to `ml/artifacts/selector`; the five redraws asserted equality with the shipped round 1 arrays; the report was byte-identical to `experiments/selector.json`. Block fits seed 42, redraws 42–46. |
| `python scripts/refit_compare.py --zenodo-zip data/raw/zenodo_4463683.zip --output-dir <scratch> --require-identical --report <scratch>` | 0. 48 s. 66 of 66 archives and 4,424 arrays byte-identical, seeds 42–46. The report equals `experiments/refit_windows.json` except for the recorded command line. The 351 MB scratch work directory was deleted afterwards. |
| `python scripts/render_round2.py` and `python scripts/render_audits.py`, both to scratch paths | 0. TeX and all three PNGs byte-identical to the shipped files. |
| `python scripts/verify_release.py --write-manifest --strict` | 0. Before the refresh, strict verification failed on the altered hashes of `selector.json` and `floor_audit.json`. The refresh changed only those two entries. 263 hashes matched. It reported that `refit_linux.json` was absent; the file is now required evidence (see the Linux section). |
| `./scripts/compile-paper.ps1` (run in a child PowerShell) | 0. Manuscript 11 pages, supplement 7, no overfull boxes and no undefined references; `paper/build_manifest.json` refreshed. All 18 pages were rendered at 70 dpi and inspected. Supplement page 5 is mostly blank because its tables float to pages 6 and 7. A first attempt that redirected all output streams inside PowerShell returned 1, because the script treats latexmk's stderr as an error under that redirection; this is not a build failure. |
| `python scripts/verify_release.py --strict` after the rebuild | 0. 263 hashes matched. |
| `python scripts/reproduce.py` | 0. Strict verification, then exact replay of `atom_shift.json`, `review_budget.json` and `selector.json`; floor audit and refit reports are hash-checked only. |
| Offline check: `data/raw` renamed away and sockets blocked, then `verify_release.py --strict`, `reproduce.py` and the six release and round 2 test files | 0, 0, and 191 passed with 1 skipped (a raw-data test). `floor_audit.py` stops with `FileNotFoundError` for the missing ZIP, as intended. The raw files were restored and their SHA-256 digests rechecked. |
| `python -m pytest -p no:cacheprovider ml/tests` | 0. 408 passed. |
| `.venv`: `python -m pytest -p no:cacheprovider apps/api/tests` | 0. 4 passed. |
| `python -m ruff check .` (Ruff 0.15.7) | 0. `ruff format --check` on the new round 2 modules would reformat `scripts/render_round2.py`; formatting is not part of the release gate and was left alone. |
| `mypy` 2.5.0 `--ignore-missing-imports --follow-imports=silent` on `floor_audit.py`, `selector.py`, `refit_compare.py`, `render_round2.py`, `verify_release.py`, `reproduce.py`, `write_build_manifest.py`, `render_audits.py` | 0 after one fix: `verify_release.py` needed a type annotation on a `Counter` (`levels: Counter[str]`). Before the fix it returned 1. |
| `npm run lint`, `npm test`, `npx --no-install tsc --noEmit`, `npm run build` in `apps/web` | 0 for each. Two Vitest tests passed. |
| `actionlint` 1.7.7 on `research.yml` and `refit.yml` (built offline from the local Go module cache) | 0. shellcheck is not installed, so the shell inside `run:` steps was not linted. |
| `git diff --check`, plus a trailing-whitespace scan of the untracked text files | 0, none found. |

Consistency corrections in this pass: the README and this record quote training-table values for the scaling band at 54 or more (64.4% of 2,374 non-atom messages within 0.1), and the manuscript quotes the raw table (63.8% of 2,956). Both are correct, so the documents now name the table and give the raw value beside the training value. The same labelling was added to the sigma-scaling (4.9% training, 5.2% raw) and geometry (68.1% and 68.8% within 0.5) figures. The selector array count was corrected to 20 archives.

Limits and items not done at that time (hosted run and Linux refit since done, see the Linux section): no hosted run of the round 2 files or the 2.4.6 pin, no Linux refit (`refit.yml` had to be on `main` and triggered), no `pip install --dry-run` against PyPI (the environment was compared with the pins instead), no fresh-clone export, no commit or push. The floor audit was rerun once, not twice, and matched the shipped JSON byte for byte. Author verification remains open.

## Linux refit and hosted checks, 22 December 2026 (commit c0438af)

Scope: evidence and wording only. No model, analysis setting, shipped archive or report changed, and `experiments/refit_linux.json` was not edited: it is the report downloaded from run 51012691381 (artifact `linux-refit-comparison`), SHA-256 `402b9a21d52baa5ffb529bb3efb31b69687fc3de81de697d69cf6d254e3d85c5`. It is required release evidence: `verify_release.py --strict` hashes it (264 hashes with this file) and fails if it is missing or altered.

### What ran

| Run | Result |
|---|---|
| [Hosted run 51012690577](https://github.com/ArjunCodess/PRISM/actions/runs/51012690577), workflow `research`, push at `c0438af` | Success, about 1 min 40 s. Pinned install, `verify_release.py --strict` with offline replay, Ruff, the research tests, and the audit and round 2 TeX comparisons all passed. It refits nothing. The selector and audit reports were recomputed on Linux from saved arrays that were fitted on Windows. |
| [Hosted run 51012691381](https://github.com/ArjunCodess/PRISM/actions/runs/51012691381), workflow `Linux refit`, manual dispatch at `c0438af` | The job succeeded in about 12 min. In the digest-pinned image on an AMD EPYC 9V74 (4 logical CPUs) it ran `python scripts/refit_compare.py --zenodo-zip /input/zenodo_4463683.zip --report /output/refit_linux.json`, with no `--require-identical`, so a divergence does not fail the job. Seeds 42–46, 1,000 paired draws, input hashes equal to the Windows run's. |

**A successful job is not a successful comparison.** The workflow exits 0 whenever the comparison finishes without an error and uploads the report, whatever it grades. The report grades all 66 archives *different*.

### Measured counts

Recomputed from the per-archive records by `scripts/render_round2.py` (`linux_inputs`) and pinned independently in `ml/tests/test_render_round2.py`.

| Set | Archives | Arrays | Arrays differing | Selected policy changed | Model high-call sets matching | Archives where all match |
|---|---:|---:|---:|---:|---:|---:|
| All | 66 | 4,424 | 2,698 | 42 | 212 of 416 | 18 |
| ESA | 6 | 384 | 248 | 4 | 24 of 36 | 1 |
| Simulation | 60 | 4,040 | 2,450 | 38 | 188 of 380 | 17 |

- Names, shapes and dtypes agree in every archive, and `event_id`, `y` and `persistence` are identical in all 66. The 1,726 arrays that agree are the rest.
- A high-call set is the events a model forecasts at or above −6. The 42 changed policies are 56 changed parameters in total.
- ESA, seed 42 official (guarded hurdle): non-floor MAE 3.192 → 3.218 (persistence 4.287, unchanged); false high calls 63 → 64 with the same true high calls; ESA loss 0.694 → 0.695 against persistence's unchanged 0.694, so the tie of the shipped fit is lost; paired ESA-loss interval [0,0] → [0,0.0032]. Direct regression's one true high call is lost (ESA loss undefined). Direct regression's high-risk coverage is 24.0% → 21.3% with marginal sets and 93.3% → 97.3% with category sets.
- Local seed-42 test: guarded non-floor MAE 3.309 → 3.266. Redraw 44: the selected policy changed and the guarded non-floor MAE is 10.665 (shipped 3.661).
- In no Linux ESA archive is the guarded hurdle's ESA loss below persistence's. The shipped ties in redraws 42, 43 and 46 are unchanged, redraw 44 now ties, and redraw 45 and the official events are slightly worse.

### What this does and does not show

- The Windows claim stays what it was: 66 of 66 archives byte-identical on one Windows machine (i7-14700K) under two NumPy pins. Byte equality is not platform-independent.
- No cause is identified. The CPU, the operating system, the Linux-only `nvidia-nccl-cu13` 2.32.7 and the pip version differ together. The fit source and configuration are identical after line-ending normalization (the Windows checkout used CRLF), and every other package version matches. There is one Linux run, so whether Linux reproduces itself is untested.
- The comparison covers the frozen FMTS protocol (6 ESA, 60 simulation archives). It is separate from the selector (its fit stage was not run on Linux, so its saved arrays remain Windows-fitted) and from the offline replay (hosted run 51012690577), which only recomputes reports from saved arrays.
- Statements about which policy a redraw selected, and about exact ties, describe the shipped archives. The Linux archives are one fit each and add no independent evidence.

### Verification of this pass

| Command | Exit status and result |
|---|---|
| `gh run view 51012690577` and `gh run view 51012691381` | 0. Both `completed` with conclusion `success`, head `c0438afaa55ffed9b17e13c29986376789cf7fdf`, events `push` and `workflow_dispatch`. |
| `sha256sum experiments/refit_linux.json` | `402b9a21…d85c5`, equal to the original download. The file is untracked at this point and was not edited. |
| Analysis of the report with `python -I` scratch scripts (counts by dataset, array differences, policy changes, high-call checks, package and source-hash comparison with `refit_windows.json`) | 0. The counts above. The same counts are now recomputed by `render_round2.linux_inputs` and pinned in the tests, so the scratch scripts are not needed to reproduce them. |
| `.venv/r2/Scripts/python.exe scripts/render_round2.py` | 0. No random draws. The TeX gained the Linux macros and Tables S13 and S14, and the input digest changed. Both round 2 PNGs are byte-identical to the shipped files, because their sources did not change. |
| `.venv/r2/Scripts/python.exe -m pytest -p no:cacheprovider ml/tests/test_render_round2.py ml/tests/test_refit_compare.py ml/tests/test_render_audits.py ml/tests/test_build_manifest.py` | 0. 88 passed (31 in `test_render_round2.py`). The Linux report is now loaded when the module is imported, so a missing file fails the module instead of skipping assertions. New tests pin the download's SHA-256, command, seeds and environment comparison, the 66/4,424/2,698/42/212-of-416 counts recomputed independently, the totals check, the ESA statements against the shipped reports, and that no active document still calls the Linux refit pending. |
| `ruff check` and `ruff format --check` on `scripts/render_round2.py` and `ml/tests/test_render_round2.py`; `mypy --ignore-missing-imports --follow-imports=silent scripts/render_round2.py` (`.venv`, since `.venv/r2` lacks mypy) | 0 and 0. Repository-wide `ruff check .` also reported one E501 in `ml/tests/test_fit_sensitivity.py`, a file outside this pass. |
| `latexmk -g -pdf main.tex`, `pdflatex supplement.tex` twice, `python scripts/write_build_manifest.py` | 0. Manuscript 11 pages, supplement 7. No overfull boxes, undefined references or warnings (one 0.36 pt overfull box in a first draft of the supplement was removed by rewording). Manuscript pages 1 and 10 and supplement pages 5 and 7 were rendered and inspected; the other pages were not. |
| `python scripts/verify_release.py --strict` | 0. 264 hashes matched, offline. Run after the final build; the release manifest was not edited in this pass, and the final build verifier owns its refresh. |

## XGBoost seed and thread sensitivity, 22 December 2026 (exploratory, Windows)

Scope: one secondary analysis, [fit_sensitivity.json](../experiments/fit_sensitivity.json), written by `scripts/fit_sensitivity.py`. No shipped archive, report or primary result changed. The command is `$env:OPENBLAS_NUM_THREADS = "1"; python scripts/fit_sensitivity.py --report experiments/fit_sensitivity.json` (the script refuses to start without that variable and refuses output inside `ml/artifacts` or `submissions`), run with `.venv/r2` (CPython 3.14.0, XGBoost 3.4.0, NumPy 2.4.6, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.8.0) on the Windows host (i7-14700K, 28 logical CPUs).

**Design.** The frozen seed-42 split (asserted against `split_manifest.json`), labels, preprocessing, `fmts_review.fit_systems` code, hyperparameters, candidate grid and sigmoid-calibration seed (42) are fixed, and the policy is selected on the validation split only. Official events are reported, never used for selection. Only `random_state` and `n_jobs` of the three XGBoost regressors and the one classifier are overridden, and the report counts those four models in every run. The runs are XGBoost seeds 42–51 and 1042–1051 at 4 threads, with 1042–1044 flagged reviewer-probed, plus seed 42 at 1 and 2 threads: 22 runs, the recorded one (seed 42, 4 threads) once. It reproduces the shipped `esa_seed42` test and official arrays exactly (`baseline_verification.all_equal`).

| Result (guarded hurdle against persistence) | Count |
|---|---|
| Official ESA loss over the 20 seeds (persistence 0.694) | 7 ties, 11 worse, 2 better (seeds 47 and 1044). Range 0.686–0.696. Group counts: seeds 42–51 4/5/1, seeds 1042–1051 3/6/1 |
| Local-test ESA loss over the 20 seeds | 20 ties |
| Overall MAE below persistence's (official and local test) | 20 of 20 |
| Non-floor MAE below persistence's | 19 of 20. Seed 1044 selected threshold 0.3 and blend 0.75, and is +4.266 (official) and +5.431 (local test) above persistence |
| Selected policy differs from the recorded one | 4 of 20 |
| Seed 42, other thread counts | 1 thread ties; 2 threads does not (64 false high calls, loss 0.695) |
| Reviewer-probed seeds | 1042 worse (0.695), 1043 worse (0.695), 1044 better (0.686) |

**Caveats.** The analysis is exploratory and ran after the official labels had been examined. It varies two settings of one library on one machine, and the runs share one dataset and split, so the 20 seeds are not independent samples and the counts are not probabilities. The tie with persistence is the exact equality of two clipped scores, so one more false high call breaks it. The thread result is two runs with no repeat. The analysis names no cause for any difference. The Linux refit's official loss (0.695) lies inside the Windows range, but the Linux archives did not come from this analysis, so that says nothing about what differed on Linux. The earlier statements that ESA loss never improves hold for the five shipped redraws, not for every XGBoost seed.

**Tests.** `ml/tests/test_fit_sensitivity.py` (11 tests: variants, override, baseline check, summaries, protected output, and the tracked report against the frozen reference) and three tests in `ml/tests/test_render_round2.py`, which recompute the counts above from the per-run records without the renderer's helpers, check the report's own summary and the Linux comparison, and check the manuscript wording. `scripts/render_round2.py` renders Tables S15 and S16 and the `\RoundSens*` macros.

**Verification of this pass.**

| Command | Exit status and result |
|---|---|
| Counts from `experiments/fit_sensitivity.json` with a `python -I` scratch script | 0. 22 runs; official loss 7 ties, 11 worse, 2 better over the 20 seeds; local test 20 ties; overall MAE lower in 20; non-floor MAE higher only at seed 1044. The same counts are pinned in the tests, so the script is not needed to reproduce them. |
| `.venv/r2/Scripts/python.exe scripts/render_round2.py` | 0. TeX gains the `\RoundSens*` macros and Tables S15 and S16. Both PNGs unchanged. |
| `.venv/r2/Scripts/python.exe -m pytest -p no:cacheprovider ml/tests/test_render_round2.py ml/tests/test_fit_sensitivity.py ml/tests/test_refit_compare.py ml/tests/test_render_audits.py ml/tests/test_build_manifest.py` | 0. 102 passed. |
| `ruff check` on `scripts/render_round2.py` and `ml/tests/test_render_round2.py` | 0. |
| `latexmk -g -pdf main.tex`, `pdflatex supplement.tex` twice, `python scripts/write_build_manifest.py` | 0. Manuscript 11 pages, supplement 8. No overfull boxes, undefined references or warnings. Manuscript pages 10 and 11 and supplement pages 7 and 8 were rendered and inspected; the other pages were not. |
| `python scripts/verify_release.py --strict` | 0. 265 hashes matched, offline. The release manifest was not edited here. |

## Post-Linux integration verification, 22 December 2026 (working tree on top of `c0438af`, not committed)

Scope: verification of the working-tree diff since `c0438af`, including the untracked `experiments/refit_linux.json`, `experiments/fit_sensitivity.json`, `scripts/fit_sensitivity.py` and `ml/tests/test_fit_sensitivity.py`. No model, analysis setting, shipped archive, report, frozen exhibit file or submission changed (`git diff --stat c0438af -- ml/artifacts ml/src submissions apps experiments/fmts_review.json` is empty). The only edit outside this record is `.github/workflows/research.yml`, whose round 2 render step now passes `--linux experiments/refit_linux.json --sensitivity experiments/fit_sensitivity.json` explicitly; these equal the renderer's defaults, so the rendered TeX is unchanged. The Windows full refit, floor audit and selector fit were verified earlier on unchanged code and were not repeated. Interpreters: `.venv/r2` (CPython 3.14.0, release pins) with `OPENBLAS_NUM_THREADS=1` for the research steps, and `.venv` for the API tests and mypy.

| Command | Exit status and result |
|---|---|
| `sha256sum experiments/refit_linux.json` | `402b9a21d52baa5ffb529bb3efb31b69687fc3de81de697d69cf6d254e3d85c5`, equal to the run 51012691381 download. Not edited. |
| `python -B scripts/verify_release.py --strict` | 0. 265 hashes matched, offline, with both new reports as required evidence. |
| `python scripts/reproduce.py` | 0. Exact replay of `atom_shift.json`, `review_budget.json` and `selector.json`; floor audit and refit reports hash-checked only. |
| CI simulation: a copy of every tracked and untracked file as checked out (some with CRLF endings) (`git ls-files -co --exclude-standard`) with no `data/raw` files, then the `research.yml` steps: `reproduce.py`, `ruff check .`, `pytest ml/tests`, `render_audits.py` and `render_round2.py` (with the new explicit flags) to temporary paths, each followed by `diff -u` against the tracked TeX | 0 for each. 438 passed and 1 skipped (`test_floor_audit.py`, raw archives absent); the 11 tests in `test_fit_sensitivity.py` all pass without raw data. Both TeX diffs empty. Sockets were not blocked in this pass. |
| `python scripts/fit_sensitivity.py --report <scratch>` (seeds 42–51 and 1042–1051 at 4 threads, seed 42 at 1 and 2 threads; 22 runs) | 0. The baseline matched the tracked seed-42 arrays, and the scratch report equals `experiments/fit_sensitivity.json` in every field except the recorded command line. A separate `python` scratch check of the tracked report reproduced the documented counts: official ESA loss 7 ties, 11 worse, 2 better (47, 1044) over 20 seeds, range 0.686–0.696 against persistence 0.694; local test 20 ties; overall MAE lower in 20; non-floor MAE higher only at seed 1044 (+4.266); policy differs at seeds 44, 49, 1044, 1051; 1 thread ties, 2 threads 64 false high calls and loss 0.695; four XGBoost models overridden in every run. |
| Linux counts from `experiments/refit_linux.json` with a scratch script | 2,698 of 4,424 arrays differ, 248 of 384 in the 6 ESA archives, as documented. |
| `python scripts/render_audits.py` and `python scripts/render_round2.py` to scratch paths | 0. Both TeX files and all three PNGs byte-identical to the tracked files. |
| `./scripts/compile-paper.ps1` (child PowerShell) | 0. Manuscript 11 pages, supplement 8, no overfull or underfull boxes and no undefined references or rerun warnings; `paper/build_manifest.json` refreshed. Pages were not re-inspected visually in this pass. |
| `python -B scripts/verify_release.py --write-manifest --strict`, then `--strict` | 0. 265 hashes matched. The refresh was a no-op: `experiments/release_manifest.json` kept SHA-256 `04423da8…0abde`. |
| `python -m pytest -p no:cacheprovider ml/tests` (raw files present) | 0. 439 passed. |
| `.venv`: `python -m pytest -p no:cacheprovider apps/api/tests` | 0. 4 passed. scikit-learn warns that the frozen exhibit's `IsotonicRegression` was pickled with 1.9.0 and is loaded with 1.8.0; this predates the pass and the exhibit is frozen. |
| `.venv`: mypy 2.5.0 `--ignore-missing-imports --follow-imports=silent` on `floor_audit.py`, `selector.py`, `refit_compare.py`, `render_round2.py`, `verify_release.py`, `reproduce.py`, `write_build_manifest.py`, `render_audits.py`, `fit_sensitivity.py` | 0. No issues in 9 files. |
| `python -m ruff check .` (Ruff 0.15.7) | 0. `ruff format --check` would still reformat `ml/tests/test_verify_release.py`, which was already unformatted at `c0438af`; formatting is not part of the release gate. |
| `npm run lint`, `npm test`, `npx --no-install tsc --noEmit`, `npm run build` in `apps/web` | 0 for each. Two Vitest tests passed. |
| `actionlint` 1.7.7 (built offline from the local Go module cache) on `research.yml` and `refit.yml` | 0. shellcheck is not installed, so shell inside `run:` steps was not linted. |
| `git diff --check`, plus a trailing-whitespace scan of the four untracked files | 0, none found. |

**Limits.** The updated `research.yml` has not run on GitHub; its effect was checked only by the local CI simulation on Windows, not on a Linux runner. There is still one Linux refit and no repeat, so whether Linux reproduces itself is untested, and no cause for the Linux differences is identified. The sensitivity analysis remains exploratory, Windows-only, and was run after the official labels had been examined. Nothing was staged, committed or pushed. Author verification remains open.

## Manuscript update for the deterministic variant and round 3 analyses, 23 December 2026 (on top of `dd2d7a0`)

Scope: `paper/main.tex`, `paper/supplement.tex`, `paper/workshop4.tex`, `paper/references.bib`, the three PDFs and `paper/build_manifest.json`, `experiments/release_manifest.json`, `README.md`, `docs/NOVELTY.md` and this record. No model, analysis setting, shipped archive, report, frozen exhibit file or submission changed. Every new number in the manuscripts is quoted from `experiments/xplat_windows.json`, `experiments/xplat_linux_ci.json`, `experiments/rt3_analyses.json`, `experiments/alert_audit.json` or `docs/LITERATURE_R3.md` (published challenge scores); nothing was recomputed.

- **Platform statement.** The Linux statements in the sections above remain true for the frozen fit: it is byte-reproducible only on the pinned Windows stack. The manuscripts now add the separately labelled deterministic variant of `docs/XPLAT_DETERMINISM.md`, whose 66 archives are byte-identical on Windows and on hosted Linux CI (run 51134971406, 0 of 5,222 hash fields differ). It changes no conclusion: official challenge loss 0.686 for `pcg64_rows`, 0.694 for `nosample`, the frozen fit and persistence; MAE 4.589, 4.365 and 4.352; mean five-rotation loss 0.975, 0.983 and 0.980 against persistence's 0.975.
- **Round 3 analyses** (`docs/RT3_ANALYSES.md`) are described in a new main-text section and a supplement section: risk bands, nested seed × rotation intervals, the decision-metric selector (inconclusive at the pre-set 0.05 margin), cross-conformal tail sets (138 of 150 official high-risk events), the censored fit (negative) and the multiplicity tally (24 contrasts, 14 survive Holm).
- **Published scores.** A main-text table compares the official-event scores with the challenge paper's final scores, with the comparability caveats of `docs/LITERATURE_R3.md` §2.
- **Bibliography.** 16 of the 18 entries of `paper/refs_r3.bib` were merged into `paper/references.bib` without their verification notes (`vovk2013` and `tuylek2026` were not). The jackknife+ paper is `barber2021jackknife`; `barber2021` is unchanged. Vovk 2012 is cited for label-conditional validity; the word "Mondrian" is attributed only to Boström et al.

| Command | Exit status and result |
|---|---|
| `./scripts/compile-paper.ps1` (child PowerShell) | 0, after widening one table and wrapping one supplement paragraph that first gave overfull boxes. Main 18 pages, supplement 11, workshop 4 (main text ends on page 3). No overfull boxes, no undefined references or citations; `paper/build_manifest.json` refreshed. |
| `python scripts/verify_release.py --write-manifest --strict`, then `--strict` | 0. 291 hashes matched, offline. |
| `python -m pytest -p no:cacheprovider ml/tests` | 0 after the manifest refresh. No pinned sentence of `main.tex` needed to change. |
| `python -m ruff check .`, `python -m ruff format --check .` | 0. |

## Raw ESA refit verification

Run `python ml/src/fmts_review.py --config experiments/fmts_review.json --dataset esa` in a separate repository copy after installing `experiments/requirements-fmts-review.txt` under CPython 3.14.0 and staging the three raw inputs listed in [input provenance](../ml/artifacts/fmts_review/input_provenance.json). The config uses seeds 42–46, CPU fits, and the seed-42 fit for official transfer. The runner checks the seed-42 local event IDs against the frozen split manifest. The 21 December Windows run on the historical pins reproduced every array in the six ESA prediction archives and matched the three raw SHA-256 digests. The full refit below extends this to the simulations. `scripts/refit_compare.py` now automates this comparison for all 66 archives (round 2 section above). To check a refit by hand, compare the regenerated `input_provenance.json` with the shipped digest map, then load each matching `esa_*_predictions.npz` with `numpy.load(..., allow_pickle=False)`, check that the array names agree, and use `numpy.testing.assert_array_equal` on each named array.

## Release verification of commit 0f09786, 21 December 2026 (superseded by the section above)

Page and test counts here describe that commit. Sections marked historical below describe the 2 October 2026 revision and are kept as recorded.

The manuscript had six pages and the supplement two. `./scripts/compile-paper.ps1` now ends by running `scripts/write_build_manifest.py`, which refreshes `paper/build_manifest.json` with the compiler version, page counts, and hashes of both sources, both PDFs, `audit_results.tex`, the embedded snippets, and both figures. It refuses to write if a log has overfull boxes or reference warnings, or if a PDF is older than one of its inputs. `verify_release.py` checks those hashes and fails if the paper reads an input or figure that the manifest does not record.

All commands ran on Windows with CPython 3.14.0. "Working tree" uses the versions in `experiments/requirements-fmts-review.txt`. "Export" is a fresh LF checkout of every tracked and new file, run in a separate environment installed from `experiments/release-requirements.txt`.

| Command | Where | Exit status and result |
|---|---|---|
| `python scripts/render_audits.py` | Working tree, export | 0. TeX and PNG identical to the shipped files. |
| `./scripts/compile-paper.ps1` | Working tree | 0. No overfull boxes, undefined references, or rerun warnings. All eight pages were rendered and inspected. |
| `python scripts/verify_release.py --strict` | Working tree, export | 0. 235 hashes matched. |
| `python scripts/reproduce.py` | Working tree, export | 0. Both analyses matched. |
| `python -m pytest -p no:cacheprovider` | Working tree | 0. 263 passed in two parallel parts (132 and 131), with the legacy scikit-learn estimator warning and a Starlette deprecation warning. |
| `python -m pytest -p no:cacheprovider ml/tests` | Export | 0. 259 passed in two parallel parts (132 and 127). The four API tests need FastAPI, which the release pins omit. |
| `python -m ruff check .` | Working tree, export | 0. 51 files linted in each. `submissions` is excluded so that lint cannot rewrite the submitted package. The export sits under an ignored directory, so its run added `--no-respect-gitignore --config 'exclude=["submissions"]'`. |
| `mypy` 2.5.0 on `verify_release.py`, `write_build_manifest.py`, `reproduce.py`, `render_audits.py`, `atom_shift.py`, `review_budget.py` | Working tree | 0 with `--ignore-missing-imports --follow-imports=silent`. Following imports reports four existing errors in `ml/src/evaluate.py` (lines 172–175), which were left alone. |
| `python -m compileall -q -f ml/src apps/api/main.py scripts` | Working tree | 0. |
| `npm run lint`, `npm test`, `npx --no-install tsc --noEmit`, `npm run build` in `apps/web` | Working tree | 0 for each. Two Vitest tests passed. |
| `git diff --check` | Working tree | 0. |

### Full refit

The current code was copied with the raw inputs into an ignored directory, and all five steps ran there: source audit (14 s), ESA (55 s), simulation (50 s), outputs (2 s), and summary (1 s). Each returned 0. Seeds were 42–46 for the ESA redraws and the simulations, seed 42 for the official transfer, and seed 42 for the paired strata. The paired intervals inside each report use that run's own seed. No shipped evidence was overwritten.

- All 66 prediction archives were rewritten by the run and are byte-identical to the shipped files: 6 ESA archives with 384 arrays and 60 simulation archives with 4,040 arrays.
- 74 of 77 JSON reports have identical content. `zenodo_metadata.json` differs only in the order Zenodo returned three communities. `runtime.json` differs only in three source hashes, because the shipped values hash LF files and this checkout has CRLF copies. `artifact_hashes.json` differs in three entries: those two files, and `publisher_reference_checks.json`, whose line endings differ.
- `fmts_review_numbers.tex` and `fmts_review_table.tex` match after line-ending normalization, and `fmts-remedy-decomposition.png` is byte-identical.

### Corrections made during this pass

- The README and this record had the official crossover reversed. Guarded MAE is lower below 68.0% atom mass and direct MAE is lower above it. The manuscript was already correct. A test now ties both statements to the report.
- The supplement now explains why its persistence intervals differ slightly from the paired MAE intervals in the main text, for example [−0.766,−0.340] against [−0.771,−0.342]. The resamples are the same. The main text lets the atom share vary with each resample, and the sensitivity table holds it at the observed value. A test recomputes both.
- The manuscript no longer says that the revision is unpushed. It gives the public merge commit and states that the workload and prevalence audits postdate it.
- The first rebuild after an unchanged render returned 1. `latexmk` skipped `main.tex` because its inputs had the same content, and the manifest step rejected the older PDF. The script now passes `-g`. Release verification and two tests failed until the paper was rebuilt.
- One batch of 13 parallel jobs exhausted the Windows paging file, and several jobs failed while loading libraries. Those results were discarded. Every job in that batch was rerun with at most three at a time, and all returned 0.
- `.gitattributes` now applies LF to all text. Without that rule, a fresh index recorded about 25 unrelated files as line-ending changes.

### Limits

- The workflow commands passed locally on Windows, and the pins resolved to Linux wheels. GitHub rejected the workflow file at `0f09786` before starting a job, so this validation recorded no hosted Linux result. (Superseded: the corrected workflow passed at `934cb6b`, as the open items above state.)
- The refit was checked on one machine. Byte equality is not claimed for other platforms or package versions.
- `numpy==2.4.0` was yanked from PyPI for a backward compatibility bug. It stays in `requirements-fmts-review.txt` as the historical recorded runtime, and exact pins still install it. The active release pin is now `numpy==2.4.6`.
- The `fmts-2026-submitted` tag exists only in the author's local repository. The commit it names is in the public history of `main`.
- A refit reproduces the recorded numbers. It does not add independent evidence or replace author verification.

## Original revision commands (historical, 2 October 2026)

Run commands from the repository root. The experiments use `experiments/fmts_review.json`, seeds 42–46, CPU models, and the versions in `experiments/requirements-fmts-review.txt`. Raw data downloads are ignored by Git; hashes are in `input_provenance.json`. All new research outputs are separate from deployed artifacts.

| Command | Exit status and result |
|---|---|
| `python scripts/audit_fmts_sources.py` | 0. Official release, raw archive, metadata and nine DOI lookups audited. One Crossref DOI lookup returns 404 and has an explicitly recorded publisher fallback. |
| `python ml/src/fmts_review.py --config experiments/fmts_review.json --dataset esa` | 0. Five local grouped redraws, seed-42 official transfer evaluation, all policies and calibrated sets. Final run asserts original seed-42 split IDs. |
| `python ml/src/fmts_review.py --config experiments/fmts_review.json --dataset simulation` | 0. All 60 mechanism/mass/drift/seed combinations retained, including absent-tail and failed-remedy results. |
| `python ml/src/fmts_review.py --config experiments/fmts_review.json --dataset outputs` | 0. Figure, table and manifest regenerated from JSON. |
| `python scripts/summarize_fmts_revision.py` | 0. Paired stratum intervals, calibration comparison, simulation aggregates and embedded manuscript numbers generated. |
| `python -m pytest ml/tests/test_fmts_review.py -k 'not generated and not saved and not all_simulations'` | 0. Initial 10 algorithm tests passed; three artifact tests deselected before outputs were complete. Existing cache permissions caused a warning; later full runs disable the cache plugin. |
| `python -m pytest -p no:cacheprovider` | 0 on both full runs: initially 74 passed, then 77 passed after manuscript, reference and simulation-consistency checks were added. Legacy API loads an isotonic estimator saved with scikit-learn 1.9.0 into 1.8.0 and emits one version warning. Revision experiments do not deserialize that estimator. |
| `python -m ruff check ml/src/fmts_remedies.py ml/src/fmts_review.py ml/tests/test_fmts_review.py scripts/audit_fmts_sources.py scripts/summarize_fmts_revision.py` | 0 after formatting and import fixes. |
| `git diff --check` | 0. Git reports only its normal LF-to-CRLF notice for the edited supplement. |

## Development attempts and failures (historical, 2 October 2026)

The first source lookup using a direct Python network call failed with exit 1 due to sandbox network restrictions. Authorized elevated retrieval succeeded with exit 0, then the source-audit script completed with exit 0. A raw-document preview initially failed with exit 1 because the terminal encoding could not print a Unicode minus; the escaped-text preview succeeded with exit 0. These were acquisition/inspection failures, not experimental results.

The initial ESA command completed with exit 0 but omitted the legacy eligibility filter, producing a different cohort. That run was rejected before manuscript generation. The filter and exact frozen-split assertion were added, and the same command reran with exit 0 on the correct 8,293-event cohort. No numerical claim in the revision uses the discarded cohort. The simulation command ran twice with exit 0: the second run used the full 19-threshold grid when refitting the prior hurdle, rather than the shorter new-policy grid.

The first summary-generation command failed with exit 1 due to a string-escaping syntax error. The string was corrected; subsequent summary runs completed with exit 0. Initial Ruff checks returned exit 1 for import ordering, unused imports and long lines. `ruff check --fix` resolved imports but still reported long lines; `ruff format` completed with exit 0, and final checks passed with exit 0. These failures are disclosed rather than counted as successful validation.

The built-in `compile_latex_document` tool failed on the pre-edit manuscript, after revision, and during the final build with `Unable to find standard directories for platform`. This is a compiler initialization failure. The existing MiKTeX installation successfully rebuilt both PDFs with `./scripts/compile-paper.ps1`; no TeX distribution was installed. An initial sandboxed invocation returned exit 1 because MiKTeX could not access its user configuration, and an intermediate rebuild returned exit 1 on a transient locked supplement PDF. The final rebuild returned exit 0. The editable source remains open in Codex. The original PDFs remain in the submitted package and Git history. Native tool results do not have shell exit codes.

## Final build before commits (historical, 2 October 2026)

Page and test counts in this section describe that build, not the current one.

The five ESA configurations and all 60 simulations were rerun from the checked-in configuration with exit 0 before committing. Outputs and manuscript summaries were regenerated with exit 0. The full Python suite passed again: 77 tests, with the same legacy estimator-version warning.

| Command | Exit status and result |
|---|---|
| `./scripts/compile-paper.ps1` | 0 using installed MiKTeX: five-page `paper/main.pdf` and one-page `paper/supplement.pdf`. |
| `npm.cmd run build` in `apps/web` | 0: Next.js production build, type checks and static generation. Initial restricted-network attempt returned 1 fetching the Google font; authorized network access succeeded. |
| `npm.cmd run lint` in `apps/web` | 0: generated `.venv` dependencies are excluded from source linting. |
| `npm.cmd test` in `apps/web` | 0: two Vitest tests. Initial sandboxed attempt returned 1 because esbuild could not access the parent directory; authorized execution succeeded. |
| `python -m compileall -q ml/src apps/api/main.py scripts/audit_fmts_sources.py scripts/summarize_fmts_revision.py` | 0: Python sources compile. |

After the completion audit, `python -m pytest -p no:cacheprovider` passed 144 tests with the same single legacy estimator-version warning. The added checks recompute every saved run's model metrics, event IDs, marginal and category coverage in all strata, and exact binomial intervals. They also verify every report hash and the final manuscript/PDF hashes. `python -m ruff check ml/tests/test_fmts_review.py --fix` and `python -m ruff format ml/tests/test_fmts_review.py` returned 0.

All six final PDF pages were rendered with `pdftoppm -r 95 -png` and visually checked for clipping, missing figures, unreadable tables and unresolved citations. Final compiler logs contain no overfull boxes or undefined references. MiKTeX emits a locale fallback notice. `paper/build_manifest.json` records final source/PDF hashes and page counts. No push or pull request had been made at that point. The revision was later merged into `main` through pull request 2 on 2 October 2026.

## Licenses, splits and artifacts

ESA Zenodo release DOI 10.5281/zenodo.4463683 specifies CC BY 4.0 in the retrieved API metadata. PRISM code and generated simulations use MIT. UCI Air Quality was inspected but not downloaded or modeled: its page calls −200 missingness and contains both a CC BY 4.0 license panel and older research-only wording. No claim about a detection floor or resolution of that license inconsistency is made. EPA documentation was inspected, but no EPA data were modeled. Simulation is not a second empirical domain.

The raw archive hash matches the prior provenance, `df1500146705305006ea506eeccc97f5c2e9593928d6650c503c4f5b5529d0bb`. The full raw table has no calendar columns or processing code. All original split IDs are retained on seed 42; each other redraw partitions eligible events. The ordered simulation splitter groups repeated observations and tied timestamps. ESA chronology and object-pair grouping remain unresolved because identifiers are unavailable, not because random IDs are treated as time.

`ml/artifacts/fmts_review` contains:

- `configuration.json`, `runtime.json` and `input_provenance.json` record configuration, source and input hashes and package versions.
- `zenodo_metadata.json`, `verified_references.json`, `publisher_reference_checks.json` and `archive_audit.json` establish source provenance and semantic limits.
- `esa_seed42.json` through `esa_seed46.json` contain splits, parameters, all validation candidates, model metrics and uncertainty. Seed 42 also contains official transfer results.
- `*_predictions.npz` contain per-event truth, prediction, probability and prediction-set components. They use numeric arrays and do not require pickle loading.
- Sixty `sim_*.json` reports preserve negative results and undefined tail metrics. `simulation_summary.json` and `simulation_aggregate.json` retain all combinations.
- `paired_strata.json` contains paired errors within strata, paired coverage differences and calibrated-minus-raw Brier differences.
- `table_manifest.json` hashes the source JSON, generated table and main figure. `artifact_hashes.json` hashes the other JSON artifacts.

The embedded generated snippets in `paper/main.tex` match `fmts_review_numbers.tex` and `fmts_review_table.tex`. Table tests recompute metrics and coverage from saved predictions, check additive decomposition, and verify content hashes. The main figure was visually inspected after generation.

## Statistical intervals and failed remedies

Reported error and cost intervals use 1,000 paired event resamples. ESA intervals omit and count draws with zero F2 or no positive target; conditional-on-defined intervals must not be read as unconditional intervals. Coverage uses exact 95% binomial intervals. Seed standard deviations describe split sensitivity and are not inferential confidence intervals. The manuscript reports selected estimates; complete intervals for all models are in the JSON.

For the selected guarded remedy, overall model-minus-persistence MAE is −0.557 [−0.771,−0.342] locally and −0.857 [−1.017,−0.704] officially. Non-floor differences are −0.764 [−1.397,−0.193] and −1.095 [−1.550,−0.640]. ESA loss differences are zero, with 998 valid local draws and two undefined draws; all 1,000 official draws are valid. Official raw high-risk MAE difference is +0.267 [−0.295,0.781], which does not establish improvement. Local calibrated-minus-raw atom Brier difference is −0.0279 [−0.0361,−0.0201].

Direct-model official high-risk category coverage is 140/150, 93.3% [88.1%,96.8%], versus 24.0% marginal coverage. The selected remedy still accepts nine falsely reassuring official forecasts. Category sets around the prior hurdle require review on every event. The mixture has zero local and official tail recall. Known-clipping simulation can have no tail positives; such runs have undefined ESA scores and are not dropped. The negative-remedy ledger reports these failures and the unresolved −30 rule.

## Documentation cleanup (historical, 2 October 2026)

Redundant manuscript copies and documents repeating the paper were removed at the author's request. The claim audit is consolidated into the response matrix; the submitted package and tag remain unchanged. After fixing references, `./scripts/compile-paper.ps1` returned 0 and both PDFs were rendered and checked. An intermediate supplement had a 0.55-point line overflow; the manifest check rejected it and one premature test run failed against the old build hashes. After correcting the layout and refreshing the manifest, `python -m pytest -p no:cacheprovider` returned 0 with 144 tests passed and the single existing estimator-version warning. Final logs contain no overfull boxes or undefined references.

## Docker removed from the repository, 23 December 2026 (working tree, not committed)

`Dockerfile.research`, `.dockerignore` and `docs/WSL_DOCKER_DIAGNOSIS.md` were deleted. Earlier sections of this record and other documents still name them as history. The Dockerfile as used is at [commit c0438af](https://github.com/ArjunCodess/PRISM/blob/c0438af/Dockerfile.research) (blob `0ff6af5d788b47528d78ed819ece1b2355c3d086`, unchanged up to `3fc54e6`).

**Which recorded results came from the container.** Both reports below are kept unchanged. Neither records an image digest itself, so it is written here:

- Base image: `python:3.14.0-slim-bookworm@sha256:d13fa0424035d290decef3d575cea23d1b7d5952cdf429df8f5542c71e961576`, plus `libgomp1` and the pins in `experiments/release-requirements.txt`.
- `experiments/refit_linux.json`: hosted run 51012691381, produced inside that container.
- `experiments/xplat_linux_ci.json`: hosted run 51134971406, produced inside that container.

The logs of both runs showed this base digest when read on 23 December 2026. `experiments/refit_linux_wsl.json` did not use Docker.

**What replaces it.** `refit.yml`, `xplat.yml` and `r4-refit.yml` now run natively on `ubuntu-24.04` with CPython 3.14.0, and run their refits in a new network namespace in place of `docker run --network none`. This is a new environment (the runner's glibc and CPython build differ from the container's), so their results may differ. They are uploaded as run artifacts and do not replace either recorded report. None of the three native workflows had been run when this was written.
