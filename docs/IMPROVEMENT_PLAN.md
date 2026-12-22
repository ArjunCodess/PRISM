# PRISM evidence upgrade

## Status, 21 December 2026

The original plan is kept unchanged below. A, B and C are on `main` at commit `0f09786`.

| Part | Status | Result |
|---|---|---|
| A. Fixed workload | Done, exploratory | [Report](../experiments/review_budget.json). At the official 10% budget the combined rank captures 20 of 35 misses, one fewer than persistence alone. Combining ranks is not shown to help. |
| B. Prevalence sensitivity | Done, exploratory | [Report](../experiments/atom_shift.json). Guarded and direct MAE cross at 68.0% atom mass on official events and at 57.1–61.5% on local redraws. |
| C. Offline release gate | Done. Hosted run passed (corrected 22 December) | `verify_release.py` and `reproduce.py` pass locally. GitHub rejected the original workflow at `0f09786`. The corrected workflow then passed every step in [run 50827746315](https://github.com/ArjunCodess/PRISM/actions/runs/50827746315) at `934cb6b` (21 December). That run covers verification, lint, tests and replay, not a refit. See the [validation record](FMTS_VALIDATION.md). |
| Integration | Done | The Windows refit matched all 66 archives. The Linux refit did not: see the round 2 status. The renderer, both PDFs and the manifests are current. |
| Consistency pass | Done, awaiting author review | Added redraw, category-set and simulation tables to the supplement, and reported the negative results that the earlier text left out. |

The refit on a second platform has since run (22 December): it differed in all 66 archives, as the round 2 status below records. Author verification and any test that compares one ranking with another remain open.

## Round 2 status, 22 December 2026

Plan: [IMPROVEMENT_PLAN_R2.md](IMPROVEMENT_PLAN_R2.md), written against `934cb6b`. Files for A, B and C are committed at `c0438af` and were replayed offline by [hosted run 51012690577](https://github.com/ArjunCodess/PRISM/actions/runs/51012690577), which passed and is not a refit. The Linux report [refit_linux.json](../experiments/refit_linux.json) is required release evidence. All results are exploratory. Updated after the Linux refit of 22 December.

| Part | Status | Result |
|---|---|---|
| A. −30 audit | Done | [Report](../experiments/floor_audit.json). The released fields are compatible with a hard lower bound on the self-computed risk. An additive floor, a higher cutoff and a geometry-independent sentinel fit the counts worse. Caveats: 82,484 raw atom messages come from only 10,612 events, post hoc tolerance, large reconstruction error in the band holding the atom, 171 raw (137 training) unexplained non-atom messages, and a selective sentinel is not excluded. **Departures from the plan:** no exact binomial limit and no automatic rule label. Messages within events are dependent, events share signatures, and a selective sentinel is observationally identical to a hard bound, so the report gives counts, shares and assumption-scenario ratios only, with no confidence levels, bounds or statistical rejections. |
| B. Blocked selector | Done | [Report](../experiments/selector.json). No demonstrated advantage over always using safeguarded direct, the ungated baseline: pooled difference −0.006 [−0.029,0.016]. Flux blocks and official transfer agree. Pooled over the blocks the guarded policy has worse recall (39 against 47 of 66) and ESA loss (1.135 against 0.804) than persistence, all of the recall gap from rotation 4. ID blocks are arbitrary partitions, neither chronological nor independent, and flux blocks are not chronological. The ID-order diagnostic and the pooled 200-shuffle summary were added to the report on 22 December. |
| C. Pin and refit | Windows byte-identical, Linux different | [Windows report](../experiments/refit_windows.json): `numpy==2.4.6`, 66 of 66 archives byte-identical on one machine. [Linux report](../experiments/refit_linux.json), [run 51012691381](https://github.com/ArjunCodess/PRISM/actions/runs/51012691381) at `c0438af`: the job succeeded and all 66 archives differ (2,698 of 4,424 arrays; selected policy changed in 42; 4 of 6 ESA). Job success is not fit agreement, and no cause is identified. The refit covers the frozen FMTS protocol, not the selector fit or the offline replay. An exploratory XGBoost seed and thread sensitivity ([report](../experiments/fit_sensitivity.json), Windows) shows the official ESA-loss tie is not stable across seeds: 7 ties, 11 worse, 2 better over 20 seeds; see the validation record. |
| D. Documents | Done, awaiting author review | The manuscript, supplement, `paper/round2_results.tex` and both round 2 figures are rendered by `scripts/render_round2.py` from the saved JSON, and corrected after review on 22 December. `verify_release.py` covers the round 2 JSON and selector arrays, `reproduce.py` replays the selector report, `paper/build_manifest.json` hashes the round 2 TeX and figures, and the research workflow re-renders and compares the TeX. The release manifest was refreshed in the final build verification. |
| E. Verification, commits, push | Done through the hosted `research` run; the final build refreshes the release hashes | The final build verification on 22 December refreshed the release manifest (263 hashes), rebuilt both PDFs, passed the full local suite (408 research and 4 API tests), Ruff, mypy on the new modules, the web checks, actionlint, `reproduce.py` and an offline check without raw files, and reran the floor audit, selector fit and report and the strict Windows refit in scratch directories with byte-identical results ([validation record](FMTS_VALIDATION.md)). The hosted `research` run passed at `c0438af` and the Linux refit has run (C above). Author verification remains open. |

Plan decisions 2 and 3 are in B: the implied-risk ablation and the flux blocks. Neither helped. The `.venv` cleanup (decision 1) belongs to the lead, and its status is not recorded here.

## Original plan

The reported risk at the last update is the target. Neither collision truth nor the recording mechanism is identified. Freeze the existing fits and splits. Treat new analyses as exploratory because official labels have already been examined. Redraws overlap and cannot serve as independent replicates. No calendar or object-pair generalization claim is possible.

## A. Fixed workload benchmark

Own ml/src/review_budget.py, ml/tests/test_review_budget.py and experiments/review_budget.json. Rank only guarded low calls using an outcome-blind combination of persistence and direct ranks. Compare both single-score ablations and random expectation at 1, 5, 10 and 20 percent of all events. Report residual misses, tie handling, and exact random-allocation tail probabilities for five redraws and official transfer. Use the official 10 percent comparison as the focal descriptive contrast. Verify with synthetic edge cases, outcome permutation and deterministic CLI replay.

## B. Prevalence sensitivity

Own ml/src/atom_shift.py, ml/tests/test_atom_shift.py and experiments/atom_shift.json. Hold conditional errors fixed and vary atom mass. Derive the MAE crossover between direct and guarded forecasts, compare persistence and old hurdle, quantify paired bootstrap uncertainty with a fixed seed and retain undefined cases. Verify observed mixture reconstruction, degenerate cases and deterministic CLI replay across all ESA splits. This is a sensitivity calculation, not a transport guarantee.

## C. Offline release gate

Own scripts/verify_release.py, ml/tests/test_verify_release.py, experiments/release*, .github/workflows/research.yml and .gitattributes. Pin test dependencies, cover prediction arrays and reports with SHA-256, handle Git line endings, fail on missing or altered inputs, and run offline verification and research tests in CI. Verify with corruption tests and a clean checkout. Keep network audit and raw refits separate.

## Integration by lead

Own remaining files. Run the pinned CPU workflow with seeds 42 through 46, compare regenerated evidence, and provide a single command for offline replay. Generate a paper figure and results from A and B, document commands, provenance and limits in README and validation notes, retain the active article format and preserve the submitted archive. Check Python tests and lint, web tests, types and build, compile both PDFs, refresh manifests and verify from a clean export.
