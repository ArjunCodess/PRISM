# PRISM evidence upgrade

## Status, 21 December 2026

The original plan is kept unchanged below. A, B and C are on `main` at commit `0f09786`.

| Part | Status | Result |
|---|---|---|
| A. Fixed workload | Done, exploratory | [Report](../experiments/review_budget.json). At the official 10% budget the combined rank captures 20 of 35 misses, one fewer than persistence alone. Combining ranks is not shown to help. |
| B. Prevalence sensitivity | Done, exploratory | [Report](../experiments/atom_shift.json). Guarded and direct MAE cross at 68.0% atom mass on official events and at 57.1–61.5% on local redraws. |
| C. Offline release gate | Works locally, hosted run pending | `verify_release.py` and `reproduce.py` pass locally. The corrected workflow still needs its first GitHub-hosted run after GitHub rejected the original workflow. See the [validation record](FMTS_VALIDATION.md). |
| Integration | Done | Refit matched all 66 archives. The renderer, both PDFs and the manifests are current. |
| Consistency pass | Done, awaiting author review | Added redraw, category-set and simulation tables to the supplement, and reported the negative results that the earlier text left out. |

TODO, not run: CI on Linux, a refit on a second platform, author verification, and any test that compares one ranking with another.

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
