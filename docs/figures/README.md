# Figure index

## Current

| Figure | Source command | Inputs | Shows |
|---|---|---|---|
| `fmts-remedy-decomposition.png` | `python ml/src/fmts_review.py --config experiments/fmts_review.json --dataset outputs` | `esa_seed42.json` | Manuscript Figure 1. Local test only: MAE split into −30 and non-floor contributions, with clipped high-risk MSE on nine events. `decision_hurdle` is the guarded policy and `old_hurdle` the refitted prior hurdle. |
| `review-sensitivity.png` | `python scripts/render_audits.py` | `experiments/review_budget.json`, `experiments/atom_shift.json` | Manuscript Figure 2. Official misses captured at each review budget, and guarded minus direct MAE as the −30 mass varies. Exploratory. |
| `round2-floor.png` | `python scripts/render_round2.py` | `experiments/floor_audit.json` (raw release table) | Round 2, exploratory. (a) Share of messages reported at −30 by the risk implied from the released maximum fields, with counts. (b) Implied minus reported risk by scaling-factor band for reports above −30. All 82,484 reports at −30 sit in the last band, where their error cannot be observed. |
| `round2-selector.png` | `python scripts/render_round2.py` | `experiments/selector.json` | Round 2, exploratory. (a) Hard selector minus constant blend, MAE, with 95% intervals, for each ID rotation, the pooled ID blocks, both flux directions and the official transfer. (b) Atom against non-atom MAE for each policy. |

All four are hashed in `paper/build_manifest.json`. The first command also rewrites tables and summaries, so run it in a separate copy of the repository. The round 2 renderer also writes `paper/round2_results.tex`. On 22 December a second render reproduced that TeX and both round 2 PNGs byte for byte, and the research workflow re-renders and compares the TeX (not the PNGs, whose bytes depend on the platform; the tests check the input digest stored in each PNG). Panel (a) of `round2-floor.png` was retitled after review so that it no longer describes a sharp switch: below implied −30 the share reported at −30 is high but below 100%.

## Historical

`python ml/src/plots.py` drew the remaining files from the frozen August 2026 bundle in `ml/artifacts/metrics.json`. They describe the submitted study and the exhibit. They do not show the guarded policy, category sets or audits, and the active manuscript uses none of them.

| Figures | Subject |
|---|---|
| `dataset-flow`, `protocol-flow` | Cohort and split design |
| `model-comparison`, `pred-vs-actual`, `error-anatomy`, `official-test-esa` | Frozen model errors |
| `horizon-decay`, `forecast-horizon` | Skill at 72, 48, 24 and 12 hours. `horizon-decay` also appears in the submitted paper. |
| `feature-ablation`, `feature-ablation-paper`, `feature-importance`, `residual-shap`, `shap-contrast` | Features and attributions |
| `calibration-reliability`, `floor-reliability`, `coverage-calibration` | Probability and interval calibration |
| `abstention-coverage`, `selective-prediction`, `failure-clusters` | Abstention and failures |
| `dilution-probe` | Covariance and maximum-risk probe |

Some of these figures call −30 a reporting floor. The revision treats it as a recorded value whose generation rule is undocumented. Round 2 found the released fields compatible with a hard lower bound on the self-computed risk, which does not identify the producer's rule. `dilution-probe` predates that audit and is not part of it.
