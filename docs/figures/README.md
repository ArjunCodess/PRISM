# Figure index

## Current

| Figure | Source command | Inputs | Shows |
|---|---|---|---|
| `fmts-remedy-decomposition.png` | `python ml/src/fmts_review.py --config experiments/fmts_review.json --dataset outputs` | `esa_seed42.json` | Manuscript Figure 1. Local test only: MAE split into −30 and non-floor contributions, with clipped high-risk MSE on nine events. `decision_hurdle` is the guarded policy and `old_hurdle` the refitted prior hurdle. |
| `review-sensitivity.png` | `python scripts/render_audits.py` | `experiments/review_budget.json`, `experiments/atom_shift.json` | Manuscript Figure 2. Official misses captured at each review budget, and guarded minus direct MAE as the −30 mass varies. Exploratory. |

Both are hashed in `paper/build_manifest.json`. The first command also rewrites tables and summaries, so run it in a separate copy of the repository.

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

Some of these figures call −30 a reporting floor. The revision treats it as a recorded value with an unresolved generation rule.
