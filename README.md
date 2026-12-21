# PRISM

PRISM forecasts later reported conjunction risk from information available 48 hours before closest approach. The target is a reported `log10(Pc)` estimate, not a collision outcome. This is a research prototype, not flight software.

The current manuscript is [paper/main.tex](paper/main.tex), with the rebuilt [main PDF](paper/main.pdf) and [supplement PDF](paper/supplement.pdf). The exact FMTS submission is commit `091d7c49fa74d28405c4cb1c9cfff4b9ab793712`, preserved by annotated tag `fmts-2026-submitted` and the package in `submissions/fmts_2026`.

| Material | Status | Where |
|---|---|---|
| FMTS submission | Historical, unchanged | `submissions/fmts_2026` |
| Exhibit model, API and website | Historical, frozen August 2026 | `ml/artifacts/*.json`, `apps/`, [model card](docs/model-card.md) |
| Remedy revision | Current, saved October 2026 and refitted identically on 21 December 2026 | [ml/artifacts/fmts_review](ml/artifacts/fmts_review) |
| Workload and prevalence audits | Current, exploratory, 21 December 2026 | [review budget](experiments/review_budget.json), [atom sensitivity](experiments/atom_shift.json) |

## Findings

"Guarded" means the validation-selected guarded hurdle, named `decision_hurdle` in the files. The refitted prior hurdle is `old_hurdle`. Its scores differ from the frozen exhibit hurdle's (local MAE 2.188 against 2.109) because it is a refit.

**What improved.** On the original 1,659-event local test, the guarded hurdle reduces non-floor MAE from 4.073 to 3.309 and ties persistence at ESA loss 0.167. On 2,167 official events, non-floor MAE falls from 4.287 to 3.192, a paired difference of −1.095 with 95% interval [−1.550,−0.640], and ESA loss ties at 0.694. Outcome-category conformal sets raise direct regression's official high-risk coverage from 24.0% to 93.3%. They use the category of each candidate outcome, not the unseen true category.

**What did not.**

- ESA loss never improves. The official tie equals the published last-known-risk baseline, and the winning challenge entry scored 0.556. In redraws 44 and 45 the guarded hurdle adds one false high call and is slightly worse than persistence (0.574 against 0.569, and 1.886 against 1.869).
- ESA loss did not select the policy. On validation the selected candidate ties persistence on ESA loss and decision cost in all five redraws, so non-floor MAE decided.
- Raw high-risk forecasts are not shown to improve. The official paired difference is +0.267 [−0.295,0.781].
- With category sets, the guarded hurdle reviews 30.0% of official events, accepts nine falsely reassuring forecasts, and has proxy cost 0.158. The same sets around persistence review 26.8%, also accept nine, and cost 0.150. Around direct regression they cost 0.134.
- Category calibration rests on 9 to 15 high-risk events. Direct regression's high-risk coverage ranges from 50% to 100% across redraws. Both redraws at 100% send about 90% of events to review.
- The mixture mean, direct, residual and prior hurdle have zero local high-risk recall. Category sets around the prior hurdle send every event to review.

**Exploratory audits.** At the official 10% review budget (216 events), the combined rank surfaces 20 of 35 guarded misses and leaves 15. Persistence alone surfaces 21, direct alone surfaces 18, and random review of guarded low calls would surface 3.80 in expectation. Holding conditional errors fixed, the guarded forecast has lower official MAE than direct below a −30 atom mass of 68.0% (paired bootstrap 95% interval 64.6–70.8%), and direct has lower MAE above it. At the observed 77.2% mass, guarded minus direct MAE is +0.841. Official labels had already been examined, the redraws overlap, and the crossover depends on the fixed-error assumption. No test compares one ranking with another.

**Simulations.** Sixty controlled runs test known recording mechanisms and drift. The structural-atom and missing-update runs use identical data under two interpretations. The guarded hurdle fails in some settings, including stationary clipping at mass 0.2, where its mean MAE is 4.825 against 1.375 for direct regression.

## What is new and what is standard

Boosted trees, two-part and mixture models, Tobit regression, sigmoid calibration, split and category-conditional conformal sets, paired bootstrap intervals, hypergeometric tails and prevalence reweighting are all established methods. PRISM introduces no estimator, metric or theorem.

The additions are specific to this benchmark:

- an audit of the released archive's −30 value, whose generation rule stays unresolved
- a comparison of known remedies that keeps the failures
- a fixed-workload audit of the guarded policy's misses
- a prevalence audit of where the MAE ordering reverses
- saved per-event evidence with hash checks and an offline replay

No systematic search for earlier uses of the two audits was made, so no priority is claimed.

## Limits

There is one empirical archive. ESA's public release has no calendar timestamps or object-pair IDs, so chronological and pair-grouped validation are not possible. No second empirical domain or pretrained temporal foundation model is tested. The intended paper positioning is aerospace.

## Documentation

- [Validation record](docs/FMTS_VALIDATION.md): commands, seeds, exit statuses, artifacts, intervals and known gaps
- [Response matrix](docs/FMTS_REVIEW_RESPONSE_MATRIX.md): reviewer concerns, old and revised claims, and claim-to-evidence links
- [Improvement plan](docs/IMPROVEMENT_PLAN.md): status of the audits and release gate
- [Figure index](docs/figures/README.md): which figures are current and which are historical
- [Data guide](docs/data-guide.md) and [provenance](data/PROVENANCE.md)
- [Model card](docs/model-card.md), [deployment guide](docs/deploy.md) and [product requirements](prd.md): the historical exhibit

## Tools

| Command | Purpose |
|---|---|
| `python scripts/reproduce.py` | Verify hashes, then replay both audits offline |
| `python scripts/verify_release.py --strict` | Check every recorded evidence, figure and PDF hash |
| `python ml/src/review_budget.py` | Write the workload audit (exact counts, no random draws) |
| `python ml/src/atom_shift.py` | Write the prevalence audit (seed 42, 1,000 resamples per split) |
| `python scripts/render_audits.py` | Render [paper/audit_results.tex](paper/audit_results.tex) and [the audit figure](docs/figures/review-sensitivity.png) from saved reports |
| `./scripts/compile-paper.ps1` | Build both PDFs, then refresh `paper/build_manifest.json` through `write_build_manifest.py` |
| `python -m pytest -p no:cacheprovider` | Run all Python tests |

## Offline replay

From the repository root, install the [pinned dependencies](experiments/release-requirements.txt) in a CPython 3.14 environment, then run the replay. The reference run used CPython 3.14.0 on Windows.

```powershell
python -m pip install -r experiments/release-requirements.txt
python scripts/reproduce.py
```

Once dependencies are installed, the replay runs offline. It verifies the release hashes first, then regenerates both analyses from saved predictions in a temporary directory and compares them with the shipped JSON. The prediction arrays, reports, and figures stay untouched. Rendering is a separate step that reads saved reports and draws no random numbers.

GitHub rejected the workflow at commit `0f09786` before any job started. The corrected workflow still needs its first GitHub-hosted Linux run. See the [validation record](docs/FMTS_VALIDATION.md).

## Raw-data refit

Use a separate copy of the repository because the refit and output commands write to paths within that copy. Use CPython 3.14.0 and [the recorded refit pins](experiments/requirements-fmts-review.txt). Place `train_data.zip`, `test_data.csv`, and `zenodo_4463683.zip` in `data/raw` and check their SHA-256 hashes against [input provenance](ml/artifacts/fmts_review/input_provenance.json). [Data provenance](data/PROVENANCE.md) describes acquisition. `python ml/src/download.py` acquires the original Kelvins files, and `python scripts/audit_fmts_sources.py` audits metadata and can download the Zenodo archive if missing. Both acquisition steps require internet access.

```powershell
python -m pip install -r experiments/requirements-fmts-review.txt
python ml/src/fmts_review.py --config experiments/fmts_review.json --dataset esa
python ml/src/fmts_review.py --config experiments/fmts_review.json --dataset simulation
python ml/src/fmts_review.py --config experiments/fmts_review.json --dataset outputs
python scripts/summarize_fmts_revision.py
```

The config uses CPU models and seeds 42–46. The runner checks that seed 42 reproduces the frozen split IDs and uses its fit for official transfer. On 21 December 2026 a full refit on the recorded Windows runtime reproduced all 66 shipped prediction archives (6 ESA, 60 simulation) byte for byte and matched all three raw input hashes. That shows determinism on one machine, not independent replication.

## Historical exhibit

The FastAPI and Next.js exhibit still serves the frozen pre-revision model bundle in `ml/artifacts`. The new remedies are research outputs and are not deployed. `python main.py` runs the original pipeline and exhibit. It is not the revision command, and without `--skip-train` it can regenerate the legacy artifact bundle. See the [data guide](docs/data-guide.md) for its options.

## License and authorship

The evaluated ESA Zenodo release is CC BY 4.0. PRISM code and generated simulations use the repository's MIT license. Arjun Vijay Prakash is the sole listed author and reports no funding or conflicts. Codex assisted with research, code, execution, artifacts, and writing. Claude Code assisted with the audits' rendering, tests and description and with documentation consistency. Independent author verification and prior AI-use history remain pending.
