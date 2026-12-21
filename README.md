# PRISM

PRISM forecasts later reported conjunction risk from information available 48 hours before closest approach. The target is a reported `log10(Pc)` estimate, not a collision outcome. This is a research prototype, not flight software.

The FMTS review revision is on `main`. The exact submission is commit `091d7c49fa74d28405c4cb1c9cfff4b9ab793712`, preserved by annotated tag `fmts-2026-submitted` and the package in `submissions/fmts_2026`. The active manuscript is [paper/main.tex](paper/main.tex), with the rebuilt [main PDF](paper/main.pdf) and [supplement PDF](paper/supplement.pdf). Both revised PDFs compile with MiKTeX.

## Revised evidence

Known censoring, mixture, decision-aware selection, and conformal methods supply the background. The revision adds a conjunction benchmark extension, not a new general statistical framework. Its observed −30 atom appears in the released raw archive, but ESA's public documentation and release do not establish its computation or export rule. Treating it as proven latent censoring would be unsupported.

On the original 1,659-event local test, the validation-ESA-selected guarded hurdle reduces non-floor MAE from 4.073 to 3.309 while tying persistence at ESA loss 0.167. On 2,167 official events, non-floor MAE falls from 4.287 to 3.192 while ESA loss ties at 0.694. The official paired non-floor difference is −1.095 with 95% interval [−1.550,−0.640]. Equal challenge score reflects preserved class calls and the official scoring clip; raw high-risk forecasting improvement is not established.

Outcome-category conformal inversion raises direct-model official high-risk coverage from 24.0% to 93.3%. It uses the category of each candidate outcome, not the unseen true category. The selected hurdle's sets review 30.0% of official events and still accept nine falsely reassuring forecasts. The calibrated mixture retains zero local high-risk recall, and category sets around the old hurdle require universal review. These failed remedies are reported alongside the gains.

Five ESA event redraws and 60 controlled simulation runs test sensitivity and known recording mechanisms. Simulations use ordered event splits and remain mechanism evidence. ESA's public raw release has no calendar timestamps or object-pair IDs, so true calendar validation is unresolved. No second empirical domain or pretrained temporal foundation model is claimed. The intended paper positioning is aerospace.

At the official 10% review budget (216 events), the combined rank surfaces 20 of 35 guarded misses and leaves 15. Persistence alone surfaces 21, direct alone surfaces 18, and random review of guarded low calls would surface 3.80 in expectation. Holding conditional errors fixed, the guarded forecast has lower official MAE than direct below a −30 atom mass of 68.0% (paired bootstrap 95% interval 64.6–70.8%), and direct has lower MAE above it. At the observed 77.2% mass, guarded minus direct MAE is +0.841. Both analyses are exploratory because official labels had already been examined. The redraws overlap, and the crossover depends on the fixed-error assumption. [Review budget report](experiments/review_budget.json) · [Atom sensitivity report](experiments/atom_shift.json)

## Revision artifacts

- [Review response matrix](docs/FMTS_REVIEW_RESPONSE_MATRIX.md) records the supplied concerns, revised claims, and remaining evidence gaps.
- [Validation record](docs/FMTS_VALIDATION.md) lists commands, exit statuses, licenses, artifacts, and intervals.
- [Machine-readable outputs](ml/artifacts/fmts_review) contain input and source hashes, splits, predictions, sets, per-model metrics, paired intervals, and simulation results.

The main figure decomposes total MAE into population-weighted atom and non-atom contributions, with the high-risk metric separately visible. It is generated from the same JSON as the manuscript table.

## Offline replay

From the repository root, install the [pinned dependencies](experiments/release-requirements.txt) in a CPython 3.14 environment, then run the replay. The reference run used CPython 3.14.0 on Windows.

```powershell
python -m pip install -r experiments/release-requirements.txt
python scripts/reproduce.py
```

Once dependencies are installed, the replay runs offline. It verifies the release hashes first, then regenerates both analyses from saved predictions in a temporary directory and compares them with the shipped JSON. The prediction arrays, reports, and figures stay untouched. `python scripts/render_audits.py` is a separate rendering step that reads the reports and writes [paper/audit_results.tex](paper/audit_results.tex) and [the audit figure](docs/figures/review-sensitivity.png).

## Raw-data refit

Use a separate copy of the repository because the refit and output commands write to paths within that copy. Use CPython 3.14.0 and [the recorded refit pins](experiments/requirements-fmts-review.txt). Place `train_data.zip`, `test_data.csv`, and `zenodo_4463683.zip` in `data/raw` and check their SHA-256 hashes against [input provenance](ml/artifacts/fmts_review/input_provenance.json). [Data provenance](data/PROVENANCE.md) describes acquisition. `python ml/src/download.py` acquires the original Kelvins files, and `python scripts/audit_fmts_sources.py` audits metadata and can download the Zenodo archive if missing. Both acquisition steps require internet access.

```powershell
python -m pip install -r experiments/requirements-fmts-review.txt
python ml/src/fmts_review.py --config experiments/fmts_review.json --dataset esa
python ml/src/fmts_review.py --config experiments/fmts_review.json --dataset simulation
python ml/src/fmts_review.py --config experiments/fmts_review.json --dataset outputs
python scripts/summarize_fmts_revision.py
```

The config uses CPU models and seeds 42–46. The runner checks that seed 42 reproduces the frozen split IDs and uses its fit for official transfer. On 21 December 2026 a full refit on the recorded Windows runtime reproduced all 66 shipped prediction archives (6 ESA, 60 simulation) byte for byte and matched all three raw input hashes. See the [validation record](docs/FMTS_VALIDATION.md) for the analysis settings and comparison procedure.

## Historical exhibit

The existing FastAPI and Next.js exhibit still serves the frozen pre-revision model bundle in `ml/artifacts`. New remedies are research outputs and are not deployed. Legacy evidence remains available at the submitted commit and in `submissions/fmts_2026`. `python main.py` runs the original pipeline and exhibit; it is not the remedy-revision command and can regenerate the legacy artifact bundle.

The evaluated ESA Zenodo release is CC BY 4.0. PRISM code and generated simulations use the repository's MIT license. Arjun Vijay Prakash is the sole listed author and reports no funding or conflicts. Codex assisted with research, code, execution, artifacts, and writing; independent author verification and prior AI-use history remain pending.
