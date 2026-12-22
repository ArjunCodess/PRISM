# ESA data and complete pipeline guide

The data section applies to all PRISM work. The one-command workflow below runs the historical August 2026 pipeline and exhibit. For the current remedies and audits, use the [README](../README.md) and the section on current analyses at the end.

## What is already downloaded

`data/raw/train_data.zip` is the labeled ESA Collision Avoidance Challenge training archive. It contains `train_data.csv` with 162,634 CDM rows, 13,154 event IDs, and 103 columns. This is the file PRISM can use for local training and held-out evaluation.

`data/raw/test_data.csv` is the official 2019 challenge test input. Every row has `time_to_tca >= 2`. The `risk` column is a pre-cutoff snapshot, not the final label.

Final official-test labels were released on 25 January 2021 as Zenodo record 4463683 (DOI `10.5281/zenodo.4463683`). PRISM stores that archive as `data/raw/zenodo_4463683.zip` (gitignored). The scored label is `true_risk` in member `Collision Avoidance Challenge - Dataset/kelvins_competition_data/test_data_private.csv` (one row per event, 2167 events, 150 high-risk). Private CDM fields in that file are not features. The `raw_data/` members are anonymized extracts used by the revision for its archive-semantics audit, not as model features.

`event_id` is independently numbered in Kelvins train and test. Numeric ID overlap does not mean the same conjunction. Features come only from `test_data.csv`; labels are joined on `event_id` after cutoff-safe histories are built.

The download URLs are:

- Training archive: https://kelvins.esa.int/media/public/competitions/collision-avoidance-challenge/train_data.zip
- Official test input: https://kelvins.esa.int/media/public/competitions/collision-avoidance-challenge/test_data.csv
- Official-test labels (Zenodo): https://doi.org/10.5281/zenodo.4463683
- ESA data page: https://kelvins.esa.int/collision-avoidance-challenge/data/

`data/PROVENANCE.md` records the download timestamp, byte size, and checksums for the Kelvins files and the Zenodo zip. Although its extension is `.md`, the content is intentionally machine-readable JSON. Do not commit the zip.

## One-command workflow

From the repository root, run:

```powershell
python main.py
```

The command performs this sequence:

1. Keeps the existing non-empty ESA downloads, or downloads missing files and records their checksums.
2. Loads `train_data.csv` directly from the ZIP without extracting a second 233 MB copy.
3. Normalizes ESA column names, validates the CDMs, and keeps realistic events with a pre-T−48 message and a final update inside T−24.
4. Builds one leakage-safe feature row per event (snapshot, history, covariance trends, encounter-plane geometry, object-type dummies) and creates disjoint train, validation, calibration, and test event sets.
5. Trains persistence, median, Ridge, XGBoost on the T−48 target, high-risk calibration, a 10-model bootstrap ensemble, then runs snapshot-versus-history ablation, multi-horizon evaluation, abstention coverage, failure clustering, and SHAP contrast.
6. Evaluates the untouched local test set, exports SHAP explanations and six curated cases, and saves all frozen artifacts.
7. Generates PNG evaluation graphs in `docs/figures/` and copies JSON into `apps/web/public/` for optional static copies. The Next app does not use those files as a fallback; FastAPI reads `ml/artifacts/`.
8. Runs Ruff, pytest, Vitest, ESLint, TypeScript, and the Next.js production build.
9. Starts FastAPI at `http://127.0.0.1:8000` and the web exhibit at `http://127.0.0.1:3000`. `NEXT_PUBLIC_API_URL` must be set.

The first real-data training run can take several minutes. Later exhibit starts can reuse the artifacts:

```powershell
python main.py --skip-download --skip-train --skip-graphs --skip-checks
```

Useful alternatives:

```powershell
# Prepare and verify everything without starting servers
python main.py --build-only

# Redownload both ESA files even when they already exist
python main.py --force-download --build-only

# Fast pipeline smoke test using generated data
python main.py --source synthetic --synthetic-events 420 --build-only

# Use different local ports and do not open a browser
python main.py --skip-train --api-port 8100 --web-port 3100 --no-browser
```

Do not leave a synthetic retrain in `ml/artifacts/` if you are about to present. The frozen exhibit numbers are from `--source real`.

## Manual stages

Each stage remains independently runnable for debugging:

```powershell
python ml/src/download.py
python ml/src/pipeline.py --source real
python ml/src/plots.py
python -m pytest ml/tests apps/api/tests -q
cd apps/web
npm ci
npm run build
```

Do not extract or edit the original ZIP in `data/raw/`; keeping it unchanged preserves provenance. Generated feature tables belong in `data/processed/`, transient manifests belong in `data/interim/`, trained files belong in `ml/artifacts/`, and evaluation images belong in `docs/figures/`.

## Current analyses

| Analysis | Reads | Writes |
|---|---|---|
| Remedy refit: `ml/src/fmts_review.py` | The three raw files and `experiments/fmts_review.json` | `ml/artifacts/fmts_review` |
| Source audit: `scripts/audit_fmts_sources.py` | Zenodo archive, metadata, DOI records | Audit JSON in the same directory |
| Paired summaries: `scripts/summarize_fmts_revision.py` | Saved predictions and reports | Paired strata, simulation aggregate, manuscript numbers |
| Workload audit: `ml/src/review_budget.py` | Six ESA prediction archives | `experiments/review_budget.json` |
| Prevalence audit: `ml/src/atom_shift.py` | The same six archives | `experiments/atom_shift.json` |
| −30 audit: `ml/src/floor_audit.py` | The raw Zenodo ZIP and `train_data.zip` in `data/raw` | `experiments/floor_audit.json` |
| Selector, fit stage: `ml/src/selector.py --stage fit` | The three raw files and the saved ESA arrays | `ml/artifacts/selector/*.npz` |
| Selector, report stage: `ml/src/selector.py --stage report` | The saved selector arrays only | `experiments/selector.json` |
| Cross-platform refit: `scripts/refit_compare.py` | The Zenodo ZIP, or the three raw files | A comparison report only. Work goes to a temporary directory, and output inside `ml/artifacts` or `submissions` is refused. `experiments/refit_windows.json` is its output on Windows. `experiments/refit_linux.json` is the unmodified report downloaded from the `Linux refit` workflow (run 51012691381) and is required release evidence, never regenerated or edited locally |
| Seed and thread sensitivity: `scripts/fit_sensitivity.py` | The three raw files, `ml/artifacts/split_manifest.json` and `OPENBLAS_NUM_THREADS=1` | `experiments/fit_sensitivity.json` only. Output inside `ml/artifacts` or `submissions` is refused. Exploratory, Windows |
| Offline replay: `scripts/reproduce.py` | Saved evidence only | Nothing in the repository |

The cohort keeps events with at least two messages, one at least two days before closest approach, and a final message less than one day before it. That gives 8,293 events and 233 numeric features. `mission_id` is excluded. The official file has 2,167 events, of which 1,673 end at −30 and 150 are high risk.

The workload and prevalence audits and the selector report stage need only saved arrays, so they run without the raw downloads. The −30 audit and the selector fit stage need the raw files. The refit needs all three raw files and writes over tracked evidence, so run it in a separate copy.

## Where the exhibit code lives

Geometry features live in `ml/src/features.py`. The T−48 ensemble lives in `ml/src/pipeline.py` and `ml/src/inference.py`. Abstention rules live in `ml/src/abstention.py`.
