# A cross-platform deterministic variant of the FMTS fit

Written 22 December 2026, on top of `153ea99`. This is an **additional, separately labelled variant**. The frozen protocol (`ml/src/fmts_review.py`, `experiments/fmts_review.json`), the shipped archives in `ml/artifacts/fmts_review/` and every reported result are unchanged. The variant is in [`ml/src/xplat_fit.py`](../ml/src/xplat_fit.py). It is run by [`scripts/xplat_refit.py`](../scripts/xplat_refit.py) and tested in [`ml/tests/test_xplat_fit.py`](../ml/tests/test_xplat_fit.py). The Windows hash report is [`experiments/xplat_windows.json`](../experiments/xplat_windows.json), and the Linux run is [`.github/workflows/xplat.yml`](../.github/workflows/xplat.yml). Background: [`PLATFORM_DETERMINISM.md`](PLATFORM_DETERMINISM.md).

## Bottom line

- **Byte-identical across Windows and Linux on this host.** Variant `pcg64_rows` refits all 66 archives (6 ESA, 60 simulation). Windows 10 and Linux (Debian bookworm image [`Dockerfile.research`](https://github.com/ArjunCodess/PRISM/blob/c0438af/Dockerfile.research), under Docker Desktop's WSL2 VM) give the same SHA-256 for every array of every archive, the same selected policies and the same Platt coefficients. Linux ran as two reports (simulation, ESA), and 0 of their 4,322 and 902 hash fields differ from the Windows report. The combined archive hash over all 66 archives is `01dda5b9ac0c055a8bdb8680ff40a0b06338eb28dca7e25ba4ce7bfa821047b5` on both. For Linux it was computed with the script's formula from the two reports' archive hashes. Both runs used the **same i7-14700K CPU**. The hosted CI run on different hardware (AMD EPYC 9V74 on an Azure runner, 4 logical CPUs) gives the same result: 66/66 archives, 0 of 5,222 hash fields differ, combined hash `01dda5b9…71b9` again (§2, [`experiments/xplat_linux_ci.json`](../experiments/xplat_linux_ci.json)).
- **No thread dependence.** On Windows, two repeat runs, `--n-jobs` 1, 4 and 8, and `OMP_NUM_THREADS=1` with `--n-jobs 4` all give the same 66 archive hashes. Variant `nosample` with 1 and 8 threads also matches. On Linux, `--n-jobs` 4 matches 1 for the 60 simulation archives.
- **The XGBoost samplers were not the whole story.** Removing all randomness from XGBoost made the 60 simulation archives identical across the two OSes at once. The 6 ESA archives still differed, with a largest difference of 24.6 log10 units in `old_hurdle`. The cause was 11 feature columns, every one of them a `*_slope` trend feature computed with `np.linalg.lstsq` (`ml/src/features.py:16`). The other 222 of the 233 canonical float32 columns were already bit-identical. Recomputing the same OLS slope in closed form with exactly rounded sums removed the last difference.
- **Effect on the headline results: within the platform noise of the frozen fit, not an improvement.** On the official split, `pcg64_rows` selects `(0.95, 0.75, guard)` in place of the frozen `(0.95, 1.0, guard)`. Its challenge loss is 0.6862 (frozen 0.6940, persistence 0.6940), its MAE 4.589 (frozen 4.352), and high-risk recall 0.773 (frozen 0.767). Over the five rotations it never loses to persistence on the challenge loss (the frozen fit does in 2 of 5), but its mean test MAE is 0.26 worse. Variant `nosample` keeps the frozen official policy (loss 0.6940, MAE 4.365) and is worse on seed 45. The variant moves the archives about as far from the shipped fit as moving the frozen fit itself from Windows to Linux does (§4).

## 1. What the variant changes

Every hyperparameter not listed keeps its frozen value: 250/180 trees, learning rate 0.05, depths 4/3, `min_child_weight` 6/5, `reg_alpha` 0.1, `reg_lambda` 2.0, seeds 42–46, the same splits, candidate grid, selection key, old-hurdle threshold grid and conformal sets (the code in `fmts_review` and `fmts_remedies` is reused).

| Frozen | Variant | Reason |
|---|---|---|
| `subsample=0.85` inside XGBoost | `pcg64_rows`: each boosting round draws a row mask with rate 0.85 from `numpy.random.Generator(PCG64(SeedSequence([seed, model])))`. Masked-out rows get gradient and hessian 0, as XGBoost's uniform sampler does. `nosample`: no row sampling | XGBoost's sampler depends on the C++ standard library and on the thread count. PCG64 and `Generator.random` are specified bit for bit |
| `colsample_bytree=0.8` | `1.0` (not emulated) | XGBoost's column sampler is also internal C++ randomness. Emulating it needs one booster per round, which was not attempted |
| `n_jobs=4`, `tree_method` default (`hist`) | `nthread=1` by default, `tree_method="hist"` | Single-threaded by default. Measured not to matter (above) |
| Built-in `reg:squarederror` / `binary:logistic` with `scale_pos_weight` | The same losses as custom objectives (weighted logistic: `w(p−y)`, `max(w·p(1−p), 1e-16)`). Intercept: mean target (`math.fsum`) or log-odds of the weighted floor fraction | XGBoost evaluates `expf` from the platform `libm`. Here `exp`, `log`, the logistic function and the logit are written with IEEE basic operations only (`+ − × ÷`, exact `frexp`/`ldexp`/`rint`). Tests bound the relative error below 5e-16 |
| Platt scaling with scikit-learn `LogisticRegression(C=1e6)` (L-BFGS, BLAS, `tol=1e-4`) | The same objective, `C·Σ logloss + coef²/2`, solved by Newton's method to a relative step of 1e-13, every sum via `math.fsum` | L-BFGS stops early along a path that depends on BLAS rounding. A test matches scikit-learn at `tol=1e-12` to 1e-6 |
| 14 `*_slope` features from `np.linalg.lstsq` | Closed-form OLS slope, `−Σ(t−t̄)(z−z̄) / Σ(t−t̄)²`, with `math.fsum`. Same edge rules (0 for fewer than 2 points or constant times; NaN for non-finite input) | LAPACK/BLAS results differ in the last bits between platforms (measured, §3). On the ESA training table the two slopes agree to 8e-8 relative wherever the slope is not negligible. The NaN patterns are identical |
| Features passed to XGBoost as a DataFrame (cast to float32) | The same float32 cast, done explicitly. NaN made canonical and `−0.0` made `+0.0` | Values XGBoost treats as equal get equal bits |
| Known-clipping Gaussian Tobit (20 simulation archives) | Not fitted | A SciPy L-BFGS baseline, not XGBoost and not part of any policy. It differs across platforms by up to 4e-4 in the frozen fit |

## 2. Determinism results

All runs used the pinned packages (NumPy 2.4.6, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.8.0, XGBoost 3.4.0, CPython 3.14.0): `.venv/r2` on Windows, the [`Dockerfile.research`](https://github.com/ArjunCodess/PRISM/blob/c0438af/Dockerfile.research) image on Linux. Each report holds the SHA-256 of every array (dtype, shape and bytes) of every archive, plus the selected policies, the Platt coefficients, the validation keys of the chosen policy and its runner-up, and the SHA-256 of every canonical float32 feature column. `xplat_refit.py compare` diffs two reports field by field.

| Comparison | Result |
|---|---|
| Windows run against Windows repeat | 66/66 archives, 0/5,222 fields differ |
| Windows `--n-jobs 1` against 4, against 8, against `OMP_NUM_THREADS=1 --n-jobs 4` | 66/66 each, 0 fields differ |
| Windows `nosample`, `--n-jobs 1` against 8 | 66/66 archives (combined `ac1794e8…` both). The 1-thread report predates moving the two float64 feature hashes to `diagnostics`, so `compare` lists those two keys as present on one side only |

| **Linux against Windows, simulation** (`--n-jobs 1`, and Linux `--n-jobs 4`) | **60/60, 0/4,322 fields differ** |
| **Linux CI (AMD EPYC 9V74) against Windows, all 66 archives** (`pcg64_rows`, `--workers 2`, `n_jobs` 1) | **66/66, 0/5,222 fields differ**; combined `01dda5b9…71b9`. The reports differ only in fit times and in the diagnostics below |
| **Linux against Windows, ESA** (5 test rotations and the official split) | **6/6, 0/902 fields differ**, including all 233 canonical feature columns of the training and official tables |
| Same, before the slope fix (frozen `lstsq` slopes) | 0/6 ESA archives identical, 293/904 fields differ. 11 training and 7 official feature columns differ, all `*_slope`. Largest array difference 24.6 (`old_hurdle`); raw floor probability up to 0.144 (seed 44). Simulation 60/60 identical |

The `--n-jobs 8` and `OMP_NUM_THREADS=1` runs and the 1-thread `nosample` run were made before that move. `ml/src/xplat_fit.py` and `ml/src/features.py` hash the same in all these reports and in `experiments/xplat_windows.json` (LF-normalised SHA-256 `7b641ea3…` and `ddb19e31…`).

Identity is claimed for the array bytes, which the hashes cover, not for the `.npz` containers. Checked for `esa_seed42_official_predictions.npz`: two Windows runs made at different times wrote byte-identical files (`43af8bc0…`). The Linux file (`ce97d5ee…`) differs although every array in it is identical. A different zlib build compressing differently is the likely reason; this was not checked.

**Float64 diagnostics.** The report also hashes the variant's feature tables before the float32 cast, outside the `hashes` section. Two float64 columns still differ between Windows and Linux: `normalized_separation` (sums of `sqrt(t² + c²)` over scalar powers) and `log_combined_sigma_det` (`np.sum(np.log(...))`). The official table differs only in `normalized_separation`. Both become bit-identical after the float32 cast on this data. That is expected for last-bit differences, but it is not guaranteed: a value lying on a float32 rounding boundary would still differ. These two columns are the first candidates if another platform diverges. On the CI hardware the float64 diagnostics differ in four ESA columns instead: `derived_miss_distance`, `derived_relative_speed`, `miss_distance_residual` and `normalized_separation` (`log_combined_sigma_det` matches there). All four are bit-identical after the float32 cast, so the canonical feature hashes and every archive still match.

## 3. Root cause of the remaining ESA difference

The first version of the variant changed only the fit (no XGBoost randomness, own gradients, Newton Platt). It made every simulation archive identical across Windows and Linux, so the XGBoost `hist` training itself, with one or more threads, custom gradients and no sampling, reproduces across these two builds. The ESA archives still differed. The per-column feature hashes in the two reports showed why. The 11 training-table columns that differ are `risk`, `relative_speed`, `t_sigma_{r,t,n}`, `c_sigma_{r,t,n}`, `log_t_position_covariance_det`, `log_c_position_covariance_det` and `c_obs_used`, all with `_slope`. These are the only features computed through `np.linalg.lstsq`. All other trend statistics of the same series (`_first`, `_mean`, `_std`, …) were identical. The tree fits magnify these last-bit differences into prediction differences of several log10 units. This confirms the "platform maths in feature construction" hypothesis of `PLATFORM_DETERMINISM.md` §3 for this host, and narrows it to LAPACK least squares. The frozen fit's own Windows–Linux difference contains this input effect as well as the sampler effect. They were not separated for the frozen settings.

## 4. Effect on the results (variant against the shipped frozen fit)

From `experiments/xplat_windows.json` (`summary.headline`, `summary.simulation`), `variant_nosample` from the same command with `--variant nosample`. Frozen values are read from the shipped `ml/artifacts/fmts_review/*.json`. The decision hurdle is the selected policy; L is the ESA challenge loss (high-risk MSE / F2, ∞ if F2 = 0).

**Official split (ESA seed 42, 2,167 events).**

| Fit | Selected policy (threshold, blend weight, guard) | Old-hurdle threshold | L | MAE | High-risk recall | F2 |
|---|---|---:|---:|---:|---:|---:|
| Persistence | — | — | 0.6940 | 5.2087 | 0.7667 | 0.7391 |
| Frozen | (0.95, 1.0, True) | 0.15 | 0.6940 | 4.3515 | 0.7667 | 0.7391 |
| `pcg64_rows` | (0.95, 0.75, True) | 0.15 | 0.6862 | 4.5889 | 0.7733 | 0.7436 |
| `nosample` | (0.95, 1.0, True) | 0.15 | 0.6940 | 4.3653 | 0.7667 | 0.7391 |

The other systems keep their frozen pattern. On the official split, direct, residual and mixture-mean regression have F2 ≈ 0 in all three fits. The old hurdle has L = 26.4 (`pcg64_rows`), 42.0 (`nosample`) and 42.3 (frozen).

**Five rotations (ESA test splits, seeds 42–46, 1,659 events each), decision hurdle.**

| Fit | Policies (seeds 42–46) | L per seed | Mean L | Mean MAE | Mean recall | Worse than persistence on L |
|---|---|---|---:|---:|---:|---:|
| Persistence | — | 0.1670, 0.9572, 0.5685, 1.8692, 1.3140 | 0.9752 | 5.0673 | 0.720 | — |
| Frozen | (.95,1,T) (.95,.75,T) (.95,1,T) (.9,.75,T) (.95,.75,T) | 0.1670, 0.9572, 0.5741, 1.8864, 1.3140 | 0.9797 | 4.4791 | 0.720 | 2 of 5 |
| `pcg64_rows` | (.95,.75,T) (.95,.5,T) (.95,.25,T) (.95,.75,T) (.95,.5,T) | 0.1670, 0.9572, 0.5685, 1.8692, 1.3140 | 0.9752 | 4.7388 | 0.720 | 0 of 5 |
| `nosample` | (.95,1,T) (.95,.75,T) (.95,1,T) (.95,1,T) (.95,.5,T) | 0.1670, 0.9572, 0.5741, 1.9035, 1.3140 | 0.9832 | 4.5518 | 0.720 | 2 of 5 |

The persistence MAE is the mean of the five persistence rows (5.0795, 5.1302, 4.9955, 5.0561, 5.0753).

**Simulation (60 runs, test split).** Mean decision-hurdle MAE: frozen 5.379, `pcg64_rows` 5.263, `nosample` 5.519 (persistence 10.375). The selected decision policy equals the frozen one in 45 of 60 runs (`pcg64_rows`) and 40 of 60 (`nosample`).

**Distance from the shipped archives** (all 66 archives; "median max" is the median over archives of the per-archive maximum absolute difference, "median median" likewise):

| Array | `pcg64_rows` median max / median median | `nosample` | Frozen fit, Windows → WSL Linux (from `PLATFORM_DETERMINISM.md` §1) |
|---|---|---|---|
| raw floor probability | 0.128 / 0.0122 | 0.183 / 0.0156 | 0.128 / 0.0115 |
| direct regression | 3.15 / 0.266 | 3.69 / 0.325 | 2.89 / 0.249 |
| decision hurdle | 2.70 / 0.126 | 13.3 / 0.186 | 2.60 / 0.152 |

High-risk calls (prediction ≥ −6) of the decision hurdle flip in 548 of 82,462 archived predictions with `pcg64_rows`, and in 702 with `nosample`.

**Verdict.** Neither variant is better than the frozen fit in a way these data can show. `pcg64_rows` departs from the shipped fit by about as much as the frozen fit departs from itself across platforms or thread counts. It trades the frozen fit's 2-of-5 small challenge-loss losses to persistence for a policy closer to persistence (lower blend weights), and so a higher MAE (+0.24 official, +0.26 mean over rotations). Its 0.0078 official loss gain comes from one more high-risk event caught (recall 0.767 → 0.773), which is not a meaningful difference. `nosample` reproduces the frozen official policy and loss but changes more of the predictions. The rotation-level changes are the same kind of near-tie flips as the frozen fit shows across platforms. For example, the frozen fit refitted on Linux (CI and WSL) selects `(0.95, 1.0, True)` with old threshold 0.2 at seed 45, as `nosample` does. In the WSL refit its L is 1.9035, the value `nosample` reaches. The selected policy is fragile to last-bit changes in the inputs. What the variant adds is that the fragility is now reproducible: one input gives one answer on both OSes and at any thread count.

## 5. How to run

Windows (or any machine; ESA needs `data/raw` or `--zenodo-zip`):

```
.venv/r2/Scripts/python -B scripts/xplat_refit.py run --dataset both --workers 4 \
    --report <dir>/xplat_mine.json [--output-dir <new dir for the .npz archives>] \
    [--variant pcg64_rows|nosample] [--n-jobs N]
.venv/r2/Scripts/python -B scripts/xplat_refit.py compare \
    --left experiments/xplat_windows.json --right <dir>/xplat_mine.json \
    [--left-dir <archives> --right-dir <archives>] [--common-only] [--output <path>]
```

`compare` exits 0 only if every hash field matches. `--common-only` restricts it to runs present in both reports (for example an ESA-only run). With archive directories, it also gives the number of differing elements and the largest absolute difference of each differing array, which is the tolerance measure if byte identity fails somewhere. Output paths inside `ml/artifacts` or `submissions` are refused.

**Linux CI (run 22 December 2026).** Started with `gh workflow run xplat.yml -f variant=pcg64_rows` on `main` at `3517992` ([run 51134971406](https://github.com/ArjunCodess/PRISM/actions/runs/51134971406), conclusion success). The artifact `xplat-linux-pcg64_rows` was downloaded into an empty directory outside the repository. Its report is kept byte for byte as [`experiments/xplat_linux_ci.json`](../experiments/xplat_linux_ci.json) (the `archives/` directory was not kept). `xplat_refit.py compare --left experiments/xplat_windows.json --right <downloaded report>` exits 0 (66/66 archives identical, 0/5,222 hash fields differ), as did the workflow's own comparison step. In that run the job built the digest-pinned [`Dockerfile.research`](https://github.com/ArjunCodess/PRISM/blob/c0438af/Dockerfile.research) image, fetched and verified the Zenodo ZIP (cached, as in `refit.yml`), and mounted the checkout read-only over `/research`. It ran `xplat_refit.py run --dataset both --workers 2 --zenodo-zip …`, then `compare` against `experiments/xplat_windows.json` (a non-blocking step), and uploaded `xplat_linux.json`, `xplat_compare.json` and the `archives/` directory. To repeat it:

```
gh run download <run id> -n xplat-linux-pcg64_rows -D <dir>
python scripts/xplat_refit.py compare --left experiments/xplat_windows.json --right <dir>/xplat_linux.json
```

**The workflow now runs natively.** Since 23 December 2026 `xplat.yml` builds no image. It runs on `ubuntu-24.04` with CPython 3.14.0 and the release pins, and runs the refit in a new network namespace. That is a different environment from run 51134971406 (the container had Debian's glibc 2.36), so a new report is new evidence, not a reproduction of that run, and it does not replace `experiments/xplat_linux_ci.json`. The native workflow had not been run when this was written.

What to compare: `summary.combined_archive_sha256` (Windows `01dda5b9…71b9`), then `hashes.archives.*.array_sha256`, `hashes.selections` and `hashes.inputs.*.canonical_float32_columns`. If an archive differs, the feature column hashes show whether the inputs already differ (and which column). The `diagnostics` section gives the float64 columns and the frozen-slope tables. The `archives/` artifact, together with `--left-dir` from a local Windows run with `--output-dir`, gives the tolerance figures.

The workflow uses `actions/checkout@v7`, `actions/cache@v6` and `actions/upload-artifact@v7`, the versions the working tree's `refit.yml` and `research.yml` use at the time of writing. It never runs on push.

## 6. Not verified

- **More Linux hardware.** The local Windows and WSL Linux runs used one Intel i7-14700K (AVX2, no AVX-512). The CI run used an AMD EPYC 9V74 (Zen 4, AVX-512) and was byte-identical to Windows (§2), so one second CPU family has been checked. Other CPUs, and other CI runner images, have not. The float32 cast absorbs last-bit differences with high probability, not with certainty.
- macOS, ARM, other Windows CPUs, and machines with fewer than 4 logical CPUs.
- Whether XGBoost's float32 margin and histogram arithmetic would differ under another compiler build of the same version (the wheels here are the official 3.4.0 builds).
- Why the Linux `.npz` container bytes differ (§2), and the conformal-interval summaries and bootstrap intervals (not computed by the variant; only the archived arrays and the point metrics are).
- The cause of the frozen fit's ESA input difference on CI hardware. Here it is the `lstsq` slopes. The CI report's frozen-slope diagnostic tables also differ from Windows in 14 (training table) and 12 (official table) of the 233 columns, all of them `*_slope`, which is what the closed-form slope removes.
- Docker Desktop's engine crashed several times during this pass (the host was also running unrelated R jobs, and C: briefly reached 0 bytes free). Every run that completed is reported. The crashed runs wrote no reports and are not used.

## 7. Commands of this pass

Scratch outputs (reports, archives) went to the session scratch directory and are not retained. Only `experiments/xplat_windows.json` is kept.

| Command | Result |
|---|---|
| `docker build --file Dockerfile.research --tag prism-refit .` | 0 (rebuilt once after a Docker crash lost the image) |
| `.venv/r2`: `xplat_refit.py run --dataset both --workers 4 [--output-dir …] --report …` (×3: two scratch runs, then `--report experiments/xplat_windows.json`) | 0. 66 archives, combined `01dda5b9…71b9` each time, about 65–80 s wall |
| `.venv/r2`: the same with `--n-jobs 4`, with `--n-jobs 8`, and with `OMP_NUM_THREADS=1 … --n-jobs 4` | 0. Same combined hash |
| `.venv/r2`: `… --variant nosample [--n-jobs 8]` | 0. Combined `ac1794e8…` both times (`nosample` numbers in §4 come from this run) |
| Docker: `docker run --rm --network none … --mount type=bind,src=<repo>,dst=/research,readonly … --entrypoint python prism-refit scripts/xplat_refit.py run --dataset simulation|esa --workers 1 …` | 0. Simulation combined `ad1eaf28…` (as Windows' simulation subset), ESA combined `f3a0db24…`. Also `--dataset simulation --n-jobs 4`: same |
| `xplat_refit.py compare [--common-only] --left experiments/xplat_windows.json --right <Linux report>` | 60/60 and 6/6 archives identical, 0 differing fields |
| Earlier version (frozen `lstsq` slopes), Windows against Linux | Simulation 60/60 identical. ESA 0/6, 293/904 fields; 11 slope columns |
| `.venv`: `python -m pytest -p no:cacheprovider ml/tests/test_xplat_fit.py` | 16 passed |
| `.venv`: `python -m ruff check` and `ruff format --check` on the three Python files | Clean |
