# Cross-platform determinism of the FMTS refit

Written 22 December 2026, working tree on top of `4910f23`. Exploratory diagnosis only: no model, analysis setting, shipped archive or report changed. The evidence is in [`experiments/platform_probe.json`](../experiments/platform_probe.json), written by [`scripts/platform_probe.py`](../scripts/platform_probe.py). The tolerance verifier is [`ml/src/platform_tolerance.py`](../ml/src/platform_tolerance.py), reached through `scripts/verify_release.py --tolerance-refit`.

## Bottom line

- **The Linux divergence is not float noise.** In the CI report, 0 of the 1,833 differing float arrays are below 1e-6. 1,753 differ by at least 1e-3, and the other 80 are all the known-clipping Tobit, a SciPy fit that does not use XGBoost. Every element of every floor-probability array differs. The largest raw floor-probability difference is 0.235.
- **Most of it is the operating system, not the CPU.** A Linux refit under WSL2 on the Windows host's own Intel i7-14700K reproduces most of the AMD EPYC CI report: 2,445 of the 2,698 per-array maximum differences are exactly equal, and 64 of 66 archives have the same policy changes.
- **The XGBoost row subsampler behaves differently on the two builds.** With the shipped settings on Windows, each thread count gives a different fit (1, 2, 4 and 8 threads give four different archives). With row subsampling off (`subsample=1`), the fit no longer depends on the thread count. On Linux, 1, 2, 4 and 8 threads give byte-identical ESA archives, and those archives differ from every Windows variant.
- **ESA inputs differ as well.** The ESA feature matrices hash differently on Windows and Linux, in float64 and after the float32 cast that XGBoost applies. Whether the values differ or only the NaN bit patterns do is not known, because the Linux feature dump could not be run (see "Not verified").
- **No fix keeps the frozen protocol.** The cause is inside the XGBoost binaries and the platform maths libraries. The one setting that removes the Windows thread dependence, `subsample=1`, changes the models, so it was not applied. Byte identity remains the standard on one machine. Across platforms, the new tolerance mode measures the agreement, and the recorded Linux refit fails it.

## Environments

| Label | Machine | OS | Python | Packages |
|---|---|---|---|---|
| Windows | i7-14700K, 28 logical CPUs | Windows 10 19045 | CPython 3.14.0 (MSC) in `.venv/r2` | NumPy 2.4.6, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.8.0, XGBoost 3.4.0 |
| WSL | the same i7-14700K | Ubuntu 24.04, WSL2 kernel 6.6.87, glibc 2.39 | CPython 3.14.0 (python-build-standalone, Clang), installed with uv 0.9.5 under `/var/tmp/prism-probe` | the same pins from `experiments/release-requirements.txt`, `--only-binary=:all:`; pip also pulled in `nvidia-nccl-cu13`, as in CI |
| CI | AMD EPYC 9V74, 4 logical CPUs | Debian bookworm image (`Dockerfile.research`), glibc 2.36 | CPython 3.14.0 (GCC 12.2) | as in `refit_linux.json` |

Docker Desktop was present but its engine never started on this host, so the WSL distribution was used instead. The Python build differs from CI (Clang vs GCC). The NumPy, SciPy and XGBoost binary wheels are the same manylinux files.

## 1. What the Linux refit changed

Sources: `linux_ci_refit` (computed from `experiments/refit_linux.json`, SHA-256 `402b9a21…d85c5`) and `linux_wsl_refit` (from the WSL refit, whose archives were kept, so element-level statistics exist). The CI archives were not uploaded, so the CI figures are per-array maxima only.

**Grading of the 4,424 arrays (CI report).** Float arrays: 861 identical, 0 float noise (max < 1e-6), 80 small (1e-6 to 1e-3), 1,753 large (≥ 1e-3). Discrete arrays (sets and coverage flags): 865 identical, 865 differing. The 80 small arrays are the Tobit point prediction and its three continuous set bounds and width in the 20 clipping archives (CI maxima 1.1e-6 to 4.4e-4; Tobit point prediction 1.3e-6 to 3.9e-4). The arrays derived from the persistence forecast are identical everywhere, and so are `event_id` and `y`.

**Element statistics, WSL refit against the shipped Windows archives (66 archives).** "Median over arrays" is the median, across archives, of that archive's maximum or median absolute difference.

| Array | Elements differing | Largest abs. difference | Median over arrays of the max | Median over arrays of the median |
|---|---:|---:|---:|---:|
| raw floor probability | 82,462 / 82,462 | 0.235 | 0.128 | 0.0115 |
| calibrated floor probability | 82,462 / 82,462 | 0.182 | 0.091 | 0.0069 |
| direct regression | 82,462 / 82,462 | 7.04 | 2.89 | 0.249 |
| residual regression | 82,462 / 82,462 | 6.38 | 2.83 | 0.286 |
| mixture mean (uses the conditional regressor) | 77,705 / 82,462 | 4.26 | 1.51 | 0.127 |
| old hurdle | 35,611 / 82,462 | 30.0 | 17.5 | 0 |
| decision hurdle | 60,306 / 82,462 | 23.9 | 2.60 | 0.152 |
| known-clipping Tobit (20 archives) | 22,981 / 24,000 | 3.9e-4 | 6.9e-6 | 1.5e-7 |
| persistence | 0 / 82,462 | 0 | 0 | 0 |

The conditional (non-floor) regressor's predictions are not stored on their own. They enter the mixture mean and both hurdle forecasts. The 30.0 maxima are events that one fit puts at the −30 floor and the other does not.

**Selected policies (65 fitted runs; seed 42's test and official archives share one fit).** 42 runs changed some selection: 19 changed the decision policy and 37 changed the old-hurdle threshold. For a decision policy, the margin is the relative gap between two candidates' validation keys (ESA loss, then decision cost, then non-floor MAE), taken at the first component where they differ, using the shipped Windows candidates.

- Of the 19 changed policies, **11 were within 1%** of the Windows choice on the Windows validation keys (one an exact tie, ten at 0.09% to 0.6%). The other 8 lay 1.3% to 70% behind.
- Of the 46 unchanged policies, 16 also had a runner-up within 1%. The median runner-up margin was 2.1%.
- So the flips concentrate among near ties, but a small margin does not predict a flip, and 8 of 19 flips were not near ties at all.
- With both sides' margins available (WSL refit; the refit's own candidates are needed too), the tolerance mode grades the decision policies as 46 match, 6 near tie (below 1% in both runs) and 13 flip.
- The reports record no validation curve for the old-hurdle threshold, so those 37 changes cannot be graded. The probe records the curve for its two runs. There the best two thresholds lie 2.1% apart (ESA seed 42) and 0.01% apart (simulation seed 42).

**WSL against CI.** Of the 2,698 arrays that differ from Windows, 2,445 have the same maximum difference in both Linux runs. The 253 that do not are all in the 6 ESA archives (XGBoost outputs as well) or in arrays that go through BLAS or an optimizer (the Tobit, and the sigmoid-calibrated probability and mixture mean in some simulation archives). In the 60 simulation archives, the raw XGBoost outputs (raw floor probability, direct, residual, both hurdles) have equal maxima in both Linux runs. The policy changes agree in 64 of 66 archives (ESA seeds 44 and 46 differ) and the metric changes in 32 of 66. Equal maxima do not prove equal arrays, so CPU-independence on Linux is supported for the simulation XGBoost fits, not proved.

## 2. Controlled experiments

`platform_probe.py probe` refits one frozen run per variant, each in a fresh interpreter: ESA seed 42 (frozen split, XGBoost `random_state` 42) and `sim_clipping_mass0.2_drift0_seed42`. Each output is compared with the shipped archive. A variant changes only the listed setting. The one-ULP variant moves 0.1% of the finite float32 training inputs up by one float32 ULP (`numpy.random.default_rng(0)`).

**Windows (`windows_probe`).** Variants with identical archive SHA-256 are grouped. The groups are the same for ESA and simulation, except where noted.

| Variant | Output |
|---|---|
| baseline, baseline repeated, float32 inputs, one-ULP float32 inputs, `OPENBLAS_NUM_THREADS=1` | **Byte-identical to the shipped archives** |
| `n_jobs` 1, 2, 8 (shipped 4) | Three more distinct fits. ESA test raw floor probability: max 0.157–0.175, median 0.0078–0.0090 |
| `OMP_NUM_THREADS=1` (with `n_jobs=4` in code) | Identical to `n_jobs=1`: the environment variable caps XGBoost's threads |
| `tree_method` exact / approx | Distinct fits (different algorithms, as expected) |
| `subsample=1` with 4 or 1 threads | **Identical to each other**: no thread dependence. Differs from shipped |
| `subsample=1, colsample_bytree=1` with 4 or 1 threads | Identical to each other. Differs from shipped |
| `colsample_bytree=1` with 4 or 1 threads (row sampling on) | The 4-thread and 1-thread fits differ in both datasets, so the thread dependence remains. ESA test, 1 thread against 4 threads: raw floor probability max 0.234 / median 0.0090, direct max 5.5 / median 0.30 (all 1,659 elements differ). Both also differ from the shipped archives (ESA 1 thread: official raw floor probability max 0.193, policy changed to `(0.95, 0.75, True)`) |

On one Windows host, changing only the thread count moves the predictions about as far as moving to Linux does. ESA test, Windows `n_jobs=1`: raw floor probability max 0.175 / median 0.0084, direct max 4.9 / median 0.32. Linux baseline: 0.176 / 0.0088 and 5.0 / 0.28. The shipped ESA policy survives 1 and 2 threads on Windows but not 8 threads, approx, or column subsampling off.

**Linux (`linux_probe`, ESA only).** Baseline, a repeat and `n_jobs` 1, 2 and 8 have identical SHA-256. The Linux baseline also equals the WSL full refit's seed-42 arrays. The exact tree method gives a different fit. The WSL probe stopped after these six variants and wrote no report (the cause was not identified; host memory is the likely one). After that, the WSL VM would not start (`Wsl/Service/CreateInstance/CreateVm/E_ACCESSDENIED`, also after `wsl --shutdown`). The simulation variants and the other ESA variants were not run on Linux.

**Windows against Linux.** No Windows variant, single-threaded or with subsampling off, reproduces the Linux XGBoost outputs for either probe run (`windows_probe_vs_linux_refit`). The smallest maximum differences are 5.07 (ESA) and 0.86 (simulation). This compares Windows variants with the Linux baseline settings only. Linux with subsampling off was not run, so whether `subsample=1` alone would make the two platforms agree is unknown.

## 3. Cause: what is established and what is inferred

Established on this hardware:

1. The inputs are the same up to the model. The raw-data SHA-256 values and the normalised fit sources match, and `y`, `event_id` and persistence are identical in all 66 archives.
2. Windows XGBoost 3.4.0 hist fits depend on the effective thread count. The dependence disappears when row subsampling is off. Column subsampling alone does not remove it (simulation).
3. On Linux, the same ESA fit does not depend on the thread count (1, 2, 4, 8) and repeats exactly.
4. Input dtype, a one-ULP float32 perturbation of 0.1% of the training inputs, and the OpenBLAS thread count do not change the Windows fit.
5. The ESA feature matrices (233 columns) hash differently on the two platforms, in float64 and after the float32 cast.

Inferred, consistent with the observations but not tested directly:

- The XGBoost CPU row sampler (read on GitHub `master`, `src/tree/hist/sampler.{h,cc}`; the 3.4.0 tag could not be fetched) splits rows into one chunk per thread. Each chunk's engine is moved to its start with `SimpleSkip(ibegin, …)`, which assumes one engine draw per row. Each row is then drawn with `std::bernoulli_distribution`. How many engine values one draw consumes, and how those values become a Bernoulli outcome, is up to the C++ standard library: libstdc++ on Linux and the MSVC STL on Windows. If MSVC consumes more than one value per draw, the chunk offsets no longer line up and the sampled rows depend on the number of threads, which is what Windows shows. Any difference in how the values are mapped would also make the two platforms sample different rows even with one thread. The MSVC and libstdc++ sources were not inspected.
- The ESA feature difference most likely comes from platform maths in feature construction (`np.linalg.lstsq` at `ml/src/features.py:16`, and `np.log`/`np.sqrt`), or only from NaN payloads. Which column differs, and by how much, is unknown. The simulation inputs are built from the NumPy PCG64 stream with plain arithmetic, and their persistence column is identical, so they are probably identical across platforms. They were hashed only on Windows.
- The small Tobit and sigmoid-calibration differences (≤ 4e-4) are what one expects from different BLAS kernels and libm. They do not depend on `OPENBLAS_NUM_THREADS` on Windows.

## 4. What is under the project's control

| Setting | Effect | Under control? |
|---|---|---|
| `n_jobs=4` (hard-coded in `fmts_review.fit_systems`) | Defines the shipped Windows fit. Any other effective thread count gives another fit on Windows | Yes. Already fixed |
| `OMP_NUM_THREADS` (and possibly fewer than 4 logical CPUs, untested) | Lowers the effective thread count on Windows and so changes the fit | Partly. It belongs to the environment, so a Windows reproduction must leave it unset or at 4 or more; no check enforces this |
| `subsample=0.85` | Source of the Windows thread dependence | Only by changing the frozen hyperparameters, which changes every result |
| `colsample_bytree=0.8`, `tree_method=hist` | Changing them gives another fit | Only by changing the frozen protocol |
| Input dtype, OpenBLAS threads | No effect on XGBoost outputs | Not needed |
| C++ standard library inside the XGBoost wheel, libm, BLAS kernels | Cause of the platform differences | No |

Options that would make a cross-platform refit byte-reproducible all change the protocol, and choosing among them is a release decision. They are: refit with `subsample=1` (cross-platform equality still unverified), draw the row subsample outside XGBoost with a NumPy generator (needs the native training API), or ship one reference set per platform. None was applied.

## 5. Tolerance verification mode

```
python scripts/verify_release.py --strict --tolerance-refit <refit_compare --output-dir> \
    [--atol 1e-6] [--rtol 1e-6] [--min-selection-margin 0.01] [--tolerance-report <path>]
```

The mode is opt-in. Without `--tolerance-refit` the verifier behaves exactly as before. With it, the byte-identity checks of the shipped evidence still run first, and any failure there still fails. After that, every archive in the refit directory is compared with the shipped one:

- float arrays must satisfy `|a − b| ≤ atol + rtol·|b|` (NaN equals NaN);
- `event_id`, `y` and every discrete array must match exactly;
- a changed decision policy passes only when the relative key margin between the two choices is below `--min-selection-margin` in both the shipped report and the refit's report (a margin that cannot be computed fails);
- a changed old-hurdle threshold always fails, because no margin is recorded for it.

Result on the WSL Linux refit, the only Linux refit whose archives exist: **exit 1**. 0 of 66 archives fall within atol = rtol = 1e-6, and also 0 of 66 at atol 0.05. Decision policies: 46 match, 6 near tie, 13 flip. Old threshold: 37 flips. The CI refit cannot be checked this way because its archives were not uploaded. The tolerances state what is accepted. They do not show that the platform difference is small, and here it is not.

## 6. Running the probe on Linux CI (prepared, not run)

`refit.yml` and `Dockerfile.research` were not changed: neither is in this pass's file list. The image copies only `scripts/refit_compare.py`, so `platform_probe.py` and `fit_sensitivity.py` would have to be added to it. Alternatively, the repository can be bind-mounted into the existing image. For example, after the Zenodo step of `refit.yml`:

```
docker run --rm --network none --user "$(id -u):$(id -g)" --env HOME=/tmp \
  --mount "type=bind,src=$GITHUB_WORKSPACE,dst=/research,readonly" \
  --mount "type=bind,src=$RUNNER_TEMP/prism-input,dst=/input,readonly" \
  --mount "type=bind,src=$RUNNER_TEMP/prism-report,dst=/output" \
  --entrypoint python prism-refit scripts/platform_probe.py probe --dataset simulation \
  --output-dir /output/probe --report /output/platform_probe_linux.json
```

`--dataset simulation` needs no data. `--dataset esa` also needs `data/raw/{train_data.zip,test_data.csv,zenodo_4463683.zip}` inside the mounted tree, extracted as `refit_compare.prepare_inputs` does. Then `platform_probe.py compare --left <windows probe dir> --right <linux probe dir>` grades each variant across the platforms. For refit-level checks, `refit_compare.py --output-dir` keeps the archives, so `verify_release.py --tolerance-refit` and `platform_probe.py analyze --candidate-dir` can be run on them. The Linux reproductions in this document come from WSL on the Windows CPU, not from CI.

## 7. Not verified or unknown

- Whether Linux reproduces itself byte for byte on the CI hardware (one CI run). Within WSL it repeats exactly for the ESA probe run.
- Linux probes remain blocked (re-tried 22 December 2026 after disk space was freed): `wsl -d CognateG -- echo hello` and `wsl -d docker-desktop -- echo hi` both fail with `Wsl/Service/CreateInstance/CreateVm/E_ACCESSDENIED` (also after `wsl --shutdown`; `LxssManager` stopped), and `docker info` cannot reach `npipe:////./pipe/dockerDesktopLinuxEngine` although `docker desktop start` reports Docker Desktop as already running. So the Linux simulation variants, Linux with `subsample=1`, and the Linux ESA feature-value dump were not run. The statements above about them stand unchanged.
- Whether Linux simulation fits are thread-invariant, and whether Windows and Linux agree once `subsample=1` is set (the Linux variants were not run).
- Which ESA feature columns differ across platforms, and by how much (WSL failed before the dump; `features_windows.npz` exists only on Windows scratch).
- The MSVC and libstdc++ `bernoulli_distribution` implementations, and the XGBoost 3.4.0 sampler source (only `master` was read).
- Whether the remaining WSL-vs-CI differences in the ESA archives come from the CPU (AVX-512 on Zen 4 vs AVX2), glibc 2.39 vs 2.36, or the Python build.
- Behaviour on Windows machines with fewer than 4 logical CPUs, or other CPUs, and on macOS.

## 8. Commands of this pass

All outputs not listed in §9 went to the session scratch directory, outside the repository. The frozen seeds were unchanged: split and XGBoost seed 42, simulation seed 42, refits seeds 42–46, and the one-ULP perturbation `default_rng(0)`.

| Command | Result |
|---|---|
| WSL: uv 0.9.5 `python install 3.14.0`, `venv`, `pip install --only-binary=:all: -r experiments/release-requirements.txt` | 0. Versions printed as in the table above |
| WSL: `python scripts/refit_compare.py --zenodo-zip data/raw/zenodo_4463683.zip --output-dir /var/tmp/prism-probe/refit-out --report /var/tmp/prism-probe/refit_wsl.json` | 0. 66 of 66 *different*. 1 min 10 s wall. Report SHA-256 `4040c94a…7012`, retained as [`experiments/refit_linux_wsl.json`](../experiments/refit_linux_wsl.json) (summarised in `platform_probe.json`) |
| `.venv/r2`: `python -B scripts/platform_probe.py probe --dataset both --output-dir <scratch>/probe_windows --report <scratch>/probe_windows.json` | First attempt: 14 of 30 variants failed with out-of-memory / "paging file too small" errors while C: had under 20 MB free. Rerun: 0, 30 of 30 fitted |
| `.venv/r2`: `… probe --dataset both --variants no_row_subsample_n_jobs_1 no_column_subsample_n_jobs_1 …` | 3 of 4 fitted. ESA column variant out of memory (also on a separate retry) |
| `.venv/r2`: `python -B scripts/platform_probe.py probe --dataset esa --variants no_column_subsample_n_jobs_1 --output-dir <scratch>/probe_esa_col1 --report <scratch>/probe_esa_col1.json` (22 December 2026, about 18 GB free on C:) | 0. Fitted in 1 min 12 s. Merged with the earlier Windows probe archives and re-assembled with the same `assemble` command as above into `experiments/platform_probe.json`; the only changes are this variant and its derived entries |
| WSL: `… probe --dataset both --output-dir /var/tmp/prism-probe/probe_linux …` | Stopped after 6 ESA variants with no report. The 6 archives were copied and summarised |
| `.venv/r2`: `python -B scripts/platform_probe.py assemble --ci-refit-report experiments/refit_linux.json --wsl-refit-report <scratch>/refit_wsl.json --wsl-refit-dir <scratch>/wsl_refit1 --windows-dir <scratch>/probe_windows --linux-dir <scratch>/probe_linux_partial --report experiments/platform_probe.json` | 0. No fitting; recomputes every figure in §§1–2 |
| `.venv/r2`: `python -B scripts/verify_release.py --strict --tolerance-refit <scratch>/wsl_refit1` (also with `--atol 0.05 --rtol 0`) | 1 and 1, as in §5. Without `--tolerance-refit`: 0, 265 hashes matched |
| `.venv`: `python -m pytest -p no:cacheprovider ml/tests/test_platform_tolerance.py ml/tests/test_verify_release.py` | 0. 118 passed |
| `.venv`: `ruff check` and `ruff format --check` on the new files and `scripts/verify_release.py` | 0 (`test_verify_release.py` was only appended to and is checked, not reformatted) |

## 9. Files

New: `scripts/platform_probe.py`, `ml/src/platform_tolerance.py`, `ml/tests/test_platform_tolerance.py`, `experiments/platform_probe.json`, this document. Changed: `scripts/verify_release.py` (the opt-in tolerance mode) and `ml/tests/test_verify_release.py` (six tests appended). `experiments/platform_probe.json` and this document are now in `REQUIRED_EVIDENCE` and the release manifest.

**Retention (added at integration, 22 December 2026).** The WSL refit report (3.3 MB) is kept as `experiments/refit_linux_wsl.json`, byte for byte (SHA-256 `4040c94a2e73c751ae20614391f8fd6328d6d9fe74c0ab908909d6e62b4e7012`), and `verify_release.py` validates it with the same refit-report checks as `experiments/refit_linux.json`. The 66 WSL refit archives (`wsl_refit1`, about 23 MB), the Windows probe archives (`probe_windows`, about 4 MB; probe diagnostics, not a refit), the partial Linux probe archives, `features_windows.npz` (13 MB) and the intermediate analyze and tolerance reports were **not retained**: they stayed in session scratch, outside the repository, and may be lost. Element-level WSL statistics in §1 and the §5 tolerance result therefore cannot be recomputed from the repository; they are recorded only in `platform_probe.json` and this document. Rerunning §6 regenerates them.
