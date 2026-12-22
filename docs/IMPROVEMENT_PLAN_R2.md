# PRISM round 2 plan

Written 21 December 2026 against `934cb6b` on `main` (clean, up to date with origin). Round 1 is recorded in [IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md), which also holds the round 2 status. The plan text is kept as written; departures and amendments are marked *Departure* or *Amended 22 December* where they occur.

## Where round 1 left us

- No review ranking has a consistent advantage. At the official 10% budget persistence captures 21 of 35 misses, the combined rank 20 and direct 18.
- With conditional errors held fixed, guarded and direct MAE cross at 68.0% atom mass on official events.
- The −30 generation rule is recorded as unresolved.
- The release has no calendar timestamps or object-pair IDs.
- A refit reproduced all 66 archives on one Windows machine, using the yanked `numpy==2.4.0`.
- The docs said the hosted Linux run was pending. **That was out of date at the time** (this plan's opening state; the Linux refit has since run and differed, see `FMTS_VALIDATION.md`). [Run 50827746315](https://github.com/ArjunCodess/PRISM/actions/runs/50827746315) passed every step at `934cb6b`. It covers verification, lint, tests and replay, not a refit.

## Rules for every part

- Every number comes from an executed command, recorded with its seed. Negative results stay in.
- All labels, local and official, were examined in round 1. Everything here is exploratory. Official results are descriptive only and never select anything.
- The target is a later reported risk, not a collision outcome.
- Do not edit `ml/artifacts/fmts_review`, `experiments/fmts_review.json`, `ml/src/fmts_review.py`, `ml/src/fmts_remedies.py` or `submissions/`. Hashes and the 66-archive comparison depend on the first four.
- Each part edits only its own files. A, B and C do not commit or push.
- At most three heavy processes at once. Thirteen exhausted the paging file in round 1.

## Planning probes

These runs tested feasibility only. They used throwaway scripts that are not in the repository, so **no number in this section may be cited in the paper until A or C reproduces it with committed code**.

**The −30 atom looks like a hard lower bound.** For a short encounter with locally constant density, scaling the covariance by `k` gives `P(k) = (C/k)·exp(−m²/2k)`, which peaks at `k* = m²/2`. The reported risk then follows from two released fields:

`implied = max_risk_estimate + log10(k*) + (1 − k*)/ln 10`, with `k* = max_risk_scaling`

| Probe, 162,634 training messages (no random draws) | Result |
|---|---|
| Implied minus reported, 95,394 non-atom messages | Median −0.002, 5th to 95th percentile −0.158 to 0.002 |
| Same, within 0.5 / within 1.0 | 98.0% / 99.0% |
| Atom messages with implied risk ≤ −30 | 99.999% of 67,240; the largest is −29.9997 |
| Atom final messages with implied risk ≤ −30 | All 8,349 |
| Non-atom messages with implied risk ≤ −30 | 137, unexplained |
| Separate recomputation from position, velocity, covariance and span | Median error −0.004, 68.1% within 0.5; 98.4% of atom messages ≤ −30 |
| Reported values just above −30 | Reach −29.9996; 823 in [−30,−29) and 865 in [−29,−28), so no gap |

**Event IDs carry no visible order.** Over 8,293 eligible events, Spearman correlation with ID is at most 0.015 in magnitude for F10, F3M, SSN, AP, mission, risk and miss distance. Lag-1 autocorrelation is at most 0.018. *Amended 22 December:* the committed diagnostic (`event_id_order` in `experiments/selector.json`) recomputes only the final report and F10: Spearman correlation with ID rank 0.015 and −0.009, lag-1 rank correlation −0.007 and −0.016. The other probe variables were not recomputed and are not cited. Low correlation in a few variables does not make arbitrary ID partitions independent, so the probe's conclusion that ID blocks behave like random draws is withdrawn.

**High-risk events are scarce.** Ten equal ID blocks hold 4 to 13 each, 66 in total. The original local test has nine.

**A non-yanked NumPy works.** `numpy==2.4.6`, with every other pin unchanged, reproduced all 66 archives byte for byte: 4,424 arrays, seeds 42–46, CPython 3.14.0 on Windows. ESA took 49 s and simulation 45 s, run side by side.

**One download is enough for a refit.** The Zenodo zip contains `train_data.zip` and `test_data.csv`, and both match the hashes in `input_provenance.json`.

## Machine limits

| Resource | State | Consequence |
|---|---|---|
| CPU, RAM | i7-14700K with 28 threads, 32 GB, about 15 GB free | All fits are CPU jobs of about a minute. No GPU is needed. |
| Disk | 1.3 to 2.0 GB free of 586 GB | **The main constraint.** Round 1 had `OSError` test failures at 1.3 GB free. |
| Docker | Installed, engine stopped | Do not build locally. Build on GitHub Actions. |
| WSL | Only `docker-desktop` and two distributions named for other projects | Leave them alone. Linux evidence comes from Actions. |

### Cleanup, awaiting approval

Nothing has been deleted. All four are ignored by Git.

| Path | Size | Contents not held elsewhere |
|---|---|---|
| `.venv/refit` | 379.2 MB | Bytecode, plus two regenerated JSON files |
| `.venv/final-refit` | 379.6 MB | Six small logs and scripts, plus three regenerated JSON files (19 KB together) |
| `.venv/release-env` | 510.2 MB | Nothing written by hand; it rebuilds from `release-requirements.txt` |
| `.venv/base.zip` | 18.3 MB | None; all 296 files are in Git objects |

Of each refit copy, 344.1 MB is a raw-data copy whose hashes match `data/raw`. Every other file was compared with the repository's Git objects.

- **Recommended:** delete all four, which frees about 1.29 GB. First copy the `final-refit` logs, `run_refit.sh` and `steps.txt` somewhere safe if they are wanted.
- **Smaller option:** delete only the two `data/raw` copies, which frees about 688 MB.
- Keep the rest of `.venv`. It is the working interpreter. `.venv/compare_refit.py` stops working once `final-refit` is gone, and C replaces it.

## A. What the archive says about −30

**Owns:** `ml/src/floor_audit.py`, `ml/tests/test_floor_audit.py`, `experiments/floor_audit.json`

**Question:** which explanations of −30 do the released fields contradict, and how much of the atom could each still explain?

| Explanation | What it predicts | Evidence against it |
|---|---|---|
| Hard lower bound, `max(−30, computed)` | Implied risk ≤ −30 on atom rows; no distortion just above −30 | Atom rows implied well above −30 |
| Additive floor, `log10(P + 1e−30)` | Reported values bend upward near −30, to −29.70 when P = 1e−30 | Reported equals implied in [−30,−28] |
| Higher cutoff recoded to −30 | An empty gap above −30 | Continuous counts down to −30 |
| Missing-update or default sentinel | Atom rows unrelated to geometry; unchanged geometry; more missing fields | Implied ≤ −30 far more often than the base rate |

Steps:

1. Compute the implied risk above and the direct geometry version on the Zenodo raw table and the Kelvins training table. Report them separately, because their rows overlap.
2. Geometry version: rotate the chaser covariance into the target frame, project onto the encounter plane, and use `(t_span + c_span)/2` as the combined radius. State the assumptions (near-circular target, short encounter, density constant over the body) and report failures.
3. Measure reconstruction error on non-atom rows, by risk band and by `k* < 1` against `k* ≥ 1`. That error sets the tolerance for atom rows.
4. Report contradiction counts at tolerances 0, 0.1, 0.5 and 1.0, for all messages and for final messages.
5. Bound a sentinel that is independent of geometry. If `q` is the share of all rows with implied risk ≤ −30, such rows contradict the bound with probability `1 − q`. Combine that with an exact binomial upper limit on the observed contradictions. Repeat with one message per event, because messages within an event are dependent. *Departure:* the audit reports no binomial limit. Messages within an event are dependent and distinct events share risk and maximum signatures, so independent binomial trials do not describe the rows, and a selective sentinel produces the same data as a hard bound, so no limit could identify the rule. The JSON gives counts, shares and ratios to the detection share under stated assumption scenarios, none of them a bound.
6. List and characterise the non-atom rows with implied risk ≤ −30. Do not drop them.
7. Report transitions into and out of the atom, and missingness by stratum.

**Allowed conclusion:** whether the released fields are consistent with a hard lower bound on the self-computed risk, with a bound on the exceptions (*Departure:* no bound is given; see step 5). **Not allowed:** that the producer's code is known, that the true collision probability is known, or that a sentinel applied only to already negligible rows is excluded. No released field can separate that last case.

**Acceptance**

- Tests build synthetic archives for all four explanations, and the audit labels each correctly, including a mixed case with a known sentinel share. *Departure:* the audit assigns no automatic rule label, for the same reasons of dependence and non-identifiability. The tests check each explanation's signature on synthetic archives instead, including a mixed case whose ratio tracks the known sentinel share and a selective sentinel that gives a zero ratio although present.
- A unit test checks the implied-risk formula against a numerically maximised `P(k)`.
- Row and atom counts equal those in `archive_audit.json`.
- Two runs give identical JSON. Runtime is under a minute (the probes took about 6 s each).

```powershell
.venv/Scripts/python.exe ml/src/floor_audit.py --output experiments/floor_audit.json
.venv/Scripts/python.exe -m pytest -p no:cacheprovider ml/tests/test_floor_audit.py
```

## B. Blocked stress tests and a conditional selector

**Owns:** `ml/src/selector.py`, `ml/tests/test_selector.py`, `experiments/selector_config.json`, `experiments/selector.json`, `ml/artifacts/selector/*.npz`

**Question:** direct wins on atom events and guarded wins off the atom. Can a predicted atom probability choose between them well enough to beat simple baselines?

### Splits

- **ID blocks, primary.** Sort the eligible event IDs and cut them into 20 contiguous blocks. For each of five rotations, take 4 blocks for test, the next 3 for calibration, the next 4 for validation and the other 9 for training. This keeps the 45/20/15/20 shares. The five test sets are disjoint and cover all 8,293 events, so all 66 high-risk events are scored once.
- **Validation is halved.** Two blocks (V1) fit the sigmoid and the guarded policy. The other two (V2) fit only the selector. Round 1 used the same validation events for everything.
- **Flux blocks, secondary.** Because IDs carry no order, ID blocks are not a real shift. Order events by the F10 value in the last message before the cutoff, keep ties together, train on one end and test on the other, in both directions. Events with no F10 go to training. This is a covariate shift, not chronology. Do not map F10 to dates.
- **Original redraws 42–46 and official transfer, descriptive.** Refit, assert that direct and guarded equal the shipped arrays exactly, then apply a selector fitted on the full validation set. State that this validation set is reused.

### Policies

All policies share one safeguard: where persistence, guarded or direct is at least −6, keep the guarded forecast. High calls then never change, so ESA loss, recall and unreviewed cost equal the guarded policy's **by construction**. Say so, and do not present it as a finding.

| Policy | Rule | Fitted on V2 |
|---|---|---|
| Persistence, guarded, direct | As in round 1 | Nothing |
| Safeguarded direct | Direct with the safeguard | Nothing |
| Global selection | The one policy above with the lowest V2 MAE | One choice |
| Constant blend | `w·direct + (1−w)·guarded` | `w` in 0, 0.1, …, 1 |
| **Hard selector, primary** | Direct if `p(x) ≥ τ`, else guarded | `τ` in 0, 0.05, …, 1, plus "never" |
| Plug-in selector | Same, with `τ` set to the V2 crossover mass | Two conditional MAE gaps |
| Propensity blend | `w = p(x)^γ` | `γ` in 0.5, 1, 2, 4 |

`p(x)` is the calibrated atom probability that `fit_systems` already returns. Ties go to the simpler rule.

### Ablations

- Uncalibrated `p(x)`
- `p(x)` shuffled within the test block (seed 42)
- True atom label in place of `p(x)`, as an upper limit that cannot be deployed
- **Implied-risk features (needs the lead's agreement; recommended).** Add A's implied risk and its margin below −30, computed only from messages before the cutoff. A reported −30 hides how far below the bound an event sits, and these two values recover that. Report it as a feature ablation, never as the primary result.

### Decision rule, fixed before running

- **Primary contrast:** pooled MAE over the 8,293 held-out events, hard selector minus constant blend. Also report it against safeguarded direct and global selection. Beating guarded alone proves little, because direct already has the lower MAE at this atom mass.
- **Claim an improvement only if** the 95% interval lies below zero against all three, and non-atom MAE is not shown to be worse than safeguarded direct's. Otherwise report no demonstrated advantage.
- **Uncertainty:** 2,000 paired event resamples, seed 42, stratified by rotation. They are conditional on the fits, and the training sets overlap. Show each rotation beside the pooled value.
- **Also report** atom and non-atom MAE, `p(x)` Brier score, ESA loss, selection frequency, and category-set coverage and review share from the untouched calibration blocks.

**Implementation:** `fit_systems(parts, cfg)` loops over every entry in `parts`. Passing V1 as `validation` and V2 as an extra `selector` entry needs no change to the frozen code, and extra numeric columns enter the features automatically. Reuse `mondrian_quantiles`, `prediction_set`, `set_covered` and `point_report`.

**Acceptance**

- Tests show that splits are disjoint and complete, changing calibration or test labels never changes a fitted choice, high calls equal guarded on every split, and both endpoints of every grid reproduce their baseline.
- On synthetic data with an informative `p(x)` the selector wins. With a shuffled `p(x)` it does not.
- `selector.json` recomputes from the saved arrays without refitting.
- `--stage fit` takes about two minutes or less. `--stage report` takes under a minute.

```powershell
.venv/Scripts/python.exe ml/src/selector.py --config experiments/selector_config.json --stage fit
.venv/Scripts/python.exe ml/src/selector.py --config experiments/selector_config.json --stage report --output experiments/selector.json
.venv/Scripts/python.exe -m pytest -p no:cacheprovider ml/tests/test_selector.py
```

## C. Runtime pin and cross-platform refit

**Owns:** `experiments/release-requirements.txt`, `scripts/refit_compare.py`, `ml/tests/test_refit_compare.py`, `experiments/refit_windows.json`, `experiments/refit_linux.json`, `Dockerfile.research`, `.dockerignore`, `.github/workflows/refit.yml`

1. Pin `numpy==2.4.6` in `release-requirements.txt`. Stay on 2.4.x, the line that was tested. Leave `requirements-fmts-review.txt` unchanged as the historical record of the original runtime.
2. Write `refit_compare.py`. Import `fmts_review`, point its `OUT` at a new directory, run the ESA and simulation datasets as two processes, and compare with the shipped files. No repository or raw-data copy is needed, because those two modes write only to `OUT`. Never run `--dataset outputs` this way, because it writes into `paper/` and `docs/`. Refuse an output path inside `ml/artifacts`.
3. Accept `--zenodo-zip`. Extract the two Kelvins files from it after checking all three hashes.
4. Report a level for each archive: byte-identical, arrays equal, or different. For differences give the maximum absolute difference, whether the selected policy and high calls match, and the metric changes. Record platform, CPU and package versions.
5. Exit nonzero for missing archives, or for different events, targets or array names. Numerical differences on another platform are results to report, not failures to hide. Add `--require-identical` for the Windows check.
6. `Dockerfile.research`: official Python 3.14 slim image pinned by a digest looked up at build time, the pinned requirements, no data in the image, and `refit_compare.py` as the entry point.
7. `refit.yml`: manual trigger only, with read-only permissions. Build the image on `ubuntu-latest`, download and cache the Zenodo zip, run the comparison and upload the JSON.

**Acceptance**

- Windows, new environment from the new pins: 66 of 66 archives compared, with the result recorded whatever it is. The probe predicts all byte-identical.
- `pip install --dry-run` resolves the pins, and no pinned version is yanked on PyPI. Check them all, not only NumPy.
- Corruption tests cover a changed value, a missing archive, a renamed array and a wrong raw hash.
- Linux stayed "not run" until E triggered the workflow. `refit_linux.json` is the downloaded workflow output and is never written by hand. (Outcome, 22 December: run 51012691381 at `c0438af`, 66 of 66 archives different.)

```powershell
uv venv --python 3.14.0 .venv/r2-env
uv pip install --python .venv/r2-env/Scripts/python.exe --only-binary :all: -r experiments/release-requirements.txt
.venv/r2-env/Scripts/python.exe scripts/refit_compare.py --require-identical --report experiments/refit_windows.json
.venv/r2-env/Scripts/python.exe -m pytest -p no:cacheprovider ml/tests/test_refit_compare.py
```

The new environment needs about 510 MB, so the cleanup must come first.

## D. Paper, documents and CI

**Owns:** `paper/`, `README.md`, all of `docs/` except this file, `scripts/render_audits.py`, `scripts/verify_release.py`, `scripts/reproduce.py`, `scripts/write_build_manifest.py`, their existing tests, `experiments/release_manifest.json`, `.github/workflows/research.yml`

Starts once A, B and C have delivered their JSON.

1. Render new tables and macros from the JSON only. Add one two-panel figure: reported against implied risk near −30, and selector MAE differences with intervals.
2. If A confirms the probe, replace "mechanism unresolved" with the bounded statement in part A, in the abstract, section 2, limitations, response matrix and README. Keep the producer's rule as undocumented. Rows describing the 2 October revision stay as history.
3. Report the selector under the decision rule above, whichever way it falls. *Amended 22 December after review:* say that ID blocks are arbitrary partitions, not chronology, and that an arbitrary partition does not imply independence.
4. Cover the new JSON and arrays in `verify_release.py`. Add the selector report to `reproduce.py`. The floor audit needs raw data, so offline replay checks its hash only.
5. Correct the "hosted run pending" text in the README, validation record and round 1 status table, citing run 50827746315.
6. Update the refit instructions to the new pins and `refit_compare.py`.
7. **Template:** no conference template file is tracked. `iaa-conference-latex-template-and-style-guide/` holds one ignored log file. Keep the current article format and do not recover anything.

**Acceptance:** a second render is byte-identical; tests tie each headline number in the paper and README to its JSON; both PDFs build with no overfull boxes or undefined references, and every page is inspected.

```powershell
.venv/Scripts/python.exe scripts/render_audits.py
./scripts/compile-paper.ps1
.venv/Scripts/python.exe scripts/verify_release.py --write-manifest --strict
.venv/Scripts/python.exe scripts/reproduce.py
```

## E. Verification, commits and push

Owned by the lead. No new content.

1. Confirm that `git status` shows only planned files and that `ml/artifacts/fmts_review` and `submissions/` are unchanged.
2. Run the checks below, with tests in two parallel parts. The baseline is 272 passing tests.
3. Commit in order: A, B, C, D, then manifests. Push `main` and wait for the `research` workflow.
4. Run `gh workflow run refit.yml`. The file must be on `main` first. Download the JSON, commit it as `experiments/refit_linux.json` with the matching text and refreshed manifests, and push again.
5. If Linux differs, publish the measured differences. Do not loosen the comparison. (Done: Linux differed, and the differences are in `experiments/refit_linux.json` and the manuscript supplement.)

```powershell
git diff --stat 934cb6b -- ml/artifacts/fmts_review submissions
.venv/Scripts/python.exe -m ruff check .
.venv/Scripts/python.exe -m pytest -p no:cacheprovider ml/tests/test_fmts_review.py
.venv/Scripts/python.exe -m pytest -p no:cacheprovider --ignore ml/tests/test_fmts_review.py
.venv/Scripts/python.exe scripts/verify_release.py --strict
.venv/Scripts/python.exe scripts/reproduce.py
git diff --check
```

## Order

1. Approve the cleanup.
2. Run A, B and C in parallel. B's implied-risk ablation uses the formula above and does not wait for A.
3. D, then E up to the first push.
4. Linux refit, then the final evidence commit.

## Out of scope

Chronological or object-pair validation, recovery of calendar dates, a second empirical dataset, temporal foundation models, a Tobit fit to ESA data, changes to the deployed exhibit, and any change to the submitted packages. Independent author verification stays open.

## Decisions for the lead

1. **Cleanup:** approve the full option? C's new environment is not safe without it.
2. **Implied-risk ablation in B:** include it? Recommended.
3. **Flux blocks in B:** include them? Recommended, because ID blocks alone do not test a shift.
