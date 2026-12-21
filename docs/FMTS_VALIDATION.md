# Validation and reproducibility record

The FMTS review revision is on `main`. The exact FMTS submission is `091d7c49fa74d28405c4cb1c9cfff4b9ab793712`, preserved by annotated tag `fmts-2026-submitted` and the submitted package.

## Offline replay and exploratory analyses

Install `experiments/release-requirements.txt` in a CPython 3.14 environment, then run `python scripts/reproduce.py` from the repository root. The reference environment was CPython 3.14.0 on Windows, with NumPy 2.4.0, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.8.0, XGBoost 3.4.0, and Matplotlib 3.10.8. The replay first runs `python scripts/verify_release.py --strict`. It then runs `python ml/src/atom_shift.py --output <temporary-path>` and `python ml/src/review_budget.py --output <temporary-path>` against the frozen ESA prediction arrays. It compares every JSON field, including split identifiers, counts, undefined values, and bootstrap summaries. Review budget values compare exactly. Atom sensitivity floats use a relative and absolute tolerance of `1e-12` for numerical rounding. A failed verification, analysis, or comparison produces a nonzero exit status. The replay matched both reports in the pinned Windows environment.

| Analysis | Settings and observed result |
|---|---|
| [Fixed review budget](../experiments/review_budget.json) | Within guarded low calls (`log10(Pc) < -6`), the combined rule sums persistence and direct midranks. It breaks ties by ascending event ID and records boundary-tie sensitivity. The budgets are 1%, 5%, 10%, and 20% of all events, rounded down and capped at the candidate count. Five local redraws (42–46) and the official transfer use the same deterministic rule. At the official 10% budget, 216 reviews capture 20 of 35 guarded misses (15 remain), versus 21 with persistence, 18 with direct, and 3.80 expected under uniform allocation. The exact probability that uniform allocation captures at least 20 is approximately `1.68e-11`. |
| [Atom prevalence sensitivity](../experiments/atom_shift.json) | For each of the same six splits, the analysis varies the weight on the observed −30 atom while holding the atom and non-atom MAEs fixed for direct, guarded, persistence, and the old hurdle. The official guarded-versus-direct crossover is 68.0% atom mass, with guarded MAE lower below that point and direct MAE lower above it. The paired 95% bootstrap percentile interval is 64.6–70.8%, based on 1,000 resamples with seed 42 reset per split. The observed official atom mass is 77.2%, where guarded minus direct MAE is +0.841. The five local crossover point estimates range from 57.1% to 61.5%. The report retains undefined draws and crossover status counts. |

The official labels had already been examined, so both analyses are exploratory. Random-allocation tails are unadjusted comparisons against random selection within the same guarded low calls. They do not test one ranking against another, and the overlapping redraws cannot be pooled as independent replicates. The prevalence curves describe how changing mixture weights affects MAE with fixed conditional errors. Conditional errors could change under deployment shift. Both analyses use the last reported risk as their target, and the data do not establish collision truth, the mechanism behind the −30 atom, or calendar and object-pair generalization.

To render the manuscript macros, tables, and figure, run `python scripts/render_audits.py` from the repository root. It reads the two JSON reports plus `esa_seed42.json` to `esa_seed46.json`, `paired_strata.json` and `simulation_aggregate.json`. It writes `paper/audit_results.tex` and `docs/figures/review-sensitivity.png`. The renderer uses no sampling and runs separately from offline replay. Its `--tex` and `--figure` options direct output elsewhere.

## Documentation and manuscript consistency pass, 21 December 2026

These are the current figures. This pass started from commit `0f09786`, changed no model, prediction, report or analysis setting, and ran no refit. It checked every active document and manuscript claim against the saved outputs and the code that made them. The manuscript now has seven pages and the supplement four.

Commands ran in the working tree with the `.venv` interpreter, CPython 3.14.0 on Windows.

| Command | Exit status and result |
|---|---|
| `python scripts/render_audits.py` | 0. A second render to a temporary path matched the shipped TeX and PNG byte for byte. The PNG is unchanged from `0f09786`. |
| `./scripts/compile-paper.ps1` | 0. No overfull boxes or undefined references. The final pages were rendered and inspected. |
| `python scripts/verify_release.py --write-manifest --strict` | 0. 235 hashes matched. The regenerated `release_manifest.json` was unchanged, because no evidence file changed. |
| `python scripts/reproduce.py` | 0. Both analyses matched (seed 42 for the prevalence bootstrap, no random draws for the workload audit). |
| `python -m pytest -p no:cacheprovider` | 0. 272 passed in two parallel parts (83 in `test_fmts_review.py`, 189 in the rest), with the same two dependency warnings as before. |
| `python -m ruff check .` | 0. |
| `git diff --check` | 0. |

Not rerun in this pass: the raw-data refit, the clean export, `mypy`, and the web checks. No code they cover changed, except that `mypy` was not repeated on the extended `render_audits.py`.

### Findings added or corrected

The findings use the saved revision reports and prediction arrays. Tests in `ml/tests/test_render_audits.py` check the manuscript wording against the reports and recompute the redraw tables from the saved predictions. The tests also recompute the redraw-44 non-floor MAE interval from those predictions using 1,000 paired bootstrap resamples with seed 42.

- **Selection.** In all five redraws the guarded candidate ties persistence on validation ESA loss and decision cost, and 37 to 42 of the 70 candidates tie on ESA loss. Non-floor MAE decided. Earlier text said validation ESA loss selected the policy.
- **Redraw losses.** In redraws 44 and 45 the guarded hurdle adds one false high call, so test ESA loss rises from 0.569 to 0.574 and from 1.869 to 1.886. Earlier text said only that every redraw selects a guard. The redraw-44 non-floor interval, [−1.140,0.028], includes zero.
- **Review cost.** Earlier text compared the guarded policy with review (0.158) to persistence without review (0.352). Under the same official category-set rule persistence costs 0.150 and direct regression 0.134, so the guarded policy has no advantage on this proxy.
- **Tail coverage.** Category sets lower the guarded policy's official high-risk coverage from 98.0% to 92.0%. In redraw 46, coverage is 50.0% for direct and 70.0% for guarded. Every high-risk radius equals the largest of 9 to 15 calibration errors.
- **Simulations.** The guarded policy's failures under stationary clipping at mass 0.2 and under structural-atom drift are now reported, as is universal review in all 20 clipping runs.
- **Challenge context.** The 0.694 baseline, the 0.556 winning score, the 12-of-97 count, the residual target and the "−30 or lower" caption were checked against the authors' preprint, [arXiv:2008.03069](https://arxiv.org/abs/2008.03069). The journal version was not compared.
- **Model card.** The 90.4% figure is the share of events accepted. Interval coverage is 90.1%. The 50% bootstrap band covers 26.0% of outcomes, not 25.8%.
- **This record.** The refit section said seed 42 was used for every bootstrap. The paired intervals inside each ESA and simulation report use that run's own seed (42–46). Paired strata and the prevalence audit use seed 42.

### Open items

- **GitHub-hosted Linux run pending.** GitHub rejected `.github/workflows/research.yml` at `0f09786` before any job started. The unquoted install command on line 20 contained `:all: -r`, which YAML read as mapping syntax. The corrected workflow puts the command in a YAML block scalar and still needs its first GitHub-hosted run.
- TODO: refit on a second platform, author verification, and any test that compares one ranking with another.
- The first full test run of this pass had 7 failures, all `OSError`, in tests that write temporary files. The system drive had 1.3 GB free of 586 GB. Low disk space is the likely cause, not a confirmed one. The affected files passed when rerun without code changes, and the complete rerun is the one in the table.

## Raw ESA refit verification

Run `python ml/src/fmts_review.py --config experiments/fmts_review.json --dataset esa` in a separate repository copy after installing `experiments/requirements-fmts-review.txt` under CPython 3.14.0 and staging the three raw inputs listed in [input provenance](../ml/artifacts/fmts_review/input_provenance.json). The config uses seeds 42–46, CPU fits, and the seed-42 fit for official transfer. The runner checks the seed-42 local event IDs against the frozen split manifest. The pinned Windows run reproduced every array in the six ESA prediction archives and matched the three raw SHA-256 digests. The full refit below extends this to the simulations. To check a refit, compare the regenerated `input_provenance.json` with the shipped digest map, then load each matching `esa_*_predictions.npz` with `numpy.load(..., allow_pickle=False)`, check that the array names agree, and use `numpy.testing.assert_array_equal` on each named array.

## Release verification of commit 0f09786, 21 December 2026 (superseded by the section above)

Page and test counts here describe that commit. Sections marked historical below describe the 2 October 2026 revision and are kept as recorded.

The manuscript had six pages and the supplement two. `./scripts/compile-paper.ps1` now ends by running `scripts/write_build_manifest.py`, which refreshes `paper/build_manifest.json` with the compiler version, page counts, and hashes of both sources, both PDFs, `audit_results.tex`, the embedded snippets, and both figures. It refuses to write if a log has overfull boxes or reference warnings, or if a PDF is older than one of its inputs. `verify_release.py` checks those hashes and fails if the paper reads an input or figure that the manifest does not record.

All commands ran on Windows with CPython 3.14.0. "Working tree" uses the versions in `experiments/requirements-fmts-review.txt`. "Export" is a fresh LF checkout of every tracked and new file, run in a separate environment installed from `experiments/release-requirements.txt`.

| Command | Where | Exit status and result |
|---|---|---|
| `python scripts/render_audits.py` | Working tree, export | 0. TeX and PNG identical to the shipped files. |
| `./scripts/compile-paper.ps1` | Working tree | 0. No overfull boxes, undefined references, or rerun warnings. All eight pages were rendered and inspected. |
| `python scripts/verify_release.py --strict` | Working tree, export | 0. 235 hashes matched. |
| `python scripts/reproduce.py` | Working tree, export | 0. Both analyses matched. |
| `python -m pytest -p no:cacheprovider` | Working tree | 0. 263 passed in two parallel parts (132 and 131), with the legacy scikit-learn estimator warning and a Starlette deprecation warning. |
| `python -m pytest -p no:cacheprovider ml/tests` | Export | 0. 259 passed in two parallel parts (132 and 127). The four API tests need FastAPI, which the release pins omit. |
| `python -m ruff check .` | Working tree, export | 0. 51 files linted in each. `submissions` is excluded so that lint cannot rewrite the submitted package. The export sits under an ignored directory, so its run added `--no-respect-gitignore --config 'exclude=["submissions"]'`. |
| `mypy` 2.5.0 on `verify_release.py`, `write_build_manifest.py`, `reproduce.py`, `render_audits.py`, `atom_shift.py`, `review_budget.py` | Working tree | 0 with `--ignore-missing-imports --follow-imports=silent`. Following imports reports four existing errors in `ml/src/evaluate.py` (lines 172–175), which were left alone. |
| `python -m compileall -q -f ml/src apps/api/main.py scripts` | Working tree | 0. |
| `npm run lint`, `npm test`, `npx --no-install tsc --noEmit`, `npm run build` in `apps/web` | Working tree | 0 for each. Two Vitest tests passed. |
| `git diff --check` | Working tree | 0. |

### Full refit

The current code was copied with the raw inputs into an ignored directory, and all five steps ran there: source audit (14 s), ESA (55 s), simulation (50 s), outputs (2 s), and summary (1 s). Each returned 0. Seeds were 42–46 for the ESA redraws and the simulations, seed 42 for the official transfer, and seed 42 for the paired strata. The paired intervals inside each report use that run's own seed. No shipped evidence was overwritten.

- All 66 prediction archives were rewritten by the run and are byte-identical to the shipped files: 6 ESA archives with 384 arrays and 60 simulation archives with 4,040 arrays.
- 74 of 77 JSON reports have identical content. `zenodo_metadata.json` differs only in the order Zenodo returned three communities. `runtime.json` differs only in three source hashes, because the shipped values hash LF files and this checkout has CRLF copies. `artifact_hashes.json` differs in three entries: those two files, and `publisher_reference_checks.json`, whose line endings differ.
- `fmts_review_numbers.tex` and `fmts_review_table.tex` match after line-ending normalization, and `fmts-remedy-decomposition.png` is byte-identical.

### Corrections made during this pass

- The README and this record had the official crossover reversed. Guarded MAE is lower below 68.0% atom mass and direct MAE is lower above it. The manuscript was already correct. A test now ties both statements to the report.
- The supplement now explains why its persistence intervals differ slightly from the paired MAE intervals in the main text, for example [−0.766,−0.340] against [−0.771,−0.342]. The resamples are the same. The main text lets the atom share vary with each resample, and the sensitivity table holds it at the observed value. A test recomputes both.
- The manuscript no longer says that the revision is unpushed. It gives the public merge commit and states that the workload and prevalence audits postdate it.
- The first rebuild after an unchanged render returned 1. `latexmk` skipped `main.tex` because its inputs had the same content, and the manifest step rejected the older PDF. The script now passes `-g`. Release verification and two tests failed until the paper was rebuilt.
- One batch of 13 parallel jobs exhausted the Windows paging file, and several jobs failed while loading libraries. Those results were discarded. Every job in that batch was rerun with at most three at a time, and all returned 0.
- `.gitattributes` now applies LF to all text. Without that rule, a fresh index recorded about 25 unrelated files as line-ending changes.

### Limits

- The workflow commands passed locally on Windows, and the pins resolved to Linux wheels. GitHub rejected the workflow file at `0f09786` before starting a job, so this validation recorded no hosted Linux result.
- The refit was checked on one machine. Byte equality is not claimed for other platforms or package versions.
- `numpy==2.4.0` was yanked from PyPI for a backward compatibility bug. It is kept because it is the recorded runtime, and exact pins still install it.
- The `fmts-2026-submitted` tag exists only in the author's local repository. The commit it names is in the public history of `main`.
- A refit reproduces the recorded numbers. It does not add independent evidence or replace author verification.

## Original revision commands (historical, 2 October 2026)

Run commands from the repository root. The experiments use `experiments/fmts_review.json`, seeds 42–46, CPU models, and the versions in `experiments/requirements-fmts-review.txt`. Raw data downloads are ignored by Git; hashes are in `input_provenance.json`. All new research outputs are separate from deployed artifacts.

| Command | Exit status and result |
|---|---|
| `python scripts/audit_fmts_sources.py` | 0. Official release, raw archive, metadata and nine DOI lookups audited. One Crossref DOI lookup returns 404 and has an explicitly recorded publisher fallback. |
| `python ml/src/fmts_review.py --config experiments/fmts_review.json --dataset esa` | 0. Five local grouped redraws, seed-42 official transfer evaluation, all policies and calibrated sets. Final run asserts original seed-42 split IDs. |
| `python ml/src/fmts_review.py --config experiments/fmts_review.json --dataset simulation` | 0. All 60 mechanism/mass/drift/seed combinations retained, including absent-tail and failed-remedy results. |
| `python ml/src/fmts_review.py --config experiments/fmts_review.json --dataset outputs` | 0. Figure, table and manifest regenerated from JSON. |
| `python scripts/summarize_fmts_revision.py` | 0. Paired stratum intervals, calibration comparison, simulation aggregates and embedded manuscript numbers generated. |
| `python -m pytest ml/tests/test_fmts_review.py -k 'not generated and not saved and not all_simulations'` | 0. Initial 10 algorithm tests passed; three artifact tests deselected before outputs were complete. Existing cache permissions caused a warning; later full runs disable the cache plugin. |
| `python -m pytest -p no:cacheprovider` | 0 on both full runs: initially 74 passed, then 77 passed after manuscript, reference and simulation-consistency checks were added. Legacy API loads an isotonic estimator saved with scikit-learn 1.9.0 into 1.8.0 and emits one version warning. Revision experiments do not deserialize that estimator. |
| `python -m ruff check ml/src/fmts_remedies.py ml/src/fmts_review.py ml/tests/test_fmts_review.py scripts/audit_fmts_sources.py scripts/summarize_fmts_revision.py` | 0 after formatting and import fixes. |
| `git diff --check` | 0. Git reports only its normal LF-to-CRLF notice for the edited supplement. |

## Development attempts and failures (historical, 2 October 2026)

The first source lookup using a direct Python network call failed with exit 1 due to sandbox network restrictions. Authorized elevated retrieval succeeded with exit 0, then the source-audit script completed with exit 0. A raw-document preview initially failed with exit 1 because the terminal encoding could not print a Unicode minus; the escaped-text preview succeeded with exit 0. These were acquisition/inspection failures, not experimental results.

The initial ESA command completed with exit 0 but omitted the legacy eligibility filter, producing a different cohort. That run was rejected before manuscript generation. The filter and exact frozen-split assertion were added, and the same command reran with exit 0 on the correct 8,293-event cohort. No numerical claim in the revision uses the discarded cohort. The simulation command ran twice with exit 0: the second run used the full 19-threshold grid when refitting the prior hurdle, rather than the shorter new-policy grid.

The first summary-generation command failed with exit 1 due to a string-escaping syntax error. The string was corrected; subsequent summary runs completed with exit 0. Initial Ruff checks returned exit 1 for import ordering, unused imports and long lines. `ruff check --fix` resolved imports but still reported long lines; `ruff format` completed with exit 0, and final checks passed with exit 0. These failures are disclosed rather than counted as successful validation.

The built-in `compile_latex_document` tool failed on the pre-edit manuscript, after revision, and during the final build with `Unable to find standard directories for platform`. This is a compiler initialization failure. The existing MiKTeX installation successfully rebuilt both PDFs with `./scripts/compile-paper.ps1`; no TeX distribution was installed. An initial sandboxed invocation returned exit 1 because MiKTeX could not access its user configuration, and an intermediate rebuild returned exit 1 on a transient locked supplement PDF. The final rebuild returned exit 0. The editable source remains open in Codex. The original PDFs remain in the submitted package and Git history. Native tool results do not have shell exit codes.

## Final build before commits (historical, 2 October 2026)

Page and test counts in this section describe that build, not the current one.

The five ESA configurations and all 60 simulations were rerun from the checked-in configuration with exit 0 before committing. Outputs and manuscript summaries were regenerated with exit 0. The full Python suite passed again: 77 tests, with the same legacy estimator-version warning.

| Command | Exit status and result |
|---|---|
| `./scripts/compile-paper.ps1` | 0 using installed MiKTeX: five-page `paper/main.pdf` and one-page `paper/supplement.pdf`. |
| `npm.cmd run build` in `apps/web` | 0: Next.js production build, type checks and static generation. Initial restricted-network attempt returned 1 fetching the Google font; authorized network access succeeded. |
| `npm.cmd run lint` in `apps/web` | 0: generated `.venv` dependencies are excluded from source linting. |
| `npm.cmd test` in `apps/web` | 0: two Vitest tests. Initial sandboxed attempt returned 1 because esbuild could not access the parent directory; authorized execution succeeded. |
| `python -m compileall -q ml/src apps/api/main.py scripts/audit_fmts_sources.py scripts/summarize_fmts_revision.py` | 0: Python sources compile. |

After the completion audit, `python -m pytest -p no:cacheprovider` passed 144 tests with the same single legacy estimator-version warning. The added checks recompute every saved run's model metrics, event IDs, marginal and category coverage in all strata, and exact binomial intervals. They also verify every report hash and the final manuscript/PDF hashes. `python -m ruff check ml/tests/test_fmts_review.py --fix` and `python -m ruff format ml/tests/test_fmts_review.py` returned 0.

All six final PDF pages were rendered with `pdftoppm -r 95 -png` and visually checked for clipping, missing figures, unreadable tables and unresolved citations. Final compiler logs contain no overfull boxes or undefined references. MiKTeX emits a locale fallback notice. `paper/build_manifest.json` records final source/PDF hashes and page counts. No push or pull request had been made at that point. The revision was later merged into `main` through pull request 2 on 2 October 2026.

## Licenses, splits and artifacts

ESA Zenodo release DOI 10.5281/zenodo.4463683 specifies CC BY 4.0 in the retrieved API metadata. PRISM code and generated simulations use MIT. UCI Air Quality was inspected but not downloaded or modeled: its page calls −200 missingness and contains both a CC BY 4.0 license panel and older research-only wording. No claim about a detection floor or resolution of that license inconsistency is made. EPA documentation was inspected, but no EPA data were modeled. Simulation is not a second empirical domain.

The raw archive hash matches the prior provenance, `df1500146705305006ea506eeccc97f5c2e9593928d6650c503c4f5b5529d0bb`. The full raw table has no calendar columns or processing code. All original split IDs are retained on seed 42; each other redraw partitions eligible events. The ordered simulation splitter groups repeated observations and tied timestamps. ESA chronology and object-pair grouping remain unresolved because identifiers are unavailable, not because random IDs are treated as time.

`ml/artifacts/fmts_review` contains:

- `configuration.json`, `runtime.json` and `input_provenance.json` record configuration, source and input hashes and package versions.
- `zenodo_metadata.json`, `verified_references.json`, `publisher_reference_checks.json` and `archive_audit.json` establish source provenance and semantic limits.
- `esa_seed42.json` through `esa_seed46.json` contain splits, parameters, all validation candidates, model metrics and uncertainty. Seed 42 also contains official transfer results.
- `*_predictions.npz` contain per-event truth, prediction, probability and prediction-set components. They use numeric arrays and do not require pickle loading.
- Sixty `sim_*.json` reports preserve negative results and undefined tail metrics. `simulation_summary.json` and `simulation_aggregate.json` retain all combinations.
- `paired_strata.json` contains paired errors within strata, paired coverage differences and calibrated-minus-raw Brier differences.
- `table_manifest.json` hashes the source JSON, generated table and main figure. `artifact_hashes.json` hashes the other JSON artifacts.

The embedded generated snippets in `paper/main.tex` match `fmts_review_numbers.tex` and `fmts_review_table.tex`. Table tests recompute metrics and coverage from saved predictions, check additive decomposition, and verify content hashes. The main figure was visually inspected after generation.

## Statistical intervals and failed remedies

Reported error and cost intervals use 1,000 paired event resamples. ESA intervals omit and count draws with zero F2 or no positive target; conditional-on-defined intervals must not be read as unconditional intervals. Coverage uses exact 95% binomial intervals. Seed standard deviations describe split sensitivity and are not inferential confidence intervals. The manuscript reports selected estimates; complete intervals for all models are in the JSON.

For the selected guarded remedy, overall model-minus-persistence MAE is −0.557 [−0.771,−0.342] locally and −0.857 [−1.017,−0.704] officially. Non-floor differences are −0.764 [−1.397,−0.193] and −1.095 [−1.550,−0.640]. ESA loss differences are zero, with 998 valid local draws and two undefined draws; all 1,000 official draws are valid. Official raw high-risk MAE difference is +0.267 [−0.295,0.781], which does not establish improvement. Local calibrated-minus-raw atom Brier difference is −0.0279 [−0.0361,−0.0201].

Direct-model official high-risk category coverage is 140/150, 93.3% [88.1%,96.8%], versus 24.0% marginal coverage. The selected remedy still accepts nine falsely reassuring official forecasts. Category sets around the prior hurdle require review on every event. The mixture has zero local and official tail recall. Known-clipping simulation can have no tail positives; such runs have undefined ESA scores and are not dropped. The negative-remedy ledger reports these failures and the unresolved −30 rule.

## Documentation cleanup (historical, 2 October 2026)

Redundant manuscript copies and documents repeating the paper were removed at the author's request. The claim audit is consolidated into the response matrix; the submitted package and tag remain unchanged. After fixing references, `./scripts/compile-paper.ps1` returned 0 and both PDFs were rendered and checked. An intermediate supplement had a 0.55-point line overflow; the manifest check rejected it and one premature test run failed against the old build hashes. After correcting the layout and refreshing the manifest, `python -m pytest -p no:cacheprovider` returned 0 with 144 tests passed and the single existing estimator-version warning. Final logs contain no overfull boxes or undefined references.
