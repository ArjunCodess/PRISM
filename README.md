# PRISM

At a 5% review budget on ESA's Collision Avoidance Challenge official test, a history ranking found 84 high-risk events against 70 for persistence. A post-hoc audit attributes 11 of the 14 additional finds to reordering existing alerts. The matched latest-message snapshot already found 80, all among existing alerts. This is a secondary, unadjusted contrast, not one of the three frozen hypotheses.

The official test had 178 alerts for 109 review slots. On development, all 308 alerts fit in their folds' 415 slots, leaving room to review potential escalations. PRISM measures both effects on archived forecasts of the final reported `log10(Pc)`, using the challenge's two-day cutoff.

## Current result

The tested history models did not establish an advantage on development. All three headline intervals include zero, and all Holm-adjusted p-values are 1.0. This is no demonstrated advantage, not evidence of equivalence. Every evaluation label had been examined before the [protocol](docs/R4_PROTOCOL.md) was frozen, so the study is retrospective and exploratory.

Development events: 8,293, of which 66 end high risk (final risk at least −6).

| | Question | Result | Difference (95% interval), p | Verdict |
|---|---|---|---|---|
| H1 | Does a tuned cascade on the latest risk beat persistence on ESA loss? | 0.839 against 0.804 | +0.035 (−0.054, +0.130), 0.47 | Not supported |
| H2 | Does ordered history beat that cascade? | 0.874 against 0.839 | +0.035 (−0.179, +0.250), 0.74 | Not supported |
| H3 | Does a history ranking find more high events at 5% review? | 51 against 53 of 66 | −2 (−6, +3), 0.63 | Not supported |

H2 changes both the input and the forecasting procedure. The shared-learner comparisons give ordered-history loss differences of −0.170 [−0.524, +0.093] versus the latest-message snapshot, −0.086 [−0.479, +0.221] versus order-free history, and −0.002 [−0.117, +0.138] versus latest risk with cadence. The snapshot excludes event and mission identifiers. Among shuffle controls, seed 12 gave 0.9493 versus 0.9599 for order-free history, but the three shuffled models also found no fewer high events than the unshuffled one (54, 53, 53 against 51), so no contribution of chronology is demonstrated.

- **Few events carry these contrasts.** H1 rests on one event (8767); without it the difference is −0.001.
- **The one positive signal is fragile and depends on the review setting.** On the official test (2,167 events, 150 high) the history ranking finds 84 high events at 5% review against 70 for latest risk (+14, +2 to +21, unadjusted p = 0.021). Reweighted to development prevalence the recall difference is +0.020 (−0.033, +0.047).
- **Other horizons.** At landmarks from 96 to 24 hours, no history model has a demonstrably lower loss than persistence.
- **Guarantees are costly and local.** With half the development events for calibration, a sequential test certifies at most 10% of high events unreviewed (95% confidence) at a latest-risk threshold of −15, which reviews 30% of events. The primary Bonferroni rule has too few positives (35 against 49 to 54 needed). Such a bound assumes exchangeability, which does not hold between development and the official test: 0.8% of events end high in one and 6.9% in the other.

Across 20 repeated five-fold partitions of the same events, with full inner selection and refitting, ordered history minus the refitted cascade ranged from −0.142 to +0.624 in loss (median +0.172, sample SD 0.184) and favoured history in 4. Its loss exceeded persistence's in 19. The history ranking minus latest risk ranged from −8 to +1 high events (median −2, sample SD 2.18): more in 1 partition, the same in 2, fewer in 17. The [per-partition report](experiments/r4/history_refits.json) is committed; the per-event forecasts are not. Regenerate both with `python scripts/refit_r4_history.py --output-dir NEW_DIRECTORY --workers 4` using `experiments/requirements-fmts-review.txt` and the checksum-verified ESA files.

Negative final `time_to_tca` occurs for 331 development targets and 97 official targets. The challenge paper and data description do not explain it. Excluding these targets without refitting keeps the loss ordering of persistence, tuned cascade and ordered history and the review ordering of history against persistence. Two secondary loss comparisons reverse: ordered history against latest risk with cadence in development, and persistence against latest risk with cadence on the official test. Run `python scripts/audit_r4_selection.py` to reproduce the post-hoc audit from committed forecasts, and add `--check-raw` to compare the saved labels with the checksum-verified ESA files.

Zerrouki et al. study Transformer-based CDM trajectory forecasts on the Kelvins archive. Equivalence of metrics and splits with the challenge comparison remains unverified. [Acta Astronautica, 249, 1175–1186](https://doi.org/10.1016/j.actaastro.2026.08.013).

Numbers and their sources are in [R4_RESULTS.md](docs/R4_RESULTS.md); later choices and failed experiments are in [R4_DEVIATIONS.md](docs/R4_DEVIATIONS.md).

## Papers

| Version | Files | For |
|---|---|---|
| Extended paper and supplement, with author details | [main.pdf](paper/main.pdf) ([source](paper/main.tex)), [supplement.pdf](paper/supplement.pdf) | Full account |
| SciEval, anonymised, ICLR 2027 style | [workshop4.pdf](paper/workshop4.pdf) ([source](paper/workshop4.tex)) | [SciEval](https://science-of-eval.github.io/) |
| Conference, anonymised, IAA SpaceAI short-paper format | [conference.pdf](paper/conference.pdf) ([source](paper/conference.tex)), [abstract text](paper/spaceai-abstract.txt) | [IAA SpaceAI 2027](https://www.iaa-spaceai.org/call-for-papers/) |
| Extended paper, anonymised, TMLR format | [tmlr.pdf](paper/tmlr.pdf) ([source](paper/tmlr.tex), built from `main.tex`) | TMLR; [style file licence](paper/tmlr_LICENSE.txt) |

The anonymised versions withhold the repository link; this public repository still carries the same title, which a double-blind venue may care about. Published challenge scores appear beside these only where loss and events match, and the protocols differ.

`conference.tex` uses `IAAConference.sty`, the organisers' style file. It states no licence, so it is not in this repository. To rebuild `conference.pdf`, download the [LaTeX template and style guide](https://www.iaa-spaceai.org/downloads/iaa-conference-latex-template-and-style-guide.zip) from the [conference call for papers](https://www.iaa-spaceai.org/call-for-papers/) and copy `IAAConference.sty` into `paper/` (the build here used SHA-256 `34dbc42f9936728fe916e8929ebeca4cec5435ac37ac8648b65435bea8669709`). Without it, `compile-paper.ps1` skips the conference version and keeps the tracked PDF.

The [SciEval call](https://science-of-eval.github.io/) lists a 1 February 2027 deadline, double-blind review, and 4–8 main-text pages, with an LLM disclosure outside that limit. Install the [ICLR 2027 template kit](https://github.com/ICLR/Master-Template/tree/master/iclr2027) locally by copying `iclr2027_conference.sty` and `iclr2027_conference.bst` into `paper/`. Without the style, the build keeps the tracked workshop PDF. The IAA abstract is also due 1 February 2027 and needs the author's details in the official Word template before submission.

The exact FMTS submission is commit `091d7c49fa74d28405c4cb1c9cfff4b9ab793712`, preserved by annotated tag `fmts-2026-submitted` and the package in `submissions/fmts_2026`.

## Quickstart

Requires CPython 3.14 (the reference runs used 3.14.0 on Windows) and, for the papers, a TeX installation with `pdflatex` or `latexmk`. Run from the repository root; PowerShell syntax shown.

```powershell
# 1. Install the pinned environment (use a fresh virtual environment)
python -m pip install -r experiments/release-requirements.txt

# 2. Check that the paper's numbers, tables and figure data match the saved
#    round 4 reports (no raw ESA files, no network)
python scripts/render_r4.py --check

# 3. Run the research tests (the API tests also need requirements.txt)
python -m pytest -p no:cacheprovider ml/tests
```

To cite this software, see [CITATION.cff](CITATION.cff).

## Reproduction commands

| Command | Purpose |
|---|---|
| `python scripts/r4_reproduce.py --check` | Verify round 4 artifact hashes, then replay offline from saved arrays. The landmark replay is listed as not replayed |
| `python scripts/r4_reproduce.py --check --allow-raw --only horizons` | Replay the landmarks, which refits them from `data/raw` |
| `python scripts/r4_verify.py --strict` | Check round 4 artifact hashes only |
| `python scripts/r4_refit.py --smoke` | Exercise the round 4 packages on synthetic data |
| `python scripts/r4_refit.py --local` | Refit round 4 from `data/raw` and compare with the saved outputs |
| `python scripts/render_r4.py` | Write `paper/r4_results.tex`, the four figures and `docs/R4_RESULTS.md` (`--check` compares only) |
| `./scripts/compile-paper.ps1` | Build the five PDFs and refresh `paper/build_manifest.json` |
| `python scripts/verify_release.py --strict` | Check every recorded evidence, document, figure and PDF hash |
| `python scripts/reproduce.py` | Replay the earlier rounds' audits from saved predictions |

The round 4 contract, including what the checks do not cover, is in [R4_REPRODUCTION.md](docs/R4_REPRODUCTION.md). Byte-identical replay of the round 4 reports was checked on one Windows machine. Rebuilt PDFs may not match the recorded hashes, so rerun the release check after compiling.

## Evidence

| Material | Status | Where |
|---|---|---|
| Round 4: cascades, history, landmarks, review queues, transfer | Current, retrospective, exploratory, 23 December 2026 | [experiments/r4](experiments/r4), [arrays](ml/artifacts/r4), records linked under [Documentation](#documentation) |
| Earlier rounds: remedies, −30 audit, selector, seed, alert and platform audits | Exploratory, October to December 2026 | `experiments/*.json`, [ml/artifacts/fmts_review](ml/artifacts/fmts_review), supplement |
| Frozen-protocol refit on Windows | 66 of 66 archives byte-identical on one machine | [report](experiments/refit_windows.json) |
| Frozen-protocol refit on Linux | Reproduced none of the 66 archives | [report](experiments/refit_linux.json), [diagnosis](docs/PLATFORM_DETERMINISM.md) |
| Separately labelled deterministic variant | Byte-identical on Windows and hosted Linux; the frozen fit is unchanged | [record](docs/XPLAT_DETERMINISM.md), [Linux report](experiments/xplat_linux_ci.json) |
| FMTS submission | Historical, unchanged | `submissions/fmts_2026` |
| Exhibit model, API and website | Historical, frozen August 2026 | `ml/artifacts/*.json`, `apps/`, [model card](docs/model-card.md) |

### Earlier rounds in brief

The released fields are consistent with the dominant value −30 being a hard lower bound on the computed risk, though the producer's rule is not identified. No tested learned remedy beat persistence on the challenge loss across refits, seed ensembles, platforms and alert layers. MAE gains depend on how many events sit at −30: holding conditional errors fixed, the guarded forecast has lower official MAE than direct below a −30 atom mass of 68.0% (paired bootstrap 95% interval 64.6–70.8%), and direct has lower MAE above it. At the observed 77.2% mass, guarded minus direct MAE is +0.841. Details are in the supplement.

### Linux reports and CI

The two recorded hosted Linux reports, [refit_linux.json](experiments/refit_linux.json) (run [51012691381](https://github.com/ArjunCodess/PRISM/actions/runs/51012691381)) and [xplat_linux_ci.json](experiments/xplat_linux_ci.json) (run [51134971406](https://github.com/ArjunCodess/PRISM/actions/runs/51134971406)), came from a container: [Dockerfile.research at `c0438af`](https://github.com/ArjunCodess/PRISM/blob/c0438af/Dockerfile.research), base image digest `sha256:d13fa0424035d290decef3d575cea23d1b7d5952cdf429df8f5542c71e961576`. The repository no longer uses Docker. `refit.yml`, `xplat.yml` and `r4-refit.yml` now run natively on `ubuntu-24.04`; that is a different environment, so their output is new evidence and does not replace the recorded reports. No native run is recorded yet.

## Raw-data refit

Use a separate copy of the repository, because refit commands write inside it. Place `train_data.zip`, `test_data.csv` and `zenodo_4463683.zip` in `data/raw` and check their SHA-256 hashes against [input provenance](ml/artifacts/fmts_review/input_provenance.json); [data provenance](data/PROVENANCE.md) describes acquisition.

```powershell
# round 4
python scripts/r4_refit.py --local

# frozen FMTS protocol: compare all 66 archives (extracts inputs from the Zenodo ZIP)
python scripts/refit_compare.py --zenodo-zip data/raw/zenodo_4463683.zip --require-identical --report <path>
```

The selector refit needed `OPENBLAS_NUM_THREADS=1` on the reference host. Other refit and audit commands are listed in the [validation record](docs/FMTS_VALIDATION.md).

## Limits

There is one empirical archive, with 66 high-risk development events. ESA's public release has no calendar timestamps or object-pair IDs, so chronological and pair-grouped validation are not possible. Intervals hold the fits fixed. Every evaluation label had been examined before round 4. No prospective or external evaluation exists, and no operational benefit is claimed: reviewing an event is not preventing a collision.

## Documentation

- Round 4: [protocol](docs/R4_PROTOCOL.md), [results](docs/R4_RESULTS.md), [deviations](docs/R4_DEVIATIONS.md), [reproduction](docs/R4_REPRODUCTION.md)
- Round 4 packages: [cascades](docs/R4_CASCADE.md), [history](docs/R4_HISTORY.md), [landmarks](docs/R4_HORIZONS.md), [review queues and risk control](docs/R4_UTILITY.md), [inference and transfer](docs/R4_INFERENCE.md)
- [Novelty statement](docs/NOVELTY.md): what is new, what is standard and what is not claimed
- Earlier rounds: [validation record](docs/FMTS_VALIDATION.md), [round 3 analyses](docs/RT3_ANALYSES.md), [literature check](docs/LITERATURE_R3.md), [platform determinism](docs/PLATFORM_DETERMINISM.md), [cross-platform variant](docs/XPLAT_DETERMINISM.md), [alert audit](docs/ALERT_AUDIT.md), [seed ensembles](docs/ENSEMBLE_AUDIT.md), [temporal proxy](docs/TEMPORAL_PROXY.md)
- [Data guide](docs/data-guide.md), [figure index](docs/figures/README.md), and the historical exhibit's [model card](docs/model-card.md), [deployment guide](docs/deploy.md) and [product requirements](prd.md)

## Historical exhibit

The FastAPI and Next.js exhibit still serves the frozen pre-revision model bundle in `ml/artifacts`. Nothing from the research rounds is deployed. `python main.py` runs the original pipeline and exhibit; without `--skip-train` it can regenerate the legacy artifact bundle. See the [data guide](docs/data-guide.md).

## License and authorship

The evaluated ESA Zenodo release is CC BY 4.0. PRISM code and generated simulations use the repository's MIT license. Arjun Vijay Prakash is the sole listed author and reports no funding or conflicts. Codex assisted with research, code, execution, artifacts, and writing. Claude Code assisted with the audits' rendering, tests and description, with the Linux refit and fit-sensitivity descriptions, with the cross-platform variant, the round 3 analyses and literature check and their description, and with documentation consistency. Independent author verification and prior AI-use history remain pending.
