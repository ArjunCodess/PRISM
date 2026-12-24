# Round 4 reproduction

How the round 4 packages are replayed, refitted and verified. The evaluation contract is in [`R4_PROTOCOL.md`](R4_PROTOCOL.md). Round 4 is retrospective; reproducing a number does not make it confirmatory.

A round 4 package run writes no historical artifact and not `experiments/release_manifest.json`, and it fails if it changes either. In the other direction the release gate covers round 4: `scripts/verify_release.py` requires the round 4 reports, saved arrays and documents, and `scripts/reproduce.py` runs `r4_verify.py --strict` and `r4_reproduce.py --check` after the replays of the earlier rounds. `environment.json` is not release evidence, because every smoke or refit run rewrites it.

## Commands

```
.venv/r2/Scripts/python.exe scripts/r4_refit.py --smoke            # synthetic data, no raw files
.venv/r2/Scripts/python.exe scripts/r4_reproduce.py --check        # offline replay
.venv/r2/Scripts/python.exe scripts/r4_verify.py --strict          # artifact hashes
.venv/r2/Scripts/python.exe scripts/r4_verify.py --write-index     # record new artifacts
.venv/r2/Scripts/python.exe scripts/r4_refit.py --local            # full refit from data/raw
.venv/r2/Scripts/python.exe scripts/r4_verify.py --compare LEFT RIGHT --require decision
.venv/Scripts/python -m pytest ml/tests/test_r4_reproduce.py ml/tests/test_r4_provenance.py
```

The versions are those of [`experiments/release-requirements.txt`](../experiments/release-requirements.txt). The scripts run with other versions and list the differences in `environment.json`.

## What each package replays

| Package | `--check` rebuilds | Needs `data/raw` |
|---|---|---|
| `cascade` | the report, from the saved predictions and `labels.npz` | no |
| `history` | the report and tables, from the saved predictions and `labels.npz` | no |
| `horizons` | every landmark fit and output, from the development archive | **yes** (`check_needs_raw`) |
| `inference` | its reports, from saved predictions and `labels.npz` | no |
| `utility` | its report, from saved predictions and `labels.npz` | no |

`labels.npz` holds what a replay needs and the predictions do not: event IDs, final risks and, for `cascade` and `history`, target times and a digest of the model-facing histories (`cascade` also the latest risk). `--local` writes it from the raw files, after every fit. An offline replay therefore takes the history digest as recorded; only a run with the raw files recomputes it.

`horizons` saves no arrays from which its fits could be skipped, so an offline run lists it as not replayed. Replay it with the raw files in place:

```
.venv/r2/Scripts/python.exe scripts/r4_reproduce.py --check --allow-raw --only horizons
```

## Adding a package

Create `scripts/r4_<name>.py`. No other file needs an edit: the script is found by its name and read with a parser, never imported, to learn its options.

| Option | Required | Contract |
|---|---|---|
| `--check` | yes | Rebuild the report from saved arrays and compare. No raw data, no network, no writes. Exit 0 only if it matches |
| `--local` | yes, or declared derived | Run from `data/raw` and write the arrays and report |
| `--smoke` | no | Exercise the package on `r4_data.synthetic_population()`. No raw data, no tracked writes |

Options must appear as literals in `add_argument`, or in a loop over a literal tuple. Anything else is declared in an optional literal dictionary at the top level of the script:

```python
R4_PACKAGE = {
    "after": ["cascade"],          # run --local after these packages
    "local_args": None,            # derived from other packages' arrays; nothing to refit
    "check_args": ["check"],       # if the check is not spelled --check
    "smoke_args": ["--smoke"],
    "check_needs_raw": True,       # --check reads data/raw; listed as not replayed offline
    "artifacts": ["docs/x.json"],  # path patterns this package owns beyond the folders below
}
```

Where outputs go:

- reports and frozen configs: `experiments/r4/<name>.json`, `experiments/r4/<name>_*.json` or `experiments/r4/<name>/`;
- arrays and tables: `ml/artifacts/r4/<name>/`.

Rules for deterministic outputs:

- No timestamps or absolute paths. Put wall times in a file named `runtime.json`.
- Sort rows and keys. Take random streams from `r4_provenance.rng_stream(seed, *keys)` or a seeded `PCG64`.
- Store plain dtypes. Object arrays cannot be hashed.
- Use at most `R4_MAX_PROCESSES` (2) worker processes.
- Keep every file `--check` reads tracked by git. `.gitignore` excludes `*.csv` and `*.zip`; `.npz` and `.csv.gz` are kept.

After a package adds or changes outputs, run `r4_verify.py --write-index`. It refuses to change or drop a recorded entry without `--accept-changes`.

Expected packages that have no script are printed as `pending` and do not fail a run. A script without `--check` does fail. Use `r4_reproduce.py --require NAME` to make an absent package a failure.

## What the checks cover

**Offline replay.** `r4_reproduce.py --check` first verifies the recorded hashes, then runs each package's `--check`, one at a time (`--jobs 2` at most). Each runs under a guard, loaded by the package process and the Python processes it starts, that refuses network access and any file under `data/raw`. `--allow-raw` lifts the raw-data part, for packages whose replay needs labels from the raw files.

**Byte equality and float noise.** `history` and `utility` compare the rebuilt report with the saved one byte for byte first. If the bytes differ, the report still passes only when every key, length and non-float value is equal and every float is within `atol` and `rtol` of 1e-9, and the check prints how many floats differed and the largest difference. This was added because the first hosted run of `r4-research.yml` ([run 51303272808](https://github.com/ArjunCodess/PRISM/actions/runs/51303272808), 23 December 2026), which required equal bytes, failed: `history.json` differed from the report written on the recording machine on both the Ubuntu and the Windows runner (the two runners rebuilt the same bytes as each other), and `utility.json` differed on Ubuntu only. No recorded report was changed. The other checks compare bytes, and passed on both runners in that run.

With the float comparison in place, [run 51311019864](https://github.com/ArjunCodess/PRISM/actions/runs/51311019864) (23 December 2026, commit `4396970`) passed on `windows-latest` and `ubuntu-latest`. `history.json` was not byte-identical on either: 69 of 6,154 values differed as floats, the largest by 2.13e-14. On Ubuntu `utility.json` also differed, in 123 of 26,712 values, the largest by 3.33e-16. The landmark replay was not run, and `r4-refit.yml` has no recorded hosted run.

**Hashes.** [`experiments/r4/artifact_index.json`](../experiments/r4/artifact_index.json) lists everything under `experiments/r4/` and `ml/artifacts/r4*/`, plus the selector config and the raw-hash record that fix the splits. NumPy files are hashed array by array (dtype, shape and bytes), so a different zip compression is not a change; `.gz` files by their decompressed content; text after CRLF to LF. The index and `environment.json` are not indexed.

**Splits.** Independently of the index, `splits.json` must match the digest of `protocol.json`, the recorded raw hashes and its own fold digests. Rewriting the index does not hide a moved event.

`--strict` fails on a modified, missing or unindexed file, on an indexed file that git would ignore, and on a missing index.

## Full refit and platform comparison

`r4_refit.py --local` checks the three raw inputs against [`input_provenance.json`](../ml/artifacts/fmts_review/input_provenance.json), rebuilds and compares the split manifest (`r4_prepare.py --check`), runs every `--local` in dependency order, checks the raw files again and compares the outputs with those present before the run. `--zenodo-zip` fills `data/raw` from the Zenodo record without replacing existing files. `--output-dir` keeps logs, a copy of the artifacts, `comparison.json` and the environment record.

It does not rerun one-off official evaluations that a package keeps behind a separate option. A package that refuses to repeat them reads its saved official arrays.

A comparison has three verdicts, reported separately:

| Verdict | Meaning |
|---|---|
| `exact` | Same dtype, shape and bytes, or the same value |
| `within_tolerance` | Floats within `--atol` and `--rtol` (both 1e-9); everything else equal |
| `decision_equal` | No forecast crossed −6, no event entered or left a 5% review set, and every discrete value and selected configuration is unchanged |

A single changed call fails `decision_equal` even when the numbers are within tolerance. Which arrays count as forecasts or ranking scores is decided by their names (`forecast`, `pred`, `challenge`, `raw`, `risk`, `hurdle`; `ranking`, `score`). Review sets are formed per block where an `outer_fold` column or array exists, otherwise over the whole array. Figures and `runtime.json` are hashed by verification and left out of comparisons. JSON fields about time, platform or package versions can fail `exact` only.

## Environment record

`r4_refit.py` writes [`experiments/r4/environment.json`](../experiments/r4/environment.json), one section per mode: wall time and peak memory per step, package versions and their differences from the pins, CPU model, logical CPUs, total memory, and artifact and free disk space. It holds no host name, user name or absolute path. Peak memory is the largest single process seen, not the sum of concurrent ones.

## Workflows

- [`r4-research.yml`](../.github/workflows/r4-research.yml): on push and pull request for round 4 paths, on Ubuntu and Windows. Lint, tests, smoke, offline replay, strict verification. Downloads no data.
- [`r4-refit.yml`](../.github/workflows/r4-refit.yml): manual. Full refit natively on `ubuntu-24.04` with CPython 3.14.0 and the release pins, without network, from the hash-checked Zenodo ZIP. Uploads logs, artifacts and the comparison. The `require` input makes a difference at the chosen level a failure.

## Limits

- The guard is a Python audit hook. It does not see native code that opens files or sockets itself, programs other than Python, or Python started with `-S` or `-I`. It guards against mistakes, not against a hostile script. The full-refit workflow also runs the refit in a new network namespace (`unshare --net`).
- Verification detects changes against a committed index. Someone who can rewrite both an artifact and the index is caught by review and by `--check`, not by hashes.
- Option discovery is static. A script that builds its options another way needs `R4_PACKAGE`.
- Identical bytes across platforms are not promised. `R4_PROTOCOL.md` and [`XPLAT_DETERMINISM.md`](XPLAT_DETERMINISM.md) describe why fits can differ; the comparison says how much.
