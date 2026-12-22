# Seed-ensemble audit of the guarded hurdle policy

Exploratory, secondary analysis on the frozen seed-42 ESA split. Not a primary result. Every number
below is read from [`experiments/ensemble_audit.json`](../experiments/ensemble_audit.json), which
`scripts/ensemble_audit.py replay` writes from
[`ml/artifacts/ensemble/esa_seed42.npz`](../ml/artifacts/ensemble/esa_seed42.npz).

## Question

[`fit_sensitivity.json`](../experiments/fit_sensitivity.json) showed that over 20 XGBoost seeds the
guarded hurdle policy beat persistence on overall MAE every time, but the official challenge loss
improved 2, tied 7 and worsened 11 times. Does averaging seeds before applying the policy remove
that fragility?

## Method

- Split, labels, features, hyperparameters and the 70-policy candidate grid are the frozen ones.
  `fmts_review.fit_systems` is called unchanged, once per seed, with only `random_state` overridden
  (the 20 seeds 42-51 and 1042-1051, `n_jobs=4`). The seed-42 fit is checked against the tracked
  `esa_seed42_{test,official}_predictions.npz` arrays before the archive is written.
- The archive stores, per seed and split, the calibrated floor probability, the conditional
  (non-floor) prediction and the fitter's own decision-hurdle output (1.7 MB; 20 x 5,485 events).
- An ensemble averages probability and conditional predictions over a seed subset, then applies the
  hurdle policy. Two variants are reported:
  - **fixed policy**: the seed-42 single-model selection (threshold 0.95, blend 1.0, guard on),
    applied unchanged;
  - **reselected**: the frozen `selection_key` search is re-run on validation labels using the
    ensemble-averaged validation predictions.
- Label use: the fitter receives `y` for train and validation only; test and official `y` are
  stripped before fitting (`fit_inputs`, tested). Selection uses validation labels only. Test and
  official labels are used for reporting.
- Sizes k = 1 (each of 20 seeds), 5 and 10 (200 distinct random subsets each, rng seed 20260101) and
  20 (one ensemble). Also reported: independent disjoint blocks (four 5-seed, two 10-seed).
- "Tied" is exact float equality with the persistence ESA loss, as in `fit_sensitivity`.

## Results (official split, reselected variant unless stated)

Persistence: ESA loss 0.693961, MAE 5.208676, non-floor MAE 4.287454, 178 high calls.

| ensembles | ESA loss improved / tied / worsened | ESA loss range | MAE beats persistence | non-floor MAE beats persistence | distinct selected policies |
|---|---|---|---|---|---|
| k=1, 20 single seeds | 2 / 7 / 11 | 0.686338 to 0.695745 | 20 / 20 | 19 / 20 | 3 (modal share 0.80) |
| k=5, 200 subsets | 0 / 110 / 90 | 0.693961 to 0.694853 | 200 / 200 | 200 / 200 | 1 |
| k=10, 200 subsets | 0 / 101 / 99 | 0.693961 to 0.694853 | 200 / 200 | 200 / 200 | 1 |
| k=20, 1 ensemble | 0 / 1 / 0 | 0.693961 | 1 / 1 | 1 / 1 | 1 |

- The single-seed row reproduces `fit_sensitivity.json` exactly (20/20 selected policies equal,
  maximum absolute official ESA-loss difference 0.0).
- Fixed-policy variant: k=1 gives 3 / 7 / 10; k=5, k=10 and k=20 give the same counts as the
  reselected variant.
- Official MAE minus persistence, median [min, max]: k=1 -0.809 [-1.817, -0.621]; k=5 -0.801
  [-0.851, -0.768]; k=10 -0.792 [-0.841, -0.767]; k=20 -0.782. Non-floor MAE minus persistence for
  k=1 spans -1.146 to +4.266 (one seed selected threshold 0.3 and lost to persistence on non-floor
  MAE); for k >= 5 it stays between -1.128 and -1.013.
- Test split: ESA loss ties persistence (0.166983) in all 20 + 200 + 200 + 1 ensembles. High calls
  are 61 throughout.
- Disjoint blocks, official ESA loss vs persistence: five-seed blocks 0 improved / 1 tied / 3
  worsened; ten-seed blocks 0 / 1 / 1. All blocks select threshold 0.95, blend 1.0, guard on.

## Reading

1. **Policy-selection instability goes away.** Every ensemble of five or more seeds selects the same
   policy; single seeds selected three different ones.
2. **The overall and non-floor MAE advantage is robust and gets tighter.** It held for every
   ensemble, and the one non-floor loss seen for single seeds disappears.
3. **The ESA-loss fragility does not turn into an improvement.** No ensemble of any size beats
   persistence on the official ESA loss. The best outcome is an exact tie. Of the 200 five-seed
   subsets 90 are worse, and of the 200 ten-seed subsets 99 are worse, each by 0.000892 (one extra
   high call: 179 against 178). The full 20-seed ensemble ties persistence exactly.
4. Ensembling removes the lucky draws (single-seed improvements down to -0.0106 on the fixed policy,
   -0.0076 reselected) together with the unlucky ones (worst +0.00178 down to +0.00089). It narrows
   the spread; it does not support a claim that the guarded policy beats persistence on the
   challenge metric.

## Caveats

- One split, one dataset, one hardware/software stack (Windows, XGBoost 3.4.0). The Linux refit
  policy flips in `experiments/refit_linux.json` are not addressed here.
- Random subsets of size 5 and 10 drawn from 20 seeds overlap heavily, so their counts (110/90,
  101/99) are not independent trials and the spread understates seed-to-seed variability. The
  disjoint blocks are independent but few. The k=20 row is a single ensemble with no spread.
- ESA-loss outcomes are discrete. Among the 200 five-seed subsets the only two outcomes are a tie
  (178 high calls) and +0.000892 (179 high calls); the 20-seed ensemble has the same TP/FP/FN as
  persistence (115 / 63 / 35). One event crossing the high-risk threshold therefore flips tied to
  worsened. Averaging reduces how often that happens but does not remove it at k=5 or k=10.
- Official labels are reported, never used for selection, but this analysis was designed after the
  official outcomes of `fit_sensitivity` were known, so it is exploratory.
- Archive and report are tied to the fitting stack. A refit on another platform may yield different
  arrays; `replay` is deterministic given the archive.

## Reproduce

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
.venv/Scripts/python scripts/ensemble_audit.py fit      # ~100 s, writes the npz archive
.venv/Scripts/python scripts/ensemble_audit.py replay   # ~4 s, no models or raw data needed
.venv/Scripts/python -m pytest ml/tests/test_ensemble_audit.py
```

`replay --archive PATH --report PATH` redirect inputs and outputs. A second replay produced a
byte-identical report (SHA-256 `fe9d0229...3a68aad`), and a second `fit` produced bit-identical
arrays; only the stored `fit_metadata` command line differed (it recorded `--archive`).
