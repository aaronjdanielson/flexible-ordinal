# Merge plan: external v0.2.0 into this repository

Assessment date 2026-09-07. Sources compared:
`~/Downloads/flexible-ordinal` (v0.2.0) against this repository.

## What the external build actually is

Not a competing implementation. `losses.py`, `evaluate.py`, and `__init__.py` are
**byte-identical** to ours, and `test_model.py` / `test_training.py` are byte-identical
too. The five files that differ -- `data.py`, `heads.py`, `io.py`, `model.py`,
`predict.py` -- are exactly the ones our precision fixes touched.

**It is a fork of our Phase A code, taken before the precision fixes, with a
benchmark harness built on top.** So this is not "which core is better"; it is one
codebase that diverged. The merge is close to separable: keep our core, take their
harness. Its `EXTENSION_PLAN.md` also says Phase A only -- it has the same two heads
(`proportional_odds`, `softmax`) and no CORN/ONTRAM.

## Scorecard

| Area | Better | Evidence |
| --- | --- | --- |
| Likelihood identity | tie | same four lines, both correct |
| Numerical precision | **ours** | theirs loses 4.8% probability mass at score 1e7 |
| Normalization validation | **ours** | theirs has none; its `sample()` silently renormalizes |
| Feature precision | **ours** | theirs collapses 400 timestamps to 4 distinct rows |
| Checkpoint dtype | **ours** | theirs demotes float64 to float32 silently |
| Losses | tie | byte-identical, 46/46 quantities agree exactly |
| Packaging | **ours** | theirs has no LICENSE, no metadata, `benchmarks/` unshipped |
| Test volume | **ours** | 89 vs 27 |
| Dataset integrity | **ours** | theirs has no expected checksums; tampering confirmed undetected |
| Training-budget fairness | **ours** | theirs inverts the ESL result (below) |
| Preprocessing / categoricals | **theirs** | leakage-free `prepare.py`; we have none |
| Calibration | **theirs** | per-boundary ECE with bin counts; we have none |
| Category-order permutations | **theirs** | correct, verified; we have none |
| Artifact saving | **theirs** | predictions, histories, splits, run config |
| Benchmark documentation | **theirs** | `benchmarks/README.md` has no counterpart here |

## The blocking finding

Their defaults are `epochs=200, patience=20` with no cap detection. Across 36 fits,
**18/18 proportional-odds fits hit the cap; 0/18 softmax fits did.** Early stopping
never fires for PO, so the budget -- not convergence -- ends every PO run.

| dataset | converged | under their defaults |
| --- | --- | --- |
| swd | +0.029 softmax | +0.256 softmax (6-11x inflated) |
| wine_red | +0.041 softmax | +0.231 softmax |
| **esl** | **-0.024, PO wins** | **+0.705, softmax "wins"** |

ESL comes out with the wrong sign at 30x magnitude. Their own validation was
`--epochs 2` execution checks, which cannot surface this and honestly says so.

**Nothing from their runner may be adopted before `budget_limited` detection and
per-dataset budgets are in place.**

## Plan

### Phase 1 -- fixes to this repository (no external code)

1. `io.py:87` -- tolerate a missing `dtype` key:
   `_dtype_from_name(checkpoint.get("dtype", "torch.float32"))`. Currently raises a
   bare `KeyError` on an external-saved checkpoint. One line; makes us a superset
   reader of v1, external-v2, and our v2. Add a regression test.
2. Bump `version` to `0.2.0`. We ship checkpoint format 2, two heads, three losses.
3. README line 218 says "18 tests pass"; actual is 89 passed, 8 skipped. Correct it
   and add an environment block (Python/torch/numpy/pytest versions).
4. Guard the shared softplus-underflow wart: at `raw_gaps <= -104` in float32,
   `cutpoints` reports tied values in both builds. The likelihood is unaffected
   because `logsigmoid(raw_gaps)` supplies the gap independently, so this is a
   reporting defect. Compute the reported property in float64.
5. Adopt `standardize=True` keyword on `fit()` (their `train.py:36`). Keyword-only,
   defaults to current behavior, no caller breaks. Prevents double-scaling when an
   external preprocessor owns standardization -- a prerequisite for Phase 3.

### Phase 2 -- adopt their harness onto our core  [items 8-11 DONE 2026-09-07]

6. Port `budget_limited` and per-dataset budgets into any adopted runner **first**.
   Make the summary refuse to compare a capped fit against a converged one.
   [DONE for the runner: `budget_limited` per fit, propagated to summary.csv.]
7. [DONE] Wrap every fit in try/except and record failures. Their `benchmarks/` package has
   zero exception handling, so one bad fit aborts a suite; the plan forbids this.
8. [DONE] Adopt `metrics.py`'s `score_predictions` shim and per-boundary calibration table.
   It duck-types into our unmodified `evaluate()`. Two additions required:
   - a **class-wise** companion, which the plan requires and they omit;
   - document the small-n floor: a *perfectly calibrated* predictor scores
     `cumulative_ece` 0.085 at ESL's n=98, 0.057 at n=200, 0.008 at n=20000. At our
     dataset sizes the scalar is mostly bin noise; the saved bins are the value.
9. [DONE] Adopt category-order permutations (`prepare.py:95-108`). Correct as written:
   excludes identity *and* reversal (reversal preserves ordinal adjacency and is not
   a control), fixed before fitting so none can be selected on test, columns remapped
   to original order. Add the within-dataset averaging they leave to the reader.
10. [DONE] Adopt artifact saving: `test_predictions.npz`, `history.csv`, `splits.npz`,
    `rows.npz`, `run.json` with library versions. Plan section 7 requires this list;
    we currently save none of it. Use `mkdir(exist_ok=False)` so runs never overwrite.
11. [DONE] Adopt learning curves (`--fractions`) with per-subset preprocessor refitting, and
    the `--splits` NPZ escape hatch for grouped/temporal partitions.
    [Learning curves DONE; `--splits` still outstanding.]
12. Adopt their rare-class split rule: for a 2-row class they place the second row in
    **test** so the rarest class is scored; ours puts it in validation where it is
    never evaluated.

### Phase 3 -- preprocessing and `car` (largest new capability)

13. Adopt `prepare.py` behind an optional `benchmark` extra. Verified leakage-free
    empirically, not just by reading: test values had zero influence on imputer
    medians or scaler statistics. Take **scikit-learn**, which genuinely earns its
    place (median imputation, missingness indicators, empty-column handling,
    unseen-level one-hot in 11 lines). **Reject scipy** -- used for exactly one
    `loadarff` call that our stdlib `_read_arff` already replaces.
14. Two caveats to fix while adopting:
    - encoding is one-hot, so all six `car` predictors lose their real order
      (`buying` vhigh>high>med>low, etc.). Add an ordinal-aware option.
    - `add_indicator` only fires for columns missing *in training*; a column clean in
      train but NaN at test is imputed with no indicator, making missingness invisible.
15. Add `car` and a `load_csv` user-data entry point. Keep our checksum-pinned,
    float64, zero-dependency loader; **reject theirs**, which has no expected digests.

### Rejected outright

- Their `heads.py`, `model.py`, `data.py`, `predict.py`, `io.py` -- the pre-fix core.
- Their `epochs=200, patience=20` defaults.
- scipy; `importlib.metadata.version()` inside library code (breaks a plain checkout:
  their suite is 24/27 from `git clone`, 27/27 only when installed).
- Their downloader and packaging metadata.

### Still missing from both

`benchmarks/simulate.py` (Phase C known-probability simulation), the continuation and
flexible-cumulative heads (Phase B), and class-wise calibration.
