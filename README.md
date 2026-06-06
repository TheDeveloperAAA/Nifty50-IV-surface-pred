# NIFTY50 Implied Volatility Surface Reconstruction

**Finance Club, IIT Roorkee — Open Project 2026**

Reconstructs the missing implied-volatility (IV) values in a NIFTY50 option chain sampled at
5-minute intervals. Exactly **20 % of the IV cells (5,460 of 27,300)** are blanked out; the task
is to predict them as accurately as possible, scored by **Mean Squared Error (MSE)**.

The solution is deliberately simple and **look-ahead-free by construction**: a smooth volatility
smile fitted per timestamp, corrected by a causal (past-only) running adjustment.

---

## Results (masked cross-validation)

The hidden truth is unobservable, so the model is validated by hiding a random 20 % of the
*observed* cells and scoring its predictions on them. Errors are split by market regime, because
the dataset contains two very different ones.

| Hold-out | MSE (all) | MSE (calm days) | MSE (expiry day) |
|---|---|---|---|
| Random 20 % (mean of 5 seeds) | **6.9 × 10⁻⁵** | **8 × 10⁻⁶** | 5–15 × 10⁻⁴ |
| Forward (last 30 % of timestamps) | 1.8 × 10⁻⁴ | 1.3 × 10⁻⁵ | 6.9 × 10⁻⁴ |

**Reading the numbers.** On the twelve calm trading days the model sits at ~10⁻⁵. Almost all of
the aggregate error comes from the **final expiry day (27-Jan)**, where IV explodes (observed max
≈ 5.38 vs ~0.13 median on calm days) and the smile becomes near-vertical — intrinsically hard to
interpolate. The forward-hold-out calm error matching the random-split calm error is the key
evidence that the model **does not depend on future information**.

---

## Method

For a missing IV at (timestamp *t*, strike *K*, type *τ*):

1. **Cross-sectional smile.** At each timestamp, calls and puts are fitted *separately* as a
   smooth curve in **log-moneyness** `k = log(K / S)`, using only that timestamp's observed
   strikes. Interior points use a distance-weighted local quadratic (degree dropped to linear when
   strikes are sparse); the wings use linear extrapolation from the two nearest observed strikes.
   Because only same-timestamp data is used, this step **cannot** see the future.
2. **Causal residual nudge.** The smile leaves a small per-strike bias. A per-strike EWMA of that
   residual — snapshotted *before* folding in the current row, so a value never influences its own
   feature — corrects it. The residual is noisy, so it is applied at half weight.

Final estimate: `IV = smile + 0.5 · causal_residual_EWMA`, clamped to be strictly positive.

### Why this design
* **Log-moneyness** puts calls and puts on a smooth, roughly symmetric curve that interpolates well.
* **Per-type fits** respect the different skew of calls vs puts.
* **A low-order smile** is the correct inductive bias for a volatility surface; higher-order or
  global fits overfit the sparse strike wings.
* **Past-only EWMA** exploits the very high bar-to-bar IV autocorrelation without any look-ahead.

### No look-ahead — the competition's hard rule
Submissions that access data from timestamps *ahead* of the prediction timestamp are disqualified.
This solution is safe by construction: the smile is purely cross-sectional (same timestamp), and
the residual adjustment is a strictly backward EWMA whose state is read before the current row is
incorporated. No `interpolate()`, no backfill, no centered windows, no future rows.

---

## Repository contents

| File | Description |
|---|---|
| `iv-surf-prediction.ipynb` | The full, commented solution notebook (EDA → model → validation → submission). |
| `dataset.csv` | The provided competition panel (975 timestamps × 30 columns). |
| `submission.csv` | Kaggle-format `id,value` file for the 5,460 originally-missing cells. |
| `filled_dataset.csv` | The complete grid: observed values kept, gaps filled. |
| `requirements.txt` | Python dependencies. |

---

## Reproducing

```bash
pip install -r requirements.txt
jupyter notebook iv-surf-prediction.ipynb   # run all cells top to bottom
```

The notebook is seeded (`RNG_SEED = 7`) and the final fill is fully deterministic, so
`submission.csv` is identical on every run.

> **Note on the data path.** The notebook's `DATA_PATH` points to the Kaggle input location
> (`/kaggle/input/...`). To run locally, change it to `"dataset.csv"` (the copy in this repo).

---

## Honest limitations

* The aggregate MSE is dominated by the **single expiry day**, where IV is extreme and any
  interpolator struggles. Calm-day accuracy is much higher than the headline number suggests.
* The model is intentionally lightweight. It was chosen because heavier models (gradient-boosted
  stacking, high-order or local-only smiles) overfit on cross-validation here; the simple,
  structure-respecting fit generalises better.
