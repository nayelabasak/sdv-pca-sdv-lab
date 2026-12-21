Model Collapse in Tabular Synthetic Data (SDV)

A Google Colab experiment testing **recursive model collapse** on tabular data using the Synthetic Data Vault (**SDV**) `GaussianCopulaSynthesizer`.

Starting from a real dataset (`coffee.csv`), Generation 1 is synthesized from the original table, and each subsequent generation is fit on the previous synthetic generation while measuring quality against the real data.

---

## What the Code Does
1. Loads `coffee.csv` from Keith Galli's `complete-pandas-tutorial` repository and inspects shape, missing values, dtypes, and head.
2. Auto-detects table metadata with `sdv.metadata.Metadata.detect_from_dataframes`.
3. Fits a `GaussianCopulaSynthesizer` on `real_df` to produce `gen1`, then iteratively fits new synthesizers on the prior synthetic generation (configured for 5 generations).
4. Evaluates each generation against `real_df` using `evaluate_quality(...).get_score()`.
5. Plots quality scores across generations with `matplotlib` and prints generation-to-generation deltas.

---

## How to Run (Google Colab)
```bash
pip -q install sdv matplotlib
