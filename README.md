# Fruit Brix Modelling

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analysis.py
```

The code is split by responsibility:

- `data_prep.py`: reads the source files, matches white references, and builds
  the one-row-per-subsample feature table.
- `modeling.py`: contains grouped validation, model tuning, metrics, and plots.
- `analysis.py`: runs the full workflow and writes the result tables.

The workflow reads `organized_fruit_csvs/Guava`, `organized_fruit_csvs/Mango`,
and `organized_fruit_csvs/reference`, then writes outputs to `deliverables/`.

## Outputs

- `analysis_table.csv`: one row per subsample and its raw/referenced features
- `held_out_predictions.csv`: predictions for every configuration, fruit IDs, and outer folds
- `model_performance.csv`: fruit-level RMSE, MAE, R2, and baselines
- `model_settings.csv`: selected PLS components or ridge regularisation by fold
- `variety_performance.csv`: held-out performance by harmonised variety
- `brix_range_performance.csv`: held-out error by Brix range
- `data_quality.csv`: preparation and matching quality counts
- PNG files: raw spectra and residual/actual-versus-predicted plots

The input dataset is expected under `organized_fruit_csvs/` with `Guava/`,
`Mango/`, and `reference/` subfolders. The weekly progress report is a separate
submission deliverable.
