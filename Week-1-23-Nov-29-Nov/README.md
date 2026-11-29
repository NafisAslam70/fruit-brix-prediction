# Week 1: Fruit Brix Analysis

**Reporting period:** 23–29 November 2026

This submission prepares the fruit-subsample dataset, matches white-reference
scans, and evaluates Brix regression models with fruit-grouped validation.

## Project files

- `analysis.py` runs the complete analysis and writes results to `deliverables/`.
- `data_prep.py` averages readings per subsample, harmonises variety names,
  matches reference scans, and builds the analysis table.
- `modeling.py` defines baselines, PLS and ridge models, grouped tuning, metrics,
  and diagnostic plots.
- `requirements.txt` lists the Python dependencies.

## Dataset setup

The source dataset is not included. Place it in this folder using this layout:

```text
Week-1-23-Nov-29-Nov/
├── organized_fruit_csvs/
│   ├── Guava/
│   ├── Mango/
│   └── reference/
├── analysis.py
└── ...
```

Each fruit folder should contain one CSV per subsample. The `reference/` folder
should contain the white and dark reference CSVs. Keep the dataset local unless
the course permits redistribution.

## Run

From the repository root:

```bash
cd Week-1-23-Nov-29-Nov
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analysis.py
```

The script writes the analysis table, data-quality summary, held-out
predictions, performance tables, and plots into `deliverables/`.

## Analysis approach

- Average the repeated instrument readings to create one observation per
  subsample; retain its Brix label and source provenance.
- Match each sample to the latest earlier white scan with the same device and
  channel. Leave the referenced features unavailable when no valid match exists.
- Compare raw intensities and white-referenced optical densities using partial
  least squares (PLS) and ridge regression.
- Evaluate five outer folds grouped by fruit ID. Select PLS components or ridge
  regularisation in four inner fruit-grouped folds, using training data only.
- Compare spectral predictions with fruit-type and variety-mean baselines.
- Keep negative optical densities; do not clip them.

## Included outputs

- `deliverables/analysis_table.csv` — one row per subsample, provenance, and
  raw/referenced spectral features.
- `deliverables/held_out_predictions.csv` — predictions, baselines, residuals,
  fruit IDs, and fold numbers for the evaluated configurations.
- `deliverables/model_performance.csv` and
  `deliverables/variety_performance.csv` — held-out metrics overall and by
  variety.
- `deliverables/data_quality.csv` — preparation and reference-matching counts.
- `deliverables/*.png` — representative spectra and model diagnostics.

The script also generates `model_settings.csv` and
`brix_range_performance.csv` when it runs. The weekly progress report is a
separate individual course submission and is not included in this folder.
