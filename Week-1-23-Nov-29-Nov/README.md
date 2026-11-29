# Week 1: 23 Nov–29 Nov

This folder contains the code and generated analysis outputs for the first
weekly submission.

## Code

- `analysis.py`: runs data preparation, model evaluation, and output generation.
- `data_prep.py`: creates the subsample-level feature table and matches white
  references.
- `modeling.py`: performs fruit-grouped cross-validation, model tuning, and
  diagnostic plotting.

## Run

Create a Python environment, install the dependencies, and run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analysis.py
```

Before running, place the supplied dataset under `organized_fruit_csvs/` in
this folder, with `Guava/`, `Mango/`, and `reference/` subfolders. The dataset
is not included in this repository.

## Included analysis outputs

- `deliverables/analysis_table.csv`: one row per subsample with provenance and
  raw and white-referenced features.
- `deliverables/held_out_predictions.csv`: fruit-grouped held-out predictions
  and fold IDs.
- `deliverables/model_performance.csv` and
  `deliverables/variety_performance.csv`: overall and variety-level metrics.
- `deliverables/data_quality.csv`: data preparation and reference-match counts.
- `deliverables/*.png`: spectra and residual diagnostic plots.

Running the script also writes selected model settings and Brix-range metrics
to CSV files in `deliverables/`.
