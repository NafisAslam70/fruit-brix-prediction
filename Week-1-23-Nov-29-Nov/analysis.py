import pandas as pd

from data_prep import OUTPUT_DIR, build_analysis_table
from modeling import (
    calculate_metrics,
    evaluate_model,
    plot_diagnostics,
    summarize_performance,
)


MODEL_CONFIGS = [
    ("raw", "PLS", False),
    ("white", "PLS", False),
    ("raw", "Ridge", False),
    ("white", "Ridge", False),
    ("white", "Ridge", True),
]


def _write_performance_tables(predictions, model_settings):
    performance_rows = []
    for (model_name, fruit_type), group in predictions.groupby(
        ["model", "fruit_type"], sort=False
    ):
        performance_rows.append({
            "model": model_name,
            "scope": fruit_type,
            **summarize_performance(group),
        })
    pd.DataFrame(performance_rows).to_csv(
        OUTPUT_DIR / "model_performance.csv", index=False
    )
    pd.DataFrame(model_settings).to_csv(
        OUTPUT_DIR / "model_settings.csv", index=False
    )

    best_predictions = predictions[
        predictions["model"] == "PLS-white-spectra"
    ].copy()
    best_predictions["brix_bin"] = pd.cut(
        best_predictions["brix"],
        bins=5,
        include_lowest=True,
    )
    brix_range_rows = []
    for brix_bin, group in best_predictions.groupby("brix_bin", observed=True):
        brix_range_rows.append({
            "brix_bin": str(brix_bin),
            "n_subsamples": len(group),
            **calculate_metrics(group["brix"], group["predicted_brix"]),
        })
    pd.DataFrame(brix_range_rows).to_csv(
        OUTPUT_DIR / "brix_range_performance.csv", index=False
    )

    variety_rows = []
    for (fruit_type, variety), group in best_predictions.groupby(
        ["fruit_type", "harmonised_variety"]
    ):
        model_metrics = calculate_metrics(group["brix"], group["predicted_brix"])
        baseline_metrics = calculate_metrics(
            group["brix"], group["variety_baseline"]
        )
        variety_rows.append({
            "fruit_type": fruit_type,
            "variety": variety,
            "n_subsamples": len(group),
            "model_RMSE": model_metrics["RMSE"],
            "model_MAE": model_metrics["MAE"],
            "model_R2": model_metrics["R2"],
            "variety_baseline_RMSE": baseline_metrics["RMSE"],
            "variety_baseline_MAE": baseline_metrics["MAE"],
            "variety_baseline_R2": baseline_metrics["R2"],
        })
    pd.DataFrame(variety_rows).to_csv(
        OUTPUT_DIR / "variety_performance.csv", index=False
    )


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    analysis_table, quality = build_analysis_table()
    prediction_tables = []
    model_settings = []

    for fruit_type in ("Guava", "Mango"):
        fruit_data = analysis_table[
            analysis_table["fruit_type"] == fruit_type
        ].copy()
        for feature_kind, model_kind, include_variety in MODEL_CONFIGS:
            results, selected_settings = evaluate_model(
                fruit_data,
                feature_kind,
                model_kind,
                include_variety,
            )
            prediction_tables.append(results)
            model_name = results["model"].iloc[0]
            for fold_number, setting in enumerate(selected_settings, start=1):
                model_settings.append({
                    "fruit_type": fruit_type,
                    "model": model_name,
                    "fold": fold_number,
                    **setting,
                })

    predictions = pd.concat(prediction_tables, ignore_index=True)
    predictions.to_csv(OUTPUT_DIR / "held_out_predictions.csv", index=False)
    _write_performance_tables(predictions, model_settings)

    best_predictions = predictions[
        predictions["model"] == "PLS-white-spectra"
    ]
    plot_diagnostics(best_predictions, analysis_table)

    white_columns = [
        column for column in analysis_table
        if column.startswith("white_")
    ]
    quality["negative_optical_density_subsamples"] = int(
        analysis_table[white_columns].lt(0).any(axis=1).sum()
    )
    quality["negative_optical_density_channels"] = int(
        analysis_table[white_columns].lt(0).any(axis=0).sum()
    )
    pd.DataFrame([quality]).to_csv(
        OUTPUT_DIR / "data_quality.csv", index=False
    )
    print(f"Analysis complete: {len(analysis_table)} subsamples.")


if __name__ == "__main__":
    main()
