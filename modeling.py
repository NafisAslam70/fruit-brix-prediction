import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.cross_decomposition import PLSRegression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_prep import CHANNELS, OUTPUT_DIR, WAVELENGTHS


def calculate_metrics(y_true, y_pred):
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def _mean_by_variety(train_varieties, train_targets, test_varieties):
    training_means = pd.DataFrame({
        "variety": train_varieties,
        "brix": train_targets,
    }).groupby("variety")["brix"].mean()
    overall_mean = float(np.mean(train_targets))
    return np.array(
        [training_means.get(variety, overall_mean) for variety in test_varieties],
        dtype=float,
    )


def _make_model(data, feature_kind, model_kind, include_variety):
    prefix = "raw_" if feature_kind == "raw" else "white_"
    feature_columns = [column for column in data.columns if column.startswith(prefix)]
    transformers = [
        ("spectra", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), feature_columns),
    ]
    if include_variety:
        transformers.append(
            ("variety", OneHotEncoder(handle_unknown="ignore"), ["harmonised_variety"])
        )
    preprocessor = ColumnTransformer(transformers)

    if model_kind == "PLS":
        max_components = min(12, max(1, len(data) // 5 - 1), len(feature_columns) - 1)
        model = Pipeline([
            ("preprocess", preprocessor),
            ("regress", PLSRegression()),
        ])
        parameter_grid = {
            "regress__n_components": list(range(1, max_components + 1))
        }
    elif model_kind == "Ridge":
        model = Pipeline([
            ("preprocess", preprocessor),
            ("regress", Ridge()),
        ])
        parameter_grid = {
            "regress__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]
        }
    else:
        raise ValueError(f"Unknown model: {model_kind}")

    return model, parameter_grid


def evaluate_model(data, feature_kind, model_kind, include_variety=False):
    data = data.copy()
    targets = data["brix"].to_numpy()
    groups = data["fruit_group"].to_numpy()
    model, parameter_grid = _make_model(
        data, feature_kind, model_kind, include_variety
    )

    predictions = np.zeros(len(data))
    fruit_baseline = np.zeros(len(data))
    variety_baseline = np.zeros(len(data))
    fold_numbers = np.full(len(data), -1, dtype=int)
    selected_settings = []

    outer_folds = GroupKFold(n_splits=5)
    for fold_number, (train_indices, test_indices) in enumerate(
        outer_folds.split(data, targets, groups), start=1
    ):
        train = data.iloc[train_indices]
        test = data.iloc[test_indices]
        train_targets = targets[train_indices]

        fruit_baseline[test_indices] = float(np.mean(train_targets))
        variety_baseline[test_indices] = _mean_by_variety(
            train["harmonised_variety"].to_numpy(),
            train_targets,
            test["harmonised_variety"].to_numpy(),
        )

        inner_folds = GroupKFold(n_splits=4)
        search = GridSearchCV(
            model,
            parameter_grid,
            cv=inner_folds,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        )
        search.fit(train, train_targets, groups=train["fruit_group"].to_numpy())
        predictions[test_indices] = np.asarray(search.predict(test)).ravel()
        fold_numbers[test_indices] = fold_number
        selected_settings.append(search.best_params_)

    results = data.copy()
    results["predicted_brix"] = predictions
    results["fold"] = fold_numbers
    results["model"] = (
        f"{model_kind}-{feature_kind}"
        + ("-variety" if include_variety else "-spectra")
    )
    results["fruit_baseline"] = fruit_baseline
    results["variety_baseline"] = variety_baseline
    results["residual"] = results["brix"] - predictions
    return results, selected_settings


def summarize_performance(predictions):
    result = calculate_metrics(predictions["brix"], predictions["predicted_brix"])
    result.update({
        f"fruit_mean_{key}": value
        for key, value in calculate_metrics(
            predictions["brix"], predictions["fruit_baseline"]
        ).items()
    })
    result.update({
        f"variety_mean_{key}": value
        for key, value in calculate_metrics(
            predictions["brix"], predictions["variety_baseline"]
        ).items()
    })
    return result


def plot_diagnostics(predictions, table):
    sns.set_theme(style="whitegrid")

    representative = (
        table.sort_values(["fruit_type", "source_filename"])
        .groupby("fruit_type")
        .head(3)
    )
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, fruit_type in zip(axes, ("Guava", "Mango")):
        subset = representative[representative["fruit_type"] == fruit_type]
        for _, row in subset.iterrows():
            axis.plot(
                [WAVELENGTHS[channel] for channel in CHANNELS],
                [row[f"raw_{channel}_{WAVELENGTHS[channel]}nm"] for channel in CHANNELS],
                marker="o",
                linewidth=1,
                label=row["source_filename"][:30],
            )
        axis.set_title(f"{fruit_type}: representative raw spectra")
        axis.set_xlabel("Wavelength (nm)")
        axis.set_ylabel("Mean intensity")
        axis.legend(fontsize=7)

        single_figure, single_axis = plt.subplots(figsize=(7, 3.5))
        for _, row in subset.iterrows():
            single_axis.plot(
                [WAVELENGTHS[channel] for channel in CHANNELS],
                [row[f"raw_{channel}_{WAVELENGTHS[channel]}nm"] for channel in CHANNELS],
                marker="o",
                linewidth=1,
                label=row["source_filename"][:30],
            )
        single_axis.set_title(f"{fruit_type}: representative raw spectra")
        single_axis.set_xlabel("Wavelength (nm)")
        single_axis.set_ylabel("Mean intensity")
        single_axis.legend(fontsize=7)
        single_figure.tight_layout()
        single_figure.savefig(
            OUTPUT_DIR / f"representative_{fruit_type.lower()}_spectra.png",
            dpi=180,
        )
        plt.close(single_figure)

    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "representative_raw_spectra.png", dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, fruit_type in zip(axes, ("Guava", "Mango")):
        subset = predictions[predictions["fruit_type"] == fruit_type]
        axis.scatter(subset["brix"], subset["predicted_brix"], s=18, alpha=0.65)
        limits = [
            min(subset["brix"].min(), subset["predicted_brix"].min()),
            max(subset["brix"].max(), subset["predicted_brix"].max()),
        ]
        axis.plot(limits, limits, "k--", linewidth=1)
        axis.set_title(f"{fruit_type}: actual vs predicted")
        axis.set_xlabel("Actual Brix")
        axis.set_ylabel("Predicted Brix")
        axis.set_xlim(limits)
        axis.set_ylim(limits)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(11, 5))
    sns.boxplot(
        data=predictions,
        x="harmonised_variety",
        y="residual",
        hue="fruit_type",
        dodge=True,
        ax=axis,
    )
    axis.axhline(0, color="black", linestyle="--")
    axis.set_xlabel("Harmonised variety")
    axis.set_ylabel("Residual (actual - predicted)")
    axis.tick_params(axis="x", rotation=45)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "residuals_by_variety.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 5))
    sns.scatterplot(
        data=predictions,
        x="reference_gap_days",
        y="residual",
        hue="device_id",
        style="fruit_type",
        ax=axis,
    )
    axis.axhline(0, color="black", linestyle="--")
    axis.set_xlabel("Reference time gap (days)")
    axis.set_ylabel("Residual (actual - predicted)")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "residuals_by_reference_gap.png", dpi=180)
    plt.close(figure)
