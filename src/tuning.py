"""Auto MPG: model optimisation with cross-validation and hyperparameter tuning.

Usage (from the repository root):
    python src/tuning.py

Steps:
1. Reuse the cleaning, split and preprocessing from baseline.py
   (same train/test split, random_state=42).
2. Score the Linear Regression baseline with 5-fold cross-validation.
3. Tune Ridge, Random Forest and Gradient Boosting with GridSearchCV
   (5-fold CV on the training set, scored by RMSE).
4. Evaluate every final model once on the held-out test set.
5. Save metrics, best hyperparameters and a comparison chart to reports/.
"""

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from sklearn.pipeline import Pipeline

import baseline as bl

REPORTS = bl.REPORTS
FIGURES = bl.FIGURES
CV = KFold(n_splits=5, shuffle=True, random_state=bl.RANDOM_STATE)
SCORING = "neg_root_mean_squared_error"


def make_pipeline(model) -> Pipeline:
    return Pipeline([("prep", bl.build_preprocessor()), ("model", model)])


SEARCH_SPACES = {
    "Ridge": (
        Ridge(),
        {"model__alpha": [0.01, 0.1, 1, 10, 100]},
    ),
    "Random Forest": (
        RandomForestRegressor(random_state=bl.RANDOM_STATE, n_jobs=-1),
        {
            "model__n_estimators": [200, 400],
            "model__max_depth": [None, 8, 12],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": [0.5, 1.0],
        },
    ),
    "Gradient Boosting": (
        GradientBoostingRegressor(random_state=bl.RANDOM_STATE),
        {
            "model__n_estimators": [200, 400],
            "model__learning_rate": [0.03, 0.1],
            "model__max_depth": [2, 3, 4],
            "model__subsample": [0.8, 1.0],
        },
    ),
}


def run_baseline_cv(X_train, y_train):
    pipe = make_pipeline(LinearRegression())
    scores = -cross_val_score(pipe, X_train, y_train, cv=CV, scoring=SCORING)
    pipe.fit(X_train, y_train)
    return pipe, scores


def tune_models(X_train, y_train) -> dict:
    tuned = {}
    for name, (model, grid) in SEARCH_SPACES.items():
        search = GridSearchCV(
            make_pipeline(model), grid, cv=CV, scoring=SCORING, n_jobs=-1
        )
        search.fit(X_train, y_train)
        best_idx = search.best_index_
        cv_rmse = -search.cv_results_["mean_test_score"][best_idx]
        cv_std = search.cv_results_["std_test_score"][best_idx]
        tuned[name] = {
            "estimator": search.best_estimator_,
            "cv_rmse": cv_rmse,
            "cv_std": cv_std,
            "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
            "n_candidates": len(search.cv_results_["params"]),
        }
        print(f"{name:<18} CV RMSE {cv_rmse:.3f} ± {cv_std:.3f}  best: {tuned[name]['best_params']}")
    return tuned


def plot_comparison(df: pd.DataFrame, path: Path) -> None:
    """Bar chart of CV RMSE (with std) and test RMSE for every model."""
    order = df.sort_values("test_rmse", ascending=False)
    y = np.arange(len(order))
    h = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(y + h / 2, order["cv_rmse"], h, xerr=order["cv_std"], color="#9ecae1",
            label="5-fold CV RMSE (train)", capsize=3)
    ax.barh(y - h / 2, order["test_rmse"], h, color="#3182bd", label="Test RMSE")
    for yi, v in zip(y, order["test_rmse"]):
        ax.text(v + 0.05, yi - h / 2, f"{v:.2f}", va="center", fontsize=9)
    baseline_rmse = df.loc[df["model"] == "Linear Regression (baseline)", "test_rmse"].iloc[0]
    ax.axvline(baseline_rmse, ls="--", color="grey", lw=1)
    ax.set_yticks(y, order["model"])
    ax.set_xlabel("RMSE (mpg) - lower is better")
    ax.set_title("Tuned models vs Linear Regression baseline")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)

    df = bl.clean_data(bl.load_data())
    X_train, X_test, y_train, y_test = bl.split_data(df)

    base_model, base_scores = run_baseline_cv(X_train, y_train)
    print(f"{'Linear Regression':<18} CV RMSE {base_scores.mean():.3f} ± {base_scores.std():.3f}  (baseline)")

    tuned = tune_models(X_train, y_train)

    rows = [{
        "model": "Linear Regression (baseline)",
        "cv_rmse": base_scores.mean(),
        "cv_std": base_scores.std(),
        **{f"test_{k}": v for k, v in bl.evaluate("", base_model, X_test, y_test).items() if k != "model"},
    }]
    for name, info in tuned.items():
        test = bl.evaluate(name, info["estimator"], X_test, y_test)
        rows.append({
            "model": f"{name} (tuned)",
            "cv_rmse": info["cv_rmse"],
            "cv_std": info["cv_std"],
            **{f"test_{k}": v for k, v in test.items() if k != "model"},
        })

    results = pd.DataFrame(rows).round(3)
    base_rmse = results.loc[0, "test_rmse"]
    results["test_rmse_improvement_%"] = ((base_rmse - results["test_rmse"]) / base_rmse * 100).round(1)
    print("\nFinal comparison:")
    print(results.to_string(index=False))

    results.to_csv(REPORTS / "tuning_results.csv", index=False)
    with open(REPORTS / "best_params.json", "w") as f:
        json.dump({k: v["best_params"] for k, v in tuned.items()}, f, indent=2, default=float)

    plot_comparison(results, FIGURES / "model_comparison.png")
    print(f"\nSaved results and chart to {REPORTS.relative_to(bl.ROOT)}/")


if __name__ == "__main__":
    main()
