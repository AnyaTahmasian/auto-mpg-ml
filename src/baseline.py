"""Auto MPG fuel-efficiency prediction: preprocessing + baseline models.

Usage (from the repository root):
    python src/baseline.py

Steps:
1. Load the raw Auto MPG dataset (data/auto_mpg.csv).
2. Clean it: standardise column names, drop duplicates, drop rows without
   a target value, convert the year column, normalise text columns.
3. Split into train/test sets.
4. Handle the remaining missing values (Horsepower) inside a scikit-learn
   pipeline, so imputation is learned from the training data only.
5. Train two baselines: a mean predictor (DummyRegressor) and
   Linear Regression.
6. Evaluate on the test set (RMSE, MAE, R^2) and save metrics and figures
   to reports/.
"""

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "auto_mpg.csv"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

TARGET = "mpg"
NUMERIC = ["cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year"]
CATEGORICAL = ["origin"]
RANDOM_STATE = 42
TEST_SIZE = 0.2

RENAME = {
    "Name": "name",
    "Miles_per_Gallon": "mpg",
    "Cylinders": "cylinders",
    "Displacement": "displacement",
    "Horsepower": "horsepower",
    "Weight_in_lbs": "weight",
    "Acceleration": "acceleration",
    "Year": "model_year",
    "Origin": "origin",
}


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV."""
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw data before modelling.

    - rename columns to short snake_case names
    - drop exact duplicate rows
    - drop rows with a missing target (mpg) - they cannot be used for training
    - convert the year (stored as a date) to an integer model year
    - strip/lowercase text columns
    Missing feature values (horsepower) are NOT filled here: they are imputed
    inside the model pipeline to avoid leaking test-set information.
    """
    df = df.rename(columns=RENAME).drop_duplicates().copy()
    df = df.dropna(subset=[TARGET])
    df["model_year"] = pd.to_datetime(df["model_year"]).dt.year
    df["origin"] = df["origin"].str.strip().str.lower()
    df["name"] = df["name"].str.strip().str.lower()
    return df.reset_index(drop=True)


def split_data(df: pd.DataFrame):
    X = df[NUMERIC + CATEGORICAL]
    y = df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)


def build_preprocessor() -> ColumnTransformer:
    """Median imputation + scaling for numbers, one-hot encoding for origin."""
    numeric = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)]
    )


def build_models() -> dict:
    return {
        "Mean predictor (Dummy)": Pipeline(
            [("prep", build_preprocessor()), ("model", DummyRegressor(strategy="mean"))]
        ),
        "Linear Regression": Pipeline(
            [("prep", build_preprocessor()), ("model", LinearRegression())]
        ),
    }


def evaluate(name: str, model, X_test, y_test) -> dict:
    pred = model.predict(X_test)
    return {
        "model": name,
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, pred))), 3),
        "mae": round(float(mean_absolute_error(y_test, pred)), 3),
        "r2": round(float(r2_score(y_test, pred)), 3),
    }


def plot_predictions(y_test, pred, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(y_test, pred, alpha=0.7, edgecolor="none")
    lims = [min(y_test.min(), pred.min()) - 1, max(y_test.max(), pred.max()) + 1]
    ax.plot(lims, lims, "--", color="grey", linewidth=1, label="Perfect prediction")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Actual MPG")
    ax.set_ylabel("Predicted MPG")
    ax.set_title("Linear Regression baseline: predicted vs actual")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)

    raw = load_data()
    print(f"Raw shape: {raw.shape}")
    print("Missing values per column:")
    print(raw.isna().sum().to_string(), "\n")

    df = clean_data(raw)
    print(f"Clean shape: {df.shape} (rows without a target removed)\n")

    X_train, X_test, y_train, y_test = split_data(df)
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows\n")

    results = []
    models = build_models()
    for name, model in models.items():
        model.fit(X_train, y_train)
        results.append(evaluate(name, model, X_test, y_test))

    results_df = pd.DataFrame(results)
    print("Test-set results:")
    print(results_df.to_string(index=False))

    results_df.to_csv(REPORTS / "baseline_metrics.csv", index=False)
    with open(REPORTS / "baseline_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    lr_pred = models["Linear Regression"].predict(X_test)
    plot_predictions(y_test, lr_pred, FIGURES / "baseline_pred_vs_actual.png")
    print(f"\nSaved metrics and figures to {REPORTS.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
