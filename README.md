# Auto MPG: Data Preprocessing & Baseline Model

Predicting a car's fuel efficiency (miles per gallon) from its specifications, using the classic **Auto MPG** dataset (UCI Machine Learning Repository; 406 cars, 1970–1982).

This first stage of the project covers loading the data, cleaning it, handling missing values, and training baseline models with evaluated performance metrics.

## Dataset

| Column | Description |
|---|---|
| `Miles_per_Gallon` | **Target**: fuel efficiency |
| `Cylinders`, `Displacement`, `Horsepower`, `Weight_in_lbs`, `Acceleration` | Numeric car specifications |
| `Year` | Model year |
| `Origin` | USA, Europe or Japan |
| `Name` | Car model name (not used as a feature) |

**Missing values:** 8 rows have no `Miles_per_Gallon` value and 6 rows have no `Horsepower` value.

## Preprocessing

1. Renamed the columns to short snake_case names
2. Removed duplicate rows
3. **Dropped the 8 rows with a missing target**, since they can't be used for training
4. Converted `Year` from a date to an integer model year
5. Split the data 80/20 into train and test sets (`random_state=42`)
6. Built a scikit-learn `Pipeline` + `ColumnTransformer`:
   - numeric features: **median imputation** (fills the missing `Horsepower` values), then standard scaling
   - `origin`: most-frequent imputation, then one-hot encoding

Imputation happens inside the pipeline, so it's learned from the training set only. This prevents data leakage from the test set.

## Baseline results (test set, 80 cars)

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Mean predictor (Dummy) | 7.347 | 5.955 | -0.004 |
| **Linear Regression** | **2.857** | **2.264** | **0.848** |

Linear Regression explains about 85% of the variance in fuel efficiency. Its residuals show a U-shaped pattern, which suggests non-linear relationships that more flexible models could capture.

![Predicted vs actual](reports/figures/baseline_pred_vs_actual.png)

## Project structure

```
auto-mpg-ml/
├── data/auto_mpg.csv                          # raw dataset
├── notebooks/01_preprocessing_and_baseline.ipynb  # exploration + full walkthrough
├── src/baseline.py                            # reproducible preprocessing + baseline script
├── reports/
│   ├── baseline_metrics.csv / .json           # saved metrics
│   └── figures/baseline_pred_vs_actual.png
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
python src/baseline.py                 # prints metrics, saves reports/
jupyter notebook notebooks/            # open the walkthrough notebook
```

## Next steps

- Non-linear models (Random Forest, Gradient Boosting)
- k-fold cross-validation
- Hyperparameter tuning with GridSearchCV / Optuna
- Comparison chart of every model against this baseline
