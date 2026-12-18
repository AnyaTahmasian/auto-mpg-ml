# Auto MPG: Fuel-Efficiency Prediction

Predicting a car's fuel efficiency (miles per gallon) from its specifications, using the classic **Auto MPG** dataset (UCI Machine Learning Repository; 406 cars, 1970–1982).

The project has two stages:
1. **Preprocessing & baseline:** data cleaning, missing-value handling, and baseline models with evaluated metrics
2. **Optimization:** cross-validation and hyperparameter tuning (GridSearchCV), compared against the baseline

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
├── notebooks/
│   ├── 01_preprocessing_and_baseline.ipynb    # EDA, cleaning, baseline
│   └── 02_model_optimization.ipynb            # CV + hyperparameter tuning
├── src/
│   ├── baseline.py                            # preprocessing + baseline script
│   └── tuning.py                              # CV + GridSearchCV script
├── reports/
│   ├── baseline_metrics.csv / .json
│   ├── tuning_results.csv, best_params.json
│   └── figures/ (baseline_pred_vs_actual.png, model_comparison.png)
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
python src/baseline.py                 # stage 1: baseline
python src/tuning.py                   # stage 2: tuning (~1 min)
jupyter notebook notebooks/            # open the walkthrough notebook
```

## Stage 2: Model optimization & hyperparameter tuning

The second stage (`src/tuning.py`, `notebooks/02_model_optimization.ipynb`) builds on the baseline:

- **5-fold cross-validation** (`KFold`, shuffled) on the training set, giving a more reliable estimate than a single split
- **GridSearchCV** tuning of three models, each using the same preprocessing pipeline as the baseline:
  - Ridge: `alpha` (5 values)
  - Random Forest: `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features` (36 combinations)
  - Gradient Boosting: `n_estimators`, `learning_rate`, `max_depth`, `subsample` (24 combinations)
- Final evaluation of every model once on the same held-out test set

### Results

| Model | CV RMSE (± std) | Test RMSE | Test MAE | Test R² | Improvement vs baseline |
|---|---|---|---|---|---|
| Linear Regression (baseline) | 3.487 ± 0.248 | 2.857 | 2.264 | 0.848 | n/a |
| Ridge (tuned) | 3.480 ± 0.235 | 2.860 | 2.265 | 0.848 | -0.1% |
| Random Forest (tuned) | 2.958 ± 0.112 | **2.085** | **1.546** | **0.919** | **27.0%** |
| Gradient Boosting (tuned) | **2.795 ± 0.177** | 2.345 | 1.771 | 0.898 | 17.9% |

![Model comparison](reports/figures/model_comparison.png)

**Takeaways**
- Ridge doesn't help: the baseline's problem isn't overfitting but non-linearity.
- Tree-based models capture the non-linear relationships and clearly beat the baseline. Random Forest cuts test RMSE by about 27%.
- Gradient Boosting is best in cross-validation and Random Forest is best on the small (80-car) test set. CV is the more reliable guide for choosing between them.
- The best hyperparameters are saved in `reports/best_params.json`.

## Next steps

- Optuna for a wider hyperparameter search
- Feature engineering (power-to-weight ratio, brand extracted from the car name)
- Train the final model on all the data and save it
