import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

from config import CDAI_FEATURES, EXTENDED_FEATURES


def run(df, table_dir, jobs):
    feature_sets = {
        "CDAI Features": CDAI_FEATURES,
        "CDAI + Extended Features": [*CDAI_FEATURES, *EXTENDED_FEATURES],
    }
    models = {
        "Linear Regression (Ridge)": {
            "pipeline": Pipeline([("scaler", StandardScaler()), ("model", Ridge())]),
            "params": {"model__alpha": [0.01, 0.1, 1, 10, 100]},
        },
        "Random Forest": {
            "pipeline": Pipeline([("model", RandomForestRegressor(random_state=42))]),
            "params": {
                "model__n_estimators": [50, 100, 200],
                "model__max_depth": [None, 5, 10],
                "model__min_samples_split": [2, 5],
            },
        },
        "XGBoost": {
            "pipeline": Pipeline([("model", XGBRegressor(objective="reg:squarederror", random_state=42))]),
            "params": {
                "model__n_estimators": [50, 100, 200],
                "model__max_depth": [3, 5, 7],
                "model__learning_rate": [0.01, 0.1, 0.2],
            },
        },
        "SVR": {
            "pipeline": Pipeline([("scaler", StandardScaler()), ("model", SVR())]),
            "params": {
                "model__C": [0.1, 1, 10],
                "model__gamma": ["scale", "auto"],
                "model__kernel": ["rbf", "linear"],
            },
        },
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    y = df["DAS28_CRP"]
    rows = []

    for feature_set_name, features in feature_sets.items():
        X = df[features]
        for name, config in models.items():
            grid = GridSearchCV(config["pipeline"], config["params"], cv=cv, scoring="neg_mean_absolute_error", n_jobs=jobs)
            grid.fit(X, y)
            scores = {"MAE": [], "RMSE": [], "R2": []}
            for train_idx, test_idx in cv.split(X, y):
                fitted = clone(grid.best_estimator_)
                fitted.fit(X.iloc[train_idx], y.iloc[train_idx])
                y_pred = fitted.predict(X.iloc[test_idx])
                y_test = y.iloc[test_idx]
                scores["MAE"].append(mean_absolute_error(y_test, y_pred))
                scores["RMSE"].append(np.sqrt(mean_squared_error(y_test, y_pred)))
                scores["R2"].append(r2_score(y_test, y_pred))
            row = {"Model": name, "Feature set": feature_set_name, "Selected parameters": grid.best_params_}
            for metric, values in scores.items():
                row[f"{metric} mean"] = np.mean(values)
                row[f"{metric} SD"] = np.std(values)
                row[metric] = f"{np.mean(values):.3f} +/- {np.std(values):.3f}"
            rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(table_dir / "ml_regression_metrics.csv", index=False)
    return out
