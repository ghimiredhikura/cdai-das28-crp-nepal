import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import CDAI_FEATURES, EXTENDED_FEATURES


def run(df, table_dir, jobs):
    feature_sets = {
        "CDAI Features": CDAI_FEATURES,
        "CDAI + Extended Features": [*CDAI_FEATURES, *EXTENDED_FEATURES],
    }
    tuned = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=42),
            {"C": [0.001, 0.01, 0.1, 1, 10], "penalty": ["l2"], "solver": ["lbfgs"]},
        ),
        "SVM (RBF Kernel)": (
            SVC(probability=True, random_state=42),
            {"C": [0.1, 1, 10, 100], "gamma": ["scale", "auto", 0.01, 0.001], "kernel": ["rbf"]},
        ),
    }
    no_tune = {"Random Forest": RandomForestClassifier(random_state=42)}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scaler = StandardScaler()
    rows = []

    for feature_set_name, features in feature_sets.items():
        X = df[features]
        y = df["Target"]
        best_models = {}
        best_params = {}
        for name, (model, grid_values) in tuned.items():
            # Match the revision workflow's scaling during grid search.
            X_used = scaler.fit_transform(X)
            grid = GridSearchCV(model, grid_values, cv=5, scoring="roc_auc", n_jobs=jobs)
            grid.fit(X_used, y)
            best_models[name] = grid.best_estimator_
            best_params[name] = grid.best_params_
        for name, model in no_tune.items():
            best_models[name] = model
            best_params[name] = {"random_state": 42, "hyperparameters": "scikit-learn defaults"}

        for name, model in best_models.items():
            scores = {"Accuracy": [], "Precision": [], "Recall": [], "ROC-AUC": []}
            for train_idx, test_idx in cv.split(X, y):
                X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
                if name in ["Logistic Regression", "SVM (RBF Kernel)"]:
                    X_train = scaler.fit_transform(X_train)
                    X_test = scaler.transform(X_test)
                else:
                    X_train = X_train.values
                    X_test = X_test.values
                fitted = clone(model)
                fitted.fit(X_train, y_train)
                y_pred = fitted.predict(X_test)
                y_prob = fitted.predict_proba(X_test)[:, 1]
                scores["Accuracy"].append(accuracy_score(y_test, y_pred))
                scores["Precision"].append(precision_score(y_test, y_pred, zero_division=0))
                scores["Recall"].append(recall_score(y_test, y_pred, zero_division=0))
                scores["ROC-AUC"].append(roc_auc_score(y_test, y_prob))
            row = {
                "Model": name,
                "Feature set": feature_set_name,
                "Selected parameters": best_params[name],
            }
            for metric, values in scores.items():
                row[f"{metric} mean"] = np.mean(values)
                row[f"{metric} SD"] = np.std(values)
                row[metric] = f"{np.mean(values):.4f} +/- {np.std(values):.4f}"
            rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(table_dir / "ml_classification_metrics.csv", index=False)
    return out
