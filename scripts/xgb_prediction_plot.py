import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import seaborn as sns
import scipy.stats as stats
import statsmodels.api as sm
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from config import CDAI_FEATURES, EXTENDED_FEATURES


def run(df, table_dir, fig_dir, jobs):
    feature_sets = {
        "XGBoost Regressor: CDAI Features": CDAI_FEATURES,
        "XGBoost Regressor: CDAI + Extended Features": [*CDAI_FEATURES, *EXTENDED_FEATURES],
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    param_grid = {
        "model__n_estimators": [50, 100, 200],
        "model__max_depth": [3, 5, 7],
        "model__learning_rate": [0.01, 0.1, 0.2],
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    sns.set_style("whitegrid")
    plt.rcParams["font.family"] = ["Times New Roman", "DejaVu Sans"]
    rows = []

    for ax, (title, features) in zip(axes, feature_sets.items()):
        X = df[features]
        y = df["DAS28_CRP"]
        grid = GridSearchCV(
            Pipeline([("scaler", StandardScaler()), ("model", XGBRegressor(objective="reg:squarederror", random_state=42))]),
            param_grid,
            cv=cv,
            scoring="neg_mean_absolute_error",
            n_jobs=jobs,
        )
        grid.fit(X, y)
        y_true_all, y_pred_all = [], []
        for train_idx, test_idx in cv.split(X, y):
            fitted = clone(grid.best_estimator_)
            fitted.fit(X.iloc[train_idx], y.iloc[train_idx])
            y_pred = fitted.predict(X.iloc[test_idx])
            y_true_all.extend(y.iloc[test_idx])
            y_pred_all.extend(y_pred)

        min_val = min(min(y_true_all), min(y_pred_all)) - 0.1
        max_val = max(max(y_true_all), max(y_pred_all)) + 0.1
        ax.scatter(y_true_all, y_pred_all, alpha=0.8, color="#2171b5", s=50, label="Data points")
        ax.plot([min_val, max_val], [min_val, max_val], color="#7f7f7f", linestyle="--", linewidth=2, label="Perfect Prediction")

        slope, intercept, _, _, _ = stats.linregress(y_true_all, y_pred_all)
        line_x = np.linspace(min_val, max_val, 100)
        line_y = slope * line_x + intercept
        x_sm = sm.add_constant(y_true_all)
        model_sm = sm.OLS(y_pred_all, x_sm).fit()
        x_pred = sm.add_constant(line_x)
        pred_frame = model_sm.get_prediction(x_pred).summary_frame(alpha=0.05)
        ax.plot(line_x, line_y, color="#d95f02", linestyle="-", linewidth=2, label=f"Fit line: y={slope:.2f}x+{intercept:.2f}")
        ax.fill_between(line_x, pred_frame["mean_ci_lower"], pred_frame["mean_ci_upper"], color="red", alpha=0.2, label="95% CI")

        ax.set_xlabel("Actual DAS28-CRP", fontsize=18)
        ax.set_ylabel("Predicted DAS28-CRP", fontsize=18)
        ax.set_title(title, fontsize=18)
        ax.set_xlim(min_val, max_val)
        ax.set_ylim(min_val, max_val)
        ax.tick_params(axis="both", labelsize=17)
        ax.xaxis.set_major_locator(ticker.MultipleLocator(1))
        ax.yaxis.set_major_locator(ticker.MultipleLocator(1))
        ax.grid(True, which="both", axis="both", linestyle="--", linewidth=0.5, alpha=0.7)
        r2 = r2_score(y_true_all, y_pred_all)
        mae = mean_absolute_error(y_true_all, y_pred_all)
        rmse = np.sqrt(mean_squared_error(y_true_all, y_pred_all))
        rows.append({"Panel": title, "R2": r2, "MAE": mae, "RMSE": rmse, "Slope": slope, "Intercept": intercept})
        text = f"$R^2$:   {r2:.3f}\nMAE:  {mae:.3f}\nRMSE: {rmse:.3f}"
        ax.text(
            0.05,
            0.95,
            text,
            transform=ax.transAxes,
            fontsize=13,
            va="top",
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "gray"},
        )

    pd.DataFrame(rows).to_csv(table_dir / "figure3_pooled_metrics.csv", index=False)
    fig.subplots_adjust(left=0.042, right=0.995, top=0.95, bottom=0.1, wspace=0.14)
    fig.savefig(fig_dir / "XGB_Predicted_vs_Actual_TwoPlots.pdf", dpi=600)
    fig.savefig(fig_dir / "XGB_Predicted_vs_Actual_TwoPlots.png", dpi=300)
    plt.close(fig)
