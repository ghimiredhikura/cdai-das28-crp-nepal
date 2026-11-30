import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

from config import SEED


def run(df, table_dir, fig_dir):
    plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
    full_feature_names = {
        "Age": "Age (years)",
        "Sex": "Sex (Male=1, Female=0)",
        "Disease_Duration": "Disease Duration (years)",
        "SJC": "Swollen Joint Count",
        "TJC": "Tender Joint Count",
        "CRP": "C-Reactive Protein (mg/L)",
        "GH": "General Health",
        "PGA": "Patient Global Assessment",
        "EGA": "Evaluator Global Assessment",
        "CDAI": "Clinical Disease Activity Index",
        "DAS28_CRP": "Disease Activity Score 28 - CRP",
        "Methotrexate": "Methotrexate (Y=1, N=0)",
        "Hydroxychloroquine": "Hydroxychloroquine (Y=1, N=0)",
        "Tofacitinib": "Tofacitinib (Y=1, N=0)",
        "Sulfasalazine": "Sulfasalazine (Y=1, N=0)",
        "Leflunomide": "Leflunomide (Y=1, N=0)",
    }
    df = df.rename(columns=full_feature_names)
    X = df.drop(
        columns=[
            "Disease Activity Score 28 - CRP",
            "C-Reactive Protein (mg/L)",
            "Clinical Disease Activity Index",
            "Target",
        ]
    )
    y = df["Target"]

    # The bar plot explains a full-cohort fit with the default model settings.
    model = XGBClassifier(eval_metric="logloss", random_state=SEED)
    model.fit(X, y)
    shap_values = shap.Explainer(model)(X)
    ranking = pd.DataFrame(
        {"Feature": list(X.columns), "Mean absolute SHAP": np.abs(shap_values.values).mean(axis=0)}
    ).sort_values("Mean absolute SHAP", ascending=False)
    ranking.to_csv(table_dir / "shap_feature_ranking.csv", index=False)

    plt.figure(figsize=(16, 8))
    shap.plots.bar(shap_values, max_display=8, show=False)
    ax = plt.gca()
    for bar in ax.patches:
        bar.set_facecolor("#6baed6")
        bar.set_edgecolor("black")
        bar.set_linewidth(0.5)
    for label in ax.get_yticklabels():
        label.set_color("black")
    plt.subplots_adjust(left=0.4)
    plt.tight_layout()
    plt.savefig(fig_dir / "bar_summary_plot.pdf", dpi=600)
    plt.close()
