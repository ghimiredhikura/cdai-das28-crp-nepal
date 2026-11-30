import numpy as np
import pandas as pd


MEDS = ["Methotrexate", "Hydroxychloroquine", "Tofacitinib", "Sulfasalazine", "Leflunomide"]
CDAI_FEATURES = ["TJC", "SJC", "PGA", "EGA"]
EXTENDED_FEATURES = ["Age", "Sex", "Disease_Duration", "GH", *MEDS]
DATA_COLUMNS = [
    "Age", "Sex", "Disease_Duration", "SJC", "TJC", "CRP", "GH", "PGA", "EGA", *MEDS, "DAS28_CRP",
]
SEED = 42


def add_category(score, kind):
    labels = ["Remission", "LDA", "MDA", "HDA"]
    if kind == "CDAI":
        return pd.cut(score, [-np.inf, 2.8, 10, 22, np.inf], labels=labels)
    # DAS28-CRP of exactly 2.6 belongs to low disease activity.
    return pd.cut(score, [-np.inf, np.nextafter(2.6, -np.inf), 3.2, 5.1, np.inf], labels=labels)


def pct_ci(count, total):
    if total == 0:
        return "not estimable"
    z = 1.96
    p = count / total
    denom = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denom
    half = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denom
    return f"{100 * p:.1f}% ({100 * (center - half):.1f}%-{100 * (center + half):.1f}%)"
