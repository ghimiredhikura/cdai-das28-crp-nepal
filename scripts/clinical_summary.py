"""Clinical summaries and interval calculations from the analysis cohort."""

import pandas as pd
from sklearn.metrics import confusion_matrix
from statsmodels.stats.proportion import proportion_confint

from config import MEDS


def run(df, table_dir):
    continuous = ["Age", "Disease_Duration", "TJC", "SJC", "CRP", "GH", "PGA", "EGA", "CDAI", "DAS28_CRP"]
    baseline = df[continuous].quantile([0.25, 0.5, 0.75]).T
    baseline.columns = ["Q1", "Median", "Q3"]
    baseline.index.name = "Variable"
    baseline.to_csv(table_dir / "table1_continuous.csv")

    counts = {"Female": df["Sex"].eq("F").sum(), "Male": df["Sex"].eq("M").sum()}
    counts.update({med: df[med].eq("Y").sum() for med in MEDS})
    categorical = pd.DataFrame({"Count": counts})
    categorical["Percent"] = 100 * categorical["Count"] / len(df)
    categorical.index.name = "Variable"
    categorical.to_csv(table_dir / "table1_categorical.csv")

    pred = df["CDAI"].gt(10)
    ref = df["DAS28_CRP"].gt(3.2)
    discordant = df.loc[(pred == 0) & (ref == 1)]
    columns = ["Age", "Sex", "TJC", "SJC", "PGA", "EGA", "GH", "CRP", *MEDS]
    cases = discordant[columns].reset_index(drop=True)
    cases.index = pd.RangeIndex(1, len(cases) + 1, name="Discordant Case")
    cases.to_csv(table_dir / "table3_discordant_cases.csv")
    discordant[["TJC", "SJC", "PGA", "EGA", "CRP", "GH"]].mean().to_csv(
        table_dir / "discordant_case_means.csv", header=["Mean"], index_label="Variable"
    )
    write_intervals(pred, ref, table_dir)


def write_intervals(pred, ref, table_dir):
    matrix = confusion_matrix(ref, pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    rows = []
    for name, correct, total in [("Sensitivity", tp, tp + fn), ("Specificity", tn, tn + fp)]:
        lo, hi = proportion_confint(correct, total, method="wilson")
        rows.append((name, correct / total, lo, hi))
    pd.DataFrame(rows, columns=["Statistic", "Estimate", "95% Wilson CI lower", "95% Wilson CI upper"]).to_csv(
        table_dir / "clinical_confidence_intervals.csv", index=False
    )
