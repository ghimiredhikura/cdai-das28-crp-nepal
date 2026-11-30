import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import auc, cohen_kappa_score, confusion_matrix, roc_curve

from config import add_category, pct_ci
from heatmap import make_heatmap


def run(df, table_dir, fig_dir):
    cdai = df["CDAI"]
    das = df["DAS28_CRP"]
    y = (das > 3.2).astype(int)

    fpr, tpr, _ = roc_curve(y, cdai)
    roc_auc = auc(fpr, tpr)
    pred = (cdai > 10).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()

    pearson_r, pearson_p = pearsonr(cdai, das)
    spearman_rho, spearman_p = spearmanr(cdai, das)
    pd.DataFrame(
        [
            {
                "Pearson r": pearson_r,
                "Pearson p": pearson_p,
                "Spearman rho": spearman_rho,
                "Spearman p": spearman_p,
                "ROC-AUC": roc_auc,
                "Clinical CDAI cutoff (strict)": 10,
                "Sensitivity": tp / (tp + fn),
                "Specificity": tn / (tn + fp),
            }
        ]
    ).to_csv(table_dir / "agreement_threshold_summary.csv", index=False)

    correlation = pd.DataFrame(
        [
            {"Statistic": "Pearson r", "Estimate": pearson_r, "p-value": pearson_p, "Interpretation": "Linear association"},
            {
                "Statistic": "Spearman rho",
                "Estimate": spearman_rho,
                "p-value": spearman_p,
                "Interpretation": "Rank-based monotonic association",
            },
        ]
    )
    correlation.to_csv(table_dir / "table_correlation_pearson_spearman.csv", index=False)

    cdai_cat = add_category(cdai, "CDAI")
    das_cat = add_category(das, "DAS28")
    table = pd.crosstab(cdai_cat, das_cat)
    table.index.name = "CDAI_4cat"
    table.to_csv(table_dir / "table_four_level_cdai_vs_das28.csv")

    write_supporting_tables(cdai, das, cdai_cat, das_cat, table, roc_auc, table_dir)
    make_roc_scatter_figure(cdai, das, fpr, tpr, roc_auc, pearson_r, spearman_rho, fig_dir)
    make_heatmap(table, fig_dir)


def write_supporting_tables(cdai, das, cdai_cat, das_cat, table, roc_auc, table_dir):
    original_pred = (cdai > 10).astype(int)
    original_ref = (das > 3.2).astype(int)
    rem_pred = (cdai > 2.8).astype(int)
    rem_ref = (das >= 2.6).astype(int)

    cdai_binary_label = np.where(original_pred == 1, "MDA/HDA", "Remission/LDA")
    das_binary_label = np.where(original_ref == 1, "MDA/HDA", "Remission/LDA")
    binary = pd.crosstab(pd.Series(cdai_binary_label, name="CDAI_binary"), pd.Series(das_binary_label))
    binary = binary.reindex(index=["Remission/LDA", "MDA/HDA"], columns=["Remission/LDA", "MDA/HDA"])
    binary.to_csv(table_dir / "table_binary_remission_lda_vs_mda_hda.csv")

    low_moderate = table.reindex(columns=["LDA", "MDA"])[["LDA", "MDA"]]
    low_moderate.to_csv(table_dir / "table_low_moderate_stratification.csv")

    write_low_moderate_summary(cdai_cat, das_cat, table_dir)
    write_threshold_sensitivity(cdai, original_ref, original_pred, rem_ref, rem_pred, roc_auc, table_dir)
    write_kappa_table(cdai_cat, das_cat, original_pred, original_ref, table_dir)


def write_low_moderate_summary(cdai_cat, das_cat, table_dir):
    rows = []
    frame = pd.DataFrame({"CDAI": cdai_cat, "DAS28": das_cat})
    for category in ["LDA", "MDA"]:
        subset = frame[frame["DAS28"] == category]
        n = len(subset)
        exact = int((subset["CDAI"] == category).sum())
        if category == "LDA":
            same_side = int(subset["CDAI"].isin(["Remission", "LDA"]).sum())
        else:
            same_side = int(subset["CDAI"].isin(["MDA", "HDA"]).sum())

        distribution_parts = []
        for cdai_group in ["Remission", "LDA", "MDA", "HDA"]:
            count = int((subset["CDAI"] == cdai_group).sum())
            distribution_parts.append(f"{cdai_group}={count}")
        distribution = "; ".join(distribution_parts)
        rows.append(
            {
                "DAS28-CRP category": category,
                "N": n,
                "Exact same CDAI category": exact,
                "Exact same CDAI category %": f"{100 * exact / n:.1f}%",
                "Same binary side of 3.2/10 treatment threshold": same_side,
                "Same binary side %": f"{100 * same_side / n:.1f}%",
                "CDAI category distribution": distribution,
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(table_dir / "table_low_moderate_summary.csv", index=False)


def write_threshold_sensitivity(cdai, original_ref, original_pred, rem_ref, rem_pred, roc_auc, table_dir):
    rows = []
    for label, ref_text, cdai_text, ref_values, pred_values, auc_value in [
        ("Original binary target: remission/LDA vs MDA/HDA", ">3.2", ">10", original_ref, original_pred, roc_auc),
        ("Sensitivity analysis: remission vs non-remission", ">=2.6", ">2.8", rem_ref, rem_pred, auc(*roc_curve(rem_ref, cdai)[:2])),
    ]:
        tn, fp, fn, tp = confusion_matrix(ref_values, pred_values).ravel()
        n = int(tp + fp + tn + fn)
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        f1 = 2 * precision * recall / (precision + recall)
        rows.append(
            {
                "Analysis": label,
                "DAS28-CRP reference threshold": ref_text,
                "CDAI threshold": cdai_text,
                "N": n,
                "TP": int(tp),
                "FP": int(fp),
                "TN": int(tn),
                "FN": int(fn),
                "Accuracy": pct_ci(int(tp + tn), n),
                "Sensitivity/Recall": pct_ci(int(tp), int(tp + fn)),
                "Specificity": pct_ci(int(tn), int(tn + fp)),
                "Precision/PPV": pct_ci(int(tp), int(tp + fp)),
                "F1": f"{f1:.3f}",
                "ROC-AUC": f"{auc_value:.3f}",
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(table_dir / "table_cdai_threshold_baseline_and_remission_sensitivity.csv", index=False)


def write_kappa_table(cdai_cat, das_cat, original_pred, original_ref, table_dir):
    labels = ["Remission", "LDA", "MDA", "HDA"]
    frame = pd.DataFrame(
        [
            {
                "Comparison": "Four-level categories",
                "Observed agreement": f"{100 * np.mean(cdai_cat == das_cat):.1f}%",
                "Cohen kappa": f"{cohen_kappa_score(cdai_cat, das_cat, labels=labels):.3f}",
                "Weighted kappa": f"{cohen_kappa_score(cdai_cat, das_cat, labels=labels, weights='quadratic'):.3f}",
            },
            {
                "Comparison": "Binary remission/LDA vs MDA/HDA",
                "Observed agreement": f"{100 * np.mean(original_pred == original_ref):.1f}%",
                "Cohen kappa": f"{cohen_kappa_score(original_pred, original_ref):.3f}",
                "Weighted kappa": "not applicable",
            },
        ]
    )
    frame.to_csv(table_dir / "table_agreement_kappa_statistics.csv", index=False)


def make_roc_scatter_figure(cdai, das, fpr, tpr, roc_auc, pearson_r, spearman_rho, fig_dir):
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25), constrained_layout=False)

    axes[0].plot(fpr, tpr, color="#c76a00", lw=2, label=f"AUC = {roc_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], color="0.35", lw=1, ls="--")
    axes[0].set_xlim(-0.02, 1.02)
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].set_xlabel("1 - Specificity")
    axes[0].set_ylabel("Sensitivity")
    axes[0].set_title("ROC Analysis")
    axes[0].legend(loc="lower right", frameon=False)
    axes[0].grid(True, color="0.88", lw=0.7)

    sns.regplot(
        x=cdai,
        y=das,
        ax=axes[1],
        scatter_kws={"s": 18, "alpha": 0.82, "color": "#2f6f9f", "edgecolors": "none"},
        line_kws={"color": "#b2182b", "lw": 1.6, "label": "Linear fit"},
        ci=95,
        seed=42,
    )
    axes[1].axhline(2.6, color="#666666", linestyle="--", linewidth=1, label="DAS28 remission 2.6")
    axes[1].axhline(3.2, color="#333333", linestyle=":", linewidth=1.2, label="DAS28 LDA 3.2")
    axes[1].axvline(2.8, color="#999999", linestyle="--", linewidth=1, label="CDAI remission 2.8")
    axes[1].axvline(10, color="#555555", linestyle=":", linewidth=1.2, label="CDAI LDA 10")
    axes[1].set_xlabel("CDAI")
    axes[1].set_ylabel("DAS28-CRP")
    axes[1].set_title("CDAI vs DAS28-CRP With Thresholds")
    axes[1].grid(True, color="0.88", lw=0.7)
    axes[1].legend(loc="lower right", fontsize=7.2, frameon=True)
    axes[1].text(
        0.03,
        0.96,
        f"Pearson r = {pearson_r:.3f}\nSpearman rho = {spearman_rho:.3f}",
        transform=axes[1].transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        bbox={"facecolor": "white", "edgecolor": "0.8", "boxstyle": "round,pad=0.25", "alpha": 0.9},
    )
    fig.tight_layout(pad=0.1, w_pad=0.45)
    fig.subplots_adjust(left=0.055, right=0.995, wspace=0.18)
    fig.savefig(fig_dir / "Figure2_ROC_threshold_scatter_combined.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "Figure2_ROC_threshold_scatter_combined.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
