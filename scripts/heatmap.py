import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

def make_heatmap(table, fig_dir):
    labels = {"LDA": "Low disease\nactivity", "MDA": "Moderate disease\nactivity", "HDA": "High disease\nactivity"}
    table = table.rename(index=labels, columns=labels)
    cmap = LinearSegmentedColormap.from_list("white_to_navy", ["#ffffff", "#d6e4ef", "#78a7c8", "#1a5276"])
    fig, ax = plt.subplots(figsize=(6.06, 3.47))
    ax.imshow(table.values, cmap=cmap, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(table.shape[1]))
    ax.set_xticklabels(table.columns, fontsize=11)
    ax.set_yticks(range(table.shape[0]))
    ax.set_yticklabels(table.index, fontsize=11)
    ax.set_xlabel("DAS28-CRP category", fontsize=12)
    ax.set_ylabel("CDAI category", fontsize=12)
    for side, spine in ax.spines.items():
        spine.set_visible(True)
        spine.set_color("#111111" if side in {"left", "bottom"} else "#eaecee")
        spine.set_linewidth(1.0 if side in {"left", "bottom"} else 0.8)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            value = int(table.values[i, j])
            ax.text(j, i, str(value), ha="center", va="center", fontsize=11, fontweight="bold",
                    color="white" if value >= 20 else "#1a1a2e")
    ax.set_xticks([x - 0.5 for x in range(1, table.shape[1])], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, table.shape[0])], minor=True)
    ax.grid(which="minor", color="#eaecee", linewidth=0.8)
    ax.tick_params(axis="x", which="major", bottom=True, top=False, length=4, width=0.8)
    ax.tick_params(axis="y", which="major", left=True, right=False, length=4, width=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)
    fig.tight_layout(pad=0.4)
    fig.savefig(fig_dir / "FigureS1_four_level_agreement_heatmap.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "FigureS1_four_level_agreement_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
