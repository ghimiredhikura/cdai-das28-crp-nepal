# CDAI and DAS28-CRP agreement in rheumatoid arthritis

> **Scientific Reports** · Open access · Published 20 November 2026
>
> **CDAI and DAS28-CRP agreement in rheumatoid arthritis: a tertiary-care cross-sectional study with exploratory machine learning**
>
> Santosh Ghimire, Buddhi Paudyal, Deepak Ghimire, Lucky Sharma, Kanshiram B. K., Md Abdus Samad, and A. S. M. Sanwar Hosen
>
> [Read the article and supplement · DOI 10.1038/s41598-026-79823-1](https://doi.org/10.1038/s41598-026-79823-1)

## Study and data

The study compared two rheumatoid arthritis disease activity measures from the same visit in 139 treated patients at a tertiary-care center in Nepal. The Clinical Disease Activity Index (CDAI) uses joint counts and global assessments. DAS28-CRP also incorporates C-reactive protein.

The de-identified CSV contains one row per participant. The workflow calculates CDAI from its components and uses the stored DAS28-CRP score as the reference. The included variables and units are documented alongside the input. [Analysis CSV](data/analysis_dataset.csv) · [Data dictionary](data/README.md)

## Main results

Binary disease activity agreed in **92.8%** of cases (Cohen’s κ **0.855**). For detecting DAS28-CRP > 3.2, CDAI > 10 had **88.1%** sensitivity and **97.2%** specificity. The ROC-AUC was **0.983**.

| CDAI category | DAS28-CRP remission or low | DAS28-CRP moderate or high |
| --- | ---: | ---: |
| Remission or low | 70 | 8 |
| Moderate or high | 2 | 59 |

Four-level agreement was **71.9%**, with a quadratic weighted κ of **0.887**.

![Four-level agreement between CDAI and DAS28-CRP disease activity categories.](assets/figure-s1.png)

*Figure S1. The diagonal cells show participants assigned to the same disease activity category by both measures.*

### Exploratory machine learning

Both examples use the CDAI components plus age, sex, disease duration, general health, and medication use. Values are mean ± standard deviation across five internal validation folds.

- **Classification.** Random forest identified moderate or high disease activity with **94.3% ± 4.8% accuracy** and a ROC-AUC of **0.983 ± 0.020**.
- **Regression.** XGBoost estimated continuous DAS28-CRP with a **mean absolute error of 0.241 ± 0.025 points** and an R² of **0.958 ± 0.008**.

## Reproduce the results

The pinned dependencies resolve on 64-bit Windows with CPython 3.12–3.14 (`>=3.12,<3.15`). The full workflow was verified with **Python 3.13.14**. Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python scripts/run_all.py
```

The workflow writes these outputs under `results/`.

- **`tables/`** holds cohort summaries, agreement and threshold analyses, results for the included classifiers and regressors, and the SHAP feature ranking.
- **`figures/`** holds the ROC and threshold plot, the four-level agreement heatmap, the XGBoost prediction plot, and the SHAP feature importance plot.
- **`run_metadata.json`** records the input checksum and software versions.

## Citation

Cite Ghimire et al. (2026) for the study. Cite the Zenodo version DOI **10.5281/zenodo.24673852** for the code and dataset in `v1.0.0`. [Scientific Reports article](https://doi.org/10.1038/s41598-026-79823-1) · [Zenodo archive](https://doi.org/10.5281/zenodo.24673852) · [GitHub release](https://github.com/ghimiredhikura/cdai-das28-crp-nepal/releases/tag/v1.0.0) · [Citation metadata](CITATION.cff)

## Licenses

- The analysis code in `scripts/` is licensed under the [MIT License](LICENSE).
- The de-identified dataset in `data/analysis_dataset.csv` is licensed under [CC BY 4.0](data/LICENSE.md).
