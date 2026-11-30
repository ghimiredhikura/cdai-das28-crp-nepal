# Analysis data

`analysis_dataset.csv` contains 139 records from the final revision’s analysis dataset. The export omits study serial numbers and workbook metadata. The row order is kept for the seeded cross-validation.

- `Age` and `Disease_Duration` are in years. `Sex` is F or M.
- `SJC` and `TJC` are swollen and tender joint counts over 28 joints. `CRP` is in mg/L.
- `GH` is general health on a 0–100 mm visual analogue scale. `PGA` and `EGA` are patient and evaluator global assessments on 0–10 cm scales.
- `Methotrexate`, `Hydroxychloroquine`, `Tofacitinib`, `Sulfasalazine` and `Leflunomide` are current use (Y or N).
- `DAS28_CRP` is the full-precision score from the final revision and the outcome used by the models.

The analysis code computes CDAI as the sum of TJC, SJC, PGA and EGA. The original DAS28-CRP calculation uses TJC, SJC, GH and CRP.

The dataset is licensed under [CC BY 4.0](LICENSE.md).
