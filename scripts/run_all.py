"""Regenerate the study's analysis outputs from the 139-record analysis CSV."""

import argparse
import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "analysis_dataset.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_CSV, help="Path to the analysis CSV")
    parser.add_argument("--output", type=Path, default=ROOT / "results", help="Output directory")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel grid-search workers")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    if not args.data.is_file():
        parser.error(f"Analysis CSV not found: {args.data}. See data/README.md.")

    # Limit worker-internal threads before importing the analysis libraries.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    os.environ["MPLBACKEND"] = "Agg"

    import agreement_thresholds
    import clinical_summary
    import ml_classification
    import ml_regression
    import shap_analysis
    import xgb_prediction_plot
    from data_prep import encode_ml_data, load_raw_data

    raw = load_raw_data(args.data)
    df = encode_ml_data(raw)
    tables = args.output / "tables"
    figures = args.output / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    print("Clinical summaries and agreement", flush=True)
    clinical_summary.run(raw, tables)
    agreement_thresholds.run(raw, tables, figures)
    print("Classification and regression", flush=True)
    ml_classification.run(df, tables, args.jobs)
    ml_regression.run(df, tables, args.jobs)
    xgb_prediction_plot.run(df, tables, figures, args.jobs)
    print("SHAP figures", flush=True)
    shap_analysis.run(df, tables, figures)

    packages = ("numpy", "pandas", "scipy", "scikit-learn", "xgboost", "shap", "matplotlib", "seaborn", "statsmodels")
    manifest = {
        "input_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "rows": len(raw),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: version(name) for name in packages},
        "grid_search_jobs": args.jobs,
    }
    (args.output / "run_metadata.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Outputs written to {args.output}")


if __name__ == "__main__":
    main()
