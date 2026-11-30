import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from config import CDAI_FEATURES, DATA_COLUMNS, MEDS


def load_raw_data(path):
    df = pd.read_csv(path, float_precision="round_trip")
    if df.columns.tolist() != DATA_COLUMNS:
        raise ValueError("Unexpected analysis dataset columns. See data/README.md for the schema.")
    if len(df) != 139 or df.isna().any().any():
        raise ValueError("The study input must contain 139 complete records.")
    if not df["Sex"].isin(["F", "M"]).all() or not df[MEDS].isin(["Y", "N"]).all().all():
        raise ValueError("Sex must be F/M and medication indicators must be Y/N.")
    if not np.isfinite(df.drop(columns=["Sex", *MEDS]).to_numpy(dtype=float)).all():
        raise ValueError("Clinical variables must be finite.")
    df["CDAI"] = df[CDAI_FEATURES].sum(axis=1)
    # Preserve the revision's DAS28-CRP values. Last-bit changes affect model selection.
    return df


def encode_ml_data(raw):
    df = raw.copy()
    df["Sex"] = LabelEncoder().fit_transform(df["Sex"])
    for col in MEDS:
        df[col] = df[col].map({"Y": 1, "N": 0}).astype(int)
    df["Target"] = (df["DAS28_CRP"] > 3.2).astype(int)
    return df
