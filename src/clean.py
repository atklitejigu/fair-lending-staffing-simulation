"""Step 2: clean 2025 Virginia HMDA home purchase records."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

RAW_CSV = "data/raw/hmda_va_2025.csv"
RAW_FILERS = "data/raw/filers_va_2025.json"
OUT = "data/processed/hmda_clean.parquet"

# Debt to income is reported in bins at the low and high ends, exact values in between
DTI_MAP = {"<20%": 15, "20%-<30%": 25, "30%-<36%": 33, "50%-60%": 55, ">60%": 65}


def parse_dti(x):
    if x in DTI_MAP:
        return DTI_MAP[x]
    return pd.to_numeric(x, errors="coerce")


def clean(path_csv=RAW_CSV, path_filers=RAW_FILERS):
    df = pd.read_csv(path_csv, low_memory=False)
    print(f"raw rows: {len(df):,}")

    # Filters the API could not apply
    df = df[(df["lien_status"] == 1)
            & (df["occupancy_type"] == 1)
            & (df["construction_method"] == 1)
            & (df["total_units"].astype(str) == "1")].copy()
    print(f"after loan filters: {len(df):,}")

    df["denied"] = (df["action_taken"] == 3).astype(int)
    for col in ["income", "loan_amount", "loan_to_value_ratio"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["dti"] = df["debt_to_income_ratio"].map(parse_dti)

    df["group"] = np.select(
        [df["derived_ethnicity"] == "Hispanic or Latino",
         df["derived_race"] == "Black or African American",
         (df["derived_race"] == "White") & (df["derived_ethnicity"] == "Not Hispanic or Latino")],
        ["Hispanic", "Black", "White"], default=None)

    df = df.dropna(subset=["income", "loan_amount", "loan_to_value_ratio", "dti", "group"])
    df = df[(df["income"] > 0) & (df["loan_to_value_ratio"].between(1, 150))]
    print(f"after cleaning: {len(df):,}")

    with open(path_filers) as f:
        raw = json.load(f)
    names = pd.DataFrame(raw["institutions"])[["lei", "name"]]
    return df.merge(names, on="lei", how="left")


if __name__ == "__main__":
    df = clean()
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT)
    print(f"lenders: {df['lei'].nunique():,}  denial rate: {df['denied'].mean():.3f}")
    print(df["group"].value_counts())
