"""Step 3: lender risk scores with bootstrap confidence ranges.

Public HMDA has no credit scores, so these are screening scores for
prioritizing review, not findings of discrimination.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from src import config

IN = "data/processed/hmda_clean.parquet"
OUT = "outputs/lender_scores.csv"


def fit_expected(df):
    """Predict each applicant's denial chance from credit factors only."""
    m = smf.logit(
        "denied ~ np.log(income) + np.log(loan_amount) + dti + loan_to_value_ratio + C(loan_type)",
        data=df).fit(disp=0)
    print(m.summary().tables[1])
    df = df.copy()
    df["resid"] = df["denied"] - m.predict(df)
    return df


def gap(d):
    """Unexplained denial rate for minority applicants minus that for White applicants."""
    minority = d.loc[d["group"] != "White", "resid"].mean()
    white = d.loc[d["group"] == "White", "resid"].mean()
    return minority - white


def lender_scores(df, min_each=30, n_boot=500, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for lei, d in df.groupby("lei"):
        n_min = (d["group"] != "White").sum()
        n_wht = (d["group"] == "White").sum()
        if n_min < min_each or n_wht < min_each:
            continue
        boots = [gap(d.sample(len(d), replace=True, random_state=int(rng.integers(10**9))))
                 for _ in range(n_boot)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({"lei": lei, "name": d["name"].iat[0], "n_apps": len(d),
                     "gap": gap(d), "gap_lo": lo, "gap_hi": hi})
    s = pd.DataFrame(rows)
    s["flagged"] = s["gap_lo"] > 0
    s["risk"] = s["gap"].clip(lower=0) * np.log(s["n_apps"])
    s["large"] = s["n_apps"] >= s["n_apps"].quantile(config.LARGE_QUANTILE)
    s["base_days"] = np.where(s["large"], config.DAYS_LARGE, config.DAYS_SMALL)
    return s.sort_values("risk", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    df = fit_expected(pd.read_parquet(IN))
    s = lender_scores(df)
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    s.to_csv(OUT, index=False)
    print(f"\nlenders scored: {len(s)}  flagged: {s['flagged'].sum()}")
    print(s.head(10)[["name", "n_apps", "gap", "gap_lo", "gap_hi", "flagged"]].round(3).to_string(index=False))
