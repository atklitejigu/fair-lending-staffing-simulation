"""Step 6: Sobol sensitivity analysis of simulated coverage."""
import numpy as np
import pandas as pd
from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol
from src.simulate import monte_carlo

PROBLEM = {"num_vars": 3,
           "names": ["n_junior", "n_senior", "dur_mult"],
           "bounds": [[2, 16], [1, 6], [0.7, 1.5]]}


def run(lenders, n=128, reps=20, seed=0):
    X = sobol_sample.sample(PROBLEM, n, seed=seed)
    Y = np.array([monte_carlo(lenders, int(round(a)), int(round(b)), c, reps=reps)["coverage_mean"]
                  for a, b, c in X])
    return X, Y, sobol.analyze(PROBLEM, Y, seed=seed)


if __name__ == "__main__":
    lenders = pd.read_csv("outputs/lender_scores.csv")
    X, Y, Si = run(lenders)
    out = pd.DataFrame({"input": PROBLEM["names"],
                        "first_order": Si["S1"], "first_order_ci": Si["S1_conf"],
                        "total": Si["ST"], "total_ci": Si["ST_conf"]})
    out.to_csv("outputs/sensitivity.csv", index=False)
    print(f"runs: {len(Y)}  coverage range: {Y.min():.2f} to {Y.max():.2f}\n")
    print(out.round(3).to_string(index=False))
