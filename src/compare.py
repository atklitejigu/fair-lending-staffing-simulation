"""Step 8: simple rule, rule with seniors reserved, and optimal assignment."""
import warnings
import pandas as pd
from src.simulate import monte_carlo
from src.optimize import optimize

warnings.filterwarnings("ignore", category=DeprecationWarning)

if __name__ == "__main__":
    lenders = pd.read_csv("outputs/lender_scores.csv")
    rows = []
    for nj, ns in [(2, 1), (4, 2), (10, 3)]:
        base = monte_carlo(lenders, nj, ns)
        res = monte_carlo(lenders, nj, ns, reserve_seniors=True)
        chosen, opt = optimize(lenders, nj, ns)
        rows.append({"junior": nj, "senior": ns,
                     "rule": base["coverage_mean"],
                     "rule_reserve_seniors": res["coverage_mean"],
                     "reserve_p05": res["coverage_p05"], "reserve_p95": res["coverage_p95"],
                     "optimal": opt, "optimal_exams": len(chosen)})
    out = pd.DataFrame(rows)
    out["gap_closed"] = (out["rule_reserve_seniors"] - out["rule"]) / (out["optimal"] - out["rule"])
    out.to_csv("outputs/comparison.csv", index=False)
    print(out.round(3).to_string(index=False))
