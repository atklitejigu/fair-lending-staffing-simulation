"""Step 7: linear program assigning examiners to lenders."""
import pulp
from src import config


def optimize(lenders, n_junior, n_senior, days=config.AVAILABLE_DAYS):
    """Choose which examiner takes which flagged lender to maximize risk covered."""
    L = lenders[lenders["flagged"]].reset_index(drop=True)
    examiners = [("S", i) for i in range(n_senior)] + [("J", i) for i in range(n_junior)]
    m = pulp.LpProblem("exam_assignment", pulp.LpMaximize)
    x = {(e, j): pulp.LpVariable(f"x_{e[0]}{e[1]}_{j}", cat="Binary")
         for e in examiners for j in L.index}

    m += pulp.lpSum(L.at[j, "risk"] * x[e, j] for e in examiners for j in L.index)
    for j in L.index:
        m += pulp.lpSum(x[e, j] for e in examiners) <= 1                       # examined at most once
        if L.at[j, "large"]:
            m += pulp.lpSum(x[e, j] for e in examiners if e[0] == "J") == 0     # seniors only
    for e in examiners:
        m += pulp.lpSum(L.at[j, "base_days"] * x[e, j] for j in L.index) <= days  # capacity

    m.solve(pulp.HiGHS(msg=False))
    chosen = [(e, L.at[j, "lei"]) for e in examiners for j in L.index
              if x[e, j].value() is not None and x[e, j].value() > 0.5]
    total = L["risk"].sum()
    covered = sum(L.loc[L["lei"] == lei, "risk"].iat[0] for _, lei in chosen) / total if total else 0
    return chosen, covered
