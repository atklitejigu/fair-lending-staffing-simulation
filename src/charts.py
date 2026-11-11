"""Step 10: charts for the README. Lenders are anonymized by risk rank."""
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src import config
from src.simulate import monte_carlo
from src.optimize import optimize

warnings.filterwarnings("ignore", category=DeprecationWarning)
HIGHLIGHT, MUTED, DARK = "#2a6f97", "#b8c4cc", "#333333"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def chart_gaps(s):
    d = s.sort_values("gap").reset_index(drop=True)
    d["label"] = [f"Lender {i:02d}" for i in range(len(d), 0, -1)]
    colors = np.where(d["flagged"], HIGHLIGHT, MUTED)
    fig, ax = plt.subplots(figsize=(7, 11))
    ax.errorbar(d["gap"] * 100, d.index,
                xerr=[(d["gap"] - d["gap_lo"]) * 100, (d["gap_hi"] - d["gap"]) * 100],
                fmt="none", ecolor=colors, elinewidth=1.2)
    ax.scatter(d["gap"] * 100, d.index, c=colors, s=18, zorder=3)
    ax.axvline(0, color=DARK, linewidth=0.8)
    ax.set_yticks(d.index, d["label"], fontsize=6)
    ax.set_xlabel("Adjusted denial gap, minority minus White (percentage points)")
    ax.set_title(f"{int(d['flagged'].sum())} of {len(d)} lenders flagged: 95% range entirely above zero",
                 loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig("figures/lender_gaps.png", dpi=200)


def chart_staffing(s, n_senior=config.N_SENIOR, reps=200):
    juniors = list(range(2, 17, 2))
    sim, opt = [], []
    for nj in juniors:
        r = monte_carlo(s, nj, n_senior, reps=reps)
        sim.append(r)
        opt.append(optimize(s, nj, n_senior)[1])
    mean = [r["coverage_mean"] * 100 for r in sim]
    lo = [r["coverage_p05"] * 100 for r in sim]
    hi = [r["coverage_p95"] * 100 for r in sim]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.fill_between(juniors, lo, hi, color=HIGHLIGHT, alpha=0.18, linewidth=0)
    ax.plot(juniors, mean, color=HIGHLIGHT, linewidth=2, label="Highest risk first (simulated mean, 5th to 95th)")
    ax.plot(juniors, [o * 100 for o in opt], color=DARK, linewidth=1.5, linestyle="--", label="Optimal assignment")
    ax.set_xlabel(f"Junior examiners (with {n_senior} senior)")
    ax.set_ylabel("Flagged risk examined in a year (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Coverage rises with staffing; the simple rule trails optimal most when staff is scarce",
                 loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig("figures/coverage_by_staffing.png", dpi=200)


def chart_sensitivity(sens):
    d = sens.sort_values("total")
    labels = {"n_junior": "Junior examiners", "n_senior": "Senior examiners", "dur_mult": "Exam length"}
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.barh([labels[i] for i in d["input"]], d["total"], xerr=d["total_ci"],
            color=[MUTED] * (len(d) - 1) + [HIGHLIGHT], error_kw={"elinewidth": 1, "ecolor": DARK})
    ax.set_xlabel("Total Sobol index (share of variation in coverage)")
    ax.set_xlim(0, 1)
    ax.set_title("What drives coverage", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig("figures/sensitivity.png", dpi=200)


if __name__ == "__main__":
    s = pd.read_csv("outputs/lender_scores.csv")
    chart_gaps(s)
    chart_staffing(s)
    chart_sensitivity(pd.read_csv("outputs/sensitivity.csv"))
    print("saved: figures/lender_gaps.png, figures/coverage_by_staffing.png, figures/sensitivity.png")
