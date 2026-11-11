"""Step 5: discrete event simulation of a year of exams, with Monte Carlo."""
import numpy as np
import pandas as pd
import simpy
from src import config


def run_year(lenders, n_junior, n_senior, dur_mult=1.0, days=config.AVAILABLE_DAYS,
             sigma=config.DUR_SIGMA, seed=0, reserve_seniors=False):
    """One simulated year. Returns the exams finished within the year.

    reserve_seniors: if True, seniors only take large lender exams.
    """
    rng = np.random.default_rng(seed)
    env = simpy.Environment()
    senior = simpy.PriorityResource(env, capacity=max(n_senior, 1))
    junior = simpy.PriorityResource(env, capacity=max(n_junior, 1))
    done = []

    def exam(l):
        dur = rng.lognormal(np.log(l.base_days * dur_mult), sigma)
        if l.large or n_junior == 0:
            pool = senior
        elif reserve_seniors or n_senior == 0 or len(junior.queue) <= len(senior.queue):
            pool = junior
        else:
            pool = senior
        if pool is senior and n_senior == 0:
            return
        with pool.request(priority=-l.risk) as req:   # highest risk goes first
            yield req
            yield env.timeout(dur)
            if env.now <= days:
                done.append((l.lei, l.risk, env.now))

    for l in lenders[lenders["flagged"]].itertuples():
        env.process(exam(l))
    env.run(until=days)
    return done


def monte_carlo(lenders, n_junior, n_senior, dur_mult=1.0, reps=config.N_REPS,
                reserve_seniors=False):
    """Repeat the year many times; report coverage of flagged risk."""
    total = lenders.loc[lenders["flagged"], "risk"].sum()
    cov, cnt = [], []
    for r in range(reps):
        done = run_year(lenders, n_junior, n_senior, dur_mult, seed=r,
                        reserve_seniors=reserve_seniors)
        cov.append(sum(x[1] for x in done) / total if total else 0)
        cnt.append(len(done))
    return {"coverage_mean": float(np.mean(cov)),
            "coverage_p05": float(np.percentile(cov, 5)),
            "coverage_p95": float(np.percentile(cov, 95)),
            "exams_mean": float(np.mean(cnt))}


if __name__ == "__main__":
    lenders = pd.read_csv("outputs/lender_scores.csv")
    print(f"flagged lenders: {lenders['flagged'].sum()}  large among them: {(lenders['flagged'] & lenders['large']).sum()}")
    for nj, ns in [(2, 1), (4, 2), (config.N_JUNIOR, config.N_SENIOR)]:
        r = monte_carlo(lenders, nj, ns)
        print(f"{nj} junior / {ns} senior: coverage {r['coverage_mean']:.2f} "
              f"[{r['coverage_p05']:.2f} to {r['coverage_p95']:.2f}], exams {r['exams_mean']:.1f}")
