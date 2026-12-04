# Allocating Fair Lending Examiners: Simulation and Optimization with HMDA Data

A regulator has a limited examiner workforce and more lenders to review than it can cover in a year. This project scores Virginia mortgage lenders for fair lending review using 2025 public HMDA data, then uses simulation and optimization to ask how much risk different staffing levels and assignment rules can cover.

## Key findings

* **27 of 85 lenders were flagged.** Among lenders with at least 30 minority and 30 White home purchase applicants, 27 had an adjusted denial gap whose 95% bootstrap range sat entirely above zero. The largest gaps were close to 20 percentage points.
* **The default team covers most, but not all, flagged risk.** With 10 junior and 3 senior examiners working highest risk first, about 84% of flagged risk is examined in a year (5th to 95th percentile: 74% to 90%). An optimal assignment covers 94%.
* **Under the simple rule, junior headcount and exam length matter most.** Total Sobol indices: junior examiners 0.52, exam length 0.34, senior examiners 0.14.
* **The best assignment rule depends on staffing.** Reserving senior examiners for large lenders raises coverage at the default team from 84% to 88%, but lowers it on lean teams (57% to 51% with 4 junior and 2 senior), where flexibility matters more than specialization.

![Coverage by staffing](figures/coverage_by_staffing.png)
![Sensitivity](figures/sensitivity.png)
![Lender gaps](figures/lender_gaps.png)

## Method

1. **Data.** 2025 HMDA Snapshot for Virginia: approved and denied home purchase applications, first lien, owner occupied, site built, single unit. 60,503 applications from 562 lenders after cleaning.
2. **Risk scores.** A logistic regression predicts denial from income, loan amount, debt to income ratio, loan to value ratio and loan type. For each lender, the adjusted gap is the unexplained denial rate for Black and Hispanic applicants minus that for White applicants, with 500 bootstrap resamples for a 95% range. A lender is flagged when the whole range is above zero.
3. **Simulation.** A discrete event simulation (SimPy) runs a year of exams with limited junior and senior examiners, random exam lengths, and exams worked in order of risk. Each scenario runs 1,000 times (Monte Carlo).
4. **Sensitivity analysis.** Sobol indices (SALib) measure how much junior headcount, senior headcount and exam length drive coverage.
5. **Optimization.** A binary linear program (PuLP with the HiGHS solver) assigns examiners to lenders to maximize risk covered, subject to examiner capacity and a rule that only seniors examine large lenders. Its result is benchmarked against the simulated rules.

## Assumptions

All set in `src/config.py` and tested in the sensitivity analysis.

| Assumption | Value |
|---|---|
| Working days per year | 250 |
| Share of examiner time on fair lending | 30% |
| Exam length, large lender | 60 examiner days |
| Exam length, other lenders | 30 examiner days |
| Large lender | top 20% by application count |
| Exam length variation | lognormal, sigma 0.3 |

## Limitations

* Public HMDA has no credit scores, so adjusted gaps may partly reflect credit history. Scores are screening measures for prioritizing review, not findings of discrimination. Lenders are shown anonymized for this reason.
* Some lenders have small minority samples, which the bootstrap ranges reflect.
* Exam lengths and examiner capacity are assumptions, not estimates. The optimizer assumes exam lengths are known in advance, so the gap between optimal and simulated coverage is an upper bound on what better planning could gain.

## Run it

Download the data into `data/raw/`:

    mkdir -p data/raw
    curl -L --compressed -o data/raw/hmda_va_2025.csv "https://ffiec.cfpb.gov/v2/data-browser-api/view/csv?states=VA&years=2025&actions_taken=1,3&loan_purposes=1"
    curl -L -o data/raw/filers_va_2025.json "https://ffiec.cfpb.gov/v2/data-browser-api/view/filers?years=2025&states=VA"

Then from the project folder:

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python -m src.clean
    python -m src.risk
    python -m src.simulate
    python -m src.sensitivity
    python -m src.compare
    python -m src.charts
    pytest -q

## Project structure

    src/clean.py        cleaning and filters
    src/risk.py         adjusted gaps and bootstrap ranges
    src/simulate.py     discrete event simulation and Monte Carlo
    src/sensitivity.py  Sobol sensitivity analysis
    src/optimize.py     examiner assignment linear program
    src/compare.py      rules versus optimal
    src/charts.py       figures
    src/config.py       assumptions
    tests/              unit tests
