"""Assumptions for the examiner allocation model. Stated, not estimated."""
N_JUNIOR = 10          # examiners
N_SENIOR = 3           # only seniors can examine large lenders
DAYS = 250             # working days in a year
FL_SHARE = 0.3         # share of examiner time spent on fair lending
AVAILABLE_DAYS = int(DAYS * FL_SHARE)
DUR_SIGMA = 0.3        # spread of exam length (lognormal)
N_REPS = 1000          # Monte Carlo runs
LARGE_QUANTILE = 0.8   # lenders above this application count percentile are "large"
DAYS_LARGE = 60        # examiner days, large lender exam
DAYS_SMALL = 30        # examiner days, other lender exams
