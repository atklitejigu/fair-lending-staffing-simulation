import pandas as pd
from src.clean import parse_dti
from src.simulate import run_year
from src.optimize import optimize


def toy():
    return pd.DataFrame({"lei": list("ABCD"), "risk": [4.0, 3.0, 2.0, 1.0], "flagged": True,
                         "large": [True, False, False, False], "base_days": [40, 15, 15, 15]})


def test_dti_parsing():
    assert parse_dti("<20%") == 15
    assert parse_dti("42") == 42


def test_simulation_is_reproducible():
    assert run_year(toy(), 1, 1, seed=1) == run_year(toy(), 1, 1, seed=1)


def test_simulation_finishes_more_with_more_staff():
    few = run_year(toy(), 1, 1, days=30, sigma=0.01, seed=0)
    many = run_year(toy(), 3, 1, days=30, sigma=0.01, seed=0)
    assert len(many) >= len(few)


def test_large_lenders_need_senior_examiners():
    chosen, _ = optimize(toy(), n_junior=2, n_senior=0)
    assert "A" not in [lei for _, lei in chosen]


def test_optimizer_respects_capacity():
    chosen, _ = optimize(toy(), n_junior=1, n_senior=0, days=20)
    assert len(chosen) == 1
