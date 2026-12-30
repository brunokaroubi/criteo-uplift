"""Sanity checks for the Qini curve, Qini coefficient and uplift deciles.

Simulated randomized experiment with a known, heterogeneous treatment effect:
ranking by the true effect must beat random ranking, and ranking by the
reverse of the true effect must do worse than random.
"""

import numpy as np

from src.uplift_metrics import qini_coefficient, qini_curve, uplift_by_decile


def _simulate(n: int = 40_000, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=n)  # effect modifier
    treatment = (rng.uniform(size=n) < 0.85).astype(int)  # Criteo-like 85% treated
    tau = 0.20 * x  # true CATE rises with x
    p = 0.10 + treatment * tau
    outcome = (rng.uniform(size=n) < p).astype(int)
    return x, tau, treatment, outcome, rng


def test_qini_curve_starts_at_origin_and_ends_at_rescaled_difference():
    x, _, t, y, _ = _simulate(n=2_000)
    xs, q = qini_curve(x, t, y)
    assert xs[0] == 0.0 and q[0] == 0.0
    assert xs[-1] == 1.0
    n_t, n_c = t.sum(), (1 - t).sum()
    expected_end = y[t == 1].sum() - y[t == 0].sum() * n_t / n_c
    assert np.isclose(q[-1], expected_end)


def test_qini_coefficient_orders_oracle_random_and_reversed():
    _, tau, t, y, rng = _simulate()
    oracle = qini_coefficient(tau, t, y)
    reversed_ = qini_coefficient(-tau, t, y)
    random_ = qini_coefficient(rng.uniform(size=len(tau)), t, y)
    assert oracle > 0
    assert reversed_ < 0
    assert reversed_ < random_ < oracle


def test_uplift_by_decile_top_bin_beats_bottom_bin_for_oracle():
    _, tau, t, y, _ = _simulate()
    rows = uplift_by_decile(tau, t, y, n_bins=10)
    assert len(rows) == 10
    assert sum(r["n"] for r in rows) == len(tau)
    assert rows[0]["decile"] == 1
    assert rows[0]["observed_uplift"] > rows[-1]["observed_uplift"]
