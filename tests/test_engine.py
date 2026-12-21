"""The effort engine: closed-form leave-one-out, monotonicity, calibration.

The engine's claims are structural, so each one is tested directly:
- the leave-one-out quantities are exact, not approximations, for fixed hyperparameters;
- effort never falls as size grows, at any quantile;
- the 90% band covers about 90% of new projects, and a quote at the p-th percentile is
  exceeded about (1 - p) of the time;
- a project far from the data gets a wider band, with no cut-off deciding it;
- the vague prior is vague, and a measured prior pulls a small sample toward it.
"""

import numpy as np
import pytest
from sklearn.gaussian_process import GaussianProcessRegressor

from metis_benchmark.engine import (
    VAGUE_VAR,
    EffortEngine,
    SlopePrior,
    pooled_slope_prior,
)


def _projects(n, rng, slope=0.9, sigma=0.4, feature_effect=0.0):
    size = np.exp(rng.uniform(2.0, 7.0, n))
    feats = np.column_stack([rng.uniform(0, 20, n), rng.normal(size=n)])
    log_effort = 1.0 + slope * np.log(size) + feature_effect * np.sin(feats[:, 1])
    effort = np.exp(log_effort + rng.normal(0.0, sigma, n))
    return size, effort, feats


def test_loo_is_exact_for_the_fitted_kernel():
    rng = np.random.default_rng(1)
    size, effort, feats = _projects(30, rng, feature_effect=0.5)
    eng = EffortEngine(seed=0).fit(size, effort, feats)
    target = np.log(effort) - (eng._a0 + eng._b0 * eng._X[:, 0])
    for i in range(len(size)):
        keep = np.arange(len(size)) != i
        gp = GaussianProcessRegressor(kernel=eng.kernel_, optimizer=None, alpha=1e-10)
        gp.fit(eng._X[keep], target[keep])
        mu, sd = gp.predict(eng._X[i : i + 1], return_std=True)
        assert eng.loo_residual_[i] == pytest.approx(target[i] - mu[0], abs=1e-7)
        assert eng.loo_sd_[i] == pytest.approx(sd[0], abs=1e-7)


def test_effort_never_falls_as_size_grows():
    rng = np.random.default_rng(2)
    size, effort, feats = _projects(60, rng, feature_effect=0.6)
    eng = EffortEngine(seed=0).fit(size, effort, feats)
    grid = np.exp(np.linspace(0.0, 10.0, 300))  # far beyond the data on both sides
    fixed = np.tile(np.median(feats, axis=0), (len(grid), 1))
    dist = eng.predict(grid, fixed)
    for curve in (dist.median, dist.lower(0.05), dist.upper(0.8), dist.upper(0.95)):
        assert np.all(np.diff(curve) >= 0)


def test_band_covers_new_projects_at_the_nominal_rate():
    rng = np.random.default_rng(3)
    hits, over80 = [], []
    for _ in range(30):
        size, effort, _ = _projects(60, rng)
        new_size, new_effort, _ = _projects(200, rng)
        dist = EffortEngine(seed=0, n_restarts=0).fit(size, effort).predict(new_size)
        lo, hi = dist.interval(0.90)
        hits.append(np.mean((new_effort >= lo) & (new_effort <= hi)))
        over80.append(np.mean(new_effort > dist.upper(0.80)))
    assert 0.87 <= np.mean(hits) <= 0.94
    assert 0.16 <= np.mean(over80) <= 0.23


def test_a_project_far_from_the_data_gets_a_wider_band():
    rng = np.random.default_rng(4)
    size, effort, _ = _projects(40, rng)
    eng = EffortEngine(seed=0).fit(size, effort)
    inside = np.exp(np.mean(np.log(size)))
    far = size.max() * 50
    dist = eng.predict(np.array([inside, far]))
    lo, hi = dist.interval(0.90)
    width = np.log(hi / lo)
    assert width[1] > width[0] * 1.2
    assert list(dist.out_of_range) == [False, True]


def test_distribution_readouts_agree_with_each_other():
    rng = np.random.default_rng(5)
    size, effort, _ = _projects(50, rng)
    dist = EffortEngine(seed=0).fit(size, effort).predict(np.array([100.0, 1000.0]))
    lo, hi = dist.interval(0.90)
    assert np.all(lo < dist.median) and np.all(dist.median < hi)
    q80 = dist.upper(0.80)
    assert np.all(dist.prob_exceed(q80) <= 0.20 + 1e-12)
    assert np.all(dist.prob_exceed(lo) > dist.prob_exceed(hi))
    assert np.all((dist.prob_within(0.25) > 0) & (dist.prob_within(0.25) < 1))


def test_levels_a_small_sample_cannot_resolve_stay_unbounded():
    rng = np.random.default_rng(6)
    size, effort, _ = _projects(8, rng)
    dist = EffortEngine(seed=0).fit(size, effort).predict(np.array([200.0]))
    lo, hi = dist.interval(0.90)  # needs 19 projects to bound either side
    assert lo[0] == 0.0 and np.isinf(hi[0])
    assert np.isfinite(dist.upper(0.80)[0])  # 8 projects do resolve the 80th percentile


def test_nineteen_projects_bound_a_ninety_percent_band():
    # (1 - 0.90) / 2 * 20 is 0.9999999999999998 in floating point; the band must still
    # be read off the first and last of the nineteen values, not left unbounded.
    rng = np.random.default_rng(9)
    size, effort, _ = _projects(19, rng)
    dist = EffortEngine(seed=0).fit(size, effort).predict(np.array([200.0]))
    lo, hi = dist.interval(0.90)
    assert lo[0] == pytest.approx(np.exp(dist.log_values[0, 0]))
    assert hi[0] == pytest.approx(np.exp(dist.log_values[0, -1]))


def test_vague_prior_is_vague():
    rng = np.random.default_rng(7)
    size, effort, _ = _projects(40, rng)
    a = EffortEngine(seed=0).fit(size, effort)
    b = EffortEngine(slope_prior=SlopePrior(mean=0.0, var=VAGUE_VAR * 10), seed=0).fit(size, effort)
    x = np.array([50.0, 500.0])
    assert np.allclose(a.predict(x).median, b.predict(x).median, rtol=2e-3)
    slope, intercept = np.polyfit(np.log(size), np.log(effort), 1)
    assert a.elasticity == pytest.approx(slope, abs=0.01)


def test_a_measured_prior_pulls_a_small_sample():
    rng = np.random.default_rng(8)
    size, effort, _ = _projects(6, rng, slope=0.9, sigma=0.6)
    free = EffortEngine(seed=0).fit(size, effort)
    held = EffortEngine(slope_prior=SlopePrior(mean=0.9, var=0.01), seed=0).fit(size, effort)
    assert abs(held.elasticity - 0.9) < abs(free.elasticity - 0.9) or abs(free.elasticity - 0.9) < 0.05


def test_pooled_prior_sits_between_the_datasets():
    rng = np.random.default_rng(9)
    contrib = []
    for slope in (0.7, 0.9, 1.1):
        s, e, _ = _projects(80, rng, slope=slope, sigma=0.3)
        contrib.append((s, e))
    prior = pooled_slope_prior(contrib)
    assert 0.7 < prior.mean < 1.1
    assert prior.var > 0.01  # the three slopes really differ: tau^2 is not zero


def test_features_that_carry_nothing_reduce_to_the_size_law():
    rng = np.random.default_rng(10)
    size, effort, feats = _projects(80, rng)  # feature_effect = 0
    with_f = EffortEngine(seed=0).fit(size, effort, feats)
    without = EffortEngine(seed=0).fit(size, effort)
    x = np.exp(rng.uniform(2.0, 7.0, 20))
    fx = np.column_stack([rng.uniform(0, 20, 20), rng.normal(size=20)])
    diff = np.log(with_f.predict(x, fx).median / without.predict(x).median)
    assert np.max(np.abs(diff)) < 0.15


def test_rejects_what_it_cannot_model():
    with pytest.raises(ValueError):
        EffortEngine().fit(np.array([10.0, 20.0, -1.0]), np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError):
        EffortEngine().fit(np.array([10.0, 20.0]), np.array([1.0, 2.0]))
    with pytest.raises(RuntimeError):
        EffortEngine().predict(np.array([10.0]))
