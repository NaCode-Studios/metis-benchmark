"""The effort engine: a size law, a Gaussian process on what it leaves over, and
a predictive distribution calibrated by normalized jackknife+.

One model in log-hours, z = log(effort):

    z = a + b * log(size) + g(features) + noise

* The size law `a + b * log(size)` enters as an explicit linear basis with a Gaussian
  prior on (a, b) (Rasmussen & Williams 2006, sec. 2.7). Its prior is vague unless the
  caller passes a measured `SlopePrior`, for example the random-effects slope pooled
  over the public datasets (`pooled_slope_prior`).
* `g` is a zero-mean GP with an RBF kernel on the OTHER features only. Size is kept out
  of the RBF on purpose: the posterior mean is then exactly linear in log(size), so more
  size never yields fewer hours. The product engine it replaces predicted 3,445 hours at
  1,000 function points and 1,423 at 3,000.
* Every hyperparameter (the RBF amplitude and length-scale, the noise) is set by the
  marginal likelihood. When the features carry nothing, the amplitude collapses and the
  model is the size law; no threshold decides that.

Calibration is jackknife+ (Barber, Candes, Ramdas, Tibshirani 2021) on scores normalized
by each leave-one-out model's own predictive standard deviation. With the kernel
hyperparameters fixed at their fitted values, every leave-one-out mean and variance has
a closed form (a rank-one downdate of the full posterior), so the whole calibration costs
one Cholesky factorization: no project is held out of the fit and none is spent on a
calibration block. Normalization does continuously what the fixed 1.25 out-of-domain
factor and the Mondrian size terciles tried to do with cut-offs: a project far from the
data gets a larger predictive variance and therefore a proportionally wider band.

The output is a distribution, not an interval: for a new project the engine returns the
n values mu_-i(x) + s_-i(x) * r_i (r_i the normalized leave-one-out residual of project
i), and every quantity the product shows is read off them: the median, any quantile, a
two-sided band, the probability that a quote is exceeded, and the probability of landing
within +-25%.

The fixed-hyperparameter shortcut means the n leave-one-out models share hyperparameters
learned on all n projects. That leaks a handful of numbers, not the data; the coverage
that counts is the one measured on later projects the fit never saw
(scripts/run_engine.py, reports/results/postg0_engine.md).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, DotProduct, Kernel, WhiteKernel

from metis_benchmark.track_a.composite_gp import OnColumns
from metis_benchmark.track_a.pooling import _dersimonian_laird, _ols_loglog

# Prior variance that stands for "let the data decide" on the size-law coefficients, in
# log-effort units: a standard deviation of 10 on the elasticity and on the intercept,
# against elasticities that sit between 0.5 and 1.5 everywhere they have been measured.
# A wider value changes no prediction at the precision anyone reads them
# (tests/test_engine.py::test_vague_prior_is_vague).
VAGUE_VAR = 1e2

# Slack on the order-statistic index level * (n + 1). The levels arrive as floats such as
# (1 - 0.90) / 2 = 0.04999999999999999, and without it 20 * that floors to 0: nineteen
# projects, exactly enough for a 90% band, would get an unbounded one.
_ORDER_EPS = 1e-9


@dataclass(frozen=True)
class SlopePrior:
    """Gaussian prior on the size elasticity b in log(effort) = a + b * log(size)."""

    mean: float
    var: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.mean) and math.isfinite(self.var) and self.var > 0):
            raise ValueError(f"slope prior needs a finite mean and a positive variance, got {self}")


def pooled_slope_prior(contributions: list[tuple[np.ndarray, np.ndarray]]) -> SlopePrior:
    """The predictive prior for a new dataset's elasticity, pooled over others.

    Random effects over per-dataset OLS slopes (DerSimonian-Laird, as in
    `track_a.pooling`): a new organization's slope is drawn from N(b_0, tau^2), and b_0
    itself is uncertain, so the prior variance is tau^2 + Var(b_0).
    """
    slopes, variances = [], []
    for size, effort in contributions:
        _, b, var = _ols_loglog(size, effort)
        if np.isfinite(var):
            slopes.append(b)
            variances.append(var)
    if len(slopes) < 2:
        raise ValueError("pooling a slope needs at least two datasets with a defined slope")
    slopes_a = np.asarray(slopes, dtype=float)
    var_a = np.asarray(variances, dtype=float)
    b_0, tau2 = _dersimonian_laird(slopes_a, var_a)
    var_b0 = 1.0 / float(np.sum(1.0 / (var_a + tau2)))
    return SlopePrior(mean=b_0, var=tau2 + var_b0)


class _FeatureMap:
    """Training-fitted transform for the non-size features: impute, log, standardize.

    Count-like columns (non-negative on the training rows) go through log1p, because
    function-point components are heavy-tailed; then every column is standardized so a
    single RBF length-scale is meaningful. Missing values take the training median, and a
    column with no spread on the training rows is dropped: it cannot inform the fit.
    """

    def fit(self, F: np.ndarray) -> "_FeatureMap":
        F = np.asarray(F, dtype=float)
        self.n_raw = F.shape[1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN column -> NaN median
            self.median = np.nanmedian(F, axis=0)
        self.median = np.where(np.isfinite(self.median), self.median, 0.0)
        filled = np.where(np.isnan(F), self.median, F)
        self.log = np.all(filled >= 0, axis=0)
        T = np.where(self.log, np.log1p(np.where(self.log, filled, 0.0)), filled)
        self.mean = T.mean(axis=0)
        self.std = T.std(axis=0)
        self.keep = self.std > 0
        # The observed support, for the out-of-range flag (raw units, NaN ignored).
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.lo = np.nanmin(F, axis=0)
            self.hi = np.nanmax(F, axis=0)
        return self

    @property
    def width(self) -> int:
        return int(self.keep.sum())

    def transform(self, F: np.ndarray) -> np.ndarray:
        F = np.asarray(F, dtype=float)
        if F.shape[1] != self.n_raw:
            raise ValueError(f"expected {self.n_raw} feature columns, got {F.shape[1]}")
        filled = np.where(np.isnan(F), self.median, F)
        # A negative value in a column that was count-like on training rows is outside
        # anything the fit has seen; clamping it at 0 keeps log1p defined.
        safe = np.where(self.log, np.maximum(filled, 0.0), filled)
        T = np.where(self.log, np.log1p(np.where(self.log, safe, 0.0)), safe)
        Z = (T[:, self.keep] - self.mean[self.keep]) / self.std[self.keep]
        return Z

    def outside(self, F: np.ndarray) -> np.ndarray:
        """Rows with any observed value outside the training range."""
        F = np.asarray(F, dtype=float)
        with np.errstate(invalid="ignore"):
            out = (F < self.lo) | (F > self.hi)
        return np.any(out & ~np.isnan(F), axis=1)


def _kernel(n_features: int, slope_var: float) -> Kernel:
    """Size-law basis + (RBF on the features) + white noise.

    Column 0 holds the centered log-size z. `c * (s0^2 + z z')` with c = slope_var and
    s0^2 = VAGUE_VAR / slope_var is the covariance of a + b*z with Var(a) = VAGUE_VAR and
    Var(b) = slope_var: the linear basis written as a kernel, all of it fixed.
    """
    basis = ConstantKernel(slope_var, "fixed") * OnColumns(
        DotProduct(sigma_0=math.sqrt(VAGUE_VAR / slope_var), sigma_0_bounds="fixed"), 0, 1
    )
    noise = WhiteKernel(noise_level=0.3, noise_level_bounds=(1e-4, 1e1))
    if n_features == 0:
        return basis + noise
    # Amplitude allowed down to 1e-4 (sd 0.01 in log-hours): the marginal likelihood can
    # switch the feature channel off when the features explain nothing.
    rbf = ConstantKernel(0.1, (1e-4, 1e1)) * OnColumns(
        RBF(length_scale=1.0, length_scale_bounds=(1e-1, 1e2)), 1, 1 + n_features
    )
    return basis + rbf + noise


@dataclass(frozen=True)
class EffortForecast:
    """The predictive distribution of effort for m projects.

    `log_values[j]` holds, sorted, the n conformal values for project j in log-hours.
    Quantiles follow the jackknife+ order statistics: an upper quantile at level p is the
    ceil(p(n+1))-th value and a lower one the floor(p(n+1))-th; a level the sample cannot
    resolve (fewer than about 1/(1-p) projects) returns an unbounded edge (0 hours or
    infinity) instead of an invented number.
    """

    log_values: np.ndarray
    mean_log: np.ndarray
    sd_log: np.ndarray
    out_of_range: np.ndarray

    @property
    def n(self) -> int:
        return int(self.log_values.shape[1])

    @property
    def median(self) -> np.ndarray:
        return np.exp(np.median(self.log_values, axis=1))

    def upper(self, level: float) -> np.ndarray:
        """Hours not exceeded with probability at least `level`."""
        k = math.ceil(level * (self.n + 1) - _ORDER_EPS)
        if k > self.n:
            return np.full(self.log_values.shape[0], np.inf)
        return np.exp(self.log_values[:, k - 1])

    def lower(self, level: float) -> np.ndarray:
        """Hours exceeded with probability at least 1 - `level`."""
        k = math.floor(level * (self.n + 1) + _ORDER_EPS)
        if k < 1:
            return np.zeros(self.log_values.shape[0])
        return np.exp(self.log_values[:, k - 1])

    def interval(self, coverage: float = 0.90) -> tuple[np.ndarray, np.ndarray]:
        """Two-sided band [lower((1-c)/2), upper((1+c)/2)]."""
        tail = (1.0 - coverage) / 2.0
        return self.lower(tail), self.upper(1.0 - tail)

    def cdf(self, hours: np.ndarray | float) -> np.ndarray:
        """P(actual <= hours), midpoint of the conformal predictive step."""
        t = np.log(np.broadcast_to(np.asarray(hours, dtype=float), (self.log_values.shape[0],)))
        below = (self.log_values <= t[:, None]).sum(axis=1)
        return (below + 0.5) / (self.n + 1)

    def prob_exceed(self, hours: np.ndarray | float) -> np.ndarray:
        """P(actual > hours): the risk that a quote of `hours` is overrun."""
        return 1.0 - self.cdf(hours)

    def prob_within(self, rel: float = 0.25) -> np.ndarray:
        """P(|median - actual| / actual <= rel): PRED(rel) of the median, read off the distribution.

        |p - y| / y <= rel  <=>  p / (1 + rel) <= y <= p / (1 - rel).
        """
        p = self.median
        lo, hi = np.log(p / (1.0 + rel)), np.log(p / (1.0 - rel))
        inside = (self.log_values >= lo[:, None]) & (self.log_values <= hi[:, None])
        return inside.sum(axis=1) / (self.n + 1)


class EffortEngine:
    """Fit once on closed projects, then forecast any number of new ones."""

    def __init__(
        self, slope_prior: SlopePrior | None = None, seed: int = 0, n_restarts: int = 4
    ) -> None:
        self.slope_prior = slope_prior
        self.seed = seed
        self.n_restarts = n_restarts
        self._fitted = False

    # -- fitting -----------------------------------------------------------------------

    def fit(
        self, size: np.ndarray, effort: np.ndarray, features: np.ndarray | None = None
    ) -> "EffortEngine":
        size = _positive(size, "size")
        effort = _positive(effort, "effort")
        if len(size) != len(effort):
            raise ValueError("size and effort must have the same length")
        n = len(effort)
        if n < 3:
            raise ValueError(f"the engine needs at least 3 closed projects, got {n}")

        log_s = np.log(size)
        self._center = float(log_s.mean())
        self._size_lo, self._size_hi = float(size.min()), float(size.max())
        z = log_s - self._center

        F = _as_matrix(features, n)
        self._features = _FeatureMap().fit(F)
        X = np.column_stack([z, self._features.transform(F)])

        y = np.log(effort)
        prior = self.slope_prior or SlopePrior(mean=1.0, var=VAGUE_VAR)
        # Prior mean of the law: the sample mean of log-effort at the mean log-size, and
        # the prior elasticity. The data then move both through the basis kernel.
        self._a0 = float(y.mean())
        self._b0 = float(prior.mean)
        self._slope_var = float(prior.var)
        target = y - (self._a0 + self._b0 * z)

        gp = GaussianProcessRegressor(
            kernel=_kernel(self._features.width, prior.var),
            normalize_y=False,
            n_restarts_optimizer=self.n_restarts,
            random_state=self.seed,
        )
        with warnings.catch_warnings():
            # A hyperparameter at its bound is the intended outcome when the features
            # carry nothing (amplitude -> floor); it is not a failure to report.
            warnings.simplefilter("ignore", ConvergenceWarning)
            gp.fit(X, target)
        self.kernel_ = gp.kernel_
        self._X = X

        K = self.kernel_(X)
        K[np.diag_indices_from(K)] += 1e-10
        A = cho_solve(cho_factor(K, lower=True), np.eye(n))
        self._A = 0.5 * (A + A.T)
        self._alpha = self._A @ target
        self._dA = np.diag(self._A).copy()

        # Leave-one-out quantities in closed form (R&W 2006, sec. 5.4.2).
        self.loo_residual_ = self._alpha / self._dA  # log(actual) - mu_-i(x_i)
        self.loo_sd_ = 1.0 / np.sqrt(self._dA)
        self.scores_ = self.loo_residual_ / self.loo_sd_
        self.n_ = n
        self._fitted = True
        return self

    # -- what the fit says about itself --------------------------------------------------

    @property
    def log_residual_sigma(self) -> float:
        """Out-of-sample scatter: sd of the leave-one-out log residuals."""
        self._check()
        return float(np.std(self.loo_residual_, ddof=1))

    @property
    def elasticity(self) -> float:
        """Posterior mean of b, the hours-per-size elasticity."""
        self._check()
        # d mu / d z at any point: the basis kernel is the only term that depends on z,
        # so the slope is b0 + Var(b) * sum_i z_i alpha_i, with Var(b) fixed by the prior.
        return float(self._b0 + self._slope_var * self._X[:, 0] @ self._alpha)

    # -- forecasting --------------------------------------------------------------------

    def predict(self, size: np.ndarray, features: np.ndarray | None = None) -> EffortForecast:
        self._check()
        size = _positive(size, "size")
        m = len(size)
        F = _as_matrix(features, m)
        z = np.log(size) - self._center
        Xs = np.column_stack([z, self._features.transform(F)])

        Kx = self.kernel_(self._X, Xs)  # (n, m), cross-covariance carries no noise term
        prior_var = self.kernel_.diag(Xs)  # (m,), includes the noise: y-predictive
        mu = self._a0 + self._b0 * z + Kx.T @ self._alpha
        C = self._A @ Kx  # (n, m)
        var = np.maximum(prior_var - np.sum(Kx * C, axis=0), 1e-12)

        # Downdate: the model without project i, evaluated at every new project.
        mu_loo = mu[None, :] - C * (self._alpha / self._dA)[:, None]
        var_loo = var[None, :] + C**2 / self._dA[:, None]
        V = mu_loo + np.sqrt(var_loo) * self.scores_[:, None]

        out = (size < self._size_lo) | (size > self._size_hi) | self._features.outside(F)
        return EffortForecast(
            log_values=np.sort(V.T, axis=1),
            mean_log=mu,
            sd_log=np.sqrt(var),
            out_of_range=out,
        )

    def _check(self) -> None:
        if not self._fitted:
            raise RuntimeError("the engine is not fitted; call fit() first")


def _positive(values: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError(f"{name} is empty")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0):
        raise ValueError(f"{name} must be finite and strictly positive")
    return arr


def _as_matrix(features: np.ndarray | None, n: int) -> np.ndarray:
    if features is None:
        return np.empty((n, 0))
    F = np.asarray(features, dtype=float)
    if F.ndim == 1:
        F = F[:, None]
    if F.shape[0] != n:
        raise ValueError(f"features have {F.shape[0]} rows, expected {n}")
    return F
