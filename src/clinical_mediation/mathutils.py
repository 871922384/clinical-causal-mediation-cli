"""Small numerical helpers implemented with the Python standard library."""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Iterable, Sequence

_NORMAL = NormalDist()

Matrix = list[list[float]]
Vector = list[float]


def normal_cdf(x: float) -> float:
    """Standard normal cumulative distribution function."""
    return _NORMAL.cdf(float(x))


def normal_ppf(q: float) -> float:
    """Standard normal quantile function."""
    q = float(q)
    if not 0.0 < q < 1.0:
        raise ValueError("normal_ppf requires 0 < q < 1")
    return _NORMAL.inv_cdf(q)


def two_sided_p(z: float) -> float:
    """Two-sided normal p-value for a z statistic."""
    return 2.0 * (1.0 - normal_cdf(abs(float(z))))


def z_critical(alpha: float) -> float:
    """Two-sided critical value at the given significance level."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    return normal_ppf(1.0 - alpha / 2.0)


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("mean of empty sequence")
    return math.fsum(values) / len(values)


def sample_variance(values: Sequence[float]) -> float:
    """Unbiased (n - 1) sample variance."""
    n = len(values)
    if n < 2:
        raise ValueError("sample_variance requires at least two values")
    m = mean(values)
    return math.fsum((v - m) ** 2 for v in values) / (n - 1)


def sample_sd(values: Sequence[float]) -> float:
    return math.sqrt(sample_variance(values))


def linear_space(start: float, stop: float, steps: int) -> list[float]:
    """Inclusive equally spaced grid, similar to numpy.linspace."""
    if steps < 2:
        raise ValueError("steps must be at least 2")
    if stop < start:
        raise ValueError("stop must be >= start")
    if steps == 2:
        return [float(start), float(stop)]
    step = (stop - start) / (steps - 1)
    grid = [start + i * step for i in range(steps)]
    grid[-1] = float(stop)
    return grid


def percentile(values: Iterable[float], q: float) -> float:
    """Linear-interpolation percentile (the numpy default)."""
    data = sorted(float(v) for v in values)
    if not data:
        raise ValueError("percentile of empty sequence")
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    if len(data) == 1:
        return data[0]
    position = (len(data) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return data[int(position)]
    weight = position - lower
    return data[lower] * (1.0 - weight) + data[upper] * weight


def percentile_interval(
    values: Sequence[float], alpha: float = 0.05
) -> tuple[float, float]:
    """Equal-tailed percentile confidence interval."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    return percentile(values, alpha / 2.0), percentile(values, 1.0 - alpha / 2.0)


def mat_zeros(rows: int, cols: int) -> Matrix:
    return [[0.0] * cols for _ in range(rows)]


def mat_transpose(a: Sequence[Sequence[float]]) -> Matrix:
    if not a:
        return []
    return [[float(a[i][j]) for i in range(len(a))] for j in range(len(a[0]))]


def mat_mul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Matrix:
    if not a or not b:
        raise ValueError("empty matrix")
    if len(a[0]) != len(b):
        raise ValueError("incompatible matrix dimensions")
    out = mat_zeros(len(a), len(b[0]))
    for i in range(len(a)):
        row = out[i]
        for k in range(len(b)):
            factor = float(a[i][k])
            if factor == 0.0:
                continue
            brow = b[k]
            for j in range(len(brow)):
                row[j] += factor * brow[j]
    return out


def mat_vec(a: Sequence[Sequence[float]], v: Sequence[float]) -> Vector:
    if not a:
        raise ValueError("empty matrix")
    if len(a[0]) != len(v):
        raise ValueError("incompatible matrix and vector dimensions")
    return [math.fsum(float(x) * float(y) for x, y in zip(row, v)) for row in a]


def invert_matrix(a: Sequence[Sequence[float]], tol: float = 1e-12) -> Matrix:
    """Gauss-Jordan inverse with partial pivoting.

    Raises ValueError for singular or numerically rank-deficient matrices.
    """
    n = len(a)
    if n == 0 or any(len(row) != n for row in a):
        raise ValueError("matrix must be square and non-empty")
    aug = [
        [float(a[i][j]) for j in range(n)]
        + [1.0 if i == j else 0.0 for j in range(n)]
        for i in range(n)
    ]
    scale = max(abs(aug[i][i]) for i in range(n)) or 1.0
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) <= tol * scale:
            raise ValueError("matrix is singular")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        pivot_value = aug[col][col]
        aug[col] = [value / pivot_value for value in aug[col]]
        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            if factor == 0.0:
                continue
            aug[row] = [
                aug[row][j] - factor * aug[col][j] for j in range(2 * n)
            ]
    return [row[n:] for row in aug]


def solve_linear_system(
    a: Sequence[Sequence[float]], b: Sequence[float], tol: float = 1e-12
) -> Vector:
    """Solve A x = b via the explicit inverse (small systems only)."""
    if len(a) != len(b):
        raise ValueError("incompatible dimensions")
    inverse = invert_matrix(a, tol=tol)
    return mat_vec(inverse, b)


def ols(
    design: Sequence[Sequence[float]],
    response: Sequence[float],
    tol: float = 1e-12,
) -> dict:
    """Ordinary least squares with classical (homoskedastic) inference.

    ``design`` must already include an intercept column.  Returns a dict with
    coefficients, standard errors, covariance matrix, residual standard
    deviation, R-squared and degrees of freedom.
    """
    n = len(design)
    if n != len(response):
        raise ValueError("design and response length mismatch")
    if n == 0:
        raise ValueError("empty regression")
    p = len(design[0])
    if p == 0 or any(len(row) != p for row in design):
        raise ValueError("design rows must have equal non-zero length")
    if n <= p:
        raise ValueError("regression requires more observations than parameters")
    y = [float(v) for v in response]
    if not all(math.isfinite(v) for v in y):
        raise ValueError("response contains non-finite values")
    xt = mat_transpose(design)
    xtx = mat_mul(xt, design)
    xty = mat_vec(xt, y)
    xtx_inv = invert_matrix(xtx, tol=tol)
    beta = mat_vec(xtx_inv, xty)
    fitted = mat_vec(design, beta)
    residuals = [y[i] - fitted[i] for i in range(n)]
    sse = math.fsum(r * r for r in residuals)
    df = n - p
    sigma2 = sse / df
    covariance = [[sigma2 * xtx_inv[i][j] for j in range(p)] for i in range(p)]
    se = [math.sqrt(max(covariance[i][i], 0.0)) for i in range(p)]
    y_mean = mean(y)
    sst = math.fsum((v - y_mean) ** 2 for v in y)
    r2 = 1.0 - sse / sst if sst > 0.0 else 0.0
    return {
        "coefficients": beta,
        "se": se,
        "covariance": covariance,
        "residuals": residuals,
        "fitted": fitted,
        "sigma2": sigma2,
        "sigma": math.sqrt(sigma2),
        "sse": sse,
        "sst": sst,
        "r2": r2,
        "df": df,
        "n": n,
        "p": p,
    }


def format_number(value: float, digits: int = 6) -> str:
    """Compact deterministic number formatting for reports and SVG."""
    if value is None:
        return "NA"
    if not math.isfinite(value):
        return "NA"
    if value == 0.0:
        return "0"
    if abs(value) >= 1e-4 and abs(value) < 1e6:
        text = f"{value:.{digits}g}"
        return "0" if text in {"-0", "-0.0"} else text
    return f"{value:.{max(digits - 1, 1)}e}"
