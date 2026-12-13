"""Tests for standard-library numerical helpers."""

from __future__ import annotations

import math
from statistics import NormalDist

import pytest

from clinical_mediation.mathutils import (
    format_number,
    invert_matrix,
    linear_space,
    mat_mul,
    mat_transpose,
    mat_vec,
    mean,
    normal_cdf,
    normal_ppf,
    ols,
    percentile,
    percentile_interval,
    sample_sd,
    sample_variance,
    solve_linear_system,
    two_sided_p,
    z_critical,
)


@pytest.mark.parametrize("z", [-4.0, -3.0, -1.96, -1.0, 0.0, 0.7, 1.96, 3.0])
def test_normal_cdf_matches_statistics(z):
    assert normal_cdf(z) == pytest.approx(NormalDist().cdf(z), abs=1e-15)


@pytest.mark.parametrize("q", [0.001, 0.025, 0.05, 0.5, 0.9, 0.975, 0.999])
def test_normal_ppf_roundtrip(q):
    z = normal_ppf(q)
    assert normal_cdf(z) == pytest.approx(q, abs=1e-12)


@pytest.mark.parametrize("q", [0.0, 1.0, -0.1, 1.1])
def test_normal_ppf_rejects_invalid(q):
    with pytest.raises(ValueError):
        normal_ppf(q)


@pytest.mark.parametrize("z", [0.0, 0.5, 1.0, 1.96, 2.575829, 3.0])
def test_two_sided_p(z):
    p = two_sided_p(z)
    assert 0.0 <= p <= 1.0
    assert p == pytest.approx(2.0 * (1.0 - NormalDist().cdf(abs(z))), abs=1e-15)


@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.10, 0.2])
def test_z_critical(alpha):
    z = z_critical(alpha)
    assert two_sided_p(z) == pytest.approx(alpha, abs=1e-10)


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.2])
def test_z_critical_invalid(alpha):
    with pytest.raises(ValueError):
        z_critical(alpha)


@pytest.mark.parametrize(
    "values,q,expected",
    [
        ([1, 2, 3, 4], 0.0, 1),
        ([1, 2, 3, 4], 0.25, 1.75),
        ([1, 2, 3, 4], 0.5, 2.5),
        ([1, 2, 3, 4], 0.75, 3.25),
        ([1, 2, 3, 4], 1.0, 4),
        ([5], 0.3, 5),
    ],
)
def test_percentile(values, q, expected):
    assert percentile(values, q) == pytest.approx(expected)


@pytest.mark.parametrize("q", [-0.1, 1.1])
def test_percentile_invalid(q):
    with pytest.raises(ValueError):
        percentile([1, 2, 3], q)


def test_percentile_empty():
    with pytest.raises(ValueError):
        percentile([], 0.5)


def test_percentile_interval():
    low, high = percentile_interval(list(range(101)), 0.1)
    assert low == pytest.approx(5.0)
    assert high == pytest.approx(95.0)


@pytest.mark.parametrize(
    "start,stop,steps,expected",
    [
        (0.0, 1.0, 2, [0.0, 1.0]),
        (0.0, 1.0, 3, [0.0, 0.5, 1.0]),
        (-0.9, 0.9, 7, [-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9]),
    ],
)
def test_linear_space(start, stop, steps, expected):
    result = linear_space(start, stop, steps)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "start,stop,steps", [(0, 1, 1), (2, 1, 5), (0, 1, 0)]
)
def test_linear_space_invalid(start, stop, steps):
    with pytest.raises(ValueError):
        linear_space(start, stop, steps)


@pytest.mark.parametrize(
    "values,expected",
    [([1, 2, 3], 1.0), ([2, 4, 6, 8], 20.0 / 3.0), ([5, 5, 5], 0.0)],
)
def test_sample_variance(values, expected):
    assert sample_variance(values) == pytest.approx(expected)


def test_sample_variance_single():
    with pytest.raises(ValueError):
        sample_variance([1])


def test_sample_sd():
    assert sample_sd([2, 4, 4, 4, 5, 5, 7, 9]) == pytest.approx(2.138089935, rel=1e-9)


def test_mean():
    assert mean([1, 2, 3, 4]) == 2.5


def test_mean_empty():
    with pytest.raises(ValueError):
        mean([])


@pytest.mark.parametrize(
    "matrix",
    [
        [[4.0, 7.0], [2.0, 6.0]],
        [[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]],
        [[1.0, 2.0], [3.0, 4.0]],
    ],
)
def test_invert_matrix_identity(matrix):
    inverse = invert_matrix(matrix)
    product = mat_mul(matrix, inverse)
    for i, row in enumerate(product):
        for j, value in enumerate(row):
            assert value == pytest.approx(1.0 if i == j else 0.0, abs=1e-12)


def test_invert_singular():
    with pytest.raises(ValueError):
        invert_matrix([[1.0, 2.0], [2.0, 4.0]])


@pytest.mark.parametrize(
    "a,b,expected",
    [
        ([[2.0, 1.0], [1.0, 3.0]], [5.0, 6.0], [1.8, 1.4]),
        ([[1.0, 0.0], [0.0, 1.0]], [3.0, 4.0], [3.0, 4.0]),
    ],
)
def test_solve_linear_system(a, b, expected):
    assert solve_linear_system(a, b) == pytest.approx(expected)


def test_mat_transpose_and_vec():
    matrix = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    transposed = mat_transpose(matrix)
    assert transposed == [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
    assert mat_vec(matrix, [1.0, 0.0, 2.0]) == [7.0, 16.0]


def test_mat_mul_dimension_mismatch():
    with pytest.raises(ValueError):
        mat_mul([[1.0, 2.0]], [[1.0, 2.0]])


def test_ols_exact_line():
    design = [[1.0, x] for x in (0.0, 1.0, 2.0, 3.0)]
    fit = ols(design, [1.0, 3.0, 5.0, 7.0])
    assert fit["coefficients"] == pytest.approx([1.0, 2.0])
    assert fit["r2"] == pytest.approx(1.0)
    assert fit["sigma"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_ols_normal_equations(seed):
    import random

    rng = random.Random(seed)
    rows = []
    y = []
    for _ in range(60):
        x1 = rng.gauss(0, 1)
        x2 = rng.gauss(0, 1)
        rows.append([1.0, x1, x2])
        y.append(2.0 + 0.5 * x1 - 1.2 * x2 + rng.gauss(0, 0.7))
    fit = ols(rows, y)
    for j in range(3):
        score = sum(fit["residuals"][i] * rows[i][j] for i in range(60))
        assert score == pytest.approx(0.0, abs=1e-10)


def test_ols_rank_deficient():
    design = [[1.0, 1.0, 2.0], [1.0, 2.0, 4.0], [1.0, 3.0, 6.0], [1.0, 4.0, 8.0]]
    with pytest.raises(ValueError):
        ols(design, [1.0, 2.0, 3.0, 4.0])


@pytest.mark.parametrize(
    "design,y",
    [([[1.0], [2.0]], [1.0]), ([[1.0, 1.0], [1.0, 2.0]], [1.0, 2.0]), ([], [])],
)
def test_ols_invalid(design, y):
    with pytest.raises(ValueError):
        ols(design, y)


@pytest.mark.parametrize(
    "value,expected",
    [
        (0.0, "0"),
        (None, "NA"),
        (float("nan"), "NA"),
        (1234567.0, "1.23457e+06"),
        (0.000123456, "0.000123456"),
    ],
)
def test_format_number(value, expected):
    assert format_number(value) == expected


def test_sqrt_helpers_are_finite():
    assert math.isfinite(normal_ppf(0.975))
