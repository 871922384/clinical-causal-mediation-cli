"""Seed-fixed randomized property checks for algebraic identities."""

from __future__ import annotations

import math
import random

import pytest

from clinical_mediation import analyze_subject_data, analyze_summary, sensitivity_curve, simulate_dataset
from clinical_mediation.core import monte_carlo_ci
from clinical_mediation.mathutils import z_critical


def _random_specs(count: int, seed: int = 1234):
    rng = random.Random(seed)
    specs = []
    for _ in range(count):
        a = rng.uniform(-1.2, 1.2)
        b = rng.uniform(-1.0, 1.0)
        c = rng.uniform(-0.8, 0.8)
        se_a = rng.uniform(0.01, 0.2)
        se_b = rng.uniform(0.01, 0.2)
        se_c = rng.uniform(0.01, 0.2)
        if abs(c + a * b) < 0.05:
            c += 0.1
        specs.append((a, b, c, se_a, se_b, se_c))
    return specs


@pytest.mark.parametrize("spec", _random_specs(20))
def test_random_effect_identities(spec):
    a, b, c, se_a, se_b, se_c = spec
    result = analyze_summary(a, b, c, se_a, se_b, se_c)
    assert result.acme == pytest.approx(a * b)
    assert result.ade == pytest.approx(c)
    assert result.total == pytest.approx(result.acme + result.ade)
    assert result.proportion_mediated == pytest.approx(result.acme / result.total)


@pytest.mark.parametrize("spec", _random_specs(15, seed=222))
def test_random_standard_errors_nonnegative(spec):
    a, b, c, se_a, se_b, se_c = spec
    result = analyze_summary(a, b, c, se_a, se_b, se_c)
    for se in (
        result.se_acme,
        result.se_ade,
        result.se_total,
        result.se_proportion,
    ):
        assert se is not None
        assert se >= 0.0
        assert math.isfinite(se)


@pytest.mark.parametrize("spec", _random_specs(15, seed=333))
def test_random_sobel_p(spec):
    a, b, c, se_a, se_b, se_c = spec
    result = analyze_summary(a, b, c, se_a, se_b, se_c)
    assert 0.0 <= result.sobel_p <= 1.0
    assert result.sobel_z * result.se_acme == pytest.approx(result.acme)


@pytest.mark.parametrize("spec", _random_specs(15, seed=444))
def test_random_delta_ci(spec):
    a, b, c, se_a, se_b, se_c = spec
    result = analyze_summary(a, b, c, se_a, se_b, se_c)
    critical = z_critical(0.05)
    for name in ("acme", "ade", "total"):
        low, high = result.delta_ci[name]
        assert low < high
    low, high = result.delta_ci["acme"]
    assert (high - low) / 2 == pytest.approx(critical * result.se_acme)


def _random_curve_specs(count: int, seed: int = 555):
    rng = random.Random(seed)
    specs = []
    for _ in range(count):
        a = rng.uniform(-1.0, 1.0)
        b = rng.uniform(-1.0, 1.0)
        c = rng.uniform(-0.8, 0.8)
        sd_m = rng.uniform(0.4, 2.0)
        sd_y = rng.uniform(0.4, 2.0)
        var_m = rng.uniform(1.0, 4.0) + sd_m**2
        var_y = rng.uniform(1.0, 4.0) + sd_y**2
        specs.append((a, b, c, sd_m, sd_y, var_m, var_y))
    return specs


@pytest.mark.parametrize("spec", _random_curve_specs(12))
def test_random_curve_total_invariant(spec):
    a, b, c, sd_m, sd_y, var_m, var_y = spec
    result = analyze_summary(
        a, b, c, 0.05, 0.06, 0.04, sd_m=sd_m, sd_y=sd_y, var_m=var_m, var_y=var_y
    )
    curve = sensitivity_curve(result)
    assert all(point["total"] == pytest.approx(result.total) for point in curve.points)


@pytest.mark.parametrize("spec", _random_curve_specs(12, seed=777))
def test_random_curve_acme_linear(spec):
    a, b, c, sd_m, sd_y, var_m, var_y = spec
    result = analyze_summary(
        a, b, c, 0.05, 0.06, 0.04, sd_m=sd_m, sd_y=sd_y, var_m=var_m, var_y=var_y
    )
    curve = sensitivity_curve(result)
    for rho in (-0.7, -0.2, 0.4, 0.8):
        assert curve.point_at(rho)["acme"] == pytest.approx(
            result.acme - rho * a * sd_y / sd_m
        )


@pytest.mark.parametrize("spec", _random_curve_specs(12, seed=888))
def test_random_curve_rho_star(spec):
    a, b, c, sd_m, sd_y, var_m, var_y = spec
    result = analyze_summary(
        a, b, c, 0.05, 0.06, 0.04, sd_m=sd_m, sd_y=sd_y, var_m=var_m, var_y=var_y
    )
    curve = sensitivity_curve(result)
    root = b * sd_m / sd_y
    if -0.9 <= root <= 0.9 and a != 0.0:
        assert curve.rho_star == pytest.approx(root, abs=1e-12)
        assert curve.point_at(root)["acme"] == pytest.approx(0.0, abs=1e-12)
    else:
        assert curve.rho_star is None


@pytest.mark.parametrize("spec", _random_curve_specs(10, seed=999))
def test_random_r2_nonnegative(spec):
    a, b, c, sd_m, sd_y, var_m, var_y = spec
    result = analyze_summary(
        a, b, c, 0.05, 0.06, 0.04, sd_m=sd_m, sd_y=sd_y, var_m=var_m, var_y=var_y
    )
    curve = sensitivity_curve(result)
    for point in curve.points:
        assert point["r2_m"] >= 0.0
        assert point["r2_y"] >= 0.0
        assert point["r2_product"] >= 0.0


@pytest.mark.parametrize("seed", list(range(10)))
def test_monte_carlo_seed_stability(seed):
    result = analyze_summary(0.5, 0.4, 0.1, 0.05, 0.06, 0.04)
    first = monte_carlo_ci(result, 60, seed=seed)
    second = monte_carlo_ci(result, 60, seed=seed)
    assert first == second
    for low, high in first.values():
        assert low < high


@pytest.mark.parametrize("seed", list(range(6)))
def test_random_subject_analyses(seed):
    rng = random.Random(seed)
    a = rng.uniform(0.2, 0.9)
    b = rng.uniform(0.2, 0.9)
    c = rng.uniform(-0.2, 0.4)
    data = simulate_dataset(n=90, a=a, b=b, c_prime=c, seed=seed + 50)
    result = analyze_subject_data(data)
    assert result.total == pytest.approx(result.acme + result.ade)
    assert result.se_acme >= 0.0
    assert result.sd_m > 0.0
    assert result.sd_y > 0.0
    assert math.isfinite(result.sobel_p)
