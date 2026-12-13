"""Tests for Imai residual-correlation sensitivity analysis."""

from __future__ import annotations

import csv
import io
import json
import math

import pytest

from clinical_mediation import analyze_summary, sensitivity_curve
from clinical_mediation.core import MediationError
from clinical_mediation.sensitivity import rho_from_r2_product


def _result(a=0.5, b=0.4, c=0.1, sd_m=1.0, sd_y=1.0, var_m=None, var_y=None):
    return analyze_summary(
        a,
        b,
        c,
        0.05,
        0.06,
        0.04,
        sd_m=sd_m,
        sd_y=sd_y,
        var_m=var_m,
        var_y=var_y,
    )


@pytest.mark.parametrize("steps", [2, 5, 21, 37])
def test_curve_grid_size(steps):
    curve = sensitivity_curve(_result(), steps=steps)
    assert len(curve.points) == steps
    assert curve.points[0]["rho"] == pytest.approx(-0.9)
    assert curve.points[-1]["rho"] == pytest.approx(0.9)


def test_custom_grid_endpoints():
    curve = sensitivity_curve(_result(), rho_min=-0.5, rho_max=0.7, steps=13)
    assert curve.points[0]["rho"] == pytest.approx(-0.5)
    assert curve.points[-1]["rho"] == pytest.approx(0.7)


@pytest.mark.parametrize("spec", [(0.5, 0.4, 0.1), (-0.4, 0.3, 0.2), (0.8, -0.5, -0.2)])
def test_zero_rho_matches_point_estimate(spec):
    result = _result(*spec)
    curve = sensitivity_curve(result, steps=11)
    assert curve.point_at(0.0)["acme"] == pytest.approx(result.acme)
    assert curve.point_at(0.0)["ade"] == pytest.approx(result.ade)
    assert curve.point_at(0.0)["total"] == pytest.approx(result.total)


@pytest.mark.parametrize("rho", [-0.8, -0.4, 0.0, 0.4, 0.8])
def test_acme_linear_in_rho(rho):
    result = _result()
    curve = sensitivity_curve(result)
    point = curve.point_at(rho)
    expected = result.acme - rho * result.a * result.sd_y / result.sd_m
    assert point["acme"] == pytest.approx(expected)


@pytest.mark.parametrize("rho", [-0.7, -0.2, 0.2, 0.7])
def test_ade_compensates_acme(rho):
    result = _result()
    curve = sensitivity_curve(result)
    point = curve.point_at(rho)
    assert point["ade"] - result.ade == pytest.approx(-(point["acme"] - result.acme))


@pytest.mark.parametrize("rho", [-0.9, -0.3, 0.0, 0.3, 0.9])
def test_total_invariant(rho):
    result = _result()
    curve = sensitivity_curve(result)
    assert curve.point_at(rho)["total"] == pytest.approx(result.total)


@pytest.mark.parametrize(
    "a,b,c,sd_m,sd_y,expected",
    [
        (0.5, 0.4, 0.1, 1.0, 1.0, 0.4),
        (-0.4, 0.3, 0.2, 2.0, 1.0, 0.6),
        (0.8, -0.5, -0.2, 0.5, 2.0, -0.125),
        (0.2, 0.0, 0.1, 1.5, 0.8, 0.0),
        (1.0, 0.5, 0.0, 1.0, 2.0, 0.25),
    ],
)
def test_rho_star_closed_form(a, b, c, sd_m, sd_y, expected):
    result = _result(a, b, c, sd_m, sd_y)
    curve = sensitivity_curve(result)
    assert curve.rho_star == pytest.approx(expected)
    assert curve.rho_star_exact == pytest.approx(expected)
    assert curve.point_at(expected)["acme"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("b", [2.0, 3.0, -2.0])
def test_no_crossing_outside_range(b):
    result = _result(b=b)
    curve = sensitivity_curve(result)
    assert curve.rho_star is None
    assert curve.r2_product_star is None


def test_crossing_at_range_boundary():
    result = _result(b=0.9, sd_m=1.0, sd_y=1.0)
    curve = sensitivity_curve(result, rho_min=-0.9, rho_max=0.9)
    assert curve.rho_star == pytest.approx(0.9)


def test_zero_a_has_no_crossing():
    result = _result(a=0.0, b=0.5)
    curve = sensitivity_curve(result)
    assert curve.rho_star is None
    assert curve.acme_slope == 0.0
    assert all(point["acme"] == 0.0 for point in curve.points)


def test_crossing_near_zero_when_b_zero():
    result = _result(b=0.0)
    curve = sensitivity_curve(result)
    assert curve.rho_star == pytest.approx(0.0)


def test_acme_slope():
    result = _result(a=0.5, sd_m=2.0, sd_y=1.0)
    curve = sensitivity_curve(result)
    assert curve.acme_slope == pytest.approx(-0.25)


@pytest.mark.parametrize("rho", [0.0, 0.3, -0.6])
def test_r2_quantities(rho):
    result = _result(sd_m=1.2, sd_y=0.8, var_m=2.0, var_y=1.6)
    point = sensitivity_curve(result).point_at(rho)
    expected_m = rho**2 * 1.2**2 / 2.0
    expected_y = rho**2 * 0.8**2 / 1.6
    assert point["r2_m"] == pytest.approx(expected_m)
    assert point["r2_y"] == pytest.approx(expected_y)
    assert point["r2_product"] == pytest.approx(expected_m * expected_y)


def test_r2_product_star():
    result = _result(b=0.4, sd_m=1.2, sd_y=0.8, var_m=2.0, var_y=1.6)
    curve = sensitivity_curve(result)
    rho = curve.rho_star
    expected = rho**4 * 1.2**2 * 0.8**2 / (2.0 * 1.6)
    assert curve.r2_product_star == pytest.approx(expected)
    assert curve.to_dict()["r2_product_star"] == pytest.approx(expected)


@pytest.mark.parametrize("rho", [-0.8, -0.3, 0.0, 0.3, 0.8])
def test_r2_product_inverse(rho):
    result = _result(sd_m=1.2, sd_y=0.8, var_m=2.0, var_y=1.6)
    point = sensitivity_curve(result).point_at(rho)
    recovered = rho_from_r2_product(result, point["r2_product"], positive=rho >= 0)
    assert recovered == pytest.approx(rho)


def test_r2_product_inverse_negative():
    result = _result()
    with pytest.raises(MediationError, match="non-negative"):
        rho_from_r2_product(result, -0.1)


def test_r2_product_inverse_too_large():
    result = _result()
    with pytest.raises(MediationError, match="exceeds"):
        rho_from_r2_product(result, 10.0)


def test_zero_total_curve_proportion_undefined():
    result = _result(a=0.5, b=0.4, c=-0.2)
    curve = sensitivity_curve(result)
    assert all(point["proportion_mediated"] is None for point in curve.points)


@pytest.mark.parametrize("rho", [-1.0, 1.0, -1.5, 2.0, float("nan")])
def test_invalid_rho(rho):
    with pytest.raises(MediationError, match="between -1 and 1"):
        sensitivity_curve(_result(), rho_min=rho, rho_max=0.9)


def test_invalid_range_order():
    with pytest.raises(MediationError, match="greater"):
        sensitivity_curve(_result(), rho_min=0.5, rho_max=0.1)


@pytest.mark.parametrize("steps", [1, 0, -3])
def test_invalid_steps(steps):
    with pytest.raises(MediationError, match="at least 2"):
        sensitivity_curve(_result(), steps=steps)


@pytest.mark.parametrize("rho", [-0.9, -0.25, 0.0, 0.25, 0.9])
def test_point_at_matches_grid_value(rho):
    curve = sensitivity_curve(_result(), steps=37)
    grid = {round(point["rho"], 12): point for point in curve.points}
    if round(rho, 12) in grid:
        expected = grid[round(rho, 12)]
        actual = curve.point_at(rho)
        for key in ("acme", "ade", "total", "r2_m", "r2_y", "r2_product"):
            assert actual[key] == pytest.approx(expected[key], abs=1e-15)


def test_sensitivity_csv():
    curve = sensitivity_curve(_result(), steps=5)
    rows = list(csv.DictReader(io.StringIO(curve.to_csv())))
    assert len(rows) == 5
    assert float(rows[0]["rho"]) == pytest.approx(-0.9)
    assert float(rows[2]["acme"]) == pytest.approx(curve.points[2]["acme"])
    assert "r2_product" in rows[0]


def test_sensitivity_markdown():
    text = sensitivity_curve(_result()).to_markdown()
    assert "# Imai Sensitivity Analysis" in text
    assert "rho*" in text
    assert "R2_M x R2_Y" in text
    assert "| rho | ACME | ADE |" in text


def test_sensitivity_text():
    text = sensitivity_curve(_result()).summary_text()
    assert "Imai sensitivity analysis" in text
    assert "rho*" in text
    assert "ACME slope" in text


def test_sensitivity_json():
    curve = sensitivity_curve(_result(sd_m=1.2, sd_y=0.8), steps=7)
    payload = json.loads(curve.to_json())
    assert payload["rho_star"] == pytest.approx(curve.rho_star)
    assert len(payload["points"]) == 7
    assert payload["points"][3]["rho"] == pytest.approx(0.0)
    assert payload["settings"]["steps"] == 7


def test_result_point_at_invalid_rho():
    curve = sensitivity_curve(_result())
    with pytest.raises(MediationError):
        curve.point_at(1.0)


def test_r2_product_finite_across_grid():
    curve = sensitivity_curve(_result(sd_m=1.2, sd_y=0.8, var_m=2.0, var_y=1.6))
    for point in curve.points:
        assert math.isfinite(point["r2_product"])
        assert point["r2_product"] >= 0.0
