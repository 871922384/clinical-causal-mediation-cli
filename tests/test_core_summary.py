"""Tests for summary-parameter mode and effect inference."""

from __future__ import annotations

import json

import pytest

from clinical_mediation import MediationResult, analyze_summary
from clinical_mediation.core import MediationError
from clinical_mediation.mathutils import z_critical

SPECS = [
    (0.5, 0.4, 0.1, 0.05, 0.06, 0.04),
    (-0.4, 0.3, 0.2, 0.06, 0.05, 0.03),
    (0.8, -0.5, -0.2, 0.1, 0.08, 0.07),
    (0.25, 0.6, -0.3, 0.04, 0.09, 0.05),
    (1.2, 0.15, 0.4, 0.12, 0.03, 0.08),
]


def _make(spec):
    a, b, c, sea, seb, sec = spec
    return analyze_summary(
        a=a, b=b, c_prime=c, se_a=sea, se_b=seb, se_c_prime=sec, n=150
    )


@pytest.mark.parametrize("spec", SPECS)
def test_effects_identity(spec):
    result = _make(spec)
    a, b, c = spec[:3]
    assert result.acme == pytest.approx(a * b)
    assert result.ade == pytest.approx(c)
    assert result.total == pytest.approx(c + a * b)


@pytest.mark.parametrize("spec", SPECS)
def test_proportion_formula(spec):
    result = _make(spec)
    a, b, c = spec[:3]
    assert result.proportion_mediated == pytest.approx(a * b / (c + a * b))


@pytest.mark.parametrize("spec", SPECS)
def test_se_acme_delta(spec):
    result = _make(spec)
    a, b, _, sea, seb, _ = spec
    expected = (b**2 * sea**2 + a**2 * seb**2) ** 0.5
    assert result.se_acme == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("spec", SPECS)
def test_se_total_formula(spec):
    result = _make(spec)
    a, b, _, sea, seb, sec = spec
    expected = (sec**2 + b**2 * sea**2 + a**2 * seb**2) ** 0.5
    assert result.se_total == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("spec", SPECS)
def test_se_proportion_formula(spec):
    result = _make(spec)
    a, b, c, sea, seb, sec = spec[:6]
    total = c + a * b
    ga = b * c / total**2
    gb = a * c / total**2
    gc = -a * b / total**2
    expected = (ga**2 * sea**2 + gb**2 * seb**2 + gc**2 * sec**2) ** 0.5
    assert result.se_proportion == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("spec", SPECS)
def test_sobel_z(spec):
    result = _make(spec)
    assert result.sobel_z == pytest.approx(result.acme / result.se_acme)
    assert result.sobel_p == pytest.approx(2 * (1 - 0.5 * (1 + _erf(abs(result.sobel_z) / 2**0.5))))


def _erf(x: float) -> float:
    import math

    return math.erf(x)


@pytest.mark.parametrize("spec", SPECS)
def test_delta_ci_width(spec):
    result = _make(spec)
    critical = z_critical(result.alpha)
    for name, estimate, se in (
        ("acme", result.acme, result.se_acme),
        ("ade", result.ade, result.se_ade),
        ("total", result.total, result.se_total),
    ):
        low, high = result.delta_ci[name]
        assert (low + high) / 2 == pytest.approx(estimate)
        assert high - low == pytest.approx(2 * critical * se)


@pytest.mark.parametrize("seed", [0, 3, 999])
def test_monte_carlo_in_summary(seed):
    result = analyze_summary(
        0.5, 0.4, 0.1, 0.05, 0.06, 0.04, monte_carlo=150, seed=seed
    )
    assert result.mc_draws == 150
    assert result.mc_ci is not None
    for low, high in result.mc_ci.values():
        assert low < high


def test_monte_carlo_reproducible():
    first = analyze_summary(0.5, 0.4, 0.1, 0.05, 0.06, 0.04, monte_carlo=100, seed=4)
    second = analyze_summary(0.5, 0.4, 0.1, 0.05, 0.06, 0.04, monte_carlo=100, seed=4)
    assert first.mc_ci == second.mc_ci


@pytest.mark.parametrize("alpha", [0.1, 0.05, 0.01])
def test_alpha_changes_delta_width(alpha):
    result = analyze_summary(
        0.5, 0.4, 0.1, 0.05, 0.06, 0.04, alpha=alpha
    )
    low, high = result.delta_ci["acme"]
    assert high - low == pytest.approx(2 * z_critical(alpha) * result.se_acme)


def test_zero_total_has_no_proportion():
    result = analyze_summary(0.5, 0.4, -0.2, 0.05, 0.06, 0.04)
    assert result.total == pytest.approx(0.0)
    assert result.proportion_mediated is None
    assert result.se_proportion is None
    assert "proportion_mediated" not in result.delta_ci


def test_zero_standard_errors():
    result = analyze_summary(0.5, 0.4, 0.1, 0.0, 0.0, 0.0)
    assert result.se_acme == 0.0
    assert result.sobel_z is None
    assert result.sobel_p is None
    low, high = result.delta_ci["acme"]
    assert low == pytest.approx(result.acme)
    assert high == pytest.approx(result.acme)


@pytest.mark.parametrize("cov_bc", [-0.002, 0.0, 0.001])
def test_cov_bc_affects_total_se(cov_bc):
    result = analyze_summary(
        0.5, 0.4, 0.1, 0.05, 0.06, 0.04, cov_bc=cov_bc
    )
    expected = (
        0.04**2
        + 0.4**2 * 0.05**2
        + 0.5**2 * 0.06**2
        + 2 * 0.5 * cov_bc
    ) ** 0.5
    assert result.se_total == pytest.approx(expected)


def test_negative_effects_proportion():
    result = analyze_summary(-0.4, -0.5, -0.5, 0.05, 0.05, 0.05)
    assert result.acme > 0
    assert result.ade < 0
    assert result.total < 0
    assert result.proportion_mediated < 0


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"se_a": -0.1}, "non-negative"),
        ({"se_b": -0.1}, "non-negative"),
        ({"se_c_prime": -0.1}, "non-negative"),
        ({"n": 1}, "at least 2"),
        ({"alpha": 0.0}, "between 0 and 1"),
        ({"alpha": 1.0}, "between 0 and 1"),
        ({"sd_m": 0.0}, "positive"),
        ({"sd_y": -1.0}, "positive"),
        ({"var_m": 0.0}, "positive"),
        ({"cov_bc": 1.0}, "inconsistent"),
        ({"monte_carlo": 5}, "at least 20"),
    ],
)
def test_summary_validation(kwargs, match):
    base = dict(
        a=0.5, b=0.4, c_prime=0.1, se_a=0.05, se_b=0.06, se_c_prime=0.04
    )
    base.update(kwargs)
    with pytest.raises(MediationError, match=match):
        analyze_summary(**base)


@pytest.mark.parametrize("name", ["a", "b", "c_prime", "se_a"])
def test_summary_rejects_non_finite(name):
    base = dict(
        a=0.5, b=0.4, c_prime=0.1, se_a=0.05, se_b=0.06, se_c_prime=0.04
    )
    base[name] = float("nan")
    with pytest.raises(MediationError, match="finite"):
        analyze_summary(**base)


def test_to_dict_structure(summary_result):
    payload = summary_result.to_dict()
    assert payload["mode"] == "summary"
    assert payload["paths"]["a"] == pytest.approx(0.5)
    assert payload["effects"]["acme"] == pytest.approx(0.2)
    assert payload["inference"]["sobel"]["z"] is not None
    assert payload["inference"]["ci"]["delta"]["acme"][0] < 0.2
    assert "settings" in payload


def test_to_json_roundtrip(summary_result):
    payload = json.loads(summary_result.to_json())
    assert payload["version"] == "1.0.0"
    assert payload["n"] == 200


def test_to_csv_parse(summary_result):
    import csv
    import io

    rows = list(csv.DictReader(io.StringIO(summary_result.to_csv())))
    names = {row["quantity"] for row in rows}
    assert {"acme", "ade", "total", "proportion_mediated"} <= names
    acme = next(row for row in rows if row["quantity"] == "acme")
    assert float(acme["estimate"]) == pytest.approx(summary_result.acme)


def test_to_markdown_content(summary_result):
    text = summary_result.to_markdown()
    assert "# Causal Mediation Analysis" in text
    assert "Sobel test" in text
    assert "ACME (indirect)" in text
    assert "Monte Carlo CI" in text


def test_summary_text_content(summary_result):
    text = summary_result.summary_text()
    assert "summary mode" in text
    assert "Sobel z" in text
    assert "Delta 95% CI" in text


def test_mediation_result_direct_validation():
    with pytest.raises(MediationError, match="cov_bc"):
        MediationResult(
            mode="summary",
            n=100,
            a=0.5,
            b=0.4,
            c_prime=0.1,
            se_a=0.05,
            se_b=0.06,
            se_c_prime=0.04,
            cov_bc=0.1,
        )


def test_ci_none_serialization():
    result = analyze_summary(0.5, 0.4, 0.1, 0.05, 0.06, 0.04)
    payload = result.to_dict()
    assert payload["inference"]["ci"]["bootstrap"] is None
    assert payload["inference"]["ci"]["monte_carlo"] is None
