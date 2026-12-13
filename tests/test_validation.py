"""Tests for synthetic-data simulation and the validate command payload."""

from __future__ import annotations

import math

import pytest

from clinical_mediation import analyze_subject_data, sensitivity_curve, simulate_dataset
from clinical_mediation.validation import run_validation, validation_text


def test_simulated_dataset_shape():
    data = simulate_dataset(n=120, seed=3)
    assert data.n == 120
    assert data.covariate_names == ["Z1"]
    assert data.source == "simulated"
    assert math.isfinite(sum(data.outcome))


def test_simulated_dataset_reproducible():
    first = simulate_dataset(n=80, seed=44)
    second = simulate_dataset(n=80, seed=44)
    assert first.treatment == second.treatment
    assert first.mediator == second.mediator
    assert first.outcome == second.outcome


def test_simulated_dataset_different_seeds():
    first = simulate_dataset(n=80, seed=44)
    second = simulate_dataset(n=80, seed=45)
    assert first.outcome != second.outcome


@pytest.mark.parametrize("covariates", [0, 1, 2, 3])
def test_simulated_covariate_count(covariates):
    data = simulate_dataset(n=50, seed=1, covariates=covariates)
    assert len(data.covariate_names) == covariates


@pytest.mark.parametrize("n", [19, 0, -5])
def test_simulated_too_small(n):
    with pytest.raises(ValueError, match="at least 20"):
        simulate_dataset(n=n)


def test_simulated_invalid_error_sd():
    with pytest.raises(ValueError, match="positive"):
        simulate_dataset(n=50, mediator_error_sd=0.0)


def test_simulated_large_effect_recovery():
    data = simulate_dataset(n=1000, a=0.9, b=0.7, c_prime=0.3, seed=123)
    result = analyze_subject_data(data)
    assert result.a == pytest.approx(0.9, abs=0.12)
    assert result.b == pytest.approx(0.7, abs=0.12)
    assert result.c_prime == pytest.approx(0.3, abs=0.12)


def test_validation_report_shape():
    report = run_validation(seed=8, n=300)
    assert report["status"] == "pass"
    assert report["seed"] == 8
    assert report["n"] == 300
    assert report["failures"] == []
    assert len(report["checks"]) >= 9


def test_validation_deterministic():
    first = run_validation(seed=11, n=250)
    second = run_validation(seed=11, n=250)
    assert first == second


def test_validation_check_values_finite():
    report = run_validation(seed=12, n=260)
    for check in report["checks"]:
        if check["value"] is not None:
            assert math.isfinite(check["value"])
        assert isinstance(check["passed"], bool)


def test_validation_estimates():
    report = run_validation(seed=13, n=300)
    estimates = report["estimates"]
    assert estimates["acme"] == pytest.approx(estimates["a"] * estimates["b"])
    assert estimates["total"] == pytest.approx(estimates["ade"] + estimates["acme"])
    assert estimates["rho_star"] is not None


def test_validation_rho_star():
    report = run_validation(seed=14, n=300)
    data = simulate_dataset(n=300, seed=14)
    fit = analyze_subject_data(data)
    curve = sensitivity_curve(fit)
    assert report["estimates"]["rho_star"] == pytest.approx(curve.rho_star)


def test_validation_text():
    text = validation_text(run_validation(seed=15, n=220))
    assert "Validation status: PASS" in text
    assert "[PASS]" in text
    assert "truth:" in text
