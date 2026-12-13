"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from clinical_mediation import (
    analyze_subject_data,
    analyze_summary,
    sensitivity_curve,
    simulate_dataset,
)


@pytest.fixture
def summary_result():
    return analyze_summary(
        a=0.5,
        b=0.4,
        c_prime=0.1,
        se_a=0.05,
        se_b=0.06,
        se_c_prime=0.04,
        n=200,
        monte_carlo=300,
        seed=11,
    )


@pytest.fixture
def dataset():
    return simulate_dataset(n=180, seed=17)


@pytest.fixture
def data_csv(tmp_path: Path, dataset):
    target = tmp_path / "subjects.csv"
    dataset.to_csv(target)
    return target


@pytest.fixture
def raw_result(dataset):
    return analyze_subject_data(
        dataset, monte_carlo=120, bootstrap=40, seed=23
    )


@pytest.fixture
def curve(summary_result):
    return sensitivity_curve(summary_result, steps=21)
