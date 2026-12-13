"""Tests for CSV loading, OLS subject-level mode and inference."""

from __future__ import annotations

import math

import pytest

from clinical_mediation import (
    SubjectData,
    analyze_csv,
    analyze_subject_data,
    analyze_summary,
    load_csv,
    simulate_dataset,
)
from clinical_mediation.core import MediationError, bootstrap_ci, monte_carlo_ci


def _write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def test_load_csv_basic(tmp_path):
    path = _write(
        tmp_path / "data.csv",
        "X,M,Y\n0,1,2\n1,2,4\n2,3,6\n3,4,8\n4,5,10\n",
    )
    data = load_csv(path)
    assert data.n == 5
    assert data.treatment == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert data.mediator == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert data.outcome == [2.0, 4.0, 6.0, 8.0, 10.0]
    assert data.covariates == {}
    assert data.rows_read == 5
    assert data.rows_dropped == 0


def test_load_csv_covariates(tmp_path):
    path = _write(
        tmp_path / "data.csv",
        "X,M,Y,Z1,Z2\n0,1,2,1,2\n1,2,4,2,3\n2,3,6,3,4\n3,4,8,4,5\n4,5,10,5,6\n",
    )
    data = load_csv(path, covariates=["Z1", "Z2"])
    assert data.covariate_names == ["Z1", "Z2"]
    assert data.covariates["Z1"] == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_load_csv_missing_rows_dropped(tmp_path):
    path = _write(
        tmp_path / "data.csv",
        "X,M,Y\n0,1,2\n1,,4\n2,3,NA\n3,4,8\n4,5,10\n5,6,12\n6,7,14\n",
    )
    data = load_csv(path)
    assert data.n == 5
    assert data.rows_read == 7
    assert data.rows_dropped == 2


def test_load_csv_none_token_dropped(tmp_path):
    path = _write(
        tmp_path / "data.csv",
        "X,M,Y\n0,1,2\n1,n/a,4\n2,3,6\n3,4,8\n4,5,10\n5,6,12\n",
    )
    assert load_csv(path).rows_dropped == 1


@pytest.mark.parametrize("missing", ["X", "M", "Y", "Z1"])
def test_load_csv_missing_column(tmp_path, missing):
    path = _write(
        tmp_path / "data.csv",
        "X,M,Y,Z2\n0,1,2,1\n1,2,4,2\n2,3,6,3\n3,4,8,4\n4,5,10,5\n",
    )
    with pytest.raises(MediationError, match="missing required column"):
        load_csv(path, covariates=["Z1"])


def test_load_csv_non_numeric(tmp_path):
    path = _write(
        tmp_path / "data.csv",
        "X,M,Y\n0,1,2\n1,oops,4\n2,3,6\n3,4,8\n4,5,10\n",
    )
    with pytest.raises(MediationError, match="non-numeric"):
        load_csv(path)


def test_load_csv_infinite_value(tmp_path):
    path = _write(
        tmp_path / "data.csv",
        "X,M,Y\n0,1,2\n1,inf,4\n2,3,6\n3,4,8\n4,5,10\n",
    )
    with pytest.raises(MediationError, match="non-finite"):
        load_csv(path)


def test_load_csv_too_few_complete_rows(tmp_path):
    path = _write(tmp_path / "data.csv", "X,M,Y\n0,1,2\n1,,4\n2,3,6\n3,4,8\n")
    with pytest.raises(MediationError, match="five complete"):
        load_csv(path)


def test_load_csv_empty_file(tmp_path):
    path = _write(tmp_path / "data.csv", "")
    with pytest.raises(MediationError, match="no header"):
        load_csv(path)


def test_load_csv_duplicate_header(tmp_path):
    path = _write(
        tmp_path / "data.csv",
        "X,M,Y,Y\n0,1,2,3\n1,2,4,5\n2,3,6,7\n3,4,8,9\n4,5,10,11\n",
    )
    with pytest.raises(MediationError, match="duplicate"):
        load_csv(path)


def test_load_csv_duplicate_roles(tmp_path):
    path = _write(
        tmp_path / "data.csv",
        "X,M,Y\n0,1,2\n1,2,4\n2,3,6\n3,4,8\n4,5,10\n",
    )
    with pytest.raises(MediationError, match="distinct"):
        load_csv(path, treatment="X", mediator="X")


def test_load_csv_missing_file(tmp_path):
    with pytest.raises(MediationError, match="not found"):
        load_csv(tmp_path / "absent.csv")


def test_load_csv_whitespace_and_bom(tmp_path):
    path = tmp_path / "data.csv"
    path.write_bytes(
        b"\xef\xbb\xbf X , M , Y \n0,1,2\n1,2,4\n2,3,6\n3,4,8\n4,5,10\n"
    )
    data = load_csv(path)
    assert data.n == 5


def test_subject_data_length_mismatch():
    with pytest.raises(MediationError, match="equal length"):
        SubjectData([1.0], [2.0, 3.0], [4.0])


def test_subject_data_covariate_mismatch():
    with pytest.raises(MediationError, match="different length"):
        SubjectData([1.0], [2.0], [3.0], {"Z": [1.0, 2.0]})


def test_subject_data_empty():
    with pytest.raises(MediationError, match="at least one"):
        SubjectData([], [], [])


def test_subject_data_to_csv_roundtrip(tmp_path, dataset):
    target = tmp_path / "roundtrip.csv"
    dataset.to_csv(target)
    loaded = load_csv(target, covariates=dataset.covariate_names)
    assert loaded.n == dataset.n
    assert loaded.treatment == pytest.approx(dataset.treatment)
    assert loaded.mediator == pytest.approx(dataset.mediator)
    assert loaded.outcome == pytest.approx(dataset.outcome)


def test_subject_data_subset(dataset):
    subset = dataset.subset([0, 2, 4])
    assert subset.n == 3
    assert subset.treatment == [dataset.treatment[i] for i in (0, 2, 4)]


def test_analyze_subject_data_recovers_truth():
    data = simulate_dataset(n=700, seed=999, a=0.5, b=0.4, c_prime=0.1)
    result = analyze_subject_data(data)
    assert result.a == pytest.approx(0.5, abs=0.15)
    assert result.b == pytest.approx(0.4, abs=0.15)
    assert result.c_prime == pytest.approx(0.1, abs=0.15)
    assert result.n == 700
    assert result.mode == "subject"


def test_subject_effect_identity(raw_result):
    assert raw_result.acme == pytest.approx(raw_result.a * raw_result.b)
    assert raw_result.ade == pytest.approx(raw_result.c_prime)
    assert raw_result.total == pytest.approx(raw_result.ade + raw_result.acme)


def test_subject_proportion(raw_result):
    expected = raw_result.acme / raw_result.total
    assert raw_result.proportion_mediated == pytest.approx(expected)


def test_subject_standard_errors_positive(raw_result):
    assert raw_result.se_a > 0
    assert raw_result.se_b > 0
    assert raw_result.se_c_prime > 0
    assert raw_result.se_acme > 0
    assert raw_result.se_total > 0


def test_subject_sd_matches_residuals(dataset):
    result = analyze_subject_data(dataset)
    assert result.sd_m > 0
    assert result.sd_y > 0
    assert result.var_m == pytest.approx(
        sum((v - sum(dataset.mediator) / dataset.n) ** 2 for v in dataset.mediator)
        / (dataset.n - 1)
    )


def test_subject_settings(raw_result, dataset):
    assert raw_result.settings["source"] == "simulated"
    assert raw_result.settings["rows_read"] == dataset.n
    assert "mediator_model_r2" in raw_result.settings
    assert "outcome_model_r2" in raw_result.settings


def test_covariate_adjustment_changes_df(dataset):
    no_covariates = analyze_subject_data(
        SubjectData(dataset.treatment, dataset.mediator, dataset.outcome)
    )
    with_covariates = analyze_subject_data(dataset)
    assert with_covariates.a != pytest.approx(no_covariates.a)
    assert with_covariates.settings["mediator_df"] < no_covariates.settings["mediator_df"]


def test_single_covariate_analysis():
    data = simulate_dataset(n=350, seed=5, covariates=1)
    result = analyze_subject_data(data)
    assert result.settings["covariates"] == ["Z1"]
    assert math.isfinite(result.acme)


def test_two_covariate_analysis():
    data = simulate_dataset(n=350, seed=6, covariates=2)
    result = analyze_subject_data(data)
    assert result.settings["covariates"] == ["Z1", "Z2"]


def test_analyze_csv(tmp_path, dataset):
    target = tmp_path / "data.csv"
    dataset.to_csv(target)
    result = analyze_csv(target, covariates=dataset.covariate_names)
    assert result.n == dataset.n
    assert result.settings["source"] == str(target)


def test_analyze_subject_data_too_few():
    data = SubjectData([1, 2], [1, 2], [1, 2])
    with pytest.raises(MediationError, match="five complete"):
        analyze_subject_data(data)


def test_analyze_subject_data_collinear():
    data = SubjectData(
        [1, 2, 3, 4, 5, 6],
        [1, 2, 3, 4, 5, 6],
        [2, 4, 6, 8, 10, 12],
        {"Z": [2, 4, 6, 8, 10, 12]},
    )
    with pytest.raises(MediationError, match="regression failed"):
        analyze_subject_data(data)


def test_monte_carlo_deterministic(summary_result):
    first = monte_carlo_ci(summary_result, 100, seed=9)
    second = monte_carlo_ci(summary_result, 100, seed=9)
    assert first == second


def test_monte_carlo_seed_changes(summary_result):
    first = monte_carlo_ci(summary_result, 100, seed=9)
    second = monte_carlo_ci(summary_result, 100, seed=10)
    assert first["acme"] != second["acme"]


def test_monte_carlo_interval_ordering(summary_result):
    intervals = monte_carlo_ci(summary_result, 200, seed=9)
    for low, high in intervals.values():
        assert low < high


def test_monte_carlo_too_few(summary_result):
    with pytest.raises(MediationError, match="at least 20"):
        monte_carlo_ci(summary_result, 10, seed=9)


def test_bootstrap_deterministic(dataset):
    first = bootstrap_ci(dataset, 40, seed=3)
    second = bootstrap_ci(dataset, 40, seed=3)
    assert first == second


def test_bootstrap_interval_ordering(dataset):
    intervals = bootstrap_ci(dataset, 50, seed=3)
    assert set(intervals).issubset({"acme", "ade", "total", "proportion_mediated"})
    for low, high in intervals.values():
        assert low <= high


def test_bootstrap_too_few(dataset):
    with pytest.raises(MediationError, match="at least 20"):
        bootstrap_ci(dataset, 5)


def test_bootstrap_too_few_subjects():
    data = SubjectData([1, 2, 3], [1, 2, 3], [1, 2, 3])
    with pytest.raises(MediationError, match="five subjects"):
        bootstrap_ci(data, 20)


@pytest.mark.parametrize("method", ["delta", "monte_carlo", "bootstrap", "DELTA", "mc"])
def test_ci_for_methods(raw_result, method):
    assert raw_result.ci_for(method) is not None


def test_ci_for_unknown(raw_result):
    with pytest.raises(MediationError, match="unknown CI"):
        raw_result.ci_for("wild")


def test_subject_json_serializable(raw_result):
    import json

    payload = json.loads(raw_result.to_json())
    assert payload["mode"] == "subject"
    assert payload["inference"]["ci"]["bootstrap"] is not None
    assert payload["inference"]["ci"]["monte_carlo"] is not None


def test_subject_csv_contains_methods(raw_result):
    text = raw_result.to_csv()
    assert "bootstrap" in text
    assert "monte_carlo" in text
    assert text.startswith("quantity,estimate,se")
