"""Cross-verification against independent base-R calculations (<= 1e-6)."""

from __future__ import annotations

import csv
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from clinical_mediation import analyze_subject_data, load_csv, sensitivity_curve

PROJECT_ROOT = Path(__file__).resolve().parents[1]
R_SCRIPT = PROJECT_ROOT / "tests" / "r_verify.R"
RSCRIPT = shutil.which("Rscript")

pytestmark = pytest.mark.r_parity

CASES = {
    "no_covariates": {
        "n": 120,
        "a": 0.45,
        "b": 0.35,
        "c_prime": 0.12,
        "seed": 101,
        "covariates": [],
    },
    "one_covariate": {
        "n": 180,
        "a": -0.30,
        "b": 0.55,
        "c_prime": 0.20,
        "seed": 202,
        "covariates": ["Z1"],
    },
    "two_covariates": {
        "n": 220,
        "a": 0.60,
        "b": -0.25,
        "c_prime": -0.15,
        "seed": 303,
        "covariates": ["Z1", "Z2"],
    },
}

TOLERANCE = 1e-6


def _write_case(path: Path, spec: dict) -> Path:
    rng = random.Random(spec["seed"])
    names = ["X", "M", "Y", *spec["covariates"]]
    rows = []
    for _ in range(spec["n"]):
        x = rng.gauss(0.0, 1.0)
        z1 = rng.gauss(0.0, 1.0)
        z2 = rng.gauss(0.0, 1.0)
        e_m = rng.gauss(0.0, 0.9)
        e_y = rng.gauss(0.0, 1.1)
        m = 0.3 + spec["a"] * x + 0.4 * z1 - 0.15 * z2 + e_m
        y = (
            0.5
            + spec["c_prime"] * x
            + spec["b"] * m
            + 0.3 * z1
            - 0.2 * z2
            + e_y
        )
        values = {"X": x, "M": m, "Y": y, "Z1": z1, "Z2": z2}
        rows.append([repr(values[name]) for name in names])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(names)
        writer.writerows(rows)
    return path


def _read_r_output(path: Path) -> dict[str, float]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return {row["key"]: float(row["value"]) for row in reader}


@pytest.fixture(scope="session")
def parity(tmp_path_factory):
    if not RSCRIPT:
        pytest.skip("Rscript is not available")
    if not R_SCRIPT.is_file():
        pytest.fail("tests/r_verify.R is missing")
    directory = tmp_path_factory.mktemp("r_parity")
    computed = {}
    for name, spec in CASES.items():
        data_path = _write_case(directory / f"{name}.csv", spec)
        output_path = directory / f"{name}_r.csv"
        completed = subprocess.run(
            [RSCRIPT, str(R_SCRIPT), str(data_path), str(output_path)],
            capture_output=True,
            text=True,
            timeout=180,
            cwd=PROJECT_ROOT,
        )
        assert completed.returncode == 0, completed.stderr
        r_values = _read_r_output(output_path)
        data = load_csv(
            data_path,
            "X",
            "M",
            "Y",
            spec["covariates"],
        )
        result = analyze_subject_data(data)
        curve = sensitivity_curve(result)
        computed[name] = {
            "r": r_values,
            "result": result,
            "curve": curve,
            "data": data,
        }
    return computed


def _assert_close(r_value: float, py_value: float, label: str) -> None:
    difference = abs(r_value - py_value)
    assert difference <= TOLERANCE, (
        f"{label}: R={r_value!r} python={py_value!r} difference={difference!r}"
    )


@pytest.mark.parametrize("case", list(CASES))
def test_r_parity_paths(parity, case):
    entry = parity[case]
    result = entry["result"]
    r = entry["r"]
    for key, value in (
        ("a", result.a),
        ("b", result.b),
        ("c_prime", result.c_prime),
        ("se_a", result.se_a),
        ("se_b", result.se_b),
        ("se_c_prime", result.se_c_prime),
    ):
        _assert_close(r[key], value, f"{case}.{key}")


@pytest.mark.parametrize("case", list(CASES))
def test_r_parity_effects(parity, case):
    entry = parity[case]
    result = entry["result"]
    r = entry["r"]
    for key, value in (
        ("acme", result.acme),
        ("ade", result.ade),
        ("total", result.total),
        ("proportion_mediated", result.proportion_mediated),
    ):
        _assert_close(r[key], value, f"{case}.{key}")


@pytest.mark.parametrize("case", list(CASES))
def test_r_parity_inference(parity, case):
    entry = parity[case]
    result = entry["result"]
    r = entry["r"]
    comparisons = {
        "se_acme": result.se_acme,
        "se_ade": result.se_ade,
        "se_total": result.se_total,
        "se_proportion_mediated": result.se_proportion,
        "sobel_z": result.sobel_z,
        "sobel_p": result.sobel_p,
        "delta_acme_lo": result.delta_ci["acme"][0],
        "delta_acme_hi": result.delta_ci["acme"][1],
        "delta_ade_lo": result.delta_ci["ade"][0],
        "delta_ade_hi": result.delta_ci["ade"][1],
        "delta_total_lo": result.delta_ci["total"][0],
        "delta_total_hi": result.delta_ci["total"][1],
        "delta_proportion_lo": result.delta_ci["proportion_mediated"][0],
        "delta_proportion_hi": result.delta_ci["proportion_mediated"][1],
    }
    for key, value in comparisons.items():
        _assert_close(r[key], value, f"{case}.{key}")


@pytest.mark.parametrize("case", list(CASES))
def test_r_parity_sensitivity(parity, case):
    entry = parity[case]
    curve = entry["curve"]
    r = entry["r"]
    assert curve.rho_star is not None
    _assert_close(r["rho_star"], curve.rho_star, f"{case}.rho_star")
    for key, rho in (
        ("acme_at_0_3", 0.3),
        ("acme_at_minus_0_3", -0.3),
        ("ade_at_0_3", 0.3),
    ):
        _assert_close(r[key], curve.point_at(rho)["acme"] if "acme" in key else curve.point_at(rho)["ade"], f"{case}.{key}")
    point = curve.point_at(0.3)
    _assert_close(r["r2_m_at_0_3"], point["r2_m"], f"{case}.r2_m")
    _assert_close(r["r2_y_at_0_3"], point["r2_y"], f"{case}.r2_y")
    _assert_close(
        r["r2_product_at_0_3"], point["r2_product"], f"{case}.r2_product"
    )


@pytest.mark.parametrize("case", list(CASES))
def test_r_parity_diagnostics(parity, case):
    entry = parity[case]
    r = entry["r"]
    _assert_close(r["sd_m"], entry["result"].sd_m, f"{case}.sd_m")
    _assert_close(r["sd_y"], entry["result"].sd_y, f"{case}.sd_y")
    _assert_close(r["var_m"], entry["result"].var_m, f"{case}.var_m")
    _assert_close(r["var_y"], entry["result"].var_y, f"{case}.var_y")
    _assert_close(r["cov_bc"], entry["result"].cov_bc, f"{case}.cov_bc")
    _assert_close(r["n"], entry["data"].n, f"{case}.n")
    _assert_close(r["df_mediator"], entry["result"].settings["mediator_df"], f"{case}.df_m")
    _assert_close(r["df_outcome"], entry["result"].settings["outcome_df"], f"{case}.df_y")


def test_r_script_is_base_only():
    text = R_SCRIPT.read_text(encoding="utf-8")
    assert "library(" not in text
    assert "require(" not in text
    assert "lm(" in text
    assert "read.csv" in text


def test_r_version():
    if not RSCRIPT:
        pytest.skip("Rscript is not available")
    completed = subprocess.run(
        [RSCRIPT, "-e", 'cat(paste(R.version$major, R.version$minor, sep="."))'],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0
    version = completed.stdout.strip()
    assert version.startswith("4.6."), f"expected R 4.6.x, found {version}"
