"""Deterministic synthetic-data validation used by the ``validate`` command."""

from __future__ import annotations

import random

from .core import SubjectData, analyze_subject_data
from .sensitivity import rho_from_r2_product, sensitivity_curve


def simulate_dataset(
    n: int = 400,
    *,
    a: float = 0.5,
    b: float = 0.4,
    c_prime: float = 0.1,
    seed: int = 2024,
    mediator_error_sd: float = 1.0,
    outcome_error_sd: float = 1.0,
    covariates: int = 1,
) -> SubjectData:
    """Simulate a linear mediation dataset with known path coefficients."""
    n = int(n)
    if n < 20:
        raise ValueError("simulation requires at least 20 subjects")
    if mediator_error_sd <= 0 or outcome_error_sd <= 0:
        raise ValueError("error standard deviations must be positive")
    rng = random.Random(int(seed))
    treatment: list[float] = []
    mediator: list[float] = []
    outcome: list[float] = []
    covariate_values: dict[str, list[float]] = {}
    for j in range(int(covariates)):
        covariate_values[f"Z{j + 1}"] = []
    for _ in range(n):
        x = rng.gauss(0.0, 1.0)
        z = [rng.gauss(0.0, 1.0) for _ in range(int(covariates))]
        e_m = rng.gauss(0.0, mediator_error_sd)
        e_y = rng.gauss(0.0, outcome_error_sd)
        m = 0.25 + a * x + (0.25 * z[0] if z else 0.0) + e_m
        y = 0.1 + c_prime * x + b * m
        if z:
            y += 0.2 * z[0]
        treatment.append(x)
        mediator.append(m)
        outcome.append(y + e_y)
        for j, value in enumerate(z):
            covariate_values[f"Z{j + 1}"].append(value)
    return SubjectData(
        treatment=treatment,
        mediator=mediator,
        outcome=outcome,
        covariates=covariate_values,
        source="simulated",
        rows_read=n,
    )


def run_validation(seed: int = 2024, n: int = 400) -> dict:
    """Run a battery of deterministic estimation and sensitivity checks."""
    truth = {"a": 0.5, "b": 0.4, "c_prime": 0.1}
    data = simulate_dataset(n=n, seed=seed, **truth)
    fit = analyze_subject_data(data, monte_carlo=500, seed=seed)
    checks: list[dict] = []

    def add(name: str, passed: bool, value: float | None, expected: float | None, tolerance: float | None = None) -> None:
        checks.append(
            {
                "name": name,
                "passed": bool(passed),
                "value": value,
                "expected": expected,
                "tolerance": tolerance,
            }
        )

    for name, estimate, se in (
        ("a", fit.a, fit.se_a),
        ("b", fit.b, fit.se_b),
        ("c_prime", fit.c_prime, fit.se_c_prime),
    ):
        tolerance = max(0.03, 6.0 * se)
        add(
            f"recover_{name}",
            abs(estimate - truth[name]) <= tolerance,
            estimate,
            truth[name],
            tolerance,
        )

    acme_truth = truth["a"] * truth["b"]
    add(
        "recover_acme",
        abs(fit.acme - acme_truth) <= 0.05,
        fit.acme,
        acme_truth,
        0.05,
    )
    add(
        "total_identity",
        abs(fit.total - (fit.ade + fit.acme)) < 1e-10,
        fit.total,
        fit.ade + fit.acme,
        1e-10,
    )
    add(
        "sobel_p_in_range",
        fit.sobel_p is not None and 0.0 <= fit.sobel_p <= 1.0,
        fit.sobel_p,
        0.0,
        1.0,
    )
    delta_acme = fit.delta_ci["acme"]
    add(
        "delta_ci_ordering",
        delta_acme[0] < fit.acme < delta_acme[1],
        fit.acme,
        None,
        None,
    )
    mc_acme = fit.mc_ci["acme"] if fit.mc_ci else None
    add(
        "mc_ci_ordering",
        mc_acme is not None and mc_acme[0] < mc_acme[1],
        None if mc_acme is None else mc_acme[0],
        None,
        None,
    )

    curve = sensitivity_curve(fit)
    at_zero = curve.point_at(0.0)
    add(
        "sensitivity_zero_matches",
        abs(at_zero["acme"] - fit.acme) < 1e-12,
        at_zero["acme"],
        fit.acme,
        1e-12,
    )
    add(
        "rho_star_closed_form",
        curve.rho_star is not None
        and abs(curve.rho_star - fit.b * fit.sd_m / fit.sd_y) < 1e-12,
        curve.rho_star,
        fit.b * fit.sd_m / fit.sd_y,
        1e-12,
    )
    add(
        "total_invariant",
        all(abs(p["total"] - fit.total) < 1e-10 for p in curve.points),
        curve.points[len(curve.points) // 2]["total"],
        fit.total,
        1e-10,
    )
    if curve.r2_product_star is not None and curve.rho_star is not None:
        recovered = rho_from_r2_product(fit, curve.r2_product_star, positive=True)
        add(
            "r2_product_inverts",
            abs(recovered - abs(curve.rho_star)) < 1e-10,
            recovered,
            abs(curve.rho_star),
            1e-10,
        )

    passed = all(check["passed"] for check in checks)
    return {
        "status": "pass" if passed else "fail",
        "seed": int(seed),
        "n": int(n),
        "truth": truth,
        "estimates": {
            "a": fit.a,
            "b": fit.b,
            "c_prime": fit.c_prime,
            "acme": fit.acme,
            "ade": fit.ade,
            "total": fit.total,
            "rho_star": curve.rho_star,
        },
        "checks": checks,
        "failures": [check for check in checks if not check["passed"]],
    }


def validation_text(report: dict) -> str:
    lines = [
        f"Validation status: {report['status'].upper()}",
        f"  seed={report['seed']} n={report['n']}",
        f"  truth: a={report['truth']['a']}, b={report['truth']['b']}, "
        f"c'={report['truth']['c_prime']}",
    ]
    for check in report["checks"]:
        mark = "PASS" if check["passed"] else "FAIL"
        lines.append(f"  [{mark}] {check['name']}")
    return "\n".join(lines) + "\n"
