"""Core causal mediation estimators.

The linear structural mediation model for a continuous mediator ``M`` and a
continuous outcome ``Y`` with a binary or continuous exposure ``X`` and
baseline covariates ``Z`` is::

    M = i_M + a X + z_M' Z + e_M
    Y = i_Y + c' X + b M + z_Y' Z + e_Y

The natural indirect (ACME), natural direct (ADE) and total effects are
``a*b``, ``c'`` and ``c' + a*b``.  Effects are reported on the scale of ``Y``.
"""

from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from .mathutils import (
    format_number,
    ols,
    percentile_interval,
    sample_variance,
    two_sided_p,
    z_critical,
)


class MediationError(ValueError):
    """Raised for invalid data or analysis settings."""


def _finite(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise MediationError(f"{name} must be finite")
    return value


def _nonnegative(name: str, value: float) -> float:
    value = _finite(name, value)
    if value < 0.0:
        raise MediationError(f"{name} must be non-negative")
    return value


def _positive(name: str, value: float) -> float:
    value = _finite(name, value)
    if value <= 0.0:
        raise MediationError(f"{name} must be positive")
    return value


def _validate_alpha(alpha: float) -> float:
    alpha = float(alpha)
    if not 0.0 < alpha < 1.0:
        raise MediationError("alpha must be strictly between 0 and 1")
    return alpha


@dataclass
class SubjectData:
    """Subject-level data used by the raw CSV mode."""

    treatment: list[float]
    mediator: list[float]
    outcome: list[float]
    covariates: dict[str, list[float]] = field(default_factory=dict)
    source: str = "<memory>"
    rows_read: int = 0
    rows_dropped: int = 0

    def __post_init__(self) -> None:
        n = len(self.treatment)
        if len(self.mediator) != n or len(self.outcome) != n:
            raise MediationError("treatment, mediator and outcome must have equal length")
        for name, values in self.covariates.items():
            if len(values) != n:
                raise MediationError(f"covariate {name!r} has a different length")
        if n < 1:
            raise MediationError("at least one complete subject is required")
        for name, values in (
            ("treatment", self.treatment),
            ("mediator", self.mediator),
            ("outcome", self.outcome),
            *self.covariates.items(),
        ):
            if not all(math.isfinite(float(v)) for v in values):
                raise MediationError(f"{name} contains non-finite values")

    @property
    def n(self) -> int:
        return len(self.treatment)

    @property
    def covariate_names(self) -> list[str]:
        return list(self.covariates)

    def subset(self, indices: Sequence[int]) -> "SubjectData":
        return SubjectData(
            treatment=[self.treatment[i] for i in indices],
            mediator=[self.mediator[i] for i in indices],
            outcome=[self.outcome[i] for i in indices],
            covariates={
                name: [values[i] for i in indices]
                for name, values in self.covariates.items()
            },
            source=self.source,
            rows_read=len(indices),
            rows_dropped=0,
        )

    def to_csv(self, path: str | Path) -> None:
        path = Path(path)
        names = ["X", "M", "Y"] + self.covariate_names
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(names)
            for i in range(self.n):
                writer.writerow(
                    [repr(self.treatment[i]), repr(self.mediator[i]), repr(self.outcome[i])]
                    + [repr(self.covariates[name][i]) for name in self.covariate_names]
                )


_MISSING = {"", "na", "n/a", "nan", "null", "none", "."}


def _parse_number(text: str | None) -> float | None:
    if text is None:
        return None
    token = text.strip()
    if token.lower() in _MISSING:
        return None
    try:
        value = float(token)
    except ValueError as exc:
        raise MediationError(f"non-numeric value {text!r}") from exc
    if not math.isfinite(value):
        raise MediationError(f"non-finite value {text!r}")
    return value


def load_csv(
    path: str | Path,
    treatment: str = "X",
    mediator: str = "M",
    outcome: str = "Y",
    covariates: Iterable[str] | None = None,
) -> SubjectData:
    """Load subject-level data from a CSV file.

    Rows with a missing required value are dropped; non-numeric values raise
    :class:`MediationError`.  Column names are case sensitive.
    """
    path = Path(path)
    if not path.is_file():
        raise MediationError(f"data file not found: {path}")
    covariate_names = list(covariates or [])
    required = [treatment, mediator, outcome, *covariate_names]
    if len(set(required)) != len(required):
        raise MediationError("treatment, mediator, outcome and covariates must be distinct")
    try:
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise MediationError("CSV file has no header row")
            fieldnames = [name.strip() for name in reader.fieldnames]
            if len(set(fieldnames)) != len(fieldnames):
                raise MediationError("CSV file has duplicate column names")
            reader.fieldnames = fieldnames
            missing = [name for name in required if name not in fieldnames]
            if missing:
                raise MediationError(
                    "missing required column(s): " + ", ".join(sorted(missing))
                )
            treatment_values: list[float] = []
            mediator_values: list[float] = []
            outcome_values: list[float] = []
            covariate_values: dict[str, list[float]] = {name: [] for name in covariate_names}
            rows_read = 0
            rows_dropped = 0
            for row in reader:
                rows_read += 1
                parsed = {name: _parse_number(row.get(name)) for name in required}
                if any(value is None for value in parsed.values()):
                    rows_dropped += 1
                    continue
                treatment_values.append(float(parsed[treatment]))
                mediator_values.append(float(parsed[mediator]))
                outcome_values.append(float(parsed[outcome]))
                for name in covariate_names:
                    covariate_values[name].append(float(parsed[name]))
    except OSError as exc:
        raise MediationError(f"unable to read {path}: {exc}") from exc
    data = SubjectData(
        treatment=treatment_values,
        mediator=mediator_values,
        outcome=outcome_values,
        covariates=covariate_values,
        source=str(path),
        rows_read=rows_read,
        rows_dropped=rows_dropped,
    )
    if data.n < 5:
        raise MediationError("at least five complete subject rows are required")
    return data


def _design(treatment: Sequence[float], covariates: dict[str, list[float]]) -> list[list[float]]:
    names = list(covariates)
    rows: list[list[float]] = []
    for i, x in enumerate(treatment):
        rows.append([1.0, float(x)] + [float(covariates[name][i]) for name in names])
    return rows


def _outcome_design(
    treatment: Sequence[float],
    mediator: Sequence[float],
    covariates: dict[str, list[float]],
) -> list[list[float]]:
    names = list(covariates)
    rows: list[list[float]] = []
    for i, (x, m) in enumerate(zip(treatment, mediator)):
        rows.append([1.0, float(x), float(m)] + [float(covariates[name][i]) for name in names])
    return rows


@dataclass
class MediationResult:
    """Point estimates and inference for a linear mediation analysis."""

    mode: str
    n: int
    a: float
    b: float
    c_prime: float
    se_a: float
    se_b: float
    se_c_prime: float
    cov_bc: float = 0.0
    sd_m: float = 1.0
    sd_y: float = 1.0
    var_m: float = 1.0
    var_y: float = 1.0
    alpha: float = 0.05
    bootstrap_reps: int = 0
    bootstrap_ci: dict[str, tuple[float, float]] | None = None
    mc_draws: int = 0
    mc_ci: dict[str, tuple[float, float]] | None = None
    seed: int | None = 0
    settings: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in (
            "a",
            "b",
            "c_prime",
            "se_a",
            "se_b",
            "se_c_prime",
            "cov_bc",
            "sd_m",
            "sd_y",
            "var_m",
            "var_y",
        ):
            _finite(name, getattr(self, name))
        if self.n < 2:
            raise MediationError("n must be at least 2")
        self.alpha = _validate_alpha(self.alpha)
        if min(self.se_a, self.se_b, self.se_c_prime) < 0.0:
            raise MediationError("standard errors must be non-negative")
        if self.sd_m <= 0.0 or self.sd_y <= 0.0:
            raise MediationError("residual standard deviations must be positive")
        if self.var_m <= 0.0 or self.var_y <= 0.0:
            raise MediationError("total variances must be positive")
        limit = self.se_b * self.se_c_prime
        if abs(self.cov_bc) > limit + 1e-12:
            raise MediationError("cov_bc is inconsistent with the supplied standard errors")

    @property
    def acme(self) -> float:
        return self.a * self.b

    @property
    def ade(self) -> float:
        return self.c_prime

    @property
    def total(self) -> float:
        return self.c_prime + self.a * self.b

    @property
    def proportion_mediated(self) -> float | None:
        total = self.total
        if abs(total) < 1e-12:
            return None
        return self.acme / total

    @property
    def se_acme(self) -> float:
        # The two path coefficients come from separate regressions, so their
        # estimation errors are uncorrelated in the linear model.
        variance = self.b * self.b * self.se_a**2 + self.a * self.a * self.se_b**2
        return math.sqrt(max(variance, 0.0))

    @property
    def se_ade(self) -> float:
        return self.se_c_prime

    @property
    def se_total(self) -> float:
        variance = (
            self.se_c_prime**2
            + self.b * self.b * self.se_a**2
            + self.a * self.a * self.se_b**2
            + 2.0 * self.a * self.cov_bc
        )
        return math.sqrt(max(variance, 0.0))

    @property
    def se_proportion(self) -> float | None:
        prop = self.proportion_mediated
        if prop is None:
            return None
        total = self.total
        # f = ab / (c' + ab); gradients w.r.t. (a, b, c')
        ga = self.b * self.c_prime / total**2
        gb = self.a * self.c_prime / total**2
        gc = -self.acme / total**2
        variance = (
            ga * ga * self.se_a**2
            + gb * gb * self.se_b**2
            + gc * gc * self.se_c_prime**2
            + 2.0 * gb * gc * self.cov_bc
        )
        return math.sqrt(max(variance, 0.0))

    @property
    def sobel_z(self) -> float | None:
        se = self.se_acme
        if se <= 0.0:
            return None
        return self.acme / se

    @property
    def sobel_p(self) -> float | None:
        z = self.sobel_z
        if z is None:
            return None
        return two_sided_p(z)

    @property
    def delta_ci(self) -> dict[str, tuple[float, float]]:
        critical = z_critical(self.alpha)
        result: dict[str, tuple[float, float]] = {}
        for name, estimate, se in (
            ("acme", self.acme, self.se_acme),
            ("ade", self.ade, self.se_ade),
            ("total", self.total, self.se_total),
        ):
            result[name] = (estimate - critical * se, estimate + critical * se)
        se_prop = self.se_proportion
        prop = self.proportion_mediated
        if se_prop is not None and prop is not None:
            result["proportion_mediated"] = (
                prop - critical * se_prop,
                prop + critical * se_prop,
            )
        return result

    def ci_for(self, method: str) -> dict[str, tuple[float, float]] | None:
        method = method.lower().replace("-", "_")
        if method == "delta":
            return self.delta_ci
        if method in {"mc", "monte_carlo"}:
            return self.mc_ci
        if method == "bootstrap":
            return self.bootstrap_ci
        raise MediationError(f"unknown CI method: {method}")

    def to_dict(self) -> dict:
        return {
            "version": "1.0.0",
            "mode": self.mode,
            "n": self.n,
            "settings": {
                "alpha": self.alpha,
                "seed": self.seed,
                "bootstrap_reps": self.bootstrap_reps,
                "mc_draws": self.mc_draws,
                **self.settings,
            },
            "paths": {
                "a": self.a,
                "b": self.b,
                "c_prime": self.c_prime,
                "total_path": self.total,
            },
            "effects": {
                "acme": self.acme,
                "ade": self.ade,
                "total": self.total,
                "proportion_mediated": self.proportion_mediated,
            },
            "inference": {
                "se": {
                    "a": self.se_a,
                    "b": self.se_b,
                    "c_prime": self.se_c_prime,
                    "acme": self.se_acme,
                    "ade": self.se_ade,
                    "total": self.se_total,
                    "proportion_mediated": self.se_proportion,
                },
                "covariance_bc": self.cov_bc,
                "sobel": {
                    "z": self.sobel_z,
                    "p": self.sobel_p,
                },
                "ci": {
                    "delta": _ci_to_json(self.delta_ci),
                    "monte_carlo": _ci_to_json(self.mc_ci),
                    "bootstrap": _ci_to_json(self.bootstrap_ci),
                },
            },
            "sensitivity_inputs": {
                "residual_sd_m": self.sd_m,
                "residual_sd_y": self.sd_y,
                "variance_m": self.var_m,
                "variance_y": self.var_y,
            },
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, allow_nan=False)

    def to_csv(self) -> str:
        rows = [["quantity", "estimate", "se", "ci_low", "ci_high", "ci_method"]]
        rows.extend(_csv_rows(self, "delta", self.delta_ci))
        if self.mc_ci:
            rows.extend(_csv_rows(self, "monte_carlo", self.mc_ci))
        if self.bootstrap_ci:
            rows.extend(_csv_rows(self, "bootstrap", self.bootstrap_ci))
        return _rows_to_csv(rows)

    def to_markdown(self) -> str:
        lines = [
            "# Causal Mediation Analysis",
            "",
            f"- Mode: `{self.mode}`",
            f"- Complete observations: {self.n}",
            f"- Confidence level: {100 * (1 - self.alpha):g}%",
        ]
        if self.settings.get("source"):
            lines.append(f"- Source: `{self.settings['source']}`")
        lines += [
            "",
            "## Path coefficients",
            "",
            "| Parameter | Estimate | SE |",
            "|:--|--:|--:|",
            f"| a (X -> M) | {format_number(self.a)} | {format_number(self.se_a)} |",
            f"| b (M -> Y) | {format_number(self.b)} | {format_number(self.se_b)} |",
            f"| c' (direct X -> Y) | {format_number(self.c_prime)} | {format_number(self.se_c_prime)} |",
            f"| Total path (c' + ab) | {format_number(self.total)} | {format_number(self.se_total)} |",
            "",
            "## Causal effects",
            "",
            "| Effect | Estimate | SE | Delta CI |",
            "|:--|--:|--:|:--|",
        ]
        for name, label, estimate, se in (
            ("acme", "ACME (indirect)", self.acme, self.se_acme),
            ("ade", "ADE (direct)", self.ade, self.se_ade),
            ("total", "Total effect", self.total, self.se_total),
            (
                "proportion_mediated",
                "Proportion mediated",
                self.proportion_mediated,
                self.se_proportion,
            ),
        ):
            ci = self.delta_ci.get(name)
            ci_text = f"[{format_number(ci[0])}, {format_number(ci[1])}]" if ci else "NA"
            lines.append(
                f"| {label} | {format_number(estimate)} | {format_number(se)} | {ci_text} |"
            )
        lines += [
            "",
            "## Sobel test",
            "",
            f"z = {format_number(self.sobel_z)}, p = {format_number(self.sobel_p)}",
        ]
        if self.mc_ci:
            lines += ["", "## Monte Carlo CI", "", "| Effect | 95% interval |", "|:--|:--|"]
            for name, interval in self.mc_ci.items():
                lines.append(
                    f"| {name} | [{format_number(interval[0])}, {format_number(interval[1])}] |"
                )
        if self.bootstrap_ci:
            lines += ["", "## Bootstrap CI", "", "| Effect | 95% interval |", "|:--|:--|"]
            for name, interval in self.bootstrap_ci.items():
                lines.append(
                    f"| {name} | [{format_number(interval[0])}, {format_number(interval[1])}] |"
                )
        return "\n".join(lines) + "\n"

    def summary_text(self) -> str:
        prop = self.proportion_mediated
        prop_text = format_number(prop) if prop is not None else "undefined (total ~ 0)"
        lines = [
            f"Causal mediation analysis ({self.mode} mode, n={self.n})",
            f"  a (X->M)      = {format_number(self.a)}  (SE {format_number(self.se_a)})",
            f"  b (M->Y)      = {format_number(self.b)}  (SE {format_number(self.se_b)})",
            f"  c' (X->Y)     = {format_number(self.c_prime)}  (SE {format_number(self.se_c_prime)})",
            f"  ACME (ab)     = {format_number(self.acme)}  (SE {format_number(self.se_acme)})",
            f"  ADE (c')      = {format_number(self.ade)}  (SE {format_number(self.se_ade)})",
            f"  Total         = {format_number(self.total)}  (SE {format_number(self.se_total)})",
            f"  Proportion    = {prop_text}",
            f"  Sobel z       = {format_number(self.sobel_z)}, p = {format_number(self.sobel_p)}",
        ]
        for name, interval in self.delta_ci.items():
            lines.append(
                f"  Delta 95% CI {name:20s} [{format_number(interval[0])}, {format_number(interval[1])}]"
            )
        if self.mc_ci:
            for name, interval in self.mc_ci.items():
                lines.append(
                    f"  MC 95% CI    {name:20s} [{format_number(interval[0])}, {format_number(interval[1])}]"
                )
        if self.bootstrap_ci:
            for name, interval in self.bootstrap_ci.items():
                lines.append(
                    f"  Boot 95% CI  {name:20s} [{format_number(interval[0])}, {format_number(interval[1])}]"
                )
        return "\n".join(lines) + "\n"


def _ci_to_json(ci: dict[str, tuple[float, float]] | None) -> dict | None:
    if ci is None:
        return None
    return {name: [float(low), float(high)] for name, (low, high) in ci.items()}


def _csv_rows(
    result: MediationResult, method: str, ci: dict[str, tuple[float, float]]
) -> list[list]:
    estimates = {
        "acme": (result.acme, result.se_acme),
        "ade": (result.ade, result.se_ade),
        "total": (result.total, result.se_total),
        "proportion_mediated": (result.proportion_mediated, result.se_proportion),
    }
    rows: list[list] = []
    for name, (estimate, se) in estimates.items():
        interval = ci.get(name)
        rows.append(
            [
                name,
                "" if estimate is None else repr(estimate),
                "" if se is None else repr(se),
                "" if interval is None else repr(interval[0]),
                "" if interval is None else repr(interval[1]),
                method,
            ]
        )
    return rows


def _rows_to_csv(rows: Sequence[Sequence[object]]) -> str:
    import io

    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerows(rows)
    return buffer.getvalue()


def analyze_summary(
    a: float,
    b: float,
    c_prime: float,
    se_a: float,
    se_b: float,
    se_c_prime: float,
    *,
    n: int = 100,
    cov_bc: float = 0.0,
    sd_m: float = 1.0,
    sd_y: float = 1.0,
    var_m: float | None = None,
    var_y: float | None = None,
    alpha: float = 0.05,
    monte_carlo: int = 0,
    seed: int = 0,
) -> MediationResult:
    """Analyze a mediation model from summary path coefficients.

    ``se_a``, ``se_b`` and ``se_c_prime`` are required for Sobel and delta
    inference.  ``sd_m``/``sd_y`` are residual standard deviations and
    ``var_m``/``var_y`` total variances; these only affect the Imai
    sensitivity scale (they default to 1, i.e. standardized units).
    """
    a = _finite("a", a)
    b = _finite("b", b)
    c_prime = _finite("c_prime", c_prime)
    se_a = _nonnegative("se_a", se_a)
    se_b = _nonnegative("se_b", se_b)
    se_c_prime = _nonnegative("se_c_prime", se_c_prime)
    n_int = int(n)
    if n_int < 2:
        raise MediationError("n must be at least 2")
    sd_m = _positive("sd_m", sd_m)
    sd_y = _positive("sd_y", sd_y)
    var_m = _positive("var_m", sd_m * sd_m if var_m is None else var_m)
    var_y = _positive("var_y", sd_y * sd_y if var_y is None else var_y)
    alpha = _validate_alpha(alpha)
    if int(monte_carlo) < 0:
        raise MediationError("monte_carlo must be non-negative")
    result = MediationResult(
        mode="summary",
        n=n_int,
        a=a,
        b=b,
        c_prime=c_prime,
        se_a=se_a,
        se_b=se_b,
        se_c_prime=se_c_prime,
        cov_bc=float(cov_bc),
        sd_m=sd_m,
        sd_y=sd_y,
        var_m=var_m,
        var_y=var_y,
        alpha=alpha,
        seed=int(seed),
        settings={"source": "summary parameters"},
    )
    if monte_carlo:
        result.mc_draws = int(monte_carlo)
        result.mc_ci = monte_carlo_ci(result, int(monte_carlo), int(seed), alpha)
    return result


def analyze_subject_data(
    data: SubjectData,
    *,
    alpha: float = 0.05,
    bootstrap: int = 0,
    monte_carlo: int = 0,
    seed: int = 0,
) -> MediationResult:
    """Fit both OLS models and return a :class:`MediationResult`."""
    alpha = _validate_alpha(alpha)
    bootstrap = int(bootstrap)
    monte_carlo = int(monte_carlo)
    if bootstrap < 0:
        raise MediationError("bootstrap must be non-negative")
    if monte_carlo < 0:
        raise MediationError("monte_carlo must be non-negative")
    if data.n < 5:
        raise MediationError("at least five complete subjects are required")

    m_design = _design(data.treatment, data.covariates)
    y_design = _outcome_design(data.treatment, data.mediator, data.covariates)
    try:
        m_fit = ols(m_design, data.mediator)
        y_fit = ols(y_design, data.outcome)
    except ValueError as exc:
        raise MediationError(f"regression failed: {exc}") from exc

    a = m_fit["coefficients"][1]
    se_a = m_fit["se"][1]
    b = y_fit["coefficients"][2]
    c_prime = y_fit["coefficients"][1]
    se_b = y_fit["se"][2]
    se_c_prime = y_fit["se"][1]
    cov_bc = y_fit["covariance"][1][2]
    result = MediationResult(
        mode="subject",
        n=data.n,
        a=a,
        b=b,
        c_prime=c_prime,
        se_a=se_a,
        se_b=se_b,
        se_c_prime=se_c_prime,
        cov_bc=cov_bc,
        sd_m=m_fit["sigma"],
        sd_y=y_fit["sigma"],
        var_m=sample_variance(data.mediator),
        var_y=sample_variance(data.outcome),
        alpha=alpha,
        seed=int(seed),
        settings={
            "source": data.source,
            "rows_read": data.rows_read,
            "rows_dropped": data.rows_dropped,
            "covariates": data.covariate_names,
            "mediator_model_r2": m_fit["r2"],
            "outcome_model_r2": y_fit["r2"],
            "mediator_df": m_fit["df"],
            "outcome_df": y_fit["df"],
        },
    )
    if monte_carlo:
        result.mc_draws = monte_carlo
        result.mc_ci = monte_carlo_ci(result, monte_carlo, int(seed), alpha)
    if bootstrap:
        result.bootstrap_reps = bootstrap
        result.bootstrap_ci = bootstrap_ci(data, bootstrap, int(seed), alpha)
    return result


def analyze_csv(
    path: str | Path,
    treatment: str = "X",
    mediator: str = "M",
    outcome: str = "Y",
    covariates: Iterable[str] | None = None,
    *,
    alpha: float = 0.05,
    bootstrap: int = 0,
    monte_carlo: int = 0,
    seed: int = 0,
) -> MediationResult:
    """Convenience wrapper: load a CSV and analyze it."""
    data = load_csv(path, treatment, mediator, outcome, covariates)
    return analyze_subject_data(
        data, alpha=alpha, bootstrap=bootstrap, monte_carlo=monte_carlo, seed=seed
    )


def _correlated_normal_pair(
    rng: random.Random,
    mean_b: float,
    mean_c: float,
    se_b: float,
    se_c: float,
    cov_bc: float,
) -> tuple[float, float]:
    z1 = rng.gauss(0.0, 1.0)
    z2 = rng.gauss(0.0, 1.0)
    b = mean_b + se_b * z1
    if se_b <= 0.0:
        return b, mean_c + se_c * z2
    slope = cov_bc / se_b
    remaining = se_c * se_c - slope * slope
    if remaining < 0.0 and remaining > -1e-12:
        remaining = 0.0
    if remaining < 0.0:
        raise MediationError("covariance matrix is not positive semidefinite")
    return b, mean_c + slope * z1 + math.sqrt(remaining) * z2


def monte_carlo_ci(
    result: MediationResult,
    draws: int = 2000,
    seed: int = 0,
    alpha: float | None = None,
) -> dict[str, tuple[float, float]]:
    """Seeded parametric Monte Carlo percentile CIs.

    ``a`` is drawn independently of ``(b, c')`` because the mediator and
    outcome regressions are fitted separately; ``b`` and ``c'`` retain their
    estimated covariance.
    """
    draws = int(draws)
    if draws < 20:
        raise MediationError("monte_carlo must be at least 20 draws")
    alpha = _validate_alpha(result.alpha if alpha is None else alpha)
    rng = random.Random(int(seed))
    acme: list[float] = []
    ade: list[float] = []
    total: list[float] = []
    prop: list[float] = []
    for _ in range(draws):
        a_draw = rng.gauss(result.a, result.se_a) if result.se_a > 0 else result.a
        b_draw, c_draw = _correlated_normal_pair(
            rng, result.b, result.c_prime, result.se_b, result.se_c_prime, result.cov_bc
        )
        indirect = a_draw * b_draw
        overall = c_draw + indirect
        acme.append(indirect)
        ade.append(c_draw)
        total.append(overall)
        if abs(overall) > 1e-12:
            prop.append(indirect / overall)
    intervals: dict[str, tuple[float, float]] = {
        "acme": percentile_interval(acme, alpha),
        "ade": percentile_interval(ade, alpha),
        "total": percentile_interval(total, alpha),
    }
    if len(prop) >= max(20, draws // 2):
        intervals["proportion_mediated"] = percentile_interval(prop, alpha)
    return intervals


def bootstrap_ci(
    data: SubjectData,
    reps: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, tuple[float, float]]:
    """Nonparametric bootstrap percentile CIs for subject-level data."""
    reps = int(reps)
    if reps < 20:
        raise MediationError("bootstrap must be at least 20 replicates")
    alpha = _validate_alpha(alpha)
    if data.n < 5:
        raise MediationError("bootstrap requires at least five subjects")
    rng = random.Random(int(seed))
    n = data.n
    acme: list[float] = []
    ade: list[float] = []
    total: list[float] = []
    prop: list[float] = []
    failures = 0
    for _ in range(reps):
        indices = [rng.randrange(n) for _ in range(n)]
        sample = data.subset(indices)
        try:
            fit = analyze_subject_data(sample)
        except MediationError:
            failures += 1
            continue
        indirect = fit.acme
        overall = fit.total
        acme.append(indirect)
        ade.append(fit.ade)
        total.append(overall)
        if abs(overall) > 1e-12:
            prop.append(indirect / overall)
    if failures > reps // 2 or len(acme) < 20:
        raise MediationError("too many bootstrap replicates failed")
    intervals: dict[str, tuple[float, float]] = {
        "acme": percentile_interval(acme, alpha),
        "ade": percentile_interval(ade, alpha),
        "total": percentile_interval(total, alpha),
    }
    if len(prop) >= 20:
        intervals["proportion_mediated"] = percentile_interval(prop, alpha)
    return intervals
