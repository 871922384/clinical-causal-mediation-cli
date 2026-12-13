"""Imai-style sensitivity analysis for unmeasured mediator-outcome confounding.

For the linear structural model

    M = i_M + a X + z_M' Z + e_M
    Y = i_Y + c' X + b M + z_Y' Z + e_Y

Imai, Keele and Tingley (2010) parameterize unmeasured confounding by the
residual correlation ``rho = corr(e_M, e_Y)``.  If the observed OLS fit is
consistent at ``rho = 0``, then for a given ``rho`` the true coefficients are

    b(rho) = b_hat - rho * sd_y / sd_m
    c'(rho) = c'_hat + rho * a * sd_y / sd_m

so that

    ACME(rho) = a * b(rho)
    ADE(rho)  = c'(rho)
    Total(rho) = c'_hat + a * b_hat   (invariant)

where ``sd_m`` and ``sd_y`` are residual standard deviations.  The ACME
crosses zero exactly at ``rho* = b_hat * sd_m / sd_y``.

The companion ``R2_M x R2_Y`` product formulation uses the proportion of the
total variance of M and Y attributable to the confounder:

    R2_M(rho) = rho^2 * sd_m^2 / Var(M)
    R2_Y(rho) = rho^2 * sd_y^2 / Var(Y)

Their product is monotone in ``|rho|`` and can be inverted (up to sign) with
:func:`rho_from_r2_product`.
"""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import dataclass, field

from .core import MediationError, MediationResult
from .mathutils import format_number, linear_space


def _rho(value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or not -1.0 < value < 1.0:
        raise MediationError("rho must lie strictly between -1 and 1")
    return value


@dataclass
class SensitivityResult:
    """ACME/ADE curve over the residual correlation sensitivity parameter."""

    analysis: MediationResult
    rho_min: float = -0.9
    rho_max: float = 0.9
    steps: int = 37
    points: list[dict] = field(default_factory=list)
    rho_star: float | None = None
    rho_star_exact: float | None = None
    settings: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.rho_min = _rho(self.rho_min)
        self.rho_max = _rho(self.rho_max)
        if self.rho_max <= self.rho_min:
            raise MediationError("rho_max must be greater than rho_min")
        self.steps = int(self.steps)
        if self.steps < 2:
            raise MediationError("steps must be at least 2")

    @property
    def r2_product_star(self) -> float | None:
        if self.rho_star is None:
            return None
        rho = abs(self.rho_star)
        analysis = self.analysis
        return (
            rho**2
            * analysis.sd_m**2
            / analysis.var_m
            * rho**2
            * analysis.sd_y**2
            / analysis.var_y
        )

    @property
    def acme_slope(self) -> float:
        """Derivative of ACME with respect to rho."""
        return -self.analysis.a * self.analysis.sd_y / self.analysis.sd_m

    def point_at(self, rho: float) -> dict:
        """Evaluate the sensitivity curve at an arbitrary rho."""
        rho = _rho(rho)
        return _evaluate(self.analysis, rho)

    def to_dict(self) -> dict:
        return {
            "version": "1.0.0",
            "mode": self.analysis.mode,
            "n": self.analysis.n,
            "settings": {
                "rho_min": self.rho_min,
                "rho_max": self.rho_max,
                "steps": self.steps,
                **self.settings,
            },
            "rho_star": self.rho_star,
            "rho_star_exact": self.rho_star_exact,
            "r2_product_star": self.r2_product_star,
            "acme_slope": self.acme_slope,
            "points": self.points,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, allow_nan=False)

    def to_csv(self) -> str:
        columns = [
            "rho",
            "acme",
            "ade",
            "total",
            "proportion_mediated",
            "r2_m",
            "r2_y",
            "r2_product",
        ]
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(columns)
        for point in self.points:
            writer.writerow(
                [
                    repr(point["rho"]),
                    repr(point["acme"]),
                    repr(point["ade"]),
                    repr(point["total"]),
                    "" if point["proportion_mediated"] is None else repr(point["proportion_mediated"]),
                    repr(point["r2_m"]),
                    repr(point["r2_y"]),
                    repr(point["r2_product"]),
                ]
            )
        return buffer.getvalue()

    def to_markdown(self) -> str:
        lines = [
            "# Imai Sensitivity Analysis",
            "",
            f"- Residual correlation range: [{self.rho_min:g}, {self.rho_max:g}]",
            f"- ACME slope per unit rho: {format_number(self.acme_slope)}",
            f"- Exact zero-crossing rho*: {format_number(self.rho_star)}",
            f"- R2_M x R2_Y at rho*: {format_number(self.r2_product_star)}",
            "",
            "| rho | ACME | ADE | Total | Prop. mediated | R2_M | R2_Y | R2_M x R2_Y |",
            "|--:|--:|--:|--:|--:|--:|--:|--:|",
        ]
        for point in self.points:
            prop = point["proportion_mediated"]
            lines.append(
                "| {rho} | {acme} | {ade} | {total} | {prop} | {r2m} | {r2y} | {prod} |".format(
                    rho=format_number(point["rho"], 4),
                    acme=format_number(point["acme"]),
                    ade=format_number(point["ade"]),
                    total=format_number(point["total"]),
                    prop="NA" if prop is None else format_number(prop),
                    r2m=format_number(point["r2_m"]),
                    r2y=format_number(point["r2_y"]),
                    prod=format_number(point["r2_product"]),
                )
            )
        if self.rho_star is not None:
            lines += [
                "",
                f"The ACME is zero at rho* = {format_number(self.rho_star)}. "
                "A confounder producing a residual correlation at least this "
                "large (in absolute value) would overturn the estimated "
                "indirect effect.",
            ]
        else:
            lines += [
                "",
                "The ACME does not cross zero within the evaluated range, so "
                "the indirect effect is robust to residual correlations up to "
                f"|rho| = {max(abs(self.rho_min), abs(self.rho_max)):g}.",
            ]
        return "\n".join(lines) + "\n"

    def summary_text(self) -> str:
        lines = [
            f"Imai sensitivity analysis ({self.analysis.mode} mode)",
            f"  rho range      : [{self.rho_min:g}, {self.rho_max:g}] with {self.steps} points",
            f"  ACME at rho=0  : {format_number(self.analysis.acme)}",
            f"  ACME slope     : {format_number(self.acme_slope)} per unit rho",
            f"  rho* (ACME=0)  : {format_number(self.rho_star)}",
            f"  R2_M x R2_Y *  : {format_number(self.r2_product_star)}",
        ]
        return "\n".join(lines) + "\n"


def _evaluate(analysis: MediationResult, rho: float) -> dict:
    shift = rho * analysis.sd_y / analysis.sd_m
    true_b = analysis.b - shift
    true_c = analysis.c_prime + analysis.a * shift
    acme = analysis.a * true_b
    ade = true_c
    total = ade + acme
    prop = acme / total if abs(total) > 1e-12 else None
    r2_m = rho * rho * analysis.sd_m * analysis.sd_m / analysis.var_m
    r2_y = rho * rho * analysis.sd_y * analysis.sd_y / analysis.var_y
    return {
        "rho": rho,
        "acme": acme,
        "ade": ade,
        "total": total,
        "proportion_mediated": prop,
        "r2_m": r2_m,
        "r2_y": r2_y,
        "r2_product": r2_m * r2_y,
    }


def _crossing(analysis: MediationResult, rho_min: float, rho_max: float) -> float | None:
    if analysis.a == 0.0:
        return None
    root = analysis.b * analysis.sd_m / analysis.sd_y
    if not (rho_min - 1e-12 <= root <= rho_max + 1e-12):
        return None
    # Verify the closed form by bisection; the ACME is linear in rho.
    low, high = rho_min, rho_max
    f_low = _evaluate(analysis, low)["acme"]
    f_high = _evaluate(analysis, high)["acme"]
    if f_low == 0.0:
        return low
    if f_high == 0.0:
        return high
    if f_low * f_high > 0.0:
        return None
    for _ in range(200):
        mid = 0.5 * (low + high)
        f_mid = _evaluate(analysis, mid)["acme"]
        if f_mid == 0.0 or abs(high - low) < 1e-14:
            return mid
        if f_low * f_mid <= 0.0:
            high = mid
            f_high = f_mid
        else:
            low = mid
            f_low = f_mid
    return 0.5 * (low + high)


def sensitivity_curve(
    analysis: MediationResult,
    rho_min: float = -0.9,
    rho_max: float = 0.9,
    steps: int = 37,
) -> SensitivityResult:
    """Evaluate the Imai sensitivity curve over ``rho``.

    The exact zero crossing is reported when it lies in the supplied range.
    """
    rho_min = _rho(rho_min)
    rho_max = _rho(rho_max)
    if rho_max <= rho_min:
        raise MediationError("rho_max must be greater than rho_min")
    steps = int(steps)
    if steps < 2:
        raise MediationError("steps must be at least 2")
    grid = linear_space(rho_min, rho_max, steps)
    points = [_evaluate(analysis, rho) for rho in grid]
    crossing = _crossing(analysis, rho_min, rho_max)
    return SensitivityResult(
        analysis=analysis,
        rho_min=rho_min,
        rho_max=rho_max,
        steps=steps,
        points=points,
        rho_star=crossing,
        rho_star_exact=crossing,
        settings={
            "residual_sd_m": analysis.sd_m,
            "residual_sd_y": analysis.sd_y,
            "variance_m": analysis.var_m,
            "variance_y": analysis.var_y,
        },
    )


def rho_from_r2_product(
    analysis: MediationResult, product: float, positive: bool = True
) -> float:
    """Invert the R2_M x R2_Y product back to a residual correlation.

    The product cannot identify the sign of rho, so ``positive`` chooses the
    branch.  Raises :class:`MediationError` when the product is negative or
    larger than its maximum at |rho| = 1.
    """
    product = float(product)
    if not math.isfinite(product) or product < 0.0:
        raise MediationError("R2 product must be finite and non-negative")
    scale = (
        analysis.sd_m**2
        * analysis.sd_y**2
        / (analysis.var_m * analysis.var_y)
    )
    if scale <= 0.0:
        raise MediationError("invalid variance scale")
    rho_fourth = product / scale
    if rho_fourth > 1.0 + 1e-12:
        raise MediationError("R2 product exceeds the maximum attainable value")
    rho = min(max(rho_fourth, 0.0), 1.0) ** 0.25
    return rho if positive else -rho
