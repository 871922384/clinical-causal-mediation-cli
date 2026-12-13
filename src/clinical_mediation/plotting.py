"""Dependency-free SVG plotting for mediation path diagrams and sensitivity."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

from .core import MediationResult
from .mathutils import format_number
from .sensitivity import SensitivityResult


def _escape(text: object) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


def _finite(value: float, fallback: float = 0.0) -> float:
    return float(value) if math.isfinite(float(value)) else fallback


def _svg_document(width: int, height: int, body: Sequence[str], title: str) -> str:
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}" '
            'font-family="Helvetica, Arial, sans-serif">'
        ),
        f"  <title>{_escape(title)}</title>",
        f'  <rect width="{width}" height="{height}" fill="#ffffff"/>',
        *body,
        "</svg>",
    ]
    return "\n".join(lines) + "\n"


def path_svg(result: MediationResult, width: int = 760, height: int = 400) -> str:
    """Render the fitted mediation path diagram as a standalone SVG."""
    body: list[str] = [
        (
            f'  <text x="{width / 2:.0f}" y="32" text-anchor="middle" '
            'font-size="20" font-weight="bold" fill="#1f2937">'
            "Causal mediation path diagram</text>"
        ),
        f'  <text x="{width / 2:.0f}" y="56" text-anchor="middle" font-size="13" fill="#4b5563">'
        f"ACME = {_escape(format_number(result.acme))}; "
        f"ADE = {_escape(format_number(result.ade))}; "
        f"Total = {_escape(format_number(result.total))}</text>",
        "  <defs>",
        '    <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '      <path d="M 0 0 L 10 5 L 0 10 z" fill="#374151"/>',
        "    </marker>",
        "  </defs>",
    ]
    nodes = {
        "X": (110.0, 250.0, "X (exposure)"),
        "M": (380.0, 105.0, "M (mediator)"),
        "Y": (650.0, 250.0, "Y (outcome)"),
        "Z": (380.0, 345.0, "Z (covariates, optional)"),
    }
    box_w, box_h = 130.0, 52.0
    for key, (x, y, label) in nodes.items():
        dash = ' stroke-dasharray="6 4"' if key == "Z" else ""
        body.append(
            f'  <rect x="{x - box_w / 2:.0f}" y="{y - box_h / 2:.0f}" '
            f'width="{box_w:.0f}" height="{box_h:.0f}" rx="9" ry="9" '
            f'fill="#f3f4f6" stroke="#6b7280" stroke-width="1.5"{dash}/>'
        )
        body.append(
            f'  <text x="{x:.0f}" y="{y + 5:.0f}" text-anchor="middle" '
            f'font-size="15" fill="#111827">{_escape(label)}</text>'
        )

    def arrow(x1: float, y1: float, x2: float, y2: float, dashed: bool = False) -> str:
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        return (
            f'  <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="#374151" stroke-width="2" marker-end="url(#arrow)"{dash}/>'
        )

    def label(x: float, y: float, text: str, anchor: str = "middle") -> str:
        return (
            f'  <text x="{x:.0f}" y="{y:.0f}" text-anchor="{anchor}" font-size="16" '
            f'font-style="italic" fill="#b91c1c">{_escape(text)}</text>'
        )

    # X -> M (a), M -> Y (b), X -> Y (c'), Z -> M and Z -> Y dashed.
    body.append(arrow(170.0, 225.0, 305.0, 130.0))
    body.append(label(230.0, 160.0, f"a = {format_number(result.a)}"))
    body.append(arrow(455.0, 130.0, 590.0, 225.0))
    body.append(label(535.0, 160.0, f"b = {format_number(result.b)}"))
    body.append(arrow(175.0, 265.0, 585.0, 265.0))
    body.append(label(380.0, 292.0, f"c' = {format_number(result.c_prime)}"))
    body.append(arrow(345.0, 330.0, 350.0, 140.0, dashed=True))
    body.append(arrow(415.0, 330.0, 440.0, 285.0, dashed=True))
    body.append(
        f'  <text x="{width / 2:.0f}" y="{height - 18:.0f}" text-anchor="middle" '
        'font-size="12" fill="#6b7280">'
        "Dashed paths are optional covariate adjustments; coefficients are "
        "reported on the outcome scale.</text>"
    )
    return _svg_document(width, height, body, "Causal mediation path diagram")


def sensitivity_svg(
    curve: SensitivityResult, width: int = 760, height: int = 480
) -> str:
    """Plot ACME against the residual correlation rho."""
    points = curve.points
    if not points:
        raise ValueError("sensitivity curve has no points")
    left, right, top, bottom = 82.0, 32.0, 64.0, 74.0
    plot_w = width - left - right
    plot_h = height - top - bottom
    rho_values = [p["rho"] for p in points]
    acme_values = [p["acme"] for p in points]
    x_min, x_max = min(rho_values), max(rho_values)
    if x_max <= x_min:
        x_max = x_min + 1.0
    y_min = min(min(acme_values), 0.0)
    y_max = max(max(acme_values), 0.0)
    if y_max <= y_min:
        y_max = y_min + 1.0
    pad = 0.08 * (y_max - y_min)
    y_min -= pad
    y_max += pad

    def sx(rho: float) -> float:
        return left + (rho - x_min) / (x_max - x_min) * plot_w

    def sy(acme: float) -> float:
        return top + (y_max - acme) / (y_max - y_min) * plot_h

    body: list[str] = [
        (
            f'  <text x="{width / 2:.0f}" y="30" text-anchor="middle" font-size="19" '
            'font-weight="bold" fill="#1f2937">'
            "Imai sensitivity: ACME vs residual correlation</text>"
        ),
    ]
    # Horizontal grid and y ticks.
    for i in range(6):
        value = y_min + (y_max - y_min) * i / 5.0
        y = sy(value)
        body.append(
            f'  <line x1="{left:.1f}" y1="{y:.1f}" x2="{left + plot_w:.1f}" y2="{y:.1f}" '
            'stroke="#e5e7eb" stroke-width="1"/>'
        )
        body.append(
            f'  <text x="{left - 10:.1f}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#4b5563">{_escape(format_number(value, 4))}</text>'
        )
    # Vertical grid and x ticks.
    for i in range(7):
        value = x_min + (x_max - x_min) * i / 6.0
        x = sx(value)
        body.append(
            f'  <line x1="{x:.1f}" y1="{top:.1f}" x2="{x:.1f}" y2="{top + plot_h:.1f}" '
            'stroke="#f3f4f6" stroke-width="1"/>'
        )
        body.append(
            f'  <text x="{x:.1f}" y="{top + plot_h + 20:.1f}" text-anchor="middle" '
            f'font-size="11" fill="#4b5563">{_escape(format_number(value, 4))}</text>'
        )
    # Axes.
    body += [
        f'  <line x1="{left:.1f}" y1="{top:.1f}" x2="{left:.1f}" y2="{top + plot_h:.1f}" stroke="#111827" stroke-width="1.5"/>',
        f'  <line x1="{left:.1f}" y1="{top + plot_h:.1f}" x2="{left + plot_w:.1f}" y2="{top + plot_h:.1f}" stroke="#111827" stroke-width="1.5"/>',
    ]
    # Zero ACME reference.
    zero_y = sy(0.0)
    body.append(
        f'  <line x1="{left:.1f}" y1="{zero_y:.1f}" x2="{left + plot_w:.1f}" y2="{zero_y:.1f}" '
        'stroke="#9ca3af" stroke-width="1" stroke-dasharray="5 4"/>'
    )
    body.append(
        f'  <text x="{left + 6:.1f}" y="{zero_y - 6:.1f}" font-size="11" fill="#6b7280">ACME = 0</text>'
    )
    # Curve.
    polyline = " ".join(f"{sx(p['rho']):.2f},{sy(p['acme']):.2f}" for p in points)
    body.append(
        f'  <polyline points="{polyline}" fill="none" stroke="#1d4ed8" '
        'stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>'
    )
    # Crossing marker.
    if curve.rho_star is not None and x_min <= curve.rho_star <= x_max:
        x_star = sx(curve.rho_star)
        body.append(
            f'  <line x1="{x_star:.1f}" y1="{top:.1f}" x2="{x_star:.1f}" y2="{top + plot_h:.1f}" '
            'stroke="#b91c1c" stroke-width="1.2" stroke-dasharray="4 3"/>'
        )
        body.append(
            f'  <circle cx="{x_star:.1f}" cy="{zero_y:.1f}" r="5" fill="#b91c1c"/>'
        )
        body.append(
            f'  <text x="{x_star + 8:.1f}" y="{zero_y - 10:.1f}" font-size="12" '
            f'fill="#b91c1c">rho* = {_escape(format_number(curve.rho_star))}</text>'
        )
    body += [
        (
            f'  <text x="{left + plot_w / 2:.0f}" y="{height - 26:.0f}" text-anchor="middle" '
            'font-size="13" fill="#374151">Residual correlation rho</text>'
        ),
        (
            f'  <text x="22" y="{top + plot_h / 2:.0f}" text-anchor="middle" font-size="13" '
            f'fill="#374151" transform="rotate(-90 22 {top + plot_h / 2:.0f})">'
            "Average causal mediation effect (ACME)</text>"
        ),
        (
            f'  <text x="{width - 20:.0f}" y="{height - 10:.0f}" text-anchor="end" '
            'font-size="10" fill="#9ca3af">clinical-mediation v1.0.0</text>'
        ),
    ]
    return _svg_document(width, height, body, "Imai sensitivity analysis")


def write_svg(content: str, path: str | Path) -> Path:
    """Write SVG content to ``path`` and return the path."""
    target = Path(path)
    target.write_text(content, encoding="utf-8")
    return target
