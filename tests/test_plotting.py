"""Tests for dependency-free SVG rendering."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from clinical_mediation import analyze_summary, path_svg, sensitivity_curve, sensitivity_svg, write_svg
from clinical_mediation.plotting import _escape


def test_path_svg_is_valid_xml(summary_result):
    text = path_svg(summary_result)
    root = ET.fromstring(text)
    assert root.tag.endswith("svg")
    assert root.attrib["width"] == "760"
    assert root.attrib["height"] == "400"


def test_path_svg_contains_effects(summary_result):
    text = path_svg(summary_result)
    assert "Causal mediation path diagram" in text
    assert "ACME" in text
    assert "ADE" in text
    assert "a = 0.5" in text
    assert "b = 0.4" in text


def test_path_svg_contains_markers(summary_result):
    text = path_svg(summary_result)
    assert "marker-end" in text
    assert text.count("<rect") >= 4


@pytest.mark.parametrize(
    "a,b,c",
    [(0.5, 0.4, 0.1), (-0.5, 0.4, -0.1), (1e-9, 2.0, 0.0), (0.0, 0.0, 0.0)],
)
def test_path_svg_finite(a, b, c):
    result = analyze_summary(a, b, c, 0.05, 0.06, 0.04)
    text = path_svg(result)
    assert "nan" not in text.lower()
    assert "inf" not in text.lower()
    ET.fromstring(text)


def test_path_svg_custom_size(summary_result):
    root = ET.fromstring(path_svg(summary_result, width=900, height=500))
    assert root.attrib["width"] == "900"
    assert root.attrib["height"] == "500"


@pytest.mark.parametrize("width,height", [(600, 360), (1024, 640), (400, 300)])
def test_sensitivity_svg_custom_size(summary_result, width, height):
    curve = sensitivity_curve(summary_result)
    root = ET.fromstring(sensitivity_svg(curve, width=width, height=height))
    assert root.attrib["width"] == str(width)
    assert root.attrib["height"] == str(height)


def test_sensitivity_svg_structure(summary_result):
    curve = sensitivity_curve(summary_result)
    text = sensitivity_svg(curve)
    assert "<polyline" in text
    assert "Residual correlation rho" in text
    assert "ACME" in text
    ET.fromstring(text)


def test_sensitivity_svg_crossing_marker(summary_result):
    curve = sensitivity_curve(summary_result)
    assert curve.rho_star is not None
    text = sensitivity_svg(curve)
    assert "<circle" in text
    assert "rho* = 0.4" in text


def test_sensitivity_svg_without_crossing():
    result = analyze_summary(0.5, 2.0, 0.1, 0.05, 0.06, 0.04)
    curve = sensitivity_curve(result)
    assert curve.rho_star is None
    text = sensitivity_svg(curve)
    assert "<circle" not in text
    assert "rho*" not in text


@pytest.mark.parametrize("steps", [2, 3, 37, 101])
def test_sensitivity_svg_steps(summary_result, steps):
    curve = sensitivity_curve(summary_result, steps=steps)
    text = sensitivity_svg(curve)
    polyline = next(line for line in text.splitlines() if "<polyline" in line)
    points = polyline.split('points="')[1].split('"')[0].strip()
    assert len(points.split()) == steps


def test_sensitivity_svg_no_nan(summary_result):
    text = sensitivity_svg(sensitivity_curve(summary_result))
    assert "nan" not in text.lower()
    assert "inf" not in text.lower()


@pytest.mark.parametrize(
    "text,expected",
    [
        ("<x>", "&lt;x&gt;"),
        ("a&b", "a&amp;b"),
        ('say "hi"', "say &quot;hi&quot;"),
        ("it's", "it&apos;s"),
        ("plain", "plain"),
    ],
)
def test_escape(text, expected):
    assert _escape(text) == expected


def test_write_svg(tmp_path, summary_result):
    target = tmp_path / "figure.svg"
    returned = write_svg(path_svg(summary_result), target)
    assert returned == target
    assert target.read_text(encoding="utf-8").startswith("<?xml")
    ET.parse(target)


def test_sensitivity_empty_curve_error(summary_result):
    curve = sensitivity_curve(summary_result)
    curve.points = []
    with pytest.raises(ValueError, match="no points"):
        sensitivity_svg(curve)
