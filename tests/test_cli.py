"""End-to-end CLI tests."""

from __future__ import annotations

import csv
import io
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from clinical_mediation.cli import main

SUMMARY = [
    "--a", "0.5",
    "--b", "0.4",
    "--c-prime", "0.1",
    "--se-a", "0.05",
    "--se-b", "0.06",
    "--se-c-prime", "0.04",
    "--n", "120",
]


def test_analyze_summary_text(capsys):
    assert main(["analyze", *SUMMARY]) == 0
    out = capsys.readouterr().out
    assert "Causal mediation analysis" in out
    assert "ACME" in out
    assert "Sobel" in out


def test_analyze_json(tmp_path, capsys):
    target = tmp_path / "out.json"
    assert main(["analyze", *SUMMARY, "--json", str(target)]) == 0
    payload = json.loads(target.read_text())
    assert payload["effects"]["acme"] == pytest.approx(0.2)
    assert payload["mode"] == "summary"
    assert capsys.readouterr().out == ""


def test_analyze_csv(tmp_path):
    target = tmp_path / "out.csv"
    assert main(["analyze", *SUMMARY, "--csv", str(target)]) == 0
    rows = list(csv.DictReader(io.StringIO(target.read_text())))
    assert {row["quantity"] for row in rows} >= {"acme", "ade", "total"}


def test_analyze_markdown(tmp_path):
    target = tmp_path / "out.md"
    assert main(["analyze", *SUMMARY, "--md", str(target)]) == 0
    text = target.read_text()
    assert "# Causal Mediation Analysis" in text
    assert "Sobel" in text


def test_analyze_svg(tmp_path):
    target = tmp_path / "path.svg"
    assert main(["analyze", *SUMMARY, "--svg", str(target)]) == 0
    assert ET.parse(target).getroot().tag.endswith("svg")


def test_analyze_all_outputs(tmp_path):
    targets = {
        "json": tmp_path / "out.json",
        "csv": tmp_path / "out.csv",
        "md": tmp_path / "out.md",
        "svg": tmp_path / "out.svg",
    }
    code = main(
        [
            "analyze",
            *SUMMARY,
            "--json", str(targets["json"]),
            "--csv", str(targets["csv"]),
            "--md", str(targets["md"]),
            "--svg", str(targets["svg"]),
        ]
    )
    assert code == 0
    for target in targets.values():
        assert target.is_file() and target.stat().st_size > 0


def test_analyze_json_stdout(capsys):
    assert main(["analyze", *SUMMARY, "--json", "-"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["n"] == 120


def test_analyze_creates_parent_directories(tmp_path):
    target = tmp_path / "nested" / "deep" / "out.json"
    assert main(["analyze", *SUMMARY, "--json", str(target)]) == 0
    assert target.is_file()


def test_analyze_subject_data(data_csv, capsys):
    assert main(
        ["analyze", "--data", str(data_csv), "--covariates", "Z1", "--monte-carlo", "50"]
    ) == 0
    out = capsys.readouterr().out
    assert "subject mode" in out
    assert "MC 95% CI" in out


def test_analyze_bootstrap(data_csv, tmp_path):
    target = tmp_path / "out.json"
    code = main(
        [
            "analyze",
            "--data", str(data_csv),
            "--covariates", "Z1",
            "--bootstrap", "30",
            "--json", str(target),
        ]
    )
    assert code == 0
    payload = json.loads(target.read_text())
    assert payload["inference"]["ci"]["bootstrap"] is not None


def test_summary_missing_parameters(capsys):
    assert main(["analyze", "--a", "0.5", "--b", "0.4"]) == 2
    err = capsys.readouterr().err
    assert "summary mode requires" in err


@pytest.mark.parametrize(
    "args",
    [
        ["analyze", *SUMMARY, "--bootstrap", "20"],
        ["analyze", *SUMMARY, "--data", "x.csv"],
        ["sensitivity", *SUMMARY, "--rho-min", "0.9", "--rho-max", "-0.9"],
        ["sensitivity", *SUMMARY, "--steps", "1"],
        ["analyze", *SUMMARY, "--alpha", "1.5"],
    ],
)
def test_cli_errors_return_two(args, capsys):
    assert main(args) == 2
    assert "error:" in capsys.readouterr().err


def test_cli_missing_data_file(tmp_path, capsys):
    assert main(["analyze", "--data", str(tmp_path / "missing.csv")]) == 2
    assert "not found" in capsys.readouterr().err


def test_cli_missing_covariate(data_csv, capsys):
    assert main(["analyze", "--data", str(data_csv), "--covariates", "NOPE"]) == 2
    assert "missing required column" in capsys.readouterr().err


def test_cli_no_command():
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2


def test_cli_unknown_command():
    with pytest.raises(SystemExit) as exc:
        main(["frobnicate"])
    assert exc.value.code == 2


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "1.0.0" in capsys.readouterr().out


def test_sensitivity_text(capsys):
    assert main(["sensitivity", *SUMMARY, "--steps", "7"]) == 0
    out = capsys.readouterr().out
    assert "Imai sensitivity analysis" in out
    assert "rho*" in out


def test_sensitivity_json(tmp_path):
    target = tmp_path / "sens.json"
    assert main(["sensitivity", *SUMMARY, "--steps", "9", "--json", str(target)]) == 0
    payload = json.loads(target.read_text())
    assert len(payload["points"]) == 9
    assert payload["rho_star"] == pytest.approx(0.4)


def test_sensitivity_csv(tmp_path):
    target = tmp_path / "sens.csv"
    assert main(["sensitivity", *SUMMARY, "--steps", "9", "--csv", str(target)]) == 0
    rows = list(csv.DictReader(io.StringIO(target.read_text())))
    assert len(rows) == 9
    assert "r2_product" in rows[0]


def test_sensitivity_markdown(tmp_path):
    target = tmp_path / "sens.md"
    assert main(["sensitivity", *SUMMARY, "--steps", "9", "--md", str(target)]) == 0
    assert "# Imai Sensitivity Analysis" in target.read_text()


def test_sensitivity_svg(tmp_path):
    target = tmp_path / "sens.svg"
    assert main(["sensitivity", *SUMMARY, "--steps", "9", "--svg", str(target)]) == 0
    root = ET.parse(target).getroot()
    assert root.tag.endswith("svg")


def test_sensitivity_subject_mode(data_csv, capsys):
    assert main(["sensitivity", "--data", str(data_csv), "--covariates", "Z1"]) == 0
    assert "Imai sensitivity" in capsys.readouterr().out


def test_plot_both(tmp_path):
    path_target = tmp_path / "path.svg"
    sens_target = tmp_path / "sens.svg"
    code = main(
        [
            "plot",
            *SUMMARY,
            "--path-svg", str(path_target),
            "--sensitivity-svg", str(sens_target),
        ]
    )
    assert code == 0
    assert path_target.is_file()
    assert sens_target.is_file()
    ET.parse(path_target)
    ET.parse(sens_target)


def test_plot_out_dir(tmp_path, capsys):
    output = tmp_path / "figures"
    assert main(["plot", *SUMMARY, "--out-dir", str(output)]) == 0
    assert (output / "path.svg").is_file()
    assert (output / "sensitivity.svg").is_file()
    assert "wrote" in capsys.readouterr().out


def test_plot_requires_target(capsys):
    assert main(["plot", *SUMMARY]) == 2
    assert "requires" in capsys.readouterr().err


def test_validate_text(capsys):
    assert main(["validate", "--n", "300", "--seed", "5"]) == 0
    out = capsys.readouterr().out
    assert "Validation status: PASS" in out
    assert "recover_a" in out


def test_validate_json(tmp_path):
    target = tmp_path / "validation.json"
    assert main(["validate", "--json", str(target)]) == 0
    payload = json.loads(target.read_text())
    assert payload["status"] == "pass"
    assert payload["checks"]
    assert not payload["failures"]


def test_validate_markdown(tmp_path):
    target = tmp_path / "validation.md"
    assert main(["validate", "--md", str(target)]) == 0
    text = target.read_text()
    assert "# Validation report" in text
    assert "Status: **PASS**" in text


def test_demo_out_dir(tmp_path, capsys):
    output = tmp_path / "demo"
    code = main(
        [
            "demo",
            "--out-dir", str(output),
            "--n", "80",
            "--bootstrap", "20",
            "--monte-carlo", "40",
        ]
    )
    assert code == 0
    expected = {
        "demo_data.csv",
        "demo_analysis.json",
        "demo_analysis.md",
        "demo_analysis.csv",
        "demo_sensitivity.json",
        "demo_sensitivity.md",
        "demo_sensitivity.csv",
        "demo_path.svg",
        "demo_sensitivity.svg",
    }
    assert {path.name for path in output.iterdir()} == expected
    assert "demo wrote 9 files" in capsys.readouterr().out
    payload = json.loads((output / "demo_analysis.json").read_text())
    assert payload["mode"] == "subject"


def test_demo_text(capsys):
    assert main(["demo", "--n", "60", "--bootstrap", "20", "--monte-carlo", "30"]) == 0
    out = capsys.readouterr().out
    assert "Causal mediation analysis" in out
    assert "Imai sensitivity analysis" in out


def test_demo_outputs(tmp_path):
    json_target = tmp_path / "d.json"
    md_target = tmp_path / "d.md"
    svg_target = tmp_path / "d.svg"
    code = main(
        [
            "demo",
            "--n", "60",
            "--bootstrap", "20",
            "--monte-carlo", "30",
            "--json", str(json_target),
            "--md", str(md_target),
            "--svg", str(svg_target),
        ]
    )
    assert code == 0
    assert json_target.is_file()
    assert "Causal Mediation Analysis" in md_target.read_text()
    assert (tmp_path / "d_path.svg").is_file()
    assert svg_target.is_file()


def test_analyze_negative_bootstrap(capsys):
    assert main(["analyze", "--data", "x.csv", "--bootstrap", "-1"]) == 2
    assert "error:" in capsys.readouterr().err
