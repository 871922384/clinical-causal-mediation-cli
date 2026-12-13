"""Run a complete mediation and sensitivity analysis on the example CSV."""

from pathlib import Path

from clinical_mediation import analyze_csv, path_svg, sensitivity_curve, sensitivity_svg

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

result = analyze_csv(
    HERE / "subject_level.csv",
    covariates=["age", "severity"],
    bootstrap=1000,
    monte_carlo=2000,
    seed=42,
)
curve = sensitivity_curve(result, rho_min=-0.9, rho_max=0.9, steps=37)

print(result.summary_text())
print(curve.summary_text())

(OUT / "analysis.json").write_text(result.to_json() + "\n", encoding="utf-8")
(OUT / "analysis.md").write_text(result.to_markdown(), encoding="utf-8")
(OUT / "sensitivity.csv").write_text(curve.to_csv(), encoding="utf-8")
(OUT / "path.svg").write_text(path_svg(result), encoding="utf-8")
(OUT / "sensitivity.svg").write_text(sensitivity_svg(curve), encoding="utf-8")
print(f"wrote artifacts to {OUT}")
