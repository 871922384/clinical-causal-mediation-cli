"""Command line interface for clinical causal mediation analysis."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from . import __version__
from .core import (
    MediationError,
    MediationResult,
    analyze_subject_data,
    analyze_summary,
    load_csv,
)
from .plotting import path_svg, sensitivity_svg
from .sensitivity import SensitivityResult, sensitivity_curve
from .validation import run_validation, simulate_dataset, validation_text


def _csv_list(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def _add_data_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("data (choose --data or summary parameters)")
    group.add_argument("--data", type=Path, help="subject-level CSV file")
    group.add_argument("--treatment", default="X", help="exposure column (default X)")
    group.add_argument("--mediator", default="M", help="mediator column (default M)")
    group.add_argument("--outcome", default="Y", help="outcome column (default Y)")
    group.add_argument(
        "--covariates",
        default="",
        help="comma-separated covariate columns adjusted in both models",
    )
    group.add_argument("--a", type=float, help="summary path X -> M")
    group.add_argument("--b", type=float, help="summary path M -> Y")
    group.add_argument("--c-prime", dest="c_prime", type=float, help="summary direct path X -> Y")
    group.add_argument("--se-a", dest="se_a", type=float, help="standard error of a")
    group.add_argument("--se-b", dest="se_b", type=float, help="standard error of b")
    group.add_argument(
        "--se-c-prime",
        dest="se_c_prime",
        type=float,
        help="standard error of c'",
    )
    group.add_argument("--n", type=int, default=100, help="sample size for summary mode")
    group.add_argument(
        "--cov-bc",
        dest="cov_bc",
        type=float,
        default=0.0,
        help="covariance between b and c' (summary mode)",
    )
    group.add_argument(
        "--sd-m", dest="sd_m", type=float, default=1.0, help="residual SD of the mediator model"
    )
    group.add_argument(
        "--sd-y", dest="sd_y", type=float, default=1.0, help="residual SD of the outcome model"
    )
    group.add_argument("--var-m", dest="var_m", type=float, help="total variance of M")
    group.add_argument("--var-y", dest="var_y", type=float, help="total variance of Y")


def _add_inference_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("inference")
    group.add_argument("--alpha", type=float, default=0.05, help="significance level")
    group.add_argument("--seed", type=int, default=0, help="seed for stochastic CIs")
    group.add_argument(
        "--bootstrap",
        type=int,
        default=0,
        help="nonparametric bootstrap replicates (subject mode; 0 disables)",
    )
    group.add_argument(
        "--monte-carlo",
        dest="monte_carlo",
        type=int,
        default=0,
        help="parametric Monte Carlo draws (0 disables)",
    )


def _add_output_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("output (omit all to print a text report)")
    group.add_argument("--json", nargs="?", const="-", metavar="PATH", help="write JSON ('-' for stdout)")
    group.add_argument("--csv", nargs="?", const="-", metavar="PATH", help="write CSV ('-' for stdout)")
    group.add_argument("--md", nargs="?", const="-", metavar="PATH", help="write Markdown ('-' for stdout)")
    group.add_argument("--svg", nargs="?", const="-", metavar="PATH", help="write SVG plot ('-' for stdout)")


def _add_sensitivity_range_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("sensitivity range")
    group.add_argument("--rho-min", dest="rho_min", type=float, default=-0.9)
    group.add_argument("--rho-max", dest="rho_max", type=float, default=0.9)
    group.add_argument("--steps", type=int, default=37)


def _build_result(args: argparse.Namespace) -> MediationResult:
    summary_flags = [args.a, args.b, args.c_prime]
    if args.data is not None:
        if any(value is not None for value in summary_flags):
            raise MediationError("use either --data or summary parameters, not both")
        if args.bootstrap and args.bootstrap < 0:
            raise MediationError("bootstrap must be non-negative")
        return analyze_subject_data(
            load_csv(
                args.data,
                args.treatment,
                args.mediator,
                args.outcome,
                _csv_list(args.covariates),
            ),
            alpha=args.alpha,
            bootstrap=args.bootstrap,
            monte_carlo=args.monte_carlo,
            seed=args.seed,
        )
    required = {
        "--a": args.a,
        "--b": args.b,
        "--c-prime": args.c_prime,
        "--se-a": args.se_a,
        "--se-b": args.se_b,
        "--se-c-prime": args.se_c_prime,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise MediationError(
            "summary mode requires " + ", ".join(missing) + " (or provide --data)"
        )
    if args.bootstrap:
        raise MediationError("bootstrap CIs require subject-level --data")
    return analyze_summary(
        a=args.a,
        b=args.b,
        c_prime=args.c_prime,
        se_a=args.se_a,
        se_b=args.se_b,
        se_c_prime=args.se_c_prime,
        n=args.n,
        cov_bc=args.cov_bc,
        sd_m=args.sd_m,
        sd_y=args.sd_y,
        var_m=args.var_m,
        var_y=args.var_y,
        alpha=args.alpha,
        monte_carlo=args.monte_carlo,
        seed=args.seed,
    )


def _build_curve(args: argparse.Namespace, result: MediationResult) -> SensitivityResult:
    return sensitivity_curve(
        result, rho_min=args.rho_min, rho_max=args.rho_max, steps=args.steps
    )


def _write(text: str, destination: str) -> None:
    if destination == "-":
        sys.stdout.write(text)
        if not text.endswith("\n"):
            sys.stdout.write("\n")
        return
    path = Path(destination)
    if path.parent and str(path.parent) not in {"", "."}:
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _emit(
    args: argparse.Namespace,
    *,
    result: MediationResult | None = None,
    curve: SensitivityResult | None = None,
    text: str,
    svg_content: str,
) -> int:
    wrote = False
    if args.json is not None:
        payload = curve.to_dict() if curve is not None else result.to_dict()
        _write(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", args.json)
        wrote = True
    if args.csv is not None:
        payload = curve.to_csv() if curve is not None else result.to_csv()
        _write(payload, args.csv)
        wrote = True
    if args.md is not None:
        payload = curve.to_markdown() if curve is not None else result.to_markdown()
        _write(payload, args.md)
        wrote = True
    if args.svg is not None:
        _write(svg_content, args.svg)
        wrote = True
    if not wrote:
        sys.stdout.write(text)
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    result = _build_result(args)
    return _emit(
        args,
        result=result,
        text=result.summary_text(),
        svg_content=path_svg(result),
    )


def _cmd_sensitivity(args: argparse.Namespace) -> int:
    result = _build_result(args)
    curve = _build_curve(args, result)
    return _emit(
        args,
        curve=curve,
        text=curve.summary_text(),
        svg_content=sensitivity_svg(curve),
    )


def _cmd_plot(args: argparse.Namespace) -> int:
    result = _build_result(args)
    curve = _build_curve(args, result)
    targets: list[tuple[str, str]] = []
    if args.path_svg:
        targets.append((args.path_svg, path_svg(result)))
    if args.sensitivity_svg:
        targets.append((args.sensitivity_svg, sensitivity_svg(curve)))
    if args.out_dir:
        output_dir = Path(args.out_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        targets.append((str(output_dir / "path.svg"), path_svg(result)))
        targets.append((str(output_dir / "sensitivity.svg"), sensitivity_svg(curve)))
    if not targets:
        raise MediationError(
            "plot requires --path-svg, --sensitivity-svg, or --out-dir"
        )
    for destination, content in targets:
        _write(content, destination)
        print(f"wrote {destination}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    report = run_validation(seed=args.seed, n=args.n)
    text = validation_text(report)
    if args.json is not None:
        _write(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", args.json)
    if args.md is not None:
        lines = [
            "# Validation report",
            "",
            f"Status: **{report['status'].upper()}** (seed={report['seed']}, n={report['n']})",
            "",
            "| Check | Passed | Value | Expected | Tolerance |",
            "|:--|:--|--:|--:|--:|",
        ]
        for check in report["checks"]:
            value = "NA" if check["value"] is None else f"{check['value']:.8g}"
            expected = "NA" if check["expected"] is None else f"{check['expected']:.8g}"
            tolerance = "NA" if check["tolerance"] is None else f"{check['tolerance']:.3g}"
            lines.append(
                f"| {check['name']} | {'yes' if check['passed'] else 'no'} | "
                f"{value} | {expected} | {tolerance} |"
            )
        _write("\n".join(lines) + "\n", args.md)
    if args.json is None and args.md is None:
        sys.stdout.write(text)
    return 0 if report["status"] == "pass" else 1


def _cmd_demo(args: argparse.Namespace) -> int:
    data = simulate_dataset(n=args.n, seed=args.seed)
    result = analyze_subject_data(
        data,
        alpha=args.alpha,
        bootstrap=args.bootstrap,
        monte_carlo=args.monte_carlo,
        seed=args.seed,
    )
    curve = _build_curve(args, result)
    outputs: list[Path] = []
    if args.out_dir:
        output_dir = Path(args.out_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        files = {
            "demo_data.csv": None,
            "demo_analysis.json": result.to_json() + "\n",
            "demo_analysis.md": result.to_markdown(),
            "demo_analysis.csv": result.to_csv(),
            "demo_sensitivity.json": curve.to_json() + "\n",
            "demo_sensitivity.md": curve.to_markdown(),
            "demo_sensitivity.csv": curve.to_csv(),
            "demo_path.svg": path_svg(result),
            "demo_sensitivity.svg": sensitivity_svg(curve),
        }
        for name, content in files.items():
            target = output_dir / name
            if name == "demo_data.csv":
                data.to_csv(target)
            else:
                target.write_text(content, encoding="utf-8")
            outputs.append(target)
    if args.json is not None:
        _write(result.to_json() + "\n", args.json)
    if args.csv is not None:
        _write(result.to_csv(), args.csv)
    if args.md is not None:
        _write(
            result.to_markdown() + "\n" + curve.to_markdown(), args.md
        )
    if args.svg is not None:
        if args.svg == "-":
            _write(sensitivity_svg(curve), "-")
        else:
            target = Path(args.svg)
            _write(path_svg(result), str(target.with_name(target.stem + "_path.svg")))
            _write(sensitivity_svg(curve), str(target))
            outputs.append(target)
    if outputs:
        print(f"demo wrote {len(outputs)} files:")
        for path in outputs:
            print(f"  {path}")
    elif args.json is None and args.csv is None and args.md is None and args.svg is None:
        sys.stdout.write(result.summary_text())
        sys.stdout.write("\n")
        sys.stdout.write(curve.summary_text())
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clinical-mediation",
        description=(
            "Causal mediation analysis (ACME, ADE, total effect, proportion "
            "mediated) with Sobel, delta, Monte Carlo, bootstrap inference and "
            "Imai sensitivity analysis."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze = subparsers.add_parser("analyze", help="fit a mediation model and report effects")
    _add_data_args(analyze)
    _add_inference_args(analyze)
    _add_output_args(analyze)
    analyze.set_defaults(handler=_cmd_analyze)

    sensitivity = subparsers.add_parser(
        "sensitivity", help="run Imai residual-correlation sensitivity analysis"
    )
    _add_data_args(sensitivity)
    _add_inference_args(sensitivity)
    _add_sensitivity_range_args(sensitivity)
    _add_output_args(sensitivity)
    sensitivity.set_defaults(handler=_cmd_sensitivity)

    plot = subparsers.add_parser("plot", help="write path and sensitivity SVG figures")
    _add_data_args(plot)
    _add_inference_args(plot)
    _add_sensitivity_range_args(plot)
    plot.add_argument("--path-svg", dest="path_svg", help="destination for the path diagram")
    plot.add_argument(
        "--sensitivity-svg", dest="sensitivity_svg", help="destination for the sensitivity curve"
    )
    plot.add_argument("--out-dir", dest="out_dir", help="write path.svg and sensitivity.svg here")
    plot.set_defaults(handler=_cmd_plot)

    validate = subparsers.add_parser(
        "validate", help="run deterministic synthetic-data validation checks"
    )
    validate.add_argument("--seed", type=int, default=2024)
    validate.add_argument("--n", type=int, default=400)
    validate.add_argument("--json", nargs="?", const="-", metavar="PATH")
    validate.add_argument("--md", nargs="?", const="-", metavar="PATH")
    validate.set_defaults(handler=_cmd_validate)

    demo = subparsers.add_parser(
        "demo", help="simulate a dataset and produce a complete example report"
    )
    demo.add_argument("--seed", type=int, default=7)
    demo.add_argument("--n", type=int, default=300)
    demo.add_argument("--alpha", type=float, default=0.05)
    demo.add_argument("--bootstrap", type=int, default=500)
    demo.add_argument("--monte-carlo", dest="monte_carlo", type=int, default=2000)
    demo.add_argument("--out-dir", dest="out_dir", help="write all demo artifacts here")
    _add_sensitivity_range_args(demo)
    _add_output_args(demo)
    demo.set_defaults(handler=_cmd_demo)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (MediationError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
