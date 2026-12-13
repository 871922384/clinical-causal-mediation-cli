# clinical-causal-mediation-cli

[![CI](https://github.com/871922384/clinical-causal-mediation-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/871922384/clinical-causal-mediation-cli/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/871922384/clinical-causal-mediation-cli?display_name=tag)](https://github.com/871922384/clinical-causal-mediation-cli/releases)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![R 4.6.1 verified](https://img.shields.io/badge/R-4.6.1%20verified-276DC3.svg)](https://www.r-project.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Causal mediation analysis and Imai sensitivity analysis for clinical studies.
Pure Python standard library: no NumPy, SciPy, pandas, or plotting packages.

The tool estimates natural indirect and direct effects for a continuous
mediator and continuous outcome, reports Sobel, delta-method, seeded Monte
Carlo and nonparametric bootstrap inference, and quantifies robustness to
unmeasured mediator-outcome confounding with the Imai residual-correlation
sensitivity analysis. Every statistical quantity is cross-verified against an
independent base-R 4.6.1 implementation.

## Highlights

- **Two input modes** — summary path coefficients (`a`, `b`, `c'`) or
  subject-level CSV with optional covariates.
- **Exact linear effects** — ACME `a*b`, ADE `c'`, total effect `c' + a*b` and
  proportion mediated `ab / (c' + ab)`.
- **Four inference routes** — Sobel z/p, delta-method 95% CI, deterministic
  seeded Monte Carlo CI, and nonparametric bootstrap CI.
- **Imai sensitivity analysis** — ACME/ADE curves over residual correlation
  `rho in [-0.9, 0.9]`, exact zero crossing `rho*`, and the `R²_M × R²_Y`
  product formulation.
- **Zero-dependency SVG** — path diagrams and sensitivity curves, safe to embed
  in reports and offline environments.
- **Five CLI commands** — `analyze`, `sensitivity`, `plot`, `validate`, `demo`
  with `--json`, `--csv`, `--md`, and `--svg` output.
- **489 pytest tests** and base-R 4.6.1 parity at `<= 1e-6` (observed maximum
  absolute difference `1.1e-14`).

## Installation

From a checkout:

```bash
python -m pip install .
clinical-mediation --version
```

For development and tests:

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

Requires Python 3.10 or newer. R is only needed for the optional parity suite.

## Quick start

### Subject-level CSV

```bash
clinical-mediation analyze \
  --data examples/subject_level.csv \
  --covariates age,severity \
  --bootstrap 2000 \
  --monte-carlo 2000 \
  --seed 42 \
  --md report.md \
  --svg path.svg
```

The CSV uses `X`, `M`, `Y` as the default exposure, mediator and outcome
columns. All other requested covariates are adjusted in both regressions.
Rows with missing required values are dropped; non-numeric values are rejected.

```csv
X,M,Y,age,severity
1,2.294512,3.676332,71.7,4.2
0,2.399655,3.790536,40.5,4.9
...
```

### Summary parameters

```bash
clinical-mediation analyze \
  --a 0.50 --b 0.40 --c-prime 0.10 \
  --se-a 0.05 --se-b 0.06 --se-c-prime 0.04 \
  --n 240 --monte-carlo 2000 --seed 42 \
  --json -
```

### Sensitivity analysis

```bash
clinical-mediation sensitivity \
  --data examples/subject_level.csv \
  --covariates age,severity \
  --rho-min -0.9 --rho-max 0.9 --steps 37 \
  --csv sensitivity.csv \
  --svg sensitivity.svg
```

Interpretation: `rho*` is the residual correlation at which the ACME crosses
zero. A confounder that induces at least that much residual correlation (in
absolute value) would overturn the sign of the estimated indirect effect.

### Figures, validation and demo

```bash
clinical-mediation plot --data examples/subject_level.csv \
  --covariates age,severity --out-dir figures

clinical-mediation validate --json validation.json

clinical-mediation demo --out-dir demo --bootstrap 1000 --monte-carlo 4000
```

Every analysis command accepts `--json [PATH]`, `--csv [PATH]`, `--md [PATH]`
and `--svg [PATH]`; omit the path or use `-` to write to standard output. With
no output flags a human-readable report is printed.

## Python API

```python
from clinical_mediation import (
    analyze_summary,
    analyze_csv,
    load_csv,
    sensitivity_curve,
    path_svg,
    sensitivity_svg,
)

# Summary mode
result = analyze_summary(
    a=0.50, b=0.40, c_prime=0.10,
    se_a=0.05, se_b=0.06, se_c_prime=0.04,
    n=240, monte_carlo=2000, seed=42,
)
print(result.acme, result.ade, result.total)
print(result.sobel_z, result.delta_ci["acme"])

# Subject-level mode
result = analyze_csv(
    "examples/subject_level.csv",
    covariates=["age", "severity"],
    bootstrap=2000,
    monte_carlo=2000,
    seed=42,
)
curve = sensitivity_curve(result, rho_min=-0.9, rho_max=0.9, steps=37)
print(curve.rho_star, curve.r2_product_star)

# Zero-dependency SVG strings
open("path.svg", "w").write(path_svg(result))
open("sensitivity.svg", "w").write(sensitivity_svg(curve))
```

The result object exposes `to_dict()`, `to_json()`, `to_csv()`,
`to_markdown()` and `summary_text()`. The sensitivity object exposes the same
serialization surface plus `point_at(rho)`.

## Model and estimators

For subject `i` with exposure `X_i`, mediator `M_i`, outcome `Y_i` and
covariates `Z_i`:

```text
M_i = i_M + a X_i + z_M' Z_i + e_Mi
Y_i = i_Y + c' X_i + b M_i + z_Y' Z_i + e_Yi
```

Both equations are estimated by OLS with classical (homoskedastic) standard
errors. Define:

| Quantity | Definition |
|:--|:--|
| ACME (natural indirect effect) | `a * b` |
| ADE (natural direct effect) | `c'` |
| Total effect | `c' + a * b` |
| Proportion mediated | `a*b / (c' + a*b)` |

Inference:

- **Delta-method ACME SE**: `sqrt(b² se_a² + a² se_b²)`. The coefficients come
  from separate regressions, so their estimation errors are uncorrelated in the
  linear model.
- **Total-effect SE** includes the within-outcome covariance of `b` and `c'`:
  `sqrt(se_c'² + b² se_a² + a² se_b² + 2 a Cov(b, c'))`.
- **Proportion-mediated SE** uses the ratio gradient with respect to
  `(a, b, c')`.
- **Sobel test**: `z = ab / se_acme`, two-sided normal p-value.
- **Monte Carlo CI**: draws `a`, `b`, `c'` from their joint normal sampling
  distribution with the estimated covariance, then takes equal-tailed
  percentiles. Fully seeded and reproducible.
- **Bootstrap CI**: resamples subjects with replacement, refits both OLS
  models, and takes equal-tailed percentile intervals. Fully seeded.

## Imai sensitivity analysis

Unmeasured mediator-outcome confounding is parameterized by
`rho = corr(e_M, e_Y)`. Under the linear model, the observed OLS coefficients
are consistent at `rho = 0`, and for a candidate `rho`:

```text
b(rho)    = b_hat - rho * sd_M / sd_Y
c'(rho)   = c'_hat + rho * a * sd_Y / sd_M
ACME(rho) = a * b(rho)
ADE(rho)  = c'(rho)
Total     = c'_hat + a * b_hat          (invariant in rho)
```

The exact zero crossing is

```text
rho* = b_hat * sd_M / sd_Y
```

and is reported only when it lies inside the requested range. The curve also
reports the `R²_M × R²_Y` product, where

```text
R²_M(rho) = rho² sd_M² / Var(M)
R²_Y(rho) = rho² sd_Y² / Var(Y)
```

`rho_from_r2_product()` inverts the product back to `|rho|` (the sign is not
identified by the product alone). In summary mode, residual standard deviations
and total variances default to 1; pass `--sd-m`, `--sd-y`, `--var-m`, and
`--var-y` when known so that `rho*` and `R²` are on the original scale.

## R 4.6.1 cross-verification

`tests/r_verify.R` independently fits both regressions with base-R `lm()`,
derives every effect and CI with base-R linear algebra, and writes full
double-precision results. The Python test suite compares every value against
the package at `<= 1e-6` across three fixtures: no covariates, one covariate,
and two covariates.

| Quantity group | Fixtures | Observed maximum absolute difference |
|:--|:--:|--:|
| Path coefficients and standard errors | 3 | `6.4e-16` |
| ACME, ADE, total, proportion mediated | 3 | `4.2e-15` |
| Sobel, delta CIs, standard errors | 3 | `1.1e-14` |
| Imai `rho*`, ACME/ADE, `R²` product | 3 | `3.0e-15` |
| Residual SDs, variances, covariance, df | 3 | `4.4e-16` |

All groups are far below the required `1e-6` tolerance. CI runs the parity
suite on R 4.6.1 in a dedicated job.

## Validation

```bash
clinical-mediation validate
```

The `validate` command simulates a known linear mediation dataset, refits the
model, and checks path recovery, effect identities, Sobel p-value range, delta
and Monte Carlo interval ordering, sensitivity consistency, the closed-form
`rho*`, total-effect invariance, and inversion of the `R²` product. It exits
non-zero if any check fails.

## Testing and packaging

```bash
python -m pytest -q                 # 489 tests
python -m build                     # wheel + sdist
python -m twine check dist/*
```

Continuous integration runs:

- Python 3.10, 3.11 and 3.12 on Ubuntu,
- the full pytest suite,
- wheel and sdist build plus `twine check`,
- a dedicated R 4.6.1 base-R parity job.

## Compliance note

This package is research and educational software, not a medical device and
not clinical decision support. It does not diagnose, treat, or recommend care.
It processes data locally, collects no telemetry, and requires no protected
health information to be transmitted; users are responsible for de-identification
and for institutional review, privacy, and security requirements.

Causal interpretation of the estimates requires the standard identification
assumptions for natural effects: no unmeasured exposure-mediator or
exposure-outcome confounding, no mediator-outcome confounding affected by the
exposure, consistency, positivity, and correct model specification. The Imai
sensitivity analysis quantifies only unmeasured mediator-outcome confounding in
the linear model. It does not address other assumption violations, model
misspecification, or measurement error. Estimates should be reported with
their uncertainty and sensitivity results, not as definitive clinical effects.

## Citation

If you use this software, cite it using [CITATION.cff](CITATION.cff). The
statistical methods follow:

- Imai, K., Keele, L., & Tingley, D. (2010). A general approach to causal
  mediation analysis. *Psychological Methods*, 15(4), 309–334.
- Imai, K., Keele, L., & Yamamoto, T. (2010). Identification, inference and
  sensitivity analysis for causal mediation effects. *Statistical Science*,
  25(1), 51–71.
- Sobel, M. E. (1982). Asymptotic confidence intervals for indirect effects in
  structural equation models. *Sociological Methodology*, 13, 290–312.
- VanderWeele, T. J. (2015). *Explanation in Causal Inference: Methods for
  Mediation and Interaction*. Oxford University Press.

## License

MIT. See [LICENSE](LICENSE).
