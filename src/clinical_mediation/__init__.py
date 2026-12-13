"""Clinical causal mediation analysis with Imai sensitivity analysis.

Pure Python standard library implementation of the linear structural
mediation model with continuous mediator and outcome, exact ACME/ADE/total
effects, Sobel and delta-method inference, seeded Monte Carlo and
nonparametric bootstrap confidence intervals, and the Imai et al. residual
correlation sensitivity analysis.

Examples
--------
>>> from clinical_mediation import analyze_summary
>>> res = analyze_summary(a=0.5, b=0.4, c_prime=0.1,
...                       se_a=0.05, se_b=0.06, se_c_prime=0.04)
>>> round(res.acme, 10)
0.2
"""

from .core import (
    SubjectData,
    MediationResult,
    analyze_csv,
    analyze_subject_data,
    analyze_summary,
    load_csv,
)
from .sensitivity import (
    SensitivityResult,
    sensitivity_curve,
)
from .plotting import path_svg, sensitivity_svg, write_svg
from .validation import simulate_dataset, run_validation

__version__ = "1.0.0"
__all__ = [
    "SubjectData",
    "MediationResult",
    "analyze_csv",
    "analyze_subject_data",
    "analyze_summary",
    "load_csv",
    "SensitivityResult",
    "sensitivity_curve",
    "path_svg",
    "sensitivity_svg",
    "write_svg",
    "simulate_dataset",
    "run_validation",
    "__version__",
]
