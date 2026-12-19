"""Diagnostic, calibration, online change-point, and trace-viewer tools for TrajAudit."""

from .calibration import (
    IsotonicCalibrator,
    PlattCalibrator,
    TemperatureScaler,
    TraceFeatures,
    adaptive_ece,
    auroc,
    brier_score,
    evaluate_calibration,
    evaluate_run_directory,
    extract_trace_features,
    mcnemar_exact_test,
    risk_coverage_curve,
    uniform_ece,
)
from .cusum import OnlineCusumDetector, compute_causal_signals, run_online_cusum
from .html_viewer import generate_html_report
from .ssf_audit import (
    SSF_ERROR_KEYWORDS,
    SSF_LENGTH_THRESHOLD,
    apply_ssf_to_steps,
    audit_ssf_corpus,
    audit_ssf_instance,
)

__all__ = [
    "IsotonicCalibrator",
    "OnlineCusumDetector",
    "PlattCalibrator",
    "SSF_ERROR_KEYWORDS",
    "SSF_LENGTH_THRESHOLD",
    "TemperatureScaler",
    "TraceFeatures",
    "adaptive_ece",
    "apply_ssf_to_steps",
    "audit_ssf_corpus",
    "audit_ssf_instance",
    "auroc",
    "brier_score",
    "compute_causal_signals",
    "evaluate_calibration",
    "evaluate_run_directory",
    "extract_trace_features",
    "generate_html_report",
    "mcnemar_exact_test",
    "risk_coverage_curve",
    "run_online_cusum",
    "uniform_ece",
]
