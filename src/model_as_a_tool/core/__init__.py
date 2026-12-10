"""Core tool functions. Adapters (MCP, CLI) are thin wrappers around these."""

from .anomaly import detect_anomalies, detect_change_points
from .data import list_datasets, register_dataset
from .explore import describe_series, plot_series, view_series
from .forecast import backtest_compare, forecast
from .gaps import fill_gaps
from .optimize import suggest_next_setpoint
from .quality import check_quality
from .relations import compare_windows, lagged_correlation, relation_check
from .rul import estimate_rul
from .signature import characterize_change
from .softsensor import estimate_quality
from .similarity import classify_window, find_similar

__all__ = [
    "backtest_compare",
    "characterize_change",
    "check_quality",
    "classify_window",
    "compare_windows",
    "describe_series",
    "estimate_quality",
    "estimate_rul",
    "detect_anomalies",
    "detect_change_points",
    "fill_gaps",
    "find_similar",
    "forecast",
    "lagged_correlation",
    "list_datasets",
    "plot_series",
    "register_dataset",
    "relation_check",
    "suggest_next_setpoint",
    "view_series",
]
