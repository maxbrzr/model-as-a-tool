"""Core tool functions. Adapters (MCP, CLI) are thin wrappers around these."""

from .anomaly import detect_anomalies, detect_change_points
from .data import list_datasets, register_dataset
from .explore import describe_series, plot_series, view_series
from .forecast import backtest_compare, forecast
from .quality import check_quality
from .relations import compare_windows, lagged_correlation, relation_check
from .similarity import classify_window, find_similar

__all__ = [
    "backtest_compare",
    "check_quality",
    "classify_window",
    "compare_windows",
    "describe_series",
    "detect_anomalies",
    "detect_change_points",
    "find_similar",
    "forecast",
    "lagged_correlation",
    "list_datasets",
    "plot_series",
    "register_dataset",
    "relation_check",
    "view_series",
]
