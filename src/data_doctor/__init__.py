"""
Data Doctor - A lightweight, config-driven data quality framework.

This package provides tools for:
- Schema validation against expected definitions
- Anomaly detection (volume, freshness, distribution checks)
- Quality metrics storage and trend analysis
- Alerting via webhooks (Slack, Discord, PagerDuty)
"""

__version__ = "0.1.0"

from data_doctor.validator import SchemaValidator
from data_doctor.anomaly import AnomalyDetector
from data_doctor.metrics import MetricsStore
from data_doctor.alerts import AlertManager
from data_doctor.config import Config

__all__ = [
    "SchemaValidator",
    "AnomalyDetector",
    "MetricsStore",
    "AlertManager",
    "Config",
    "__version__",
]
