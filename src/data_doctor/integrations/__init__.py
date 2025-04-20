"""Orchestrator integrations for Data Doctor.

Provides helpers for integrating data quality checks with:
- Apache Airflow
- Dagster
"""

from data_doctor.integrations.core import DataQualityCheck, run_quality_check

__all__ = ["DataQualityCheck", "run_quality_check"]
